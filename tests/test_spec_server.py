#!/usr/bin/env python3
"""Unit tests for copy-drafting speculative decoding in server/inkling_server.py (no GPU/.so required)."""
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "server"))

import inkling_server as srv  # type: ignore[import-not-found]  # noqa: E402


class StubTokenizer:
    """Minimal ByteLevel-like tokenizer stub supporting decode(ids, skip_special_tokens=False)."""

    def __init__(self, id_to_bytes, specials):
        self.id_to_bytes = dict(id_to_bytes)
        self.specials = dict(specials)
        self.tok_to_id = {v: k for k, v in specials.items()}

    def token_to_id(self, s):
        return self.tok_to_id.get(s)

    def encode(self, text, add_special_tokens=False):
        ids = []
        for ch in text.encode("utf-8"):
            ids.append(ch + 100)
        return SimpleNamespace(ids=ids)

    def decode(self, ids, skip_special_tokens=False):
        buf = bytearray()
        out = []
        for tid in ids:
            if tid in self.specials:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                if not skip_special_tokens:
                    out.append(self.specials[tid])
            elif tid in self.id_to_bytes:
                buf.extend(self.id_to_bytes[tid])
            else:
                buf.extend(bytes([tid - 100]) if 100 <= tid < 356 else b"?")
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)


def make_specials():
    return {
        1: srv.T_MODEL,
        2: srv.T_THINK,
        3: srv.T_TEXT,
        4: srv.T_TOOL,
        5: srv.T_END,
        6: srv.T_STOP,
        7: "<|endoftext|>",
    }


class MockEngine:
    """Deterministic/logit-table mock of Engine verifying exact commit() & KV state invariants."""

    def __init__(self, n_vocab, n_ctx, next_fn, logits_fn=None):
        self.n_vocab = n_vocab
        self.n_ctx = n_ctx
        self.next_fn = next_fn
        self.logits_fn = logits_fn
        self.logits = np.zeros(n_vocab, dtype=np.float32)
        self.tokens = []
        self.committed_hist = []  # exact token sequence committed to conv history
        self.kv_slots = {}        # pos -> tok (simulates speculative KV overwrite + rollback)
        self.uncommitted_verify = False
        self.calls = {"prefill": 0, "step": 0, "verify": 0, "commit": 0, "dspark_inject": 0, "dspark_draft": 0}
        self.tok_override: list | None = None  # tests force exact tokens through the drafter
        self.dspark_draft_fn: Callable | None = None
        self.dspark_logits_fn: Callable | None = None
        self.has_dspark = False

    def broken(self):
        return False

    def _fill_logits(self, seq):
        if self.logits_fn is not None:
            self.logits[:] = self.logits_fn(seq)
        else:
            self.logits.fill(-10.0)
            self.logits[self.next_fn(seq)] = 10.0

    def load_prompt(self, toks):
        self.calls["prefill"] += 1
        self.tokens = list(toks)
        self.committed_hist = list(toks)
        self.kv_slots = {i: t for i, t in enumerate(toks)}
        self.dspark_injected_until = len(toks)
        self._fill_logits(self.committed_hist)
        return len(toks)

    def step(self, tok, pos):
        assert not self.uncommitted_verify, "step() called with uncommitted verify()"
        assert pos == len(self.committed_hist), f"step pos={pos} != hist={len(self.committed_hist)}"
        self.calls["step"] += 1
        self.committed_hist.append(tok)
        self.kv_slots[pos] = tok
        self._fill_logits(self.committed_hist)

    def step_argmax(self, tok, pos):
        self.step(tok, pos)
        return int(np.argmax(self.logits))

    def verify(self, toks, pos0):
        assert not self.uncommitted_verify, "verify() called before commit()"
        assert pos0 == len(self.committed_hist), f"verify pos0={pos0} != hist={len(self.committed_hist)}"
        assert pos0 + len(toks) <= self.n_ctx, "verify exceeded n_ctx"
        self.calls["verify"] += 1
        self.uncommitted_verify = True
        self._pending_batch = list(toks)
        self._pending_pos0 = pos0
        out = np.zeros((len(toks), self.n_vocab), dtype=np.float32)
        seq = list(self.committed_hist)
        for i, tok in enumerate(toks):
            self.kv_slots[pos0 + i] = tok
            seq.append(tok)
            if self.logits_fn is not None:
                out[i] = self.logits_fn(seq)
            else:
                out[i].fill(-10.0)
                out[i, self.next_fn(seq)] = 10.0
        return out

    def verify_argmax(self, toks, pos0):
        vl = self.verify(toks, pos0)
        return [int(np.argmax(vl[i])) for i in range(len(toks))]

    def commit(self, keep):
        assert self.uncommitted_verify, "commit() without verify()"
        assert 0 <= keep <= len(self._pending_batch)
        self.calls["commit"] += 1
        self.committed_hist.extend(self._pending_batch[:keep])
        self.uncommitted_verify = False

    def dspark_inject(self, n, pos0):
        assert pos0 == self.dspark_injected_until, f"inject pos0={pos0} != {self.dspark_injected_until}"
        assert pos0 + n <= len(self.committed_hist), "inject past committed target hist"
        self.calls["dspark_inject"] += 1
        self.dspark_injected_until = pos0 + n

    # the server's name since DFlash2: one inject for whichever drafter is open
    drafter_inject = dspark_inject

    def dspark_draft_greedy(self, last_tok, pos0, k):
        assert self.dspark_injected_until == pos0, f"draft pos0={pos0} != injected={self.dspark_injected_until}"
        self.calls["dspark_draft"] += 1
        assert self.dspark_draft_fn is not None, "no drafter drafted through this engine"
        return list(self.dspark_draft_fn(last_tok, pos0, k))

    def dspark_backbone(self, last_tok, pos0, k):
        assert self.dspark_injected_until == pos0
        self.calls["dspark_draft"] += 1
        self._dspark_pos0 = pos0

    def dspark_markov_step(self, slot, prev_tok):
        assert self.dspark_logits_fn is not None, "no drafter logits through this engine"
        return self.dspark_logits_fn(self._dspark_pos0 + slot, prev_tok)


def make_server(eng, tok, spec_copy=False, spec_dspark=None, spec_draft_k=3, spec_min_match=8, max_tokens=256):
    s = object.__new__(srv.Server)
    s.args = SimpleNamespace(
        reasoning_effort="low",
        max_tokens=max_tokens,
        temperature=0.0,
        spec_copy=spec_copy,
        spec_dspark=spec_dspark,
        spec_draft_k=spec_draft_k,
        spec_min_match=spec_min_match,
    )
    s.tok = tok
    s.tmpl = SimpleNamespace(render=lambda **kw: "")
    s.ids = {name: tok.token_to_id(name) for name in (srv.T_MODEL, srv.T_THINK, srv.T_TEXT, srv.T_TOOL, srv.T_END, srv.T_STOP)}
    s.eos_id = tok.token_to_id("<|endoftext|>")
    s.eng = eng
    s.rng = np.random.default_rng(123)
    s.render = lambda body: ""
    s.stats = {"started": 0, "requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "gen_s": 0.0, "last": None, "last_at": None}
    return s


def test_engine_broken_flag():
    """Engine.broken(): the live flag from the library's ink_alive(); libraries without it are never "broken"."""
    eng = srv.Engine.__new__(srv.Engine)
    eng.h = object()
    eng.has_alive = True
    eng.lib = SimpleNamespace(ink_alive=lambda h: 0)
    assert eng.broken()
    eng.lib = SimpleNamespace(ink_alive=lambda h: 1)
    assert not eng.broken()
    eng.has_alive = False  # a library predating ink_alive keeps the previous behaviour
    eng.lib = object()
    assert not eng.broken()


def test_prompt_lookup_drafter_invariants():
    prompt = [10, 11, 12, 13, 14, 15, 16, 17, 99, 98, 97]
    d = srv.PromptLookupDrafter(prompt, min_match=4)
    # Current suffix [17, 99, 98, 97] must never match itself
    assert d.propose(4) == []
    # Append [10, 11, 12, 13]: matches earlier occurrence of length 4 -> predicts [14, 15, 16, 17]
    for tok in (10, 11, 12, 13):
        d.append(tok)
    assert d.propose(4) == [14, 15, 16, 17]
    assert d.propose(2) == [14, 15]
    assert d.propose(0) == []

    # Longest match preferred (8 over 4) and latest occurrence wins
    d2 = srv.PromptLookupDrafter(
        [1, 2, 3, 4, 5, 6, 7, 8, 50, 51, 9, 9, 5, 6, 7, 8, 60, 61, 1, 2, 3, 4, 5, 6, 7, 8],
        min_match=4,
        n_grams=(8, 4),
    )
    assert d2.propose(2) == [50, 51]  # 8-gram match [1..8] beats 4-gram [5..8] -> [60, 61]

    d2.reset([1, 2, 3])
    assert d2.propose(3) == []


def test_greedy_equivalence_full_partial_and_zero_accept():
    # Prompt contains repeated 10-token segments; target follows part of them, diverges, then hits another match
    seg_a = list(range(200, 212))  # 12 bytes
    seg_b = list(range(220, 232))  # 12 bytes
    prompt = [1, 3] + seg_a + [40, 41, 42] + seg_b + [5]
    # Desired generated stream:
    # [1, 3] + seg_a (full accept on draft) + [99] (0-accept mismatch!) + seg_b[:9] + [245, 246] (partial accept) + [5, 6]
    desired = [1, 3] + seg_a + [99] + seg_b[:9] + [245, 246, 5, 6]

    def oracle(seq):
        gen_len = len(seq) - len(prompt)
        return desired[gen_len] if gen_len < len(desired) else 6

    tok = StubTokenizer({}, make_specials())
    body = {"messages": [], "temperature": 0.0, "max_tokens": 128}

    # Baseline (no spec decode)
    eng_base = MockEngine(400, 512, oracle)
    eng_base.tok_override = prompt
    s_base = make_server(eng_base, tok, spec_copy=False)
    s_base.tok.encode = lambda text, add_special_tokens=False: SimpleNamespace(ids=list(prompt))
    events_base = []
    res_base = s_base.generate(body, lambda k, v: events_base.append((k, v)))

    for k in (1, 3, 7):
        eng_spec = MockEngine(400, 512, oracle)
        s_spec = make_server(eng_spec, tok, spec_copy=True, spec_draft_k=k, spec_min_match=8)
        s_spec.tok.encode = lambda text, add_special_tokens=False: SimpleNamespace(ids=list(prompt))
        events_spec = []
        res_spec = s_spec.generate(body, lambda kind, v: events_spec.append((kind, v)))

        assert res_spec["finish"] == res_base["finish"] == "stop"
        assert res_spec["timing"]["completion_tokens"] == res_base["timing"]["completion_tokens"]
        assert res_spec["timing"]["spec_accepted"] > 0
        assert events_spec == events_base
        assert eng_spec.tokens == eng_base.tokens
        assert eng_spec.committed_hist == eng_base.committed_hist
        assert not eng_spec.uncommitted_verify
        assert eng_spec.calls["verify"] > 0


def test_mid_draft_stop_and_max_new_boundaries():
    # Prompt ends with 8 tokens that earlier preceded [101, 102, T_STOP, 103]
    prefix = [110, 111, 112, 113, 114, 115, 116, 117]
    prompt = [1, 3] + prefix + [101, 102, 6, 103] + prefix
    desired = [1, 3, 101, 102, 6, 999]  # stop token appears at draft index 2

    def oracle(seq):
        return desired[len(seq) - len(prompt)]

    tok = StubTokenizer({}, make_specials())
    tok.encode = lambda text, add_special_tokens=False: SimpleNamespace(ids=list(prompt))

    eng = MockEngine(1024, 512, oracle)
    s = make_server(eng, tok, spec_copy=True, spec_draft_k=3, spec_min_match=8)
    # Prefix before stop: first 2 tokens [1, 3] generated normally, then prefix matches!
    # Wait: prompt already ends with `prefix`, so after emitting t=1, suffix is `prefix + [1]` (no match).
    # Test explicit mid-draft stop by ending prompt with `prefix[:-1]` and generating `prefix[-1]` first.
    prompt2 = [1, 3] + prefix + [101, 102, 6, 103] + prefix[:-1]
    desired2 = [prefix[-1], 101, 102, 6, 999]
    tok.encode = lambda text, add_special_tokens=False: SimpleNamespace(ids=list(prompt2))
    eng = MockEngine(1024, 512, lambda seq: desired2[len(seq) - len(prompt2)])
    s = make_server(eng, tok, spec_copy=True, spec_draft_k=3, spec_min_match=8)
    ev = []
    res = s.generate({"messages": [], "temperature": 0.0}, lambda k, v: ev.append((k, v)))
    assert res["finish"] == "stop"
    # Stop token (6) is at draft[2]: only [prefix[-1], 101, 102] are committed; 6 is NOT committed
    assert eng.committed_hist == prompt2 + [prefix[-1], 101, 102]
    assert eng.tokens == eng.committed_hist
    assert res["timing"]["completion_tokens"] == 4  # prefix[-1], 101, 102, 6
    assert not eng.uncommitted_verify

    # max_new clipping: max_new=3 must stop cleanly at 3 tokens without exceeding max_new
    eng2 = MockEngine(1024, 512, lambda seq: desired2[len(seq) - len(prompt2)])
    s2 = make_server(eng2, tok, spec_copy=True, spec_draft_k=7, spec_min_match=8, max_tokens=3)
    res2 = s2.generate({"messages": [], "temperature": 0.0, "max_tokens": 3}, lambda k, v: None)
    assert res2["finish"] == "length"
    assert res2["timing"]["completion_tokens"] == 3
    assert not eng2.uncommitted_verify

    # n_ctx clipping: leave just enough room for 2 more tokens
    n_ctx = len(prompt2) + 3
    eng3 = MockEngine(1024, n_ctx, lambda seq: desired2[len(seq) - len(prompt2)])
    s3 = make_server(eng3, tok, spec_copy=True, spec_draft_k=7, spec_min_match=8)
    res3 = s3.generate({"messages": [], "temperature": 0.0}, lambda k, v: None)
    assert res3["timing"]["completion_tokens"] <= 2
    assert len(eng3.committed_hist) <= n_ctx - 1
    assert not eng3.uncommitted_verify


def test_multibyte_utf8_and_tool_call_burst_streaming():
    emoji_bytes = list("🚀✨".encode("utf-8"))  # 4-byte + 3-byte UTF-8 characters
    tool_json = list(b'{"name":"ping","args":{"x":1}}')
    prefix = [100 + b for b in b"prefix01"]

    id_to_bytes = {100 + b: bytes([b]) for b in range(256)}
    for i, b in enumerate(emoji_bytes):
        id_to_bytes[400 + i] = bytes([b])
    emoji_toks = list(range(400, 400 + len(emoji_bytes)))
    tool_toks = [100 + b for b in tool_json]
    # Prompt has [T_MODEL, T_TEXT] + prefix + emoji + ... and ends with [T_MODEL, T_TEXT] + prefix[:-1]
    prompt = [1, 3] + prefix + emoji_toks + [5, 1, 4] + tool_toks + [5, 6] + [1, 3] + prefix[:-1]
    desired = [1, 3] + prefix + emoji_toks + [5, 1, 4] + tool_toks + [5, 6]

    tok = StubTokenizer(id_to_bytes, make_specials())
    tok.encode = lambda text, add_special_tokens=False: SimpleNamespace(ids=list(prompt))

    eng = MockEngine(600, 512, lambda seq: desired[len(seq) - len(prompt)] if len(seq) - len(prompt) < len(desired) else 6)
    s = make_server(eng, tok, spec_copy=True, spec_draft_k=7, spec_min_match=8)
    ev = []
    res = s.generate({"messages": [], "temperature": 0.0}, lambda k, v: ev.append((k, v)))
    assert res["finish"] == "tool_calls"
    text_out = "".join(v for k, v in ev if k == "content")
    assert "\ufffd" not in text_out
    assert text_out == "prefix01🚀✨"
    assert len(res["tool_calls"]) == 1
    assert res["tool_calls"][0]["function"]["name"] == "ping"
    assert res["tool_calls"][0]["function"]["arguments"] == '{"x": 1}'


def test_lossless_probabilistic_rejection_sampling():
    rng = np.random.default_rng(2026)
    logits = np.array([2.1, 1.4, 0.3, -1.2, -20.0], dtype=np.float32)

    # Edge case 1: drafted token has 0 probability under top_k=1 -> always rejected, returns argmax
    vlogits_k1 = np.stack([logits, logits])
    a, nxt = srv.verify_accept_probabilistic([1], vlogits_k1, temperature=1.0, top_p=1.0, top_k=1, rng=rng)
    assert (a, nxt) == (0, 0)

    # Edge case 2: drafted token has probability 1.0 under top_k=1 -> always accepted
    a2, nxt2 = srv.verify_accept_probabilistic([0], vlogits_k1, temperature=1.0, top_p=1.0, top_k=1, rng=rng)
    assert (a2, nxt2) == (1, 0)

    # Statistical equivalence: arbitrary wrong/partially-matching draft distribution must yield exact target distribution
    idx, target_p = srv.filtered_probs(logits, temperature=0.8, top_p=0.92, top_k=4)
    expected = np.zeros(5, dtype=np.float64)
    for t_idx, p_val in zip(idx, target_p):
        expected[t_idx] = p_val

    vlogits = np.stack([logits, logits])
    counts = np.zeros(5, dtype=np.int64)
    trials = 150000
    for i in range(trials):
        draft_tok = i % 5  # intentionally cycle over every token, including out-of-nucleus token 4
        acc, nxt = srv.verify_accept_probabilistic([draft_tok], vlogits, temperature=0.8, top_p=0.92, top_k=4, rng=rng)
        emitted = draft_tok if acc == 1 else nxt
        counts[emitted] += 1

    empirical = counts / trials
    max_err = float(np.max(np.abs(empirical - expected)))
    assert max_err < 0.005, f"max distribution error {max_err:.5f}: empirical={empirical}, expected={expected}"


def test_dspark_speculative_rejection_sampling():
    rng = np.random.default_rng(777)
    target_logits = np.array([2.4, 1.7, 0.9, -0.3, -2.5], dtype=np.float32)
    draft_logits = np.array([1.1, 2.2, 1.5, 0.2, -1.0], dtype=np.float32)

    idx_p, target_p = srv.filtered_probs(target_logits, temperature=1.0, top_p=0.95, top_k=5)
    expected = np.zeros(5, dtype=np.float64)
    for tid, pval in zip(idx_p, target_p):
        expected[tid] = pval

    idx_q, q_p = srv.filtered_probs(draft_logits, temperature=1.0, top_p=0.95, top_k=5)
    vlogits = np.stack([target_logits, target_logits])

    counts = np.zeros(5, dtype=np.int64)
    trials = 120000
    for _ in range(trials):
        d = int(rng.choice(idx_q, p=q_p))
        acc, nxt = srv.verify_accept_spec_probabilistic([d], [(idx_q, q_p)], vlogits, 1.0, 0.95, 5, rng)
        emitted = d if acc == 1 else nxt
        counts[emitted] += 1

    empirical = counts / trials
    max_err = float(np.max(np.abs(empirical - expected)))
    assert max_err < 0.005, f"DSpark lossless rejection error {max_err:.5f}: emp={empirical}, exp={expected}"


def test_dspark_server_loop_greedy_stop_and_prob():
    prompt = [1, 3, 10, 11]
    desired = [12, 13, 14, 15, 16, 6]  # ends cleanly at T_STOP (6) inside second verify round
    tok = StubTokenizer({}, make_specials())
    tok.encode = lambda text, add_special_tokens=False: SimpleNamespace(ids=list(prompt))

    eng = MockEngine(20, 128, lambda seq: desired[len(seq) - len(prompt)] if len(seq) - len(prompt) < len(desired) else 6)
    eng.has_dspark = True
    # Imperfect drafter: misses 3rd token in first round (14 vs 19), perfect in second round hitting T_STOP (6)
    eng.dspark_draft_fn = lambda last_tok, pos0, k: [13, 14, 19][:k] if pos0 == 4 else [16, 6, 18][:k]
    s = make_server(eng, tok, spec_dspark="dummy.gguf", spec_draft_k=3)
    res = s.generate({"messages": [], "temperature": 0.0}, lambda k, v: None)
    assert res["finish"] == "stop"
    assert res["timing"]["completion_tokens"] == len(desired)
    assert res["timing"]["spec_steps"] == 2
    assert eng.dspark_injected_until == len(prompt) + len(desired) - 1  # T_STOP is not committed
    assert eng.committed_hist == prompt + desired[:-1]
    assert not eng.uncommitted_verify

    # Probabilistic mode with temperature=1.0 hitting max_tokens (keep non-special tokens 10..14 active)
    probs_target = np.full(20, -30.0, dtype=np.float32)
    probs_target[10:15] = np.array([2.0, 1.8, 1.2, 0.4, -0.5], dtype=np.float32)
    eng2 = MockEngine(20, 128, None, logits_fn=lambda seq: probs_target)
    eng2.has_dspark = True
    eng2.dspark_logits_fn = lambda pos, prev: np.where((np.arange(20) >= 10) & (np.arange(20) < 15), probs_target + 0.3, -30.0).astype(np.float32)
    s2 = make_server(eng2, tok, spec_dspark="dummy.gguf", spec_draft_k=3, max_tokens=10)
    res2 = s2.generate({"messages": [], "temperature": 1.0, "max_tokens": 10}, lambda k, v: None)
    assert res2["finish"] == "length"
    assert res2["timing"]["completion_tokens"] == 10
    assert res2["timing"]["spec_steps"] >= 2
    assert eng2.dspark_injected_until == len(eng2.committed_hist)
    assert not eng2.uncommitted_verify


@pytest.mark.parametrize("max_check,draft_k", [(8, 7), (16, 7), (4, 7)])
def test_copy_checks_stay_within_engine_max_check(max_check, draft_k):
    # With expert offload the engine reports max_check 8 (CpuExperts::run_batch takes at most 8 tokens): copy drafts
    # accepted whole must not grow the check past it ("cpu experts: at most 8 tokens per batch"). Without offload: 16.
    # Qwen4 reports its spec_max (4 by default): the first copy draft (--spec-draft-k, up to 7) must fit it as well
    # ("qwen4 engine: verify batch larger than spec_max()").
    seg = list(range(200, 260))  # a long stretch the answer copies verbatim, so every copy draft is kept whole
    prompt = [1, 3] + seg + [5]
    desired = [1, 3] + seg + [6]

    def oracle(seq):
        gen_len = len(seq) - len(prompt)
        return desired[gen_len] if gen_len < len(desired) else 6

    eng = MockEngine(400, 512, oracle)
    eng.max_check = max_check
    sizes = []
    verify = eng.verify
    eng.verify = lambda toks, pos0: (sizes.append(len(toks)), verify(toks, pos0))[1]
    s = make_server(eng, StubTokenizer({}, make_specials()), spec_copy=True, spec_draft_k=draft_k, spec_min_match=8)
    s.tok.encode = lambda p, add_special_tokens=False: SimpleNamespace(ids=list(prompt))
    res = s.generate({"messages": [], "temperature": 0.0, "max_tokens": 128}, lambda k, v: None)
    assert res["finish"] == "stop" and res["timing"]["spec_accepted"] > 0
    assert max(sizes) <= max_check
    assert max(sizes) == max_check  # long checks are still used up to the limit

# --------------------------------------------------------------------------------------------------
# GET /metrics

def parse_metrics(text):
    """Prometheus text format -> {'name{labels}': value}; checks every sample has HELP and TYPE first."""
    samples, typed = {}, set()
    for line in text.splitlines():
        if line.startswith("# TYPE "):
            typed.add(line.split()[2])
        elif line and not line.startswith("#"):
            key, val = line.rsplit(" ", 1)
            base = key.split("{", 1)[0]
            assert base in typed or base.rsplit("_", 1)[0] in typed, f"sample before its TYPE: {line}"
            samples[key] = float(val)
    return samples


def test_metrics_render_format():
    m = srv.Metrics()
    m.observe("generation_tokens_per_second", 12.0)
    m.observe("generation_tokens_per_second", 70.0)
    m.inc("http_requests_total", method="GET", path='/we"ird\\', code="200")
    s = parse_metrics(m.render([("x_gauge", "A gauge.", 3, {"a": "b"})]))
    assert s['arcangel_generation_tokens_per_second_bucket{le="10"}'] == 0
    assert s['arcangel_generation_tokens_per_second_bucket{le="15"}'] == 1
    assert s['arcangel_generation_tokens_per_second_bucket{le="80"}'] == 2
    assert s['arcangel_generation_tokens_per_second_bucket{le="+Inf"}'] == 2
    assert s["arcangel_generation_tokens_per_second_sum"] == 82.0
    assert s['arcangel_requests_total{finish="error"}'] == 0  # present before any request
    assert s["arcangel_completion_tokens_total"] == 0
    assert s['arcangel_http_requests_total{code="200",method="GET",path="/we\\"ird\\\\"}'] == 1
    assert s['x_gauge{a="b"}'] == 3


def test_generate_records_metrics():
    prompt = [1, 3, 10, 11, 12]
    desired = [1, 3, 20, 21, 22, 6]  # T_STOP is id 6
    tok = StubTokenizer({}, make_specials())
    eng = MockEngine(400, 512, lambda seq: desired[len(seq) - len(prompt)])
    s = make_server(eng, tok)
    s.tok.encode = lambda p, add_special_tokens=False: SimpleNamespace(ids=list(prompt))
    s.metrics = srv.Metrics()
    res = s.generate({"messages": [], "temperature": 0.0}, lambda k, v: None, arrived=srv.time.time() - 2.0)
    m = parse_metrics(s.metrics.render())
    assert res["finish"] == "stop"
    assert m['arcangel_requests_total{finish="stop"}'] == 1
    assert m["arcangel_prompt_tokens_total"] == len(prompt)
    assert m["arcangel_prompt_tokens_processed_total"] == len(prompt)
    assert m["arcangel_completion_tokens_total"] == res["timing"]["completion_tokens"] == len(desired)
    assert m["arcangel_time_to_first_token_seconds_count"] == 1
    assert m["arcangel_time_to_first_token_seconds_sum"] >= 2.0  # counts from arrival
    assert m['arcangel_request_duration_seconds_bucket{le="1"}'] == 0


def test_metrics_endpoint_over_http():
    import json
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    prompt = [1, 3, 10]
    desired = [1, 3, 20, 6]
    tok = StubTokenizer({}, make_specials())
    eng = MockEngine(400, 512, lambda seq: desired[len(seq) - len(prompt)])
    s = make_server(eng, tok)
    s.tok.encode = lambda p, add_special_tokens=False: SimpleNamespace(ids=list(prompt))
    s.args.name, s.args.kv_bits = "test-model", 8
    s.version, s.lock, s.metrics = "9.9.9", threading.Lock(), srv.Metrics()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(s))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps({"messages": [], "temperature": 0}).encode(),
                                     headers={"Content-Type": "application/json"})
        assert urllib.request.urlopen(req).status == 200
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/nope")
        r = urllib.request.urlopen(base + "/metrics")
        assert r.headers["Content-Type"].startswith("text/plain; version=0.0.4")
        m = parse_metrics(r.read().decode())
    finally:
        httpd.shutdown()
    assert m['arcangel_requests_total{finish="stop"}'] == 1
    assert m["arcangel_queue_wait_seconds_count"] == 1
    assert m["arcangel_requests_running"] == 0
    assert m["arcangel_requests_waiting"] == 0
    assert m["arcangel_context_size_tokens"] == 512
    assert m['arcangel_build_info{model="test-model",version="9.9.9"}'] == 1
    assert m['arcangel_http_requests_total{code="200",method="POST",path="/v1/chat/completions"}'] == 1
    assert m['arcangel_http_requests_total{code="404",method="GET",path="other"}'] == 1



def test_metrics_device_labels():
    """Several cards: every per-request family has one series a card from the start, and a request counts on its card."""
    m = srv.Metrics(devices=["1", "0"])
    s = parse_metrics(m.render())
    for dev in ("0", "1"):
        assert s[f'arcangel_requests_total{{device="{dev}",finish="stop"}}'] == 0
        assert s[f'arcangel_completion_tokens_total{{device="{dev}"}}'] == 0
        assert s[f'arcangel_generation_tokens_per_second_count{{device="{dev}"}}'] == 0
    assert "arcangel_completion_tokens_total" not in s  # no unlabelled series beside the cards'
    assert s["arcangel_queue_wait_seconds_count"] == 0  # the queue is the cards' together
    timing = {"prompt_tokens": 100, "prompt_processed": 80, "prompt_s": 0.5, "completion_tokens": 40, "gen_s": 0.5}
    m.request_done(timing, "stop", 0.0, 0.6, 1.1, device="0")
    s = parse_metrics(m.render())
    assert s['arcangel_requests_total{device="0",finish="stop"}'] == 1
    assert s['arcangel_requests_total{device="1",finish="stop"}'] == 0
    assert s['arcangel_completion_tokens_total{device="0"}'] == 40
    assert s['arcangel_completion_tokens_total{device="1"}'] == 0
    assert s['arcangel_generation_tokens_per_second_bucket{device="0",le="80"}'] == 1
    assert s['arcangel_generation_tokens_per_second_bucket{device="1",le="+Inf"}'] == 0
    assert s['arcangel_prefill_tokens_per_second_sum{device="0"}'] == 160.0


def test_metrics_device_label_one_engine(monkeypatch):
    """One engine: no device label unless ARCANGEL_DEVICE names its card."""
    monkeypatch.delenv("ARCANGEL_DEVICE", raising=False)
    assert srv.device_label(SimpleNamespace()) is None
    assert "arcangel_completion_tokens_total 0" in srv.Metrics(devices=[None]).render()
    monkeypatch.setenv("ARCANGEL_DEVICE", "1")
    assert srv.device_label(SimpleNamespace()) == "1"
    assert srv.device_label(SimpleNamespace(device=0)) == "0"


def test_metrics_gauges_one_series_a_card():
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    tok = StubTokenizer({}, make_specials())
    e0 = MockEngine(400, 98304, lambda seq: 6)
    e1 = MockEngine(400, 262144, lambda seq: 6)
    e0.device, e1.device = 0, 1
    e1.tokens = list(range(1000))
    s = make_server(e1, tok)
    s.engines = [e1, e0]
    s.pool, s.busy = threading.Condition(), [True, False]
    s.args.name, s.args.kv_bits, s.args.kv_bits_list = "test-model", 8, [8, 4]
    s.version, s.lock, s.metrics = "9.9.9", threading.Lock(), srv.Metrics(devices=["1", "0"])
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(s, metrics_only=True))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        m = parse_metrics(urllib.request.urlopen(f"http://127.0.0.1:{httpd.server_address[1]}/metrics").read().decode())
    finally:
        httpd.shutdown()
    assert m['arcangel_requests_running{device="1"}'] == 1
    assert m['arcangel_requests_running{device="0"}'] == 0
    assert m['arcangel_context_size_tokens{device="1"}'] == 262144
    assert m['arcangel_context_size_tokens{device="0"}'] == 98304
    assert m['arcangel_context_used_tokens{device="1"}'] == 1000
    assert m['arcangel_context_used_tokens{device="0"}'] == 0
    assert m['arcangel_kv_cache_bits{device="0"}'] == 4
    assert m["arcangel_requests_waiting"] == 0

def test_metrics_only_listener_serves_no_api():
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    tok = StubTokenizer({}, make_specials())
    s = make_server(MockEngine(400, 512, lambda seq: 6), tok)
    s.args.name, s.args.kv_bits = "test-model", 8
    s.version, s.lock, s.metrics = "9.9.9", threading.Lock(), srv.Metrics()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(s, metrics_only=True))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        assert urllib.request.urlopen(base + "/metrics").status == 200
        assert urllib.request.urlopen(base + "/health").status == 200
        for path, data in (("/stats", None), ("/v1/models", None), ("/v1/chat/completions", b"{}"), ("/tokenize", b"{}")):
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(urllib.request.Request(base + path, data=data))
            assert e.value.code == 404, path
    finally:
        httpd.shutdown()


def test_metrics_bad_requests_get_answers_and_bounded_labels():
    # a bad request line reaches send_response before path and command are set; made-up methods must not add series
    import socket
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    s = make_server(MockEngine(400, 512, lambda seq: 6), StubTokenizer({}, make_specials()))
    s.args.name, s.args.kv_bits = "test-model", 8
    s.version, s.lock, s.metrics = "9.9.9", threading.Lock(), srv.Metrics()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(s, metrics_only=True))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]

    def status(raw):
        with socket.create_connection(("127.0.0.1", port), timeout=5) as c:
            c.sendall(raw)
            return c.recv(64).split(b"\r\n")[0]

    try:
        assert b" 400 " in status(b"GET / extra HTTP/1.1\r\n\r\n")
        assert b" 414 " in status(b"GET /" + b"a" * 70000 + b" HTTP/1.1\r\n\r\n")
        for i in range(3):
            assert b" 501 " in status(f"FOO{i} / HTTP/1.1\r\nHost: x\r\n\r\n".encode())
        m = parse_metrics(urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics").read().decode())
    finally:
        httpd.shutdown()
    assert m['arcangel_http_requests_total{code="501",method="other",path="other"}'] == 3
    assert m['arcangel_http_requests_total{code="400",method="other",path="other"}'] == 1
    assert m['arcangel_http_requests_total{code="414",method="other",path="other"}'] == 1
    assert not any("FOO" in k for k in m)


@pytest.mark.parametrize("metrics_only", [False, True])
def test_metrics_integration_reports_broken_engine(metrics_only):
    import json
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    eng = MockEngine(400, 512, lambda seq: 6)
    eng.broken = lambda: True
    s = make_server(eng, StubTokenizer({}, make_specials()))
    s.version, s.metrics = "9.9.9", srv.Metrics()
    with ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(s, metrics_only=metrics_only)) as httpd:
        worker = threading.Thread(target=httpd.serve_forever, daemon=True)
        worker.start()
        try:
            url = f"http://127.0.0.1:{httpd.server_address[1]}/health"
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(url, timeout=5)
            with exc.value as response:
                assert response.code == 503
                assert json.load(response)["status"] == "engine-broken"
            assert parse_metrics(s.metrics.render())['arcangel_http_requests_total{code="503",method="GET",path="/health"}'] == 1
        finally:
            httpd.shutdown()
            worker.join()


@pytest.mark.parametrize("stream", [False, True])
def test_metrics_integration_counts_error_before_dead_engine_exit(stream):
    import json
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    eng = MockEngine(400, 512, lambda seq: 6)
    eng.broken = lambda: True
    s = make_server(eng, StubTokenizer({}, make_specials()))
    s.version, s.lock, s.metrics = "9.9.9", threading.Lock(), srv.Metrics()
    s.args.name = "test-model"
    observed = []
    exited = threading.Event()

    def fail(*args):
        raise RuntimeError("test shard failure")

    def record_exit():
        observed.append(parse_metrics(s.metrics.render())['arcangel_requests_total{finish="error"}'])
        exited.set()

    s.generate = fail
    s.exit_if_broken = record_exit
    with ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(s)) as httpd:
        worker = threading.Thread(target=httpd.serve_forever, daemon=True)
        worker.start()
        try:
            url = f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions"
            req = urllib.request.Request(url, data=json.dumps({"stream": stream}).encode())
            if stream:
                with urllib.request.urlopen(req, timeout=5) as res:
                    assert res.status == 200 and b"test shard failure" in res.read()
            else:
                with pytest.raises(urllib.error.HTTPError) as exc:
                    urllib.request.urlopen(req, timeout=5)
                with exc.value as res:
                    assert res.code == 500 and b"test shard failure" in res.read()
            assert exited.wait(5)
            assert observed == [1]
        finally:
            httpd.shutdown()
            worker.join()


# --------------------------------------------------------------------------------------------------
# prompt-cache snapshots (Engine.load_prompt): no GPU/.so required, the ctypes calls are stubbed

class _StashLib:
    """The snapshot calls load_prompt makes, by id, as the sequence the stub engine held. Restoring a stash puts its K/V
    rows back too; a plain snapshot holds the state alone, so the rows below it must still be that sequence's."""

    def __init__(self, eng):
        self.eng = eng
        self.seq = {srv.Engine.SNAP_ZERO: []}
        self.full = set()  # the ids that hold their rows
        self.rows = []  # the card's K/V rows, as tokens

    def sync(self):
        """The rows of what the engine read or generated since the last call."""
        self.rows[:len(self.eng.read)] = self.eng.read

    def ink_save(self, h, snap, pos):
        self.sync()
        if pos != len(self.eng.read):
            return -1  # snapshots are taken at the end of the sequence
        self.seq[snap] = list(self.eng.read)
        self.full.discard(snap)
        return 0

    def ink_restore(self, h, snap):
        self.sync()
        if snap not in self.seq:
            return -1
        seq = self.seq[snap]
        if snap in self.full:
            self.rows[:len(seq)] = seq
        assert self.rows[:len(seq)] == seq, "a state restored over another conversation's rows"
        self.eng.read = list(seq)
        return len(seq)

    def ink_stash(self, h, snap, sid):
        self.sync()
        seq = self.seq[snap]
        assert snap in self.full or self.rows[:len(seq)] == seq, "stashed another conversation's rows"
        self.seq[sid] = seq
        self.full.add(sid)
        return 0

    def ink_drop(self, h, sid):
        self.seq.pop(sid, None)
        self.full.discard(sid)
        return 0


def _logits_after(toks):
    """What the stub engine's logits are after reading `toks`: a function of the whole prefix."""
    out = np.zeros(16, dtype=np.float32)
    out[hash(tuple(toks)) % 16] = 1.0
    return out


def _bare_engine():
    """An Engine with the ctypes .so stubbed: load_prompt's bookkeeping, and logits that depend on what was read."""
    e = srv.Engine.__new__(srv.Engine)
    e.h = 1
    e.n_ctx = 1 << 20
    e.tokens = []
    e.stash_bpt = 1
    e.stash_budget = 1 << 40
    e.lib = _StashLib(e)
    e.logits = np.zeros(16, dtype=np.float32)
    e.read = []  # the engine's sequence, as prefill and restore leave it
    e.processed = []
    e.keep_replies = True  # as Qwen4

    def check(rc):
        assert rc >= 0
        return rc

    e.check = check

    def prefill(toks, start):
        assert toks, "a prefill of no tokens leaves the logits stale"
        assert start == len(e.read), "read from somewhere else than where the state is"
        e.lib.sync()
        e.read = e.read[:start] + list(toks)
        e.logits[:] = _logits_after(e.read)
        e.processed.append(len(toks))

    e.prefill = prefill
    return e


def _load(e, toks):
    e.load_prompt(toks)
    assert e.read == list(toks)
    assert np.array_equal(e.logits, _logits_after(toks)), "first-token logits do not belong to this prompt"
    e.logits[:] = 0  # generation overwrites them
    return e.processed.pop() if e.processed else 0


def test_an_exact_repeat_reads_nothing_and_keeps_its_logits():
    e = _bare_engine()
    p = list(range(1, 2000))
    assert _load(e, p) == len(p)
    e.tokens = p + [3, 4, 5]  # what generation leaves behind
    e.read = list(e.tokens)
    assert _load(e, p) == 0  # a retry of the same request: the prompt snapshot, with its logits
    assert _load(e, p[:-1]) == len(p) - 1  # a strict prefix of the snapshot cannot be rewound: read again
    assert _load(e, p[:-1] + [9]) == 1


def test_a_stashed_prompt_serves_a_shorter_prefix():
    # issue #24: long (74k) and its follow-up (long + 22) alternate with short requests. The follow-up came from long's
    # stash, but long itself -- a strict prefix of the live follow-up -- was read again on every pass.
    e = _bare_engine()
    long_p = list(range(1, 1100))  # >= Engine.STASH_MIN
    follow_p = long_p + [7] * 22
    short = [5, 6, 7]
    assert _load(e, long_p) == len(long_p)  # pass 1
    assert _load(e, short) == 3  # stashes long
    assert _load(e, follow_p) == 22  # from long's stash
    for _ in range(3):  # later passes
        assert _load(e, long_p) == 0  # long's stash, exactly (the live follow-up is stashed)
        assert _load(e, follow_p) == 0  # the follow-up's own stash, exactly
        assert _load(e, short) == 3
    assert sorted(len(p) for _, p in e.stash) == [len(long_p), len(follow_p)]
    assert set(e.stash_logits) == {sid for sid, _ in e.stash}


def test_the_bench_order_keeps_every_long_prompt_cached():
    # issue #14: bench/sbench.py "code edit follow long short" read long (86k) again on every pass: long, a strict
    # prefix of the live follow-up, and a third stashable conversation (edit) pushed each other out of a 2-entry stash
    e = _bare_engine()
    long_p = list(range(1000, 3000))
    reqs = {"code": [1, 2, 3], "edit": list(range(5000, 6200)), "follow": long_p + list(range(5, 27)), "long": long_p,
            "short": [7, 8, 9]}
    order = ["code", "edit", "follow", "long", "short"]
    for rep in range(4):
        read = {}
        for n in order:
            read[n] = _load(e, reqs[n])
            e.tokens = e.tokens + [42] * 5  # generation
            e.read = list(e.tokens)
        if rep >= 2:
            assert read == {"code": 3, "edit": 0, "follow": 0, "long": 0, "short": 3}


def _generate(e, n=5):
    e.tokens = e.tokens + [42] * n
    e.read = list(e.tokens)


def test_a_prompt_changed_near_its_end_goes_on_from_an_older_stash():
    # the live conversation shares more of the prompt, but its state is kept past the change and cannot be rewound
    e = _bare_engine()
    old = list(range(1000, 4000))
    assert _load(e, old) == len(old)
    assert _load(e, [5, 6, 7]) == 3  # stashes old
    live = old + list(range(5000, 5500))
    assert _load(e, live) == 500
    _generate(e)
    assert _load(e, live[:-10] + [9] * 20) == 510  # from old's stash, not all 3,510
    assert e.reuse_source == "stash" and e.reread == 490


def test_a_stash_that_cannot_be_resumed_is_not_brought_back():
    e = _bare_engine()
    a = list(range(1000, 4000))
    assert _load(e, a) == len(a)
    assert _load(e, [5, 6, 7]) == 3  # stashes a
    changed = a[:-10] + [9] * 20
    assert _load(e, changed) == len(changed)
    assert e.reuse_source is None and e.reread == len(a) - 10
    assert [p for _, p in e.stash] == [a]  # still there for a itself
    _generate(e)
    assert _load(e, a + [1]) == 1


def _held_ids(e):
    """The snapshots the engine should hold: the prompt's, the empty one, each stash and the prompt state beside it."""
    return {e.SNAP_PROMPT, e.SNAP_ZERO} | {sid for sid, _ in e.stash} | {p for p, _ in (e.stash_replies or {}).values()}


def test_a_stash_keeps_the_reply_after_its_prompt():
    # 2026-12-17: two agents took turns on a card; after replies of 9,236 and 7,565 tokens the next turn read them again
    e = _bare_engine()
    a, b = list(range(1000, 4000)), list(range(10000, 13000))
    _load(e, a)
    _generate(e, 900)
    a = a + [42] * 900
    assert _load(e, b) == len(b)  # stashes a with its reply
    _generate(e, 700)
    b = b + [42] * 700
    for turn in range(4):
        a = a + [turn] * 30
        assert _load(e, a) == 30  # only what is new
        assert e.reuse_source == "stash" and e.reread == 0
        _generate(e, 300)
        a = a + [42] * 300
        b = b + [turn] * 20
        assert _load(e, b) == 20
        _generate(e, 300)
        b = b + [42] * 300
    assert set(e.lib.seq) == _held_ids(e)  # nothing left behind


def test_a_reply_that_comes_back_changed_goes_on_from_the_prompt():
    e = _bare_engine()
    a = list(range(1000, 4000))
    _load(e, a)
    _generate(e, 900)
    _load(e, [5, 6, 7])
    assert _load(e, a + [42] * 600 + [9] * 50) == 650  # the state cannot be rewound into the reply
    assert e.reuse_source == "stash" and e.reread == 600
    _load(e, [5, 6, 7])
    assert _load(e, a) == 0  # the same request once more: its prompt's end, with the logits there
    assert _load(e, a + [42] * 900 + [1]) == 1  # and the reply is still there


def test_the_same_prompt_answered_again_keeps_the_new_reply():
    e = _bare_engine()
    a = list(range(1000, 4000))
    _load(e, a)
    _generate(e, 900)
    _load(e, [5, 6, 7])
    assert _load(e, a) == 0
    e.tokens = a + [43] * 500
    e.read = list(e.tokens)
    _load(e, [5, 6, 7])
    assert len(e.stash) == 1
    assert _load(e, a + [43] * 500 + [1]) == 1
    assert set(e.lib.seq) == _held_ids(e)


def test_a_reply_is_left_out_when_short_failed_or_not_supported():
    a = list(range(1000, 4000))
    for n, broken, keep in ((srv.Engine.REPLY_MIN - 1, False, True), (900, True, True), (900, False, False)):
        e = _bare_engine()
        e.keep_replies = keep
        _load(e, a)
        _generate(e, n)
        if broken:  # a step that failed: the engine is not where the token list says
            e.read = e.read + [1]
        _load(e, [5, 6, 7])
        assert not e.stash_replies
        assert _load(e, a + [42] * n + [1]) == n + 1
        assert e.reuse_source == "stash"


def test_the_stash_budget_counts_replies_and_their_second_state():
    e = _bare_engine()
    e.metrics = srv.Metrics()
    e.layout = [1, 2, 4, 4, 4, 500, 8]
    _load(e, list(range(1000, 4000)))
    _generate(e, 900)
    _load(e, [5, 6, 7])
    assert e.stash_bytes() == 3900 + 500
    e.stash_budget = 4399
    e._trim_stash()
    assert e.stash == [] and e.stash_bytes() == 0 and not e.stash_replies
    assert set(e.lib.seq) == _held_ids(e)


def test_a_card_is_chosen_by_the_reply_a_stash_keeps():
    e = _bare_engine()
    a = list(range(1000, 4000))
    _load(e, a)
    _generate(e, 900)
    _load(e, [5, 6, 7])
    assert srv.prompt_reuse(e, a + [42] * 900 + [1]) == 3900


def test_outdated_stashes_go_before_other_conversations():
    e = _bare_engine()
    e.metrics = srv.Metrics()
    idle = list(range(50000, 52000))
    a, b = list(range(1000, 3000)), list(range(10000, 12000))
    for p in (idle, a, b):
        assert _load(e, p) == len(p)
    for turn in range(6):  # two conversations take turns and grow; the idle one is the least recently used throughout
        a, b = a + [turn] * 30, b + [turn] * 30
        assert _load(e, a) == 30
        assert _load(e, b) == 30
    assert _load(e, idle + [1]) == 1
    m = parse_metrics(e.metrics.render())
    assert m['arcangel_stash_drops_total{reason="outdated"}'] > 0
    assert m['arcangel_stash_drops_total{reason="count"}'] == 0


def _disk_engine(tmp_path):
    """_bare_engine with a real session cache; saving and loading its rows and state are stubbed."""
    import session_cache as sc
    e = _bare_engine()
    e.layout = [1, 2, 4, 4, 4, 8, 8]
    e.rows_read = lambda p0, p1, b0, b1: np.zeros((p1 - p0) * 4 + (b1 - b0) * 4, np.uint8)
    e.rows_write = lambda p0, p1, b0, b1, buf: None
    e.state_save = lambda: np.zeros(8, np.uint8)

    def state_load(snap, toks, buf):
        e.lib.seq[snap] = [int(t) for t in toks]
        e.lib.full.add(snap)  # its rows were written just before

    e.state_load = state_load
    e.metrics = srv.Metrics()
    e.cache = sc.SessionCache(tmp_path / "cache", 1 << 30, 5000, {"layout": e.layout}, metrics=e.metrics,
                              log=lambda s: None)
    return e


def test_a_prompt_changed_near_its_end_goes_on_from_disk(tmp_path):
    # 2026-12-16: a 160k conversation whose last tokens changed was read in full (~165 s) beside a saved copy 5k tokens
    # shorter, because the live one shared more tokens, although its state could not be rewound
    e = _disk_engine(tmp_path)
    saved = list(range(1000, 11000))
    assert _load(e, saved) == len(saved)
    e.save_to_disk("checkpoint")
    live = saved + list(range(20000, 20600))
    assert _load(e, live) == 600
    _generate(e)
    changed = live[:-10] + [9] * 20
    # stashing the live one must not move the saved state past the point to load
    assert _load(e, changed) == len(changed) - len(saved)
    assert e.reuse_source == "disk" and e.reread == 590
    m = parse_metrics(e.metrics.render())
    assert m["arcangel_session_cache_hits_total"] == 1
    assert m['arcangel_session_cache_errors_total{op="load"}'] == 0
    _generate(e)
    assert _load(e, live) == 0  # and the one it replaced is still in RAM


def _given_up_and_sent_again(e):
    """2026-12-16 19:27: two conversations take turns beside an idle third; the client gives up on a request of one (its
    prompt is read and stashed), and after a turn of the other sends it again with the last tokens changed. Returns the
    tokens read then."""
    a, b = list(range(1000, 11000)), list(range(20000, 30000))
    for p in (list(range(40000, 50000)), a, b):
        _load(e, p)
    for turn in range(5):
        a, b = a + [turn + 1] * 300, b + [turn + 1] * 300
        for p in (a, b):
            assert _load(e, p) == 300
            _generate(e)
    given_up = a + list(range(500, 800))
    assert _load(e, given_up) == 300
    assert _load(e, b + [9] * 300) == 300
    return _load(e, given_up[:-20] + [7] * 100)


def test_a_prompt_given_up_on_and_sent_again_is_not_read_in_full():
    e = _bare_engine()
    assert _given_up_and_sent_again(e) == 380  # from the copy before the one given up on
    assert e.reuse_source == "stash"


def test_a_prompt_given_up_on_and_sent_again_comes_from_disk_without_stashes(tmp_path):
    e = _disk_engine(tmp_path)
    e.stash_budget = 0
    e.DISK_MIN_GAIN = 1
    assert _given_up_and_sent_again(e) == 380
    assert e.reuse_source == "disk"


def _saved(e):
    return sorted(x.p for x in e.cache.entries.values())


def test_a_fork_for_one_reply_is_not_saved_again(tmp_path):
    # 2026-12-16 20:21: a fork of a saved conversation, one long reply, then the original goes on
    e = _disk_engine(tmp_path)
    e.checkpoint_tokens = e.SPLIT_MIN = 2000
    main = list(range(1000, 11000))
    for p in (main, main + [1] * 2500):
        _load(e, p)
        e.checkpoint()
    main = main + [1] * 2500
    fork = main[:-3] + [7] * 700
    _load(e, fork)
    _generate(e, 400)
    e.checkpoint()
    assert _saved(e) == [len(main)]
    main = main + [2] * 900
    _load(e, main)  # switches away from the fork
    _load(e, [5, 6, 7])
    assert _saved(e) == [len(main)]  # the original's new part is added to its own files
    assert _load(e, fork + [8]) == 1  # the fork is still in RAM
    grown = fork + [8] * 1500
    _load(e, grown)
    e.checkpoint()
    assert _saved(e) == sorted([len(main), len(grown)])  # a conversation of its own by now


def test_a_fork_does_not_take_over_the_original_s_files(tmp_path):
    # 2026-12-16 21:42: the original had grown since its last save, so the fork continued the saved copy too
    e = _disk_engine(tmp_path)
    e.checkpoint_tokens = e.SPLIT_MIN = 2000
    saved = list(range(1000, 11000))
    _load(e, saved)
    e.checkpoint()
    main = saved + [1] * 800
    _load(e, main)
    _generate(e)
    _load(e, main[:-3] + [7] * 700)  # from disk
    e.checkpoint()
    main = main + [2] * 300
    _load(e, main)  # back to the original, from RAM
    assert _saved(e) == [len(saved)]
    main = main + [3] * 2000
    _load(e, main)
    e.checkpoint()
    assert _saved(e) == [len(main)]


def test_a_fork_is_saved_before_a_sleep(tmp_path):
    e = _disk_engine(tmp_path)
    main = list(range(1000, 11000))
    _load(e, main)
    e.save_to_disk("checkpoint")
    _load(e, main[:-3] + [7] * 20)
    e.save_to_disk("going to sleep")  # its RAM copy is about to go, and it is the one in use
    assert len(_saved(e)) == 2


def test_a_full_read_of_a_held_prompt_counts_as_a_miss(tmp_path):
    e = _disk_engine(tmp_path)
    p = list(range(1000, 11000))
    assert _load(e, p) == len(p)
    changed = p[:-10] + [9] * 20
    assert _load(e, changed) == len(changed)  # nothing saved, no stash: no state to go on from
    assert e.reread == len(p) - 10
    assert parse_metrics(e.metrics.render())["arcangel_session_cache_misses_total"] == 2


# several cards in one process (--devices): one engine a card, requests side by side

def make_pool_server(engines, tok, max_tokens=40):
    import threading
    s = make_server(engines[0], tok, max_tokens=max_tokens)
    s.engines = engines
    s.pool = threading.Condition()
    s.busy = [False] * len(engines)
    s.used = [0.0] * len(engines)
    s.stats_lock = threading.Lock()
    for i, e in enumerate(engines):
        e.device = i
    return s


def test_card_choice_follows_the_conversation():
    """A prompt goes to the card holding most of it; a new conversation to an empty card, then the least recently used;
    a prompt too long for the free card waits for one it fits."""
    tok = StubTokenizer({}, make_specials())
    e0, e1 = MockEngine(400, 512, lambda seq: 6), MockEngine(400, 512, lambda seq: 6)
    s = make_pool_server([e0, e1], tok)
    a, b = list(range(10, 200)), list(range(300, 500))
    assert s.acquire_card(a) == 0  # both empty: the first listed (the main card)
    e0.tokens = a + [7]
    assert s.acquire_card(b) == 1  # card 0 busy
    e1.tokens = b
    s.release_card(0)
    s.release_card(1)
    assert s.acquire_card(b + [1, 2]) == 1  # its follow-up goes back to its card
    assert s.acquire_card(a + [7, 8]) == 0
    s.release_card(0)
    s.release_card(1)
    s.used = [5.0, 1.0]
    assert s.acquire_card([3, 4, 5]) == 1  # nothing shared, none empty: the least recently used
    s.release_card(1)
    e1.n_ctx = 64  # a long prompt fits only card 0: it waits for that card rather than failing on card 1
    s.busy[0] = True
    import threading
    got = []
    t = threading.Thread(target=lambda: got.append(s.acquire_card(list(range(100)))))
    t.start()
    t.join(0.2)
    assert t.is_alive() and not got
    s.release_card(0)
    t.join(5)
    assert got == [0]


def test_stats_and_stash_gauge_cover_every_card():
    """/stats' top-level context is the card's that finished a request last, not always the first card's; the stash
    gauge counts every card's stashes."""
    import json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    e0, e1 = MockEngine(400, 512, lambda seq: 6), MockEngine(400, 256, lambda seq: 6)
    s = make_pool_server([e0, e1], StubTokenizer({}, make_specials()))
    s.args.name, s.args.kv_bits, s.args.kv_bits_list = "test-model", 8, [8, 4]
    s.version, s.metrics = "9.9.9", srv.Metrics()
    e0.tokens, e1.tokens = [1] * 10, [2] * 20
    e0.stash, e1.stash = [(10, [1])], [(10, [2]), (11, [3])]
    top = lambda st: (st["n_ctx"], st["ctx_used"], st["kv_bits"])
    with ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(s)) as httpd:
        worker = threading.Thread(target=httpd.serve_forever, daemon=True)
        worker.start()
        url = f"http://127.0.0.1:{httpd.server_address[1]}"
        get = lambda path: urllib.request.urlopen(url + path, timeout=5).read().decode()
        try:
            assert top(json.loads(get("/stats"))) == (512, 10, 8)  # no request yet: the first card
            s.release_card(1)
            st = json.loads(get("/stats"))
            m = parse_metrics(get("/metrics"))
        finally:
            httpd.shutdown()
            worker.join()
    assert top(st) == (256, 20, 4)
    assert st["cards"] == [{"device": 0, "busy": False, "n_ctx": 512, "ctx_used": 10, "kv_bits": 8},
                           {"device": 1, "busy": False, "n_ctx": 256, "ctx_used": 20, "kv_bits": 4}]
    assert sum(v for k, v in m.items() if k.startswith("arcangel_stashed_conversations")) == 3


def test_cards_run_requests_side_by_side_with_their_own_answers():
    import threading
    # each request's continuation depends only on its own sequence: running on the wrong card changes the output
    nxt = lambda seq: (seq[-1] * 7 + len(seq)) % 300 + 10
    prompts = [[1, 2, 3, 4, 5, 6] * 3, [9, 8, 7] * 5]
    tok = StubTokenizer({}, make_specials())
    serial = []
    for p in prompts:
        eng = MockEngine(400, 512, nxt)
        s = make_server(eng, tok, max_tokens=40)
        s.tok.encode = lambda _p, add_special_tokens=False, p=p: SimpleNamespace(ids=list(p))
        s.generate({"messages": [], "temperature": 0.0}, lambda k, v: None)
        serial.append(list(eng.committed_hist))

    inside, peak, lk = [0], [0], threading.Lock()

    class SlowEngine(MockEngine):
        def step(self, tok_, pos):
            with lk:
                inside[0] += 1
                peak[0] = max(peak[0], inside[0])
            time.sleep(0.002)  # a GPU call: the other card's request runs meanwhile
            with lk:
                inside[0] -= 1
            return super().step(tok_, pos)

    engines = [SlowEngine(400, 512, nxt), SlowEngine(400, 512, nxt)]
    s = make_pool_server(engines, tok)
    by_text = {f"p{i}": p for i, p in enumerate(prompts)}
    s.render = lambda body: body["p"]
    s.tok.encode = lambda text, add_special_tokens=False: SimpleNamespace(ids=list(by_text[text]))
    gate = threading.Barrier(len(prompts))
    results = [None] * len(prompts)

    def run(i):
        gate.wait()
        results[i] = s.generate({"messages": [], "temperature": 0.0, "p": f"p{i}"}, lambda k, v: None)

    th = [threading.Thread(target=run, args=(i,)) for i in range(len(prompts))]
    for t in th:
        t.start()
    for t in th:
        t.join(timeout=30)
    assert all(r is not None for r in results)
    assert sorted(tuple(e.committed_hist) for e in engines) == sorted(tuple(h) for h in serial)
    assert peak[0] == 2  # both cards were generating at the same time
    assert not any(s.busy) and s.stats["requests"] == 2


@pytest.mark.parametrize("stream", [False, True])
def test_a_request_waiting_for_a_card_gives_up_when_its_client_leaves(stream):
    """All cards busy: a client that hangs up leaves the queue without ever getting a card; one that stays is served
    once a card is free."""
    import json
    import socket
    import threading
    from http.server import ThreadingHTTPServer

    engines = [MockEngine(400, 512, lambda seq: 6) for _ in range(2)]
    tok = StubTokenizer({}, make_specials())
    tok.encode = lambda text, add_special_tokens=False: SimpleNamespace(ids=[1, 2, 3, 4])
    s = make_pool_server(engines, tok, max_tokens=5)
    s.version, s.metrics, s.GONE_POLL = "9.9.9", srv.Metrics(), 0.02
    s.args.name = "test-model"
    s.busy = [True, True]

    def until(cond):
        end = time.time() + 5
        while not cond():
            assert time.time() < end, "timed out"
            time.sleep(0.01)

    def post(httpd):
        c = socket.create_connection(httpd.server_address, timeout=5)
        data = json.dumps({"messages": [], "temperature": 0.0, "stream": stream}).encode()
        c.sendall(b"POST /v1/chat/completions HTTP/1.0\r\nContent-Length: %d\r\n\r\n" % len(data) + data)
        return c

    cancelled = lambda: parse_metrics(s.metrics.render()).get('arcangel_requests_total{finish="cancelled"}', 0)
    with ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(s)) as httpd:
        worker = threading.Thread(target=httpd.serve_forever, daemon=True)
        worker.start()
        try:
            leaves, stays = post(httpd), post(httpd)
            until(lambda: s.metrics.waiting == 2)
            leaves.close()
            until(lambda: s.metrics.waiting == 1)  # with both cards still busy
            until(lambda: cancelled() == 1)
            time.sleep(5 * s.GONE_POLL)
            assert s.metrics.waiting == 1 and s.busy == [True, True]  # the connected client still waits
            s.release_card(1)
            with stays, stays.makefile("rb") as f:
                reply = f.read()
            assert b" 200 " in reply.split(b"\r\n", 1)[0] and b'"finish_reason": "stop"' in reply
            until(lambda: s.busy == [True, False])
            assert cancelled() == 1 and s.stats["requests"] == 1
            assert not engines[0].tokens and engines[1].tokens
        finally:
            s.release_card(0)
            s.release_card(1)
            httpd.shutdown()
            worker.join()

# --------------------------------------------------------------------------------------------------
# --sleep-idle-seconds: the engines close when idle and open again on the next chat completion

def make_sleepy(eng, fail_open=None, delay=0.0):
    """Give a MockEngine Engine's sleep surface: release / open_handle / attach / free_mb, counting calls.
    fail_open: a list; while it holds True, open_handle raises (another program took the card)."""
    eng.h = "h0"
    eng.counts = {"release": 0, "open": 0, "attach": 0}

    def release():
        eng.counts["release"] += 1
        eng.h = None
        eng.tokens, eng.stash, eng.prompt_len = [], None, 0

    def open_handle():
        eng.counts["open"] += 1
        time.sleep(delay)
        if fail_open and fail_open[0]:
            raise RuntimeError("engine: out of device memory")
        return f"h{eng.counts['open']}"

    def attach(h):
        eng.counts["attach"] += 1
        eng.h = h

    eng.release, eng.open_handle, eng.attach = release, open_handle, attach
    eng.free_mb = lambda: None
    return eng


def make_sleepy_server(eng):
    import threading
    tok = StubTokenizer({}, make_specials())
    s = make_server(eng, tok)
    s.tok.encode = lambda p, add_special_tokens=False: SimpleNamespace(ids=[1, 3, 10])
    s.args.name, s.args.kv_bits = "test-model", 8
    s.version, s.lock, s.stats_lock, s.metrics = "9.9.9", threading.Lock(), threading.Lock(), srv.Metrics()
    s.residency = threading.Condition()
    s.last_active = 100.0
    s.model_info = {"id": "test-model", "object": "model"}
    return s


def test_sleep_after_idle_and_not_while_a_request_runs():
    eng = make_sleepy(MockEngine(400, 512, lambda seq: 6))
    s = make_sleepy_server(eng)
    eng.tokens = [1, 2, 3]
    assert not s.maybe_sleep(30, now=120.0)  # 20 s idle: too soon
    with s.resident():  # a request running (or queued) holds the engines however long it takes
        assert not s.maybe_sleep(30, now=1e9)
    s.last_active = 100.0
    assert s.maybe_sleep(30, now=131.0)
    assert s.asleep and eng.counts["release"] == 1 and eng.h is None and eng.tokens == []
    assert not s.maybe_sleep(30, now=1e9)  # already asleep: nothing more to close
    assert eng.counts["release"] == 1
    assert parse_metrics(s.metrics.render())["arcangel_sleeps_total"] == 1


def test_wake_once_for_concurrent_requests():
    import threading
    eng = make_sleepy(MockEngine(400, 512, lambda seq: 6), delay=0.2)
    s = make_sleepy_server(eng)
    s.maybe_sleep(1, now=1e9)
    seen = []

    def req():
        with s.resident():
            seen.append(eng.h)

    ts = [threading.Thread(target=req) for _ in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(5)
    assert eng.counts["open"] == eng.counts["attach"] == 1
    assert seen == ["h1"] * 3 and not s.asleep and s.active == 0
    m = parse_metrics(s.metrics.render())
    assert m["arcangel_wakes_total"] == 1 and m["arcangel_wake_seconds_count"] == 1


def test_sleep_and_wake_over_http():
    import json
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    fail = [False]
    eng = make_sleepy(MockEngine(400, 512, lambda seq: 6), fail_open=fail)
    s = make_sleepy_server(eng)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(s))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    chat = lambda: urllib.request.urlopen(urllib.request.Request(
        base + "/v1/chat/completions", data=json.dumps({"messages": [], "temperature": 0}).encode()), timeout=5)
    try:
        assert s.maybe_sleep(1, now=1e9)
        # these do not wake the server
        assert urllib.request.urlopen(base + "/health").status == 200
        assert json.load(urllib.request.urlopen(base + "/stats"))["sleeping"] is True
        assert parse_metrics(urllib.request.urlopen(base + "/metrics").read().decode())["arcangel_sleeping"] == 1
        assert urllib.request.urlopen(base + "/v1/models").status == 200
        assert eng.counts["open"] == 0 and s.asleep
        # the card is taken meanwhile: 503, still asleep, and the next request tries again
        fail[0] = True
        with pytest.raises(urllib.error.HTTPError) as exc:
            chat()
        with exc.value as r:
            assert r.code == 503 and b"could not be loaded again" in r.read()
        assert s.asleep and s.active == 0
        fail[0] = False
        assert chat().status == 200
        assert not s.asleep and eng.counts["attach"] == 1
        m = parse_metrics(urllib.request.urlopen(base + "/metrics").read().decode())
    finally:
        httpd.shutdown()
    assert m["arcangel_sleeping"] == 0
    assert m['arcangel_requests_total{finish="error"}'] == 1
    assert m['arcangel_requests_total{finish="stop"}'] == 1


def test_cards_wake_together(monkeypatch):
    tok = StubTokenizer({}, make_specials())
    e0, e1 = (make_sleepy(MockEngine(400, 512, lambda seq: 6)) for _ in range(2))
    s = make_pool_server([e0, e1], tok)
    s.residency, s.last_active, s.lib_path = srv.threading.Condition(), 0.0, "lib.so"
    reopened = []
    monkeypatch.setattr(srv, "reopen_shared_engines", lambda lib, engines: reopened.append((lib, engines)) or
                        [e.attach(f"s{i}") for i, e in enumerate(engines)])
    assert s.maybe_sleep(1, now=10.0)
    assert e0.h is None and e1.h is None
    s.busy = [True, False]  # stale state must not survive a wake
    with s.resident():
        assert (e0.h, e1.h) == ("s0", "s1")
        assert s.busy == [False, False]
    assert reopened == [("lib.so", [e0, e1])]
    assert e0.counts["open"] == 0  # the cards open together (ink_open_shared), never one by one


# --------------------------------------------------------------------------------------------------
# cache metrics: RAM stashes and where reused prompt tokens came from

def make_stash_engine(device=None, budget=1 << 40):
    """A real Engine's stash logic over a stub library (stash / drop / save succeed)."""
    e = srv.Engine.__new__(srv.Engine)
    e.lib = SimpleNamespace(ink_stash=lambda h, a, b: 0, ink_drop=lambda h, a: 0, ink_save=lambda h, a, b: 0)
    e.h, e.device, e.cache = 1, device, None
    e.stash, e.prompt_len, e.tokens = None, 0, []
    e.stash_bpt, e.stash_budget = 100, budget
    e.metrics = srv.Metrics(devices=[None if device is None else str(device)])
    return e


def test_metrics_cache_series_exist_from_the_start():
    s = parse_metrics(srv.Metrics(devices=["1", "0"]).render())
    for dev in ("0", "1"):
        for src in ("live", "stash", "disk"):
            assert s[f'arcangel_prompt_reused_tokens_total{{device="{dev}",source="{src}"}}'] == 0
        assert s[f'arcangel_prompt_reread_tokens_total{{device="{dev}"}}'] == 0
        assert s[f'arcangel_stashes_total{{device="{dev}"}}'] == 0
        for why in ("budget", "count", "outdated"):
            assert s[f'arcangel_stash_drops_total{{device="{dev}",reason="{why}"}}'] == 0
        assert s[f'arcangel_stash_restore_seconds_count{{device="{dev}"}}'] == 0
    assert s['arcangel_session_cache_errors_total{op="save"}'] == 0
    assert s["arcangel_session_cache_misses_total"] == 0


def test_metrics_stash_counts_and_drop_reasons():
    n = srv.Engine.STASH_MAX
    e = make_stash_engine(device=0, budget=100 * (2000 * n + 1000))  # room for n stashes of 2,000 tokens
    for k in range(n + 1):
        e.tokens = [k + 10] * 2000
        e.prompt_len = 2000
        e._stash_active()
    m = parse_metrics(e.metrics.render())
    assert m['arcangel_stashes_total{device="0"}'] == n + 1
    # the last stash is over both the count and the budget; the count wins the reason
    assert m['arcangel_stash_drops_total{device="0",reason="count"}'] == 1
    assert len(e.stash) == n and e.stash_bytes() == 100 * 2000 * n
    e.stash_budget = 100 * (2000 * (n - 1) + 1000)
    e._trim_stash()
    m = parse_metrics(e.metrics.render())
    assert m['arcangel_stash_drops_total{device="0",reason="budget"}'] == 1


def test_metrics_reused_tokens_by_source():
    prompt = [1, 3, 10, 11, 12]
    tok = StubTokenizer({}, make_specials())
    eng = MockEngine(400, 512, lambda seq: 6)
    s = make_server(eng, tok)
    s.tok.encode = lambda p, add_special_tokens=False: SimpleNamespace(ids=list(prompt))
    s.metrics = srv.Metrics()

    real = eng.load_prompt

    def load(toks):  # report 3 of the 5 tokens as brought back from a RAM stash
        real(toks)
        eng.reuse_source = "stash"
        eng.reread = 2
        return 2
    eng.load_prompt = load
    s.generate({"messages": [], "temperature": 0.0}, lambda k, v: None)
    m = parse_metrics(s.metrics.render())
    assert m['arcangel_prompt_reused_tokens_total{source="stash"}'] == 3
    assert m['arcangel_prompt_reread_tokens_total'] == 2
    assert m['arcangel_prompt_reused_tokens_total{source="disk"}'] == 0


def test_metrics_stash_gauges_over_http():
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    e = make_stash_engine(device=None, budget=4 * 2**30)
    e.tokens, e.prompt_len = [7] * 3000, 3000
    e._stash_active()
    tok = StubTokenizer({}, make_specials())
    s = make_server(MockEngine(400, 512, lambda seq: 6), tok)
    s.engines = [e]
    e.n_ctx = 512
    s.args.name, s.args.kv_bits = "test-model", 8
    s.version, s.lock, s.metrics = "9.9.9", threading.Lock(), e.metrics
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(s, metrics_only=True))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        m = parse_metrics(urllib.request.urlopen(f"http://127.0.0.1:{httpd.server_address[1]}/metrics").read().decode())
    finally:
        httpd.shutdown()
    assert m["arcangel_stash_bytes"] == 300000
    assert m["arcangel_stash_budget_bytes"] == 4 * 2**30
    assert m["arcangel_stashed_conversations"] == 1


# --------------------------------------------------------------------------------------------------
# several cards with the session cache: a resumed session goes where it displaces least

class FakeDiskCache:
    """lookup() answers with a saved conversation of `p` tokens when it is a prefix of the prompt and fits n_ctx."""

    def __init__(self, saved, min_tokens=1000):
        self.saved, self.min_tokens = list(saved), min_tokens

    def lookup(self, toks, n_ctx):
        p = len(self.saved)
        if p < len(toks) and p < n_ctx and list(toks[:p]) == self.saved:
            return SimpleNamespace(p=p)
        return None


def test_resumed_session_goes_to_the_idle_card_not_over_a_live_one():
    tok = StubTokenizer({}, make_specials())
    e0, e1 = MockEngine(400, 100000, lambda seq: 6), MockEngine(400, 100000, lambda seq: 6)
    s = make_pool_server([e0, e1], tok)
    system = list(range(10, 5010))                     # 5,000 tokens every session starts with
    old = system + list(range(20000, 45000))           # the session to resume: 30,000 tokens, saved on disk
    other = system + list(range(60000, 70000))         # card 0 holds another session with the same start
    e0.tokens, e0.prompt_len = list(other), len(other)
    cache = FakeDiskCache(old)
    e0.cache = e1.cache = cache
    prompt = old + [5, 6, 7]
    # without the session cache card 0 wins on the shared start (5,000 tokens) and would be overwritten
    e0.cache = e1.cache = None
    assert s.acquire_card(prompt) == 0
    s.release_card(0)
    # with it: the empty card loads the session from disk; card 0 keeps its conversation
    e0.cache = e1.cache = cache
    assert s.acquire_card(prompt) == 1
    s.release_card(1)


def test_resumed_session_prefers_the_card_it_continues_then_the_least_recently_used():
    tok = StubTokenizer({}, make_specials())
    e0, e1 = MockEngine(400, 100000, lambda seq: 6), MockEngine(400, 100000, lambda seq: 6)
    s = make_pool_server([e0, e1], tok)
    old = list(range(10, 40010))                       # 40,000 tokens saved on disk
    e0.tokens, e0.prompt_len = list(range(90000, 92000)), 2000   # an unrelated conversation
    e1.tokens, e1.prompt_len = old[:3000], 3000                   # an older turn of this very session
    e0.cache = e1.cache = FakeDiskCache(old)
    assert s.acquire_card(old + [1]) == 1  # nothing to lose on card 1
    s.release_card(1)
    e1.tokens, e1.prompt_len = list(range(95000, 96000)), 1000   # now both hold other conversations
    s.used = [5.0, 9.0]
    assert s.acquire_card(old + [1]) == 0  # the least recently used
    s.release_card(0)


def test_resumed_session_only_on_a_card_whose_context_fits_it():
    tok = StubTokenizer({}, make_specials())
    small, big = MockEngine(400, 32768, lambda seq: 6), MockEngine(400, 262144, lambda seq: 6)
    s = make_pool_server([small, big], tok)
    old = list(range(10, 30010))                        # 30,000 tokens: fits both contexts
    small.cache = big.cache = FakeDiskCache(old)
    assert s.acquire_card(old + [1]) == 0              # both empty, both fit: the first listed
    s.release_card(0)
    longer = list(range(10, 40010))                     # 40,000 tokens: only the big card's context holds it
    small.cache = big.cache = FakeDiskCache(longer)
    assert s.acquire_card(longer + [1]) == 1
    s.release_card(1)


def test_disk_does_not_override_a_card_that_already_holds_the_prompt():
    tok = StubTokenizer({}, make_specials())
    e0, e1 = MockEngine(400, 100000, lambda seq: 6), MockEngine(400, 100000, lambda seq: 6)
    s = make_pool_server([e0, e1], tok)
    conv = list(range(10, 30010))
    e1.tokens, e1.prompt_len = list(conv), len(conv)    # card 1 holds it live
    e0.cache = e1.cache = FakeDiskCache(conv[:29000])   # disk has a little less: no gain
    assert s.acquire_card(conv + [1, 2]) == 1
    s.release_card(1)
