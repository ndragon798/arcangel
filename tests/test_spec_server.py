#!/usr/bin/env python3
"""Unit tests for copy-drafting speculative decoding in server/inkling_server.py (no GPU/.so required)."""
import sys
from collections.abc import Callable
import time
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
    s.render = lambda body: ("", True)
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


@pytest.mark.parametrize("max_check", [8, 16])
def test_copy_checks_stay_within_engine_max_check(max_check):
    # With expert offload the engine reports max_check 8 (CpuExperts::run_batch takes at most 8 tokens): copy drafts
    # accepted whole must not grow the check past it ("cpu experts: at most 8 tokens per batch"). Without offload: 16.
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
    s = make_server(eng, StubTokenizer({}, make_specials()), spec_copy=True, spec_draft_k=7, spec_min_match=8)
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


class MockSlotEngine(MockEngine):
    """MockEngine with --parallel slots: per-slot state swapped in by use(); every call checks it runs on its slot."""

    def __init__(self, n_vocab, n_ctx, next_fn, n_seq):
        super().__init__(n_vocab, n_ctx, next_fn)
        self.dspark_injected_until = 0  # use() saves it before a slot's first prompt
        self.n_seq = n_seq
        self.slots = [SimpleNamespace(id=i, tokens=[], hist=[], logits=np.zeros(n_vocab, dtype=np.float32), pending=False,
                                     injected=0)
                      for i in range(n_seq)]
        self.cur = self.slots[0]
        self.log = []  # (slot, op) in engine order
        self.inside = 0

    def use(self, i):
        assert self.inside == 0, "slot switched during an engine call"
        c = self.cur
        c.tokens, c.hist, c.logits, c.pending = self.tokens, self.committed_hist, self.logits, self.uncommitted_verify
        c.injected = self.dspark_injected_until
        assert not c.pending, "slot switched with an uncommitted check"
        self.cur = n = self.slots[i]
        self.tokens, self.committed_hist, self.logits, self.uncommitted_verify = n.tokens, n.hist, n.logits, n.pending
        self.dspark_injected_until = n.injected

    def load_prompt(self, toks, turn=None, slice_n=0, gone=None):
        if turn is None:
            return super().load_prompt(toks)
        for i in range(0, len(toks), slice_n):
            with turn():
                self.log.append((self.cur.id, "prefill"))
                if i + slice_n >= len(toks):
                    return super().load_prompt(toks)

    def step(self, tok, pos):
        self.log.append((self.cur.id, "step"))
        self.inside += 1
        time.sleep(0.001)  # a GPU call: the other requests' threads run meanwhile and queue for their turns
        self.inside -= 1
        super().step(tok, pos)

    def verify(self, toks, pos0):
        self.log.append((self.cur.id, "verify"))
        return super().verify(toks, pos0)


def test_parallel_slots_interleave_and_match_serial():
    import threading
    # each request's continuation depends only on its own sequence: a slot mix-up changes the output
    nxt = lambda seq: (seq[-1] * 7 + len(seq)) % 300 + 10
    prompts = [[1, 2, 3, 4, 5, 6] * 3, [9, 8, 7] * 5, [40 + i for i in range(20)]]
    tok = StubTokenizer({}, make_specials())
    serial = []
    for p in prompts:
        eng = MockEngine(400, 512, nxt)
        s = make_server(eng, tok, max_tokens=40)
        s.tok.encode = lambda _p, add_special_tokens=False, p=p: SimpleNamespace(ids=list(p))
        s.generate({"messages": [], "temperature": 0.0}, lambda k, v: None)
        serial.append(list(eng.committed_hist))

    eng = MockSlotEngine(400, 512, nxt, n_seq=len(prompts))
    s = make_server(eng, tok, max_tokens=40)
    s.parallel = len(prompts)
    s.prompt_slice = 4
    s.turns = srv.Turns()
    s.slot_cv = threading.Condition()
    s.slot_busy = [False] * len(prompts)
    s.slot_used = [0.0] * len(prompts)
    s.stats_lock = threading.Lock()
    by_text = {}
    s.render = lambda body: (body["p"], True)
    s.tok.encode = lambda text, add_special_tokens=False: SimpleNamespace(ids=list(by_text[text]))
    gate = threading.Barrier(len(prompts))
    results = [None] * len(prompts)

    def run(i):
        by_text[f"p{i}"] = prompts[i]
        gate.wait()
        results[i] = s.generate({"messages": [], "temperature": 0.0, "p": f"p{i}"}, lambda k, v: None)

    th = [threading.Thread(target=run, args=(i,)) for i in range(len(prompts))]
    for t in th:
        t.start()
    for t in th:
        t.join(timeout=30)
    assert all(r is not None for r in results)
    got = {tuple(sl.hist if sl is not eng.cur else eng.committed_hist) for sl in eng.slots}
    assert got == {tuple(h) for h in serial}
    # the requests took turns: some slot ran between two steps of another
    order = [sl for sl, _ in eng.log]
    switches = sum(1 for a, b in zip(order, order[1:]) if a != b)
    assert switches >= 2 * len(prompts), switches
    assert not any(s.slot_busy)


def test_slot_choice_keeps_other_conversations():
    """A prompt sharing only a few tokens with a slot's conversation (the chat template's start) takes an empty slot,
    not that one; a follow-up goes back to its own slot; with no empty slot, the least recently used goes."""
    import threading
    s = object.__new__(srv.Server)
    s.eng = SimpleNamespace(slots=[SimpleNamespace(tokens=[]) for _ in range(3)])
    s.slot_cv = threading.Condition()
    s.slot_busy = [False] * 3
    s.slot_used = [0.0] * 3
    head = [1, 2, 3]
    a, b = head + list(range(100, 200)), head + list(range(300, 400))
    i = s.acquire_slot(a)
    s.eng.slots[i].tokens = a + [7, 8]
    s.release_slot(i)
    j = s.acquire_slot(b)
    assert j != i
    s.eng.slots[j].tokens = b
    s.release_slot(j)
    assert s.acquire_slot(a + [7, 8, 9]) == i  # its follow-up
    s.release_slot(i)
    k = s.acquire_slot([5, 6])
    s.eng.slots[k].tokens = [5, 6]
    s.release_slot(k)
    assert k not in (i, j)
    s.slot_used = [3.0, 1.0, 2.0]
    assert s.acquire_slot([9, 9, 9]) == 1  # all hold something else: the least recently used


def test_turns_share_the_gpu_between_a_long_prompt_and_an_answer():
    """While a long prompt is read in slices, an answer being written in another slot keeps getting turns (about
    half the time), though it comes back for each step only after its last one."""
    import threading
    t = srv.Turns()
    log = []
    stop = threading.Event()

    def prompt():
        while not stop.is_set():
            t.acquire("prompt")
            log.append("p")
            time.sleep(0.03)
            t.release()

    th = threading.Thread(target=prompt)
    th.start()
    time.sleep(0.05)
    t0 = time.monotonic()
    for _ in range(20):
        t.acquire("gen")
        log.append("g")
        time.sleep(0.003)
        t.release()
        time.sleep(0.001)  # the answer's own work between two steps (parsing, sending)
    gen_s = time.monotonic() - t0
    stop.set()
    th.join()
    # strict alternation would be 20 slices of 30 ms (0.6 s); a fair share is ~2 x 20 x 3 ms plus a slice or two
    assert gen_s < 0.3, gen_s
    assert "p" in log[log.index("g"):]  # and the prompt still got turns in between
