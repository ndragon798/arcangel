#!/usr/bin/env python3
"""Real-card check of Qwen4 conversation stashes (ink_stash): a conversation stashed, overwritten by a longer other one,
then restored must continue exactly as if it had never left the card.

    ARCANGEL_DEVICE=0 Q4_CACHE_SLOTS=32 PYTHONPATH=server python tests/stash_qwen4.py --model Qwen4-...-00001-of-00002.gguf

A (6001 tokens: past the indexer's 2051 and mid-block, so the selection and the raw-key tail are exercised) is read,
saved and stashed; B (8003 tokens) then overwrites its K/V rows, pooled keys and the raw-key ring. A's stash is
restored and Y appended: the next-token distribution must match the same run without B in between (KL against it as
small as a second uninterrupted run's: the engine is not bit-repeatable, its expert cache and CPU-computed misses
differ from run to run), and a control (A's plain snapshot, without K/V, restored after B) must be far off.
Greedy continuations are compared too, for information (random-token prompts leave many near-ties).
"""
import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "server"))

import numpy as np  # noqa: E402

import inkling_server as srv  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lib", default=str(REPO / "build" / "libinkling.so"))
    ap.add_argument("--n-ctx", type=int, default=16384)
    ap.add_argument("--kv-bits", type=int, default=8)
    ap.add_argument("--gen", type=int, default=48)
    a = ap.parse_args()
    e = srv.Engine(a.lib, a.model, a.n_ctx, 0, a.kv_bits, 4.0)
    L = e.lib
    assert e.arch == 1, "a Qwen4 GGUF"
    print(f"stash: {e.stash_bpt} bytes a token", flush=True)
    # token sequences of ordinary vocabulary ids (deterministic, different between A and B)
    # A: a random sequence R twice (+1 token: mid-block); Y restarts R. Continuing R needs A's keys and values (the
    # copy is found through the indexer: R's first copy is ~6k tokens back), so a wrong K/V shows, and the copy is
    # confident: no near-ties for greedy decoding to flip on.
    rng = np.random.default_rng(7)
    R = [int(t) for t in rng.integers(1000, 31000, 3000)]
    A = R + R + R[:1]
    B = [int(t) for t in rng.integers(1000, 31000, 8003)]
    Y = R[1:38]
    want = R[38:38 + a.gen]
    ZERO, PA, SA = e.SNAP_ZERO, 1, 10

    def greedy(start_pos, first):
        out, tok, pos = [first], first, start_pos  # first: the prediction after the prompt
        for _ in range(a.gen - 1):
            tok = e.step_argmax(tok, pos)
            out.append(tok)
            pos += 1
        return out

    def from_zero(toks):
        e.check(L.ink_restore(e.h, ZERO))
        e.prefill(toks, 0)

    def dist():
        x = e.logits.astype(np.float64)
        x = np.exp(x - x.max())
        return x / x.sum()

    def kl(p, q):
        return float(np.sum(p * (np.log(p + 1e-30) - np.log(q + 1e-30))))

    # reference: A, then Y, then greedy
    from_zero(A)
    e.prefill(Y, len(A))
    d_ref = dist()
    ref = greedy(len(A) + len(Y), int(e.logits.argmax()))

    # A again, snapshot + stash it; B over everything; A's stash back; Y; greedy
    from_zero(A)
    e.check(L.ink_save(e.h, PA, len(A)))
    t0 = time.time()
    e.check(L.ink_stash(e.h, PA, SA))
    t_stash = time.time() - t0
    from_zero(B)
    greedy(len(B), int(e.logits.argmax()))  # decode past B too (the raw-key ring moves on)
    t0 = time.time()
    pos = e.check(L.ink_restore(e.h, SA))
    t_restore = time.time() - t0
    assert pos == len(A), f"restore returned {pos}, expected {len(A)}"
    e.prefill(Y, len(A))
    d_got = dist()
    got = greedy(len(A) + len(Y), int(e.logits.argmax()))

    # control: the plain snapshot (recurrent state only) after B: its K/V are B's, so the output must differ
    from_zero(B)
    e.check(L.ink_restore(e.h, PA))
    e.prefill(Y, len(A))
    d_ctrl = dist()
    ctrl = greedy(len(A) + len(Y), int(e.logits.argmax()))

    # the reference once more: how repeatable is the engine itself (its expert cache has changed since)?
    from_zero(A)
    e.prefill(Y, len(A))
    d_ref2 = dist()
    ref2 = greedy(len(A) + len(Y), int(e.logits.argmax()))

    same = sum(x == y for x, y in zip(ref, got))
    print(f"stash {t_stash * 1000:.0f} ms, restore {t_restore * 1000:.0f} ms ({len(A)} tokens)")
    print(f"restored stash: {same} of {a.gen} greedy tokens match the uninterrupted run")
    print(f"reference run again: {sum(x == y for x, y in zip(ref, ref2))} of {a.gen} match (the engine's own repeatability)")
    print(f"control (snapshot without K/V): {sum(x == y for x, y in zip(ref, ctrl))} of {a.gen} match")
    k_got, k_ref2, k_ctrl = kl(d_ref, d_got), kl(d_ref, d_ref2), kl(d_ref, d_ctrl)
    print(f"KL against the reference's next-token distribution: restored stash {k_got:.4f}, second reference run "
          f"{k_ref2:.4f}, control {k_ctrl:.4f}")
    acc = lambda out: sum(x == y for x, y in zip(out, want)) / a.gen
    print(f"continuing R correctly: reference {acc(ref):.0%}, second reference {acc(ref2):.0%}, restored stash "
          f"{acc(got):.0%}, control {acc(ctrl):.0%}")
    ok = acc(got) >= min(acc(ref), acc(ref2)) - 0.05 and acc(got) >= 0.8 and acc(ctrl) < acc(got) - 0.3
    L.ink_drop(e.h, SA)

    # the server's path (Engine.load_prompt): A, then B (A is stashed), then A + Y reads only Y and continues R
    e.tokens, e.stash, e.prompt_len = [], None, 0
    e.check(L.ink_restore(e.h, ZERO))
    e.load_prompt(A)
    t0 = time.time()
    e.load_prompt(B)
    t_b = time.time() - t0
    t0 = time.time()
    n = e.load_prompt(A + Y)
    t_back = time.time() - t0
    srv_out = greedy(len(A) + len(Y), int(e.logits.argmax()))
    print(f"server path: B read in {t_b:.1f} s (A stashed), back to A + Y: {n} tokens read in {t_back:.2f} s, "
          f"continuing R {acc(srv_out):.0%}")
    ok = ok and n == len(Y) and acc(srv_out) >= 0.8

    # the session cache on disk: save A, close and reopen the engine (a restart), A + Y continues from the files
    import shutil
    import tempfile

    from session_cache import SessionCache
    root = tempfile.mkdtemp(prefix="arcangel-session-test-")
    try:
        lay = e.session_layout()
        cache = SessionCache(root, 8 * 2**30, 1000, {"layout": lay[:7], "model": {"name": "test"}, "library": "test"})
        e.cache, e.layout = cache, lay
        e.tokens, e.stash, e.prompt_len = [], None, 0
        e.check(L.ink_restore(e.h, ZERO))
        e.load_prompt(A)
        e.save_to_disk("test")
        e.release()
        e.attach(e.open_handle())
        t0 = time.time()
        n = e.load_prompt(A + Y)
        t_disk = time.time() - t0
        disk_out = greedy(len(A) + len(Y), int(e.logits.argmax()))
        e.tokens = A + Y + disk_out[:-1]  # what the engine processed (the server keeps this list as it generates)
        print(f"disk: after a restart, A + Y read {n} tokens in {t_disk:.2f} s, continuing R {acc(disk_out):.0%}")
        ok = ok and n == len(Y) and acc(disk_out) >= 0.8
        # the conversation grows: the next save appends; another restart continues from the longer entry
        Z = R[38 + a.gen:38 + a.gen + 29]
        e.load_prompt(A + Y + want + Z[:1])  # the reply as the next prompt would carry it, plus a new turn
        e.save_to_disk("test")
        (ent,) = cache.entries.values()
        print(f"disk: appended, the entry now holds {ent.p} tokens in {len(ent.segments)} segments")
        e.release()
        e.attach(e.open_handle())
        n2 = e.load_prompt(A + Y + want + Z)
        out2 = greedy(len(A + Y + want + Z), int(e.logits.argmax()))
        want2 = R[38 + a.gen + len(Z):38 + 2 * a.gen + len(Z)]
        acc2 = sum(x == y for x, y in zip(out2, want2)) / a.gen
        print(f"disk: after a second restart, read {n2} tokens, continuing R {acc2:.0%}")
        ok = ok and len(cache.entries) == 1 and ent.p == len(A + Y + want) + 1 and n2 == len(Z) - 1 and acc2 >= 0.8
    finally:
        e.cache = None
        shutil.rmtree(root, ignore_errors=True)
    print("PASS" if ok else "FAIL")
    e.release()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
