#!/usr/bin/env python3
"""Real-card check for --sleep-idle-seconds: open the engine, read a prompt, close it (what a sleep does), N times.
The card's free VRAM just after each reopen must stay the same every round (a few MiB of drift at most); if it falls,
ink_close leaks and a server that sleeps loses VRAM at every sleep.

    PYTHONPATH=server python tests/sleep_cycle.py --model M.gguf [--n-ctx 32768] [--rounds 10] [--prompt 3000]
                                                  [--spec-dflash2 DIR] [--devices 0,1]

Needs the card(s) to itself: stop the ArcAngel service first. The Qwen4 engine sizes its expert cache to the free VRAM,
which would hide a leak (fewer cache slots, same free VRAM): the cache is fixed at Q4_CACHE_SLOTS (default here 128).
"""
import argparse
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "server"))

import inkling_server as srv  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lib", default=str(REPO / "build" / "libinkling.so"))
    ap.add_argument("--n-ctx", type=int, default=32768)
    ap.add_argument("--kv-bits", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--prompt", type=int, default=3000, help="prompt tokens read each round (grows the prompt scratch)")
    ap.add_argument("--spec-dflash2", default=None)
    ap.add_argument("--devices", default=None, help="Qwen4 on several cards (ink_open_shared), e.g. 0,1")
    a = ap.parse_args()
    os.environ.setdefault("Q4_CACHE_SLOTS", "128")  # a fixed cache: a leak then shows as less free VRAM
    devices = [int(d) for d in a.devices.split(",")] if a.devices else []
    t0 = time.time()
    if devices:
        engines = srv.open_shared_engines(a.lib, a.model, devices, [a.n_ctx] * len(devices), 0,
                                          [a.kv_bits] * len(devices), 1.0)
    else:
        engines = [srv.Engine(a.lib, a.model, a.n_ctx, 0, a.kv_bits, 1.0, dflash2_dir=a.spec_dflash2)]
    toks = [(i * 7919) % 20000 + 1000 for i in range(min(a.prompt, a.n_ctx - 1))]
    first = None
    for r in range(a.rounds):
        if r:
            t0 = time.time()
            if devices:
                srv.reopen_shared_engines(a.lib, engines)
            else:
                engines[0].attach(engines[0].open_handle())
        t_open = time.time() - t0
        free = [e.free_mb() for e in engines]
        first = first or free
        for e in engines:
            e.load_prompt(toks)
        for e in engines:
            e.release()
        drift = ", ".join(f"{f - f0:+d}" for f, f0 in zip(free, first))
        print(f"round {r}: open {t_open:.1f} s, free after open {free} MiB (drift {drift} MiB)", flush=True)
    worst = min(f - f0 for f, f0 in zip(free, first))
    print("ok: no leak" if worst >= -64 else f"LEAK: {-worst} MiB lost over {a.rounds - 1} close/reopen cycles")
    sys.exit(0 if worst >= -64 else 1)


if __name__ == "__main__":
    main()
