#!/usr/bin/env python3
"""OpenAI-compatible server for ArcAngel, the engine in libinkling.so (Inkling 2 Mini, Qwen4-35B-A3B).

    inkling_server.py --model MODEL.gguf [--n-ctx 32768] [--port 8082] [--reasoning-effort low]

Endpoints: GET /health, GET /stats, GET /metrics (Prometheus), GET /v1/models, POST /v1/chat/completions (streaming
and not, reasoning in `reasoning_content`, OpenAI tool calls). One request at a time; the engine keeps the last conversation, so a
request that extends it only processes the new tokens. When a request diverges from what the engine holds
(for example the previous answer re-sent without its reasoning), the engine rolls back to the snapshot taken
at the end of the last prompt and continues from there.
"""
import argparse
import contextlib
import subprocess
import ctypes
import hashlib
import json
import os
import re
import select
import socket
import struct
import tempfile
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import jinja2
import numpy as np
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent

# The release: stable releases are tagged vX.Y.Z on main; the nightly branch carries the next version with "-dev".
__version__ = "1.3.0-dev"


def version_string():
    """The release, plus the commit and branch when the server runs from a git checkout (not in the Docker image)."""
    try:
        git = lambda *a: subprocess.run(["git", "-C", str(HERE), *a], capture_output=True, text=True, timeout=2)
        out, br = git("rev-parse", "--short", "HEAD"), git("rev-parse", "--abbrev-ref", "HEAD")
        sha = out.stdout.strip() if out.returncode == 0 else None
        branch = br.stdout.strip() if br.returncode == 0 else "?"
    except (OSError, subprocess.SubprocessError, ValueError):
        sha = branch = None
    return f"{__version__} ({branch} {sha})" if sha else __version__

TEMPLATE_SHA256 = (HERE / "chat_template.sha256").read_text(encoding="ascii").strip()

# special tokens of the Inkling 2 vocabulary
T_MODEL = "<|message_model|>"
T_THINK = "<|content_thinking|>"
T_TEXT = "<|content_text|>"
T_TOOL = "<|content_invoke_tool_json|>"
T_END = "<|end_message|>"
T_STOP = "<|content_model_end_sampling|>"


# --------------------------------------------------------------------------------------------------
# engine

class Slot:
    """One parallel sequence of the engine (--parallel): what it holds and its own logits buffer."""
    SNAP_BASE = 1 << 30  # prompt snapshot ids of slots > 0 (slot 0 keeps id 0; stashes count up from 10)

    def __init__(self, i, n_vocab):
        self.id = i
        self.tokens = []    # what this sequence has processed, in order
        self.prompt_len = 0
        self.snap = 0 if i == 0 else self.SNAP_BASE + i  # the snapshot taken at the end of its last prompt
        self.logits = np.zeros(n_vocab, dtype=np.float32)
        self.lp = self.logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class Engine:
    SNAP_ZERO = 9

    # the active slot's state (use() switches slots)
    tokens = property(lambda self: self.cur.tokens, lambda self, v: setattr(self.cur, "tokens", v))
    prompt_len = property(lambda self: self.cur.prompt_len, lambda self, v: setattr(self.cur, "prompt_len", v))
    logits = property(lambda self: self.cur.logits)
    lp = property(lambda self: self.cur.lp)
    SNAP_PROMPT = property(lambda self: self.cur.snap)

    def __init__(self, lib_path, model, n_ctx, chunk, kv_bits=8, stash_ram_gb=None, dspark_path=None, dflash2_dir=None,
                 n_seq=1):
        self.lib = ctypes.CDLL(str(lib_path))
        L = self.lib
        L.ink_open.restype = ctypes.c_void_p
        L.ink_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        if n_seq > 1:
            if not hasattr(L, "ink_open_seq"):
                raise RuntimeError("libinkling.so does not support --parallel (rebuild it)")
            L.ink_open_seq.restype = ctypes.c_void_p
            L.ink_open_seq.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            L.ink_select_seq.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.ink_error.restype = ctypes.c_char_p
        L.ink_n_vocab.argtypes = [ctypes.c_void_p]
        f32p = ctypes.POINTER(ctypes.c_float)
        i32p = ctypes.POINTER(ctypes.c_int32)
        L.ink_prefill.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, f32p]
        L.ink_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, f32p]
        L.ink_step_argmax.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int]
        L.ink_step_argmax.restype = ctypes.c_int
        L.ink_verify.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, f32p]
        L.ink_commit.argtypes = [ctypes.c_void_p, ctypes.c_int]
        if hasattr(L, "ink_verify_argmax"):
            L.ink_verify_argmax.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, i32p]
        if hasattr(L, "ink_dspark_open"):
            L.ink_dspark_open.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            L.ink_dspark_inject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            L.ink_dspark_draft_greedy.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int, i32p]
            L.ink_dspark_backbone.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int]
            L.ink_dspark_markov_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, f32p]
        if hasattr(L, "ink_step_sample"):
            L.ink_step_sample.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_float, ctypes.c_uint64]
            L.ink_verify_sample.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_uint64, i32p]
        self.gpu_sample = hasattr(L, "ink_step_sample") and os.environ.get("ARCANGEL_GPU_SAMPLE", "1") != "0"
        if hasattr(L, "ink_dflash2_open"):
            L.ink_dflash2_open.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            L.ink_dflash2_inject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            L.ink_dflash2_draft.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int, i32p, ctypes.c_int, i32p, f32p]
        L.ink_save.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.ink_restore.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.ink_stash.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.ink_drop.argtypes = [ctypes.c_void_p, ctypes.c_int]
        if dflash2_dir:  # the drafter's needs while the engine plans (265 MiB of weights, 91 MiB of state, ~57 MiB of the
            os.environ["INK_RESERVE_MB"] = "420"  # engine's tap buffers); the safety margin is the engine's (vram_margin_bytes)
        self.h = L.ink_open_seq(model.encode(), n_ctx, chunk, kv_bits, n_seq) if n_seq > 1 else L.ink_open(model.encode(), n_ctx, chunk, kv_bits)
        os.environ.pop("INK_RESERVE_MB", None)
        if not self.h:
            raise RuntimeError("engine: " + L.ink_error().decode())
        self.n_ctx = n_ctx  # per slot
        self.n_vocab = L.ink_n_vocab(self.h)
        self.n_seq = n_seq
        self.slots = [Slot(i, self.n_vocab) for i in range(n_seq)]
        self.cur = self.slots[0]
        # 0: Inkling 2 Mini, 1: Qwen4 (its own engine: MTP drafts, host sampling, no conversation stashes)
        self.arch = 0
        if hasattr(L, "ink_arch"):
            L.ink_arch.argtypes = [ctypes.c_void_p]
            self.arch = L.ink_arch(self.h)
        # ink_alive (newer libraries): 1 while the engine can still serve, 0 once a failure has broken it
        # for good (tensor parallel: a shard failed, every later call throws). Older .so files lack the symbol.
        self.has_alive = hasattr(L, "ink_alive")
        if self.has_alive:
            L.ink_alive.restype = ctypes.c_int
            L.ink_alive.argtypes = [ctypes.c_void_p]
        self.has_mtp = False
        if self.arch == 1:
            L.ink_mtp_draft.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int, i32p]
            self.has_mtp = True
            self.STASH_MIN = 1 << 30
            self._mtp_out = (ctypes.c_int32 * 16)()
        L.ink_chunk.argtypes = [ctypes.c_void_p]
        self.chunk = L.ink_chunk(self.h)
        self.max_check = 8  # tokens a check runs on the fast path (older libraries: 8)
        if hasattr(L, "ink_max_check"):
            L.ink_max_check.argtypes = [ctypes.c_void_p]
            self.max_check = L.ink_max_check(self.h)
        self._vlogits = None
        self._dlogits = None
        self.has_dspark = False
        if dspark_path:
            if not hasattr(L, "ink_dspark_open"):
                raise RuntimeError("libinkling.so does not support --spec-dspark")
            self.check(L.ink_dspark_open(self.h, str(dspark_path).encode()))
            self.has_dspark = True
            self._dlogits = np.zeros(self.n_vocab, dtype=np.float32)
            self._dlp = self._dlogits.ctypes.data_as(f32p)
        self.has_dflash2 = False
        if dflash2_dir:
            if not hasattr(L, "ink_dflash2_open"):
                raise RuntimeError("libinkling.so does not support --spec-dflash2")
            mib = L.ink_dflash2_open(self.h, str(dflash2_dir).encode())
            if mib < 0:  # e.g. too little VRAM next to this context: serve without it
                print(f"DFlash2 drafter: not loaded ({L.ink_error().decode()}); speculative decoding without it", flush=True)
            else:
                print(f"DFlash2 drafter: {mib} MiB ({dflash2_dir})", flush=True)
                self.has_dflash2 = True
                self._d2tok = (ctypes.c_int32 * 7)()
        # host RAM per stashed prompt token: 8 full-attention slots x K and V x 8 heads x 128 dims (+1 slot if dspark),
        # plus the f16 scale per 32 values (the sliding-window slots add a fixed ~10-20 MB per stash)
        n_full_stash = 8 + (1 if self.has_dspark else 0)
        self.stash_bpt = n_full_stash * 2 * 1024 * (kv_bits / 8 + 2 / 32)
        if stash_ram_gb is None:  # default: a quarter of the machine's RAM
            try:
                kb = int(next(l for l in open("/proc/meminfo") if l.startswith("MemTotal")).split()[1])
                stash_ram_gb = kb / 2**20 / 4
            except (OSError, StopIteration, ValueError):
                stash_ram_gb = 4.0
        self.stash_budget = stash_ram_gb * 2**30
        self.check(L.ink_save(self.h, self.SNAP_ZERO, 0))  # the empty state (zero convolution history)

    def check(self, rc):
        if rc < 0:
            raise RuntimeError("engine: " + self.lib.ink_error().decode())
        return rc

    def broken(self):
        """True once the engine reports it is permanently broken ("tensor parallel: a shard failed earlier;
        restart the engine" -- no retry heals it). Libraries without ink_alive are never "broken" (old behavior)."""
        if not self.has_alive:
            return False
        try:
            return self.lib.ink_alive(self.h) <= 0
        except Exception:
            return False

    def use(self, i):
        """Make slot i the sequence the engine calls work on."""
        if self.cur.id != i:
            self.check(self.lib.ink_select_seq(self.h, i))
            self.cur = self.slots[i]

    def prefill(self, toks, pos0):
        arr = (ctypes.c_int32 * len(toks))(*toks)
        self.check(self.lib.ink_prefill(self.h, arr, len(toks), pos0, self.lp))

    def step(self, tok, pos):
        self.check(self.lib.ink_step(self.h, tok, pos, self.lp))

    def step_argmax(self, tok, pos):
        return self.check(self.lib.ink_step_argmax(self.h, tok, pos))

    def verify(self, toks, pos0):
        n = len(toks)
        if self._vlogits is None or self._vlogits.shape[0] < n:
            self._vlogits = np.zeros((max(n, 8), self.n_vocab), dtype=np.float32)
        arr = (ctypes.c_int32 * n)(*toks)
        vp = self._vlogits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.check(self.lib.ink_verify(self.h, arr, n, pos0, vp))
        return self._vlogits[:n]

    def verify_argmax(self, toks, pos0):
        n = len(toks)
        if hasattr(self.lib, "ink_verify_argmax"):
            arr = (ctypes.c_int32 * n)(*toks)
            out = (ctypes.c_int32 * n)()
            self.check(self.lib.ink_verify_argmax(self.h, arr, n, pos0, out))
            return [int(out[i]) for i in range(n)]
        vl = self.verify(toks, pos0)
        return [int(np.argmax(vl[i])) for i in range(n)]

    def commit(self, keep):
        self.check(self.lib.ink_commit(self.h, keep))

    def step_sample(self, tok, pos, temp, seed):
        return self.check(self.lib.ink_step_sample(self.h, tok, pos, temp, seed))

    def verify_sample(self, toks, pos0, temp, seed):
        """Check toks[1:] as drafts with sampling on the GPU: (accepted count, next token)."""
        arr = (ctypes.c_int32 * len(toks))(*toks)
        nxt = ctypes.c_int32(0)
        a = self.check(self.lib.ink_verify_sample(self.h, arr, len(toks), pos0, temp, seed, ctypes.byref(nxt)))
        return a, int(nxt.value)

    def dflash2_draft(self, last_tok, pos, max_k):
        """DFlash2 draft after last_tok and the number of its tokens worth checking (the engine's policy)."""
        rec = self.tokens[-7:]
        arr = (ctypes.c_int32 * max(1, len(rec)))(*rec)
        n = self.check(self.lib.ink_dflash2_draft(self.h, last_tok, pos, max_k, arr, len(rec), self._d2tok, None))
        return [int(self._d2tok[i]) for i in range(n)]

    def mtp_draft(self, last_tok, pos, k):
        """Qwen4: k greedy draft tokens from the MTP block after last_tok (the next check's first token) at pos."""
        n = self.check(self.lib.ink_mtp_draft(self.h, last_tok, pos, k, self._mtp_out))
        return [int(self._mtp_out[i]) for i in range(n)]

    def drafter_inject(self, n, pos0):
        """Give the draft model (DSpark or DFlash2) the target's hidden states of the n tokens just committed at pos0."""
        if self.has_dspark:
            self.check(self.lib.ink_dspark_inject(self.h, n, pos0))
        if self.has_dflash2:
            self.check(self.lib.ink_dflash2_inject(self.h, n, pos0))

    def dspark_draft_greedy(self, last_tok, pos0, k):
        out = (ctypes.c_int32 * k)()
        self.check(self.lib.ink_dspark_draft_greedy(self.h, last_tok, pos0, k, out))
        return [int(out[i]) for i in range(k)]

    def dspark_backbone(self, last_tok, pos0, k):
        self.check(self.lib.ink_dspark_backbone(self.h, last_tok, pos0, k))

    def dspark_markov_step(self, slot, prev_tok):
        self.check(self.lib.ink_dspark_markov_step(self.h, slot, prev_tok, self._dlp))
        return self._dlogits

    # Whole conversations stashed in host RAM (full KV up to their prompt end), so a short unrelated request
    # (opencode's titles and summaries) does not cost the main conversation a full re-read.
    STASH_MIN = 1024  # only conversations with prompts at least this long are worth stashing
    STASH_MAX = 2
    stash: list | None = None  # [(id, prompt tokens)], made on first stash (see _stash_active)
    prompt_len = 0

    @staticmethod
    def lcp(a, b):
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return i

    def _stash_active(self):
        if self.stash is None:
            self.stash, self.next_id = [], 10
        if self.prompt_len < self.STASH_MIN:
            return
        ptoks = self.tokens[:self.prompt_len]
        if any(p == ptoks for _, p in self.stash):
            return
        sid = self.next_id
        self.next_id += 1
        self.check(self.lib.ink_stash(self.h, self.SNAP_PROMPT, sid))
        self.stash.append((sid, ptoks))
        self._trim_stash()

    def _trim_stash(self, keep=0):
        """Keep at most STASH_MAX stashes and within the host RAM budget (oldest go first); never drops the
        newest `keep` entries."""
        if not self.stash:
            return
        while len(self.stash) > keep and (len(self.stash) > self.STASH_MAX or
                              sum(len(p) for _, p in self.stash) * self.stash_bpt > self.stash_budget):
            old, _ = self.stash.pop(0)
            self.lib.ink_drop(self.h, old)

    def load_prompt(self, toks, turn=None, slice_n=0, gone=None):
        """Bring the engine to the state after `toks`, reusing what it holds. Returns tokens processed (None: gone()
        said the client left between two slices).

        With `turn` (a context manager factory: hold the engine for this slot, for n prompt tokens) the prompt is read in slices of
        `slice_n` tokens, each in its own turn, so the other slots keep generating meanwhile."""
        if turn is None:
            return self._load_prompt(toks)
        with turn():
            start = start0 = self._load_prompt(toks, plan_only=True)
            if start < self.prompt_len:
                # the prompt snapshot lies past where reading restarts: the slices overwrite its K/V, so it goes now
                self.lib.ink_drop(self.h, self.SNAP_PROMPT)
                self.prompt_len = 0
        while True:
            end = len(toks) if slice_n <= 0 else min(len(toks), start + slice_n)
            with turn(end - start):  # the slice's size: long ones share the GPU with the other slots' answers
                if end > start:
                    self.prefill(toks[start:end], start)
                self.tokens = list(toks[:end])
                if end == len(toks):
                    self.prompt_len = len(toks)
                    self.check(self.lib.ink_save(self.h, self.SNAP_PROMPT, len(toks)))
                    return len(toks) - start0
            start = end
            if gone is not None and gone():
                return None

    def _load_prompt(self, toks, plan_only=False):
        if len(toks) >= self.n_ctx:
            raise ValueError(f"prompt of {len(toks)} tokens does not fit the {self.n_ctx}-token context")
        lcp = self.lcp(self.tokens, toks)
        best, best_l = None, 0
        for i, (sid, ptoks) in enumerate(self.stash or []):
            l = self.lcp(ptoks, toks)
            if l > best_l:
                best, best_l = i, l
        if best is not None and self.stash is not None and best_l > lcp and best_l >= self.STASH_MIN:
            # an earlier conversation fits better: stash the live one, bring that one back
            sid, ptoks = self.stash.pop(best)  # take it out first so stashing cannot evict it
            self._stash_active()
            self.stash.append((sid, ptoks))  # most recently used last
            self._trim_stash(keep=1)  # it is restored next
            pos = self.check(self.lib.ink_restore(self.h, sid))
            self.check(self.lib.ink_save(self.h, self.SNAP_PROMPT, pos))
            self.tokens, self.prompt_len = list(ptoks), pos
            lcp = self.lcp(self.tokens, toks)
            print(f"cache: switched to a stashed conversation ({pos} tokens)", flush=True)
        elif lcp < self.STASH_MIN and self.prompt_len >= self.STASH_MIN:
            self._stash_active()  # about to overwrite a long conversation
        have = self.tokens
        if lcp == len(have) and lcp < len(toks):
            start = lcp  # the prompt extends what the engine holds
        else:
            # diverged (or nothing new): roll back to the prompt snapshot if it lies inside the shared prefix
            # (strictly before the prompt end, so there is at least one token to process), else start over
            pos = self.lib.ink_restore(self.h, self.SNAP_PROMPT)  # -1: no snapshot yet
            if 0 < pos <= lcp and pos < len(toks):
                start = pos
            else:
                self.check(self.lib.ink_restore(self.h, self.SNAP_ZERO))
                start = 0
        if plan_only:  # the caller reads toks[start:] (the engine holds toks[:start])
            self.tokens = list(toks[:start])
            return start
        self.prefill(toks[start:], start)
        self.tokens = list(toks)
        self.prompt_len = len(toks)
        self.check(self.lib.ink_save(self.h, self.SNAP_PROMPT, len(toks)))
        return len(toks) - start


# --------------------------------------------------------------------------------------------------
# chat template

def _tojson(value, indent=None, sort_keys=False, separators=None, ensure_ascii=False):
    return json.dumps(value, indent=indent, sort_keys=sort_keys, separators=separators, ensure_ascii=ensure_ascii)


def _raise(msg):
    raise jinja2.exceptions.TemplateError(msg)


def load_template(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEMPLATE_SHA256:
        raise ValueError(f"SHA-256 checksum mismatch for chat template: {path}")
    # the Hugging Face {% generation %} block only marks assistant text for training; render its contents
    src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", raw.decode("utf-8"))
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals = {"namespace": env.globals["namespace"], "raise_exception": _raise}
    env.filters = {name: env.filters[name] for name in ("dictsort", "float", "trim")}
    env.filters["tojson"] = _tojson
    return env.from_string(src)


def gguf_arch(path):
    """general.architecture of a GGUF file ("" when it cannot be read)."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return ""
            f.read(4 + 8)
            nkv = int.from_bytes(f.read(8), "little")
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            for _ in range(min(nkv, 64)):
                k = f.read(int.from_bytes(f.read(8), "little")).decode("utf-8", "replace")
                t = int.from_bytes(f.read(4), "little")
                if t == 8:
                    v = f.read(int.from_bytes(f.read(8), "little")).decode("utf-8", "replace")
                    if k == "general.architecture":
                        return v
                elif t in sizes:
                    f.read(sizes[t])
                else:
                    return ""  # an array before the architecture key: not expected
    except OSError:
        pass
    return ""


def load_template_qwen4(path):
    """The Qwen4 template as the GGUF carries it (qwen4_assets); rendered in the same sandbox."""
    src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", Path(path).read_text(encoding="utf-8"))
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals = {"namespace": env.globals["namespace"], "raise_exception": _raise}
    env.filters = {name: env.filters[name] for name in ("default", "trim", "items", "sort", "string", "dictsort")}
    env.filters["tojson"] = _tojson
    return env.from_string(src)


# Qwen4: tokenizer.json (byte-level BPE, llama.cpp's "qwen4" pre-tokenizer: the Qwen3.5 split, whole-word vocabulary
# hits before merges) and chat_template.jinja come from the model's own GGUF metadata
QWEN4_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+"
               r"|\s+(?!\S)|\s+")
_GGUF_T = {0: ('B', 1), 1: ('b', 1), 2: ('H', 2), 3: ('h', 2), 4: ('I', 4), 5: ('i', 4), 6: ('f', 4), 7: ('?', 1),
           10: ('Q', 8), 11: ('q', 8), 12: ('d', 8)}


def gguf_meta(path, want):
    """The metadata keys in `want` of a GGUF file."""
    out = {}
    with open(path, 'rb') as f:
        def rd(fmt, n):
            return struct.unpack('<' + fmt, f.read(n))[0]

        def rstr():
            return f.read(rd('Q', 8)).decode('utf-8', 'surrogatepass')

        def rval(t):
            if t == 8:
                return rstr()
            if t == 9:
                at, n = rd('I', 4), rd('Q', 8)
                return [rval(at) for _ in range(n)]
            fmt, n = _GGUF_T[t]
            return rd(fmt, n)

        if f.read(4) != b'GGUF':
            raise ValueError(f"{path}: not a GGUF file")
        rd('I', 4)
        rd('Q', 8)
        nkv = rd('Q', 8)
        for _ in range(nkv):
            k = rstr()
            v = rval(rd('I', 4))
            if k in want:
                out[k] = v
    return out


def build_qwen4_assets(gguf, out):
    meta = gguf_meta(gguf, {"tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens", "tokenizer.ggml.token_type",
                            "tokenizer.ggml.merges", "tokenizer.chat_template"})
    if meta.get("tokenizer.ggml.model") != "gpt2" or meta.get("tokenizer.ggml.pre") != "qwen4":
        raise ValueError("expected a gpt2 / qwen4 tokenizer in the GGUF")
    toks, types, merges = meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.token_type"], meta["tokenizer.ggml.merges"]
    added = [{"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False,
              "special": True} for i, (t, ty) in enumerate(zip(toks, types)) if ty in (3, 4)]
    tj = {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": added, "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": QWEN4_SPLIT}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "", "end_of_word_suffix": "",
                  "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                  "vocab": {t: i for i, t in enumerate(toks)}, "merges": [m.split(" ", 1) for m in merges]},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "tokenizer.json").write_text(json.dumps(tj, ensure_ascii=False), encoding="utf-8")
    (out / "chat_template.jinja").write_text(meta["tokenizer.chat_template"], encoding="utf-8")


def qwen4_assets(model):
    """tokenizer.json and chat_template.jinja for a Qwen4 GGUF, built from its metadata once (cached by file) in
    $XDG_CACHE_HOME/arcangel (else ~/.cache/arcangel; the temporary directory when neither is writable, e.g. in a
    container)."""
    st = os.stat(model)
    key = hashlib.sha256(f"{Path(model).resolve()}:{st.st_size}:{int(st.st_mtime)}".encode()).hexdigest()[:16]
    bases = [Path(os.environ["XDG_CACHE_HOME"])] if os.environ.get("XDG_CACHE_HOME") else []
    bases += [Path.home() / ".cache", Path(tempfile.gettempdir())]
    err = None
    for base in bases:
        out = base / "arcangel" / f"qwen4-{key}"
        if (out / "tokenizer.json").exists() and (out / "chat_template.jinja").exists():
            return out
        try:
            build_qwen4_assets(model, out)
            return out
        except OSError as e:  # not writable: the next place
            err = e
    raise RuntimeError(f"could not write the Qwen4 tokenizer and chat template: {err}")


def normalise_messages(messages):
    """OpenAI messages -> what the Inkling template expects (tool call arguments as objects)."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("content") is None:
            m["content"] = ""
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc = json.loads(json.dumps(tc))
                fn = tc.get("function", {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        fn["arguments"] = {}
                tcs.append(tc)
            m["tool_calls"] = tcs
        if m.get("role") == "developer":
            m["role"] = "system"
        out.append(m)
    return out


# --------------------------------------------------------------------------------------------------
# sampling and output parsing

def filtered_probs(logits, temperature, top_p, top_k):
    k = top_k if top_k and top_k > 0 else 4096
    k = min(k, logits.size)
    idx = np.argpartition(logits, -k)[-k:]
    vals = logits[idx].astype(np.float64) / temperature
    order = np.argsort(-vals)
    idx, vals = idx[order], vals[order]
    p = np.exp(vals - vals[0])
    p /= p.sum()
    if 0 < top_p < 1:
        keep = int(np.searchsorted(np.cumsum(p), top_p) + 1)
        idx, p = idx[:keep], p[:keep] / p[:keep].sum()
    return idx, p


def sample(logits, temperature, top_p, top_k, rng):
    if temperature <= 0:
        return int(np.argmax(logits))
    idx, p = filtered_probs(logits, temperature, top_p, top_k)
    return int(rng.choice(idx, p=p))


def verify_accept_greedy(draft, pred):
    for a, d in enumerate(draft):
        if pred[a] != d:
            return a, int(pred[a])
    return len(draft), int(pred[len(draft)])


def verify_accept_probabilistic(draft, vlogits, temperature, top_p, top_k, rng):
    for a, d in enumerate(draft):
        idx, p = filtered_probs(vlogits[a], temperature, top_p, top_k)
        matches = np.nonzero(idx == d)[0]
        pd = float(p[matches[0]]) if matches.size else 0.0
        if pd >= 1.0 or (pd > 0.0 and rng.random() < pd):
            continue
        if matches.size:
            p = p.copy()
            p[matches[0]] = 0.0
            s = float(p.sum())
            p = p / s if s > 0.0 else np.ones_like(p) / p.size
        return a, int(rng.choice(idx, p=p))
    return len(draft), sample(vlogits[len(draft)], temperature, top_p, top_k, rng)


def verify_accept_spec_probabilistic(draft, draft_q, vlogits, temperature, top_p, top_k, rng):
    """Lossless speculative rejection sampling given draft distribution q per slot (idx, probs)."""
    for a, d in enumerate(draft):
        idx_p, p = filtered_probs(vlogits[a], temperature, top_p, top_k)
        idx_q, q = draft_q[a]
        mp = np.nonzero(idx_p == d)[0]
        p_d = float(p[mp[0]]) if mp.size else 0.0
        mq = np.nonzero(idx_q == d)[0]
        q_d = float(q[mq[0]]) if mq.size else 0.0
        if q_d > 0.0 and rng.random() < min(1.0, p_d / q_d):
            continue
        q_map = dict(zip(idx_q.tolist(), q.tolist()))
        q_on_p = np.array([q_map.get(int(tid), 0.0) for tid in idx_p], dtype=np.float64)
        res = np.maximum(0.0, p - q_on_p)
        s = float(res.sum())
        if s > 0.0:
            return a, int(rng.choice(idx_p, p=res / s))
        return a, int(rng.choice(idx_p, p=p))
    return len(draft), sample(vlogits[len(draft)], temperature, top_p, top_k, rng)


class PromptLookupDrafter:
    """N-gram suffix matcher over prompt + accepted tokens (never matches the live suffix itself)."""

    def __init__(self, seq=(), min_match=8, n_grams=(16, 8)):
        self.min_match = min_match
        self.n_grams = tuple(sorted({n for n in n_grams if n >= min_match} | {min_match}, reverse=True))
        self.seq = []
        self.idx = {}
        self.reset(seq)

    def _index_at(self, end):
        for n in self.n_grams:
            if end >= n:
                self.idx[(n, tuple(self.seq[end - n:end]))] = end

    def reset(self, seq):
        self.seq = list(seq)
        self.idx = {}
        for end in range(1, len(self.seq)):
            self._index_at(end)

    def append(self, tok):
        self.seq.append(tok)
        if len(self.seq) > 1:
            self._index_at(len(self.seq) - 1)

    def propose(self, max_k):
        if max_k <= 0:
            return []
        for n in self.n_grams:
            if len(self.seq) >= n:
                j = self.idx.get((n, tuple(self.seq[-n:])))
                if j is not None:
                    return list(self.seq[j:j + max_k])
        return []


class OutputParser:
    """Turns generated token ids into reasoning / text deltas and tool calls, as they arrive."""

    def __init__(self, tok, ids):
        self.tok = tok
        self.ids = ids
        self.mode = None  # None (between blocks), "header", "think", "text", "tool"
        self.block = []   # token ids of the current block's body
        self.sent = ""    # text of the current block already emitted
        self.anchor_ids = []
        self.anchor_text = ""
        self.pending = []
        self.header = []  # token ids of a tool header (the tool's name)
        self.tool_calls = []
        self.events = []  # (kind, value): ("reasoning", str) / ("content", str) / ("tool", dict)

    def _reset_block(self, mode, tok_list=None):
        self.mode = mode
        self.block = list(tok_list) if tok_list else []
        self.sent = ""
        self.anchor_ids = []
        self.anchor_text = ""
        self.pending = list(tok_list) if tok_list else []

    def _set_anchor(self):
        cand = self.pending[-1:]
        cand_txt = self.tok.decode(cand, skip_special_tokens=False)
        if not cand_txt.endswith("\ufffd") and not cand_txt.startswith("\ufffd"):
            self.anchor_ids, self.anchor_text = cand, cand_txt
            return
        cand = (self.anchor_ids + self.pending)[-4:]
        cand_txt = self.tok.decode(cand, skip_special_tokens=False)
        if not cand_txt.endswith("\ufffd") and not cand_txt.startswith("\ufffd"):
            self.anchor_ids, self.anchor_text = cand, cand_txt
        else:
            self.anchor_ids, self.anchor_text = [], ""

    def _flush(self, final=False):
        if not self.pending:
            return
        chunk = self.tok.decode(self.anchor_ids + self.pending, skip_special_tokens=False)
        if not final and chunk.endswith("\ufffd"):
            return  # a multi-byte character is not complete yet
        if chunk.startswith(self.anchor_text):
            new = chunk[len(self.anchor_text):]
            if new and self.mode in ("think", "text"):
                self.events.append(("reasoning" if self.mode == "think" else "content", new))
            self.sent += new
            self._set_anchor()
            self.pending = []
            return
        # Fallback if a token alters the decoded anchor boundary
        text = self.tok.decode(self.block, skip_special_tokens=False)
        if not final and text.endswith("\ufffd"):
            return
        new = text[len(self.sent):]
        if new and self.mode in ("think", "text"):
            self.events.append(("reasoning" if self.mode == "think" else "content", new))
        self.sent = text
        self._set_anchor()
        self.pending = []

    def feed(self, t):
        i = self.ids
        if t == i[T_MODEL]:
            self._reset_block("header")
            self.header = []
        elif self.mode == "header" and t == i[T_THINK]:
            self.mode = "think"
        elif self.mode == "header" and t == i[T_TEXT]:
            self.mode = "text"
        elif self.mode == "header" and t == i[T_TOOL]:
            self.mode = "tool"
        elif t == i[T_END]:
            if self.mode in ("think", "text"):
                self._flush(final=True)
            elif self.mode == "tool":
                self._close_tool()
            self._reset_block(None)
        elif self.mode == "header":
            self.header.append(t)
        elif self.mode in ("think", "text", "tool"):
            self.block.append(t)
            if self.mode != "tool":
                self.pending.append(t)
                self._flush()
        else:
            # text outside any block (should not happen): treat as content
            self._reset_block("text", [t])
            self._flush()

    def _close_tool(self):
        name = self.tok.decode(self.header, skip_special_tokens=False).strip()
        body = self.tok.decode(self.block, skip_special_tokens=False)
        try:
            obj = json.loads(body)
            args = obj.get("args", {})
            name = obj.get("name", name) or name
        except json.JSONDecodeError:
            args = {"_raw": body}
        call = {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
        self.tool_calls.append(call)
        self.events.append(("tool", call))

    def take(self):
        ev, self.events = self.events, []
        return ev


class Qwen4Parser:
    """Qwen4 output: reasoning until </think> (the prompt opens <think>), then text; tool calls as
    <tool_call><function=NAME><parameter=P>VALUE</parameter>...</function></tool_call>."""

    def __init__(self, tok, thinking):
        self.tok = tok
        self.think_end = tok.token_to_id("</think>")
        self.tool_start = tok.token_to_id("<tool_call>")
        self.tool_end = tok.token_to_id("</tool_call>")
        self.mode = "think" if thinking else "text"
        self.block = []    # token ids of the current block (tool bodies are parsed whole)
        self.pending = []  # ids not yet emitted
        self.anchor = []   # the last emitted ids, decoded with the pending ones so multi-token characters join up
        self.started = False  # something emitted in this block (leading newlines are dropped before that)
        self.tool_calls = []
        self.events = []

    def _flush(self, final=False):
        if self.mode not in ("think", "text") or not self.pending:
            return
        a = self.tok.decode(self.anchor, skip_special_tokens=False) if self.anchor else ""
        full = self.tok.decode(self.anchor + self.pending, skip_special_tokens=False)
        if not final and full.endswith("\ufffd"):
            return  # a multi-byte character is not complete yet
        new = full[len(a):] if full.startswith(a) else full
        if not self.started:
            new = new.lstrip("\n")
        if new:
            self.events.append(("reasoning" if self.mode == "think" else "content", new))
            self.started = True
        self.anchor = (self.anchor + self.pending)[-3:]
        self.pending = []

    def _switch(self, mode):
        self._flush(final=True)
        self.mode, self.block, self.pending, self.anchor, self.started = mode, [], [], [], False

    def feed(self, t):
        if t == self.think_end and self.mode == "think":
            self._switch("text")
        elif t == self.tool_start:
            self._switch("tool")
        elif t == self.tool_end and self.mode == "tool":
            self._close_tool()
            self._switch("text")
        elif self.mode == "tool":
            self.block.append(t)
        else:
            self.pending.append(t)
            self._flush()

    def _close_tool(self):
        body = self.tok.decode(self.block, skip_special_tokens=False)
        m = re.search(r"<function=([^>\n]+)>", body)
        name = m.group(1).strip() if m else ""
        args = {}
        for pm in re.finditer(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", body, re.S):
            val = pm.group(2)
            try:
                args[pm.group(1).strip()] = json.loads(val)
            except (json.JSONDecodeError, ValueError):
                args[pm.group(1).strip()] = val
        call = {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
        self.tool_calls.append(call)
        self.events.append(("tool", call))

    def take(self):
        ev, self.events = self.events, []
        return ev


# --------------------------------------------------------------------------------------------------
# metrics

class Metrics:
    """Counters and histograms for GET /metrics, written in the Prometheus text format (0.0.4) here so the server
    needs no prometheus_client. Thread-safe: scrapes run on their own threads while a request generates."""

    SECONDS = (0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120, 300, 600, 1800)
    DECODE_TOK_S = (1, 2.5, 5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200, 300)
    PREFILL_TOK_S = (25, 50, 100, 250, 500, 1000, 2000, 4000, 8000, 16000)
    TOKENS = (16, 64, 256, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)
    FINISH = ("stop", "length", "tool_calls", "cancelled", "error")

    # name (without the arcangel_ prefix) -> (type, help, histogram buckets)
    FAMILIES = {
        "requests_total": ("counter", "Chat completions finished, by finish reason.", None),
        "prompt_tokens_total": ("counter", "Prompt tokens of finished requests, including those reused from the cache.", None),
        "prompt_tokens_processed_total": ("counter", "Prompt tokens the engine had to run (the rest came from the cache).", None),
        "completion_tokens_total": ("counter", "Tokens generated.", None),
        "prompt_seconds_total": ("counter", "Time spent reading prompts (prefill).", None),
        "generation_seconds_total": ("counter", "Time spent generating (decode); completion_tokens_total over this is decode tok/s.", None),
        "spec_checks_total": ("counter", "Speculative decoding: checks of drafted tokens run.", None),
        "spec_drafted_tokens_total": ("counter", "Speculative decoding: tokens drafted.", None),
        "spec_accepted_tokens_total": ("counter", "Speculative decoding: drafted tokens kept.", None),
        "http_requests_total": ("counter", "HTTP responses, by method, path and status code.", None),
        "queue_wait_seconds": ("histogram", "Time a chat completion waited for the engine (one request runs at a time).", SECONDS),
        "time_to_first_token_seconds": ("histogram", "From the request's arrival to its first generated token: queue wait plus prefill.", SECONDS),
        "prompt_seconds": ("histogram", "Prefill time per request.", SECONDS),
        "request_duration_seconds": ("histogram", "From the request's arrival to its last token.", SECONDS),
        "generation_tokens_per_second": ("histogram", "Decode speed per request.", DECODE_TOK_S),
        "prefill_tokens_per_second": ("histogram", "Prefill speed per request (requests that ran at least 64 prompt tokens).", PREFILL_TOK_S),
        "prompt_tokens": ("histogram", "Prompt length per request.", TOKENS),
        "completion_tokens": ("histogram", "Tokens generated per request.", TOKENS),
    }

    def __init__(self):
        self._lock = threading.Lock()
        self._counters = {}  # (name, ((label, value), ...)) -> value
        self._hists = {name: [[0] * len(b), 0.0, 0] for name, (kind, _, b) in self.FAMILIES.items() if kind == "histogram"}
        self.waiting = 0
        self.last_request_at = None
        for f in self.FINISH:  # present from the start, so rate() and increase() see the first request
            self._counters[("requests_total", (("finish", f),))] = 0

    def inc(self, name, value=1, **labels):
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            self._counters[key] = self._counters.get(key, 0) + value

    def observe(self, name, value):
        buckets = self.FAMILIES[name][2]
        with self._lock:
            h = self._hists[name]
            for i, le in enumerate(buckets):
                if value <= le:
                    h[0][i] += 1
            h[1] += value
            h[2] += 1

    def queue_enter(self):
        with self._lock:
            self.waiting += 1

    def queue_leave(self, waited):
        with self._lock:
            self.waiting -= 1
        self.observe("queue_wait_seconds", waited)

    def request_done(self, timing, finish, arrived, t_first, t_end):
        """Record a finished chat completion (timing as Server.generate returns it)."""
        self.inc("requests_total", finish=finish)
        self.inc("prompt_tokens_total", timing["prompt_tokens"])
        self.inc("prompt_tokens_processed_total", timing["prompt_processed"])
        self.inc("completion_tokens_total", timing["completion_tokens"])
        self.inc("prompt_seconds_total", timing["prompt_s"])
        self.inc("generation_seconds_total", timing["gen_s"])
        if "spec_steps" in timing:
            self.inc("spec_checks_total", timing["spec_steps"])
            self.inc("spec_drafted_tokens_total", timing["spec_drafted"])
            self.inc("spec_accepted_tokens_total", timing["spec_accepted"])
        self.observe("time_to_first_token_seconds", t_first - arrived)
        self.observe("prompt_seconds", timing["prompt_s"])
        self.observe("request_duration_seconds", t_end - arrived)
        self.observe("prompt_tokens", timing["prompt_tokens"])
        self.observe("completion_tokens", timing["completion_tokens"])
        if timing["completion_tokens"] > 1 and timing["gen_s"] > 0:
            self.observe("generation_tokens_per_second", timing["completion_tokens"] / timing["gen_s"])
        if timing["prompt_processed"] >= 64 and timing["prompt_s"] > 0:
            self.observe("prefill_tokens_per_second", timing["prompt_processed"] / timing["prompt_s"])
        self.last_request_at = t_end

    @staticmethod
    def _labels(pairs):
        if not pairs:
            return ""
        esc = lambda v: str(v).replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n")
        return "{" + ",".join(f'{k}="{esc(v)}"' for k, v in pairs) + "}"

    @staticmethod
    def _num(v):
        if isinstance(v, float):
            if v != v:
                return "NaN"
            if abs(v) == float("inf"):
                return "+Inf" if v > 0 else "-Inf"
            return repr(v)
        return str(int(v))

    def render(self, gauges=()):
        """The exposition text. gauges: (name, help, value, labels dict) read at scrape time by the caller."""
        out = []
        with self._lock:
            counters = dict(self._counters)
            hists = {k: ([*v[0]], v[1], v[2]) for k, v in self._hists.items()}
        for name, (kind, help_, buckets) in self.FAMILIES.items():
            full = "arcangel_" + name
            out.append(f"# HELP {full} {help_}")
            out.append(f"# TYPE {full} {kind}")
            if kind == "counter":
                samples = sorted((k[1], v) for k, v in counters.items() if k[0] == name)
                if not samples and name != "http_requests_total":
                    samples = [((), 0)]
                out.extend(f"{full}{self._labels(lb)} {self._num(v)}" for lb, v in samples)
            else:
                counts, total, n = hists[name]
                for le, c in zip(buckets, counts):
                    out.append(f'{full}_bucket{{le="{le}"}} {c}')
                out.append(f'{full}_bucket{{le="+Inf"}} {n}')
                out.append(f"{full}_sum {self._num(float(total))}")
                out.append(f"{full}_count {n}")
        seen = set()
        for name, help_, value, labels in gauges:
            if name not in seen:
                seen.add(name)
                out.append(f"# HELP {name} {help_}")
                out.append(f"# TYPE {name} gauge")
            out.append(f"{name}{self._labels(sorted(labels.items()))} {self._num(value)}")
        return "\n".join(out) + "\n"


# --------------------------------------------------------------------------------------------------
# HTTP

class Turns:
    """The engine, held by one request at a time for one piece of work. Two kinds of work queue for it: "gen"
    (decode steps, checks, short prompts) and "prompt" (slices of long prompts). Within a kind, first come first
    served, so requests that keep coming back take turns; between kinds, while both are active, the one that has had
    less GPU time goes next: a long prompt and the answers being written meanwhile each get about half.

    A request writing an answer comes back for its next step a moment after its last one, so the queue alone does not
    show it: a kind that released the engine within GRACE seconds still counts, and the engine waits for it when it is
    behind. A kind away for IDLE seconds has stopped: the time accounts start over."""

    KINDS = ("gen", "prompt")
    GRACE, IDLE = 0.05, 1.0

    def __init__(self):
        self.cv = threading.Condition()
        self.queue = {k: [] for k in self.KINDS}
        self.used = {k: 0.0 for k in self.KINDS}  # seconds held while both kinds were active
        self.last = {k: float("-inf") for k in self.KINDS}  # when each kind last released the engine
        self.busy = None  # (kind, start) of the work running

    def _next(self, now):
        waiting = [k for k in self.KINDS if self.queue[k]]
        if not waiting:
            return None
        if any(not self.queue[k] and now - self.last[k] > self.IDLE for k in self.KINDS):
            self.used = {k: 0.0 for k in self.KINDS}
        pick = min(waiting, key=lambda k: self.used[k])
        for k in self.KINDS:  # a kind between two of its steps, behind on time: keep the engine for it
            if k not in waiting and now - self.last[k] < self.GRACE and self.used[k] < self.used[pick]:
                return None
        return self.queue[pick][0]

    def acquire(self, kind="gen"):
        me = object()
        with self.cv:
            self.queue[kind].append(me)
            while self.busy is not None or self._next(time.monotonic()) is not me:
                self.cv.wait(self.GRACE)
            self.queue[kind].pop(0)
            self.busy = (kind, time.monotonic())

    def release(self):
        with self.cv:
            kind, t0 = self.busy
            now = time.monotonic()
            self.used[kind] += now - t0
            self.last[kind] = now
            self.busy = None
            self.cv.notify_all()


class Server:
    qwen4 = False  # set by __init__ for a Qwen4 GGUF (tests build a Server without it)
    metrics = None  # set by __init__ (tests build a Server without it)
    parallel = 1

    def __init__(self, args):
        self.args = args
        self.qwen4 = gguf_arch(args.model) == "qwen4exp"
        if self.qwen4:
            assets = Path(args.assets) if args.assets else qwen4_assets(args.model)
            self.tmpl = load_template_qwen4(assets / "chat_template.jinja")
            self.tok = Tokenizer.from_file(str(assets / "tokenizer.json"))
            self.ids = {T_STOP: self.tok.token_to_id("<|im_end|>")}
            if args.name == "inkling-2-mini":
                args.name = "qwen4-35b-a3b"
        else:
            assets = Path(args.assets) if args.assets else HERE
            self.tmpl = load_template(assets / "chat_template.jinja")
            self.tok = Tokenizer.from_file(str(assets / "tokenizer.json"))
            self.ids = {s: self.tok.token_to_id(s) for s in (T_MODEL, T_THINK, T_TEXT, T_TOOL, T_END, T_STOP)}
        self.eos_id = self.tok.token_to_id("<|endoftext|>")
        lib = Path(args.lib) if args.lib else HERE.parent / "build" / "libinkling.so"
        dspark_path = getattr(args, "spec_dspark", None)
        dflash2_dir = None if getattr(args, "no_spec_dflash2", False) else getattr(args, "spec_dflash2", None)
        if dspark_path and bool(getattr(args, "spec_copy", False)):
            raise ValueError("--spec-dspark and --spec-copy are mutually exclusive")
        if dspark_path and dflash2_dir:
            raise ValueError("--spec-dspark and --spec-dflash2 are mutually exclusive")
        # With expert offloading, checks run the offloaded layers' experts on the CPU, batched over the check's tokens
        # (CpuExperts::run_batch), next to the cached ones on the GPU: copy drafting and DFlash2 work there too
        # (B580, UD-Q4_K_XL offload: +5% prose, +21% new code, +64% a file rewrite). ARCANGEL_OFFLOAD_SPEC=0 turns them
        # off there; DSpark stays off with offloading.
        offload = os.environ.get("INK_OFFLOAD", "none") not in ("", "none")
        if offload and (dspark_path or dflash2_dir or getattr(args, "spec_copy", False)):
            if os.environ.get("ARCANGEL_OFFLOAD_SPEC", "") == "0":
                print("speculative decoding: off with expert offloading (ARCANGEL_OFFLOAD_SPEC=0)", flush=True)
                dflash2_dir = None
                args.spec_dflash2 = None
                args.spec_copy = False
            elif dspark_path:
                print("speculative decoding: DSpark is not used with expert offloading", flush=True)
            dspark_path = None
            args.spec_dspark = None
        # --parallel N: N slots, each its own sequence of n_ctx / N tokens in the engine (K/V caches, histories); requests
        # run at the same time, taking turns at the engine one decode step / check / prompt slice at a time
        self.parallel = par = max(1, int(getattr(args, "parallel", 1) or 1))
        n_ctx = args.n_ctx
        if par > 1:
            if os.environ.get("ARCANGEL_TP", "") not in ("", "0", "1"):
                raise ValueError("--parallel is not supported with tensor parallel (ARCANGEL_TP)")
            if dspark_path or dflash2_dir:
                print("parallel slots: the DSpark / DFlash2 drafters hold one sequence, not used with --parallel "
                      "(copy drafting is)", flush=True)
                dspark_path = dflash2_dir = None
                args.spec_dspark = args.spec_dflash2 = None
            n_ctx = args.n_ctx // par // 256 * 256
            if n_ctx < 1024:
                raise ValueError(f"--n-ctx {args.n_ctx} over --parallel {par} leaves {n_ctx} tokens a slot")
        t0 = time.time()
        self.eng = Engine(lib, args.model, n_ctx, args.chunk, args.kv_bits, args.stash_ram_gb, dspark_path=dspark_path,
                          dflash2_dir=dflash2_dir, n_seq=par)
        self.version = version_string()
        tp = os.environ.get("ARCANGEL_TP", "")
        tp_note = f", tensor parallel over devices {os.environ.get('ARCANGEL_TP_DEVS') or 'auto'} (EXPERIMENTAL)" if tp not in ("", "0", "1") else ""
        ctx_note = f"{par} slots of {n_ctx} tokens" if par > 1 else f"context {n_ctx}"
        print(f"ArcAngel {self.version}: engine ready in {time.time() - t0:.1f} s: {ctx_note}, {args.kv_bits}-bit KV cache, prompt chunk {self.eng.chunk}, vocab {self.eng.n_vocab}{tp_note}", flush=True)
        self.model_info = {
            "id": args.name,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "arcangel",
            "aliases": [args.name],
            "tags": [],
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            "context_length": self.eng.n_ctx,
            "meta": {"n_ctx": self.eng.n_ctx, "n_vocab": self.eng.n_vocab},
        }
        self.turns = Turns()
        self.slot_cv = threading.Condition()
        self.slot_busy = [False] * par
        self.slot_used = [0.0] * par  # when each slot last finished (the least recently used goes first)
        # prompt tokens a turn reads while other slots wait (0: whole prompts, the default with one slot)
        self.prompt_slice = 0 if par == 1 else int(getattr(args, "prompt_slice", 0) or 0) or self.eng.chunk
        self.stats_lock = threading.Lock()
        self.rng = np.random.default_rng()
        # running totals for GET /stats (the Omarchy panel's speed line); written under self.stats_lock
        self.stats = {"started": int(time.time()), "requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
                      "gen_s": 0.0, "last": None, "last_at": None}
        self.metrics = Metrics()

    def exit_if_broken(self):
        """The engine declares itself permanently broken ("tensor parallel: a shard failed earlier; restart
        the engine" -- no retry heals it): exit non-zero so a supervisor (Restart=on-failure, an init
        container) restarts us, instead of answering /health 200 and 500ing every request forever."""
        if self.eng.broken():
            print("engine: permanently broken (a shard failed earlier); exiting 70 so the supervisor restarts us",
                  flush=True)
            os._exit(70)

    def acquire_slot(self, toks):
        """A free slot for a prompt (waits while every slot is busy): the one whose conversation it continues (it shares
        at least half of what the slot holds), else an empty one, else the least recently used. A prefix shared by
        chance (the chat template's first tokens, a common system prompt) does not count: taking that slot would
        evict its conversation while another slot is free."""
        if not hasattr(self, "slot_cv"):  # tests: a Server without slots
            return 0
        with self.slot_cv:
            while all(self.slot_busy):
                self.slot_cv.wait()
            free = [i for i, b in enumerate(self.slot_busy) if not b]
            held = {i: self.eng.slots[i].tokens for i in free}
            shared = {i: Engine.lcp(held[i], toks) for i in free}
            cont = [i for i in free if held[i] and shared[i] * 2 >= len(held[i])]
            empty = [i for i in free if not held[i]]
            if cont:
                best = max(cont, key=lambda i: shared[i])
            elif empty:
                best = empty[0]
            else:
                best = min(free, key=lambda i: self.slot_used[i])
            self.slot_busy[best] = True
            return best

    def release_slot(self, i):
        if not hasattr(self, "slot_cv"):
            return
        with self.slot_cv:
            self.slot_busy[i] = False
            self.slot_used[i] = time.time()
            self.slot_cv.notify_all()

    @contextlib.contextmanager
    def turn(self, slot, kind="gen"):
        """Hold the engine, switched to `slot`, for one piece of work (kind: see Turns)."""
        if not hasattr(self, "turns"):  # tests: one mock engine, no slots
            yield
            return
        self.turns.acquire(kind)
        try:
            self.eng.use(slot)
            yield
        finally:
            self.turns.release()

    def busy(self):
        return any(getattr(self, "slot_busy", [False]))

    def render(self, body):
        """The prompt text, and (Qwen4) whether the model thinks first."""
        kw = dict(body.get("chat_template_kwargs") or {})
        effort = body.get("reasoning_effort") or kw.get("reasoning_effort") or self.args.reasoning_effort
        tools = body.get("tools") or None
        if body.get("tool_choice") == "none":
            tools = None
        if self.qwen4:
            if effort not in ("xhigh", "high", "low", "off"):
                effort = {"none": "off", "minimal": "off", "medium": "high"}.get(effort, "low")
            if kw.get("enable_thinking") is False:
                effort = "off"
            return self.tmpl.render(messages=normalise_messages(body.get("messages", [])), tools=tools,
                                    reasoning_effort=effort, add_generation_prompt=True), effort != "off"
        prompt = self.tmpl.render(messages=normalise_messages(body.get("messages", [])), tools=tools,
                                  reasoning_effort=effort, add_generation_prompt=True)
        return prompt, True

    def generate(self, body, emit, gone=None, arrived=None):
        """Run one chat completion; emit(kind, value) for streaming. Returns the final result dict.
        gone(): True when the client has disconnected (checked every 16 tokens; generation stops).
        arrived: time.time() when the request came in (before waiting for a slot), for the metrics."""
        arrived = time.time() if arrived is None else arrived
        prompt, thinking = self.render(body)
        toks = self.tok.encode(prompt, add_special_tokens=False).ids
        mx = self.metrics
        if mx is not None:
            mx.queue_enter()
        try:
            slot = self.acquire_slot(toks)
        finally:
            if mx is not None:
                mx.queue_leave(time.time() - arrived)
        try:
            return self._generate(body, emit, gone, toks, thinking, slot, arrived)
        finally:
            self.release_slot(slot)

    def _generate(self, body, emit, gone, toks, thinking, slot, arrived):
        eng = self.eng
        # a prompt slice of n tokens: "prompt" work when it is long (short reads go with the answers being written)
        turn = lambda n=0: self.turn(slot, "prompt" if n >= 512 else "gen")
        max_new = int(body.get("max_completion_tokens") or body.get("max_tokens") or self.args.max_tokens)
        max_new = max(1, min(max_new, eng.n_ctx - len(toks) - 1))
        temp = float(body.get("temperature", self.args.temperature))
        top_p = float(body.get("top_p", 1.0))
        top_k = int(body.get("top_k", 0) or 0)
        rng = np.random.default_rng(body["seed"]) if body.get("seed") is not None else self.rng
        parser = Qwen4Parser(self.tok, thinking) if self.qwen4 else OutputParser(self.tok, self.ids)
        t0 = time.time()
        if self.parallel > 1:  # read in slices, the other slots' requests going on between them
            processed = eng.load_prompt(toks, turn=turn, slice_n=self.prompt_slice, gone=gone)
            if processed is None:
                return {"finish": "cancelled", "tool_calls": [], "timing": {}}
        else:
            with turn():
                processed = eng.load_prompt(toks)
        t1 = time.time()
        pos = len(toks)
        stop_id = self.ids[T_STOP]
        eos_id = self.eos_id
        spec_copy = bool(getattr(self.args, "spec_copy", False))
        spec_dspark = bool(getattr(self.args, "spec_dspark", None)) or bool(getattr(eng, "has_dspark", False))
        spec_dflash2 = bool(getattr(eng, "has_dflash2", False))
        spec_mtp = bool(getattr(eng, "has_mtp", False)) and os.environ.get("ARCANGEL_MTP", "1") != "0"
        draft_k = int(getattr(self.args, "spec_draft_k", 3))
        mtp_k = int(os.environ.get("ARCANGEL_MTP_K", "1"))
        copy_k = 7 if spec_dflash2 else draft_k  # with DFlash2 the copy matches get a full check of 8
        # a copy run that was kept whole earns a long draft next (a check of up to 16 tokens), a poor one goes back to
        # copy_k (an edited file copies long stretches; elsewhere matches end soon and a long check costs more)
        copy_long = min(15, getattr(eng, "max_check", 8) - 1)
        copy_cur = copy_k
        min_match = int(getattr(self.args, "spec_min_match", 8))
        drafter = PromptLookupDrafter(toks, min_match=min_match) if spec_copy else None
        spec_steps = spec_drafted = spec_accepted = 0
        last_gone_check = 0
        n_gen, finish = 0, "length"
        gen = []
        with turn():  # the slot's logits after its prompt
            next_tok = sample(eng.logits, temp, top_p, top_k, rng)
        t_first = time.time()
        # sampling on the GPU (temperature only): only token ids cross to the host
        gpu = temp > 0 and not (0 < top_p < 1) and top_k <= 0 and getattr(eng, "gpu_sample", False) and not spec_dspark
        _prof = {"copy": 0.0, "mtp": 0.0, "verify": 0.0, "commit": 0.0}
        while n_gen < max_new:
            t = next_tok
            n_gen += 1
            gen.append(t)
            if t == stop_id or t == eos_id:
                finish = "stop"
                break
            parser.feed(t)
            for kind, val in parser.take():
                emit(kind, val)
            if pos + 1 >= eng.n_ctx or n_gen >= max_new:
                break
            if gone is not None and n_gen - last_gone_check >= 16:
                last_gone_check = n_gen
                if gone():
                    finish = "cancelled"
                    break
            # one turn at the engine: draft, then a decode step or a check; the accepted drafts are emitted after it
            kept, stop_tok = [], None
            with turn():
                draft = []
                draft_q = None
                copy_draft = False
                _p0 = time.perf_counter()
                if drafter is not None:
                    drafter.append(t)
                    max_draft = min(copy_cur, eng.n_ctx - pos - 2, max_new - n_gen - 1)
                    draft = drafter.propose(max_draft)
                    copy_draft = bool(draft)
                _p1 = time.perf_counter()
                _prof["copy"] += _p1 - _p0
                if not draft and spec_mtp:
                    max_draft = min(mtp_k, getattr(eng, "max_check", 4) - 1, eng.n_ctx - pos - 2, max_new - n_gen - 1)
                    if max_draft >= 1:
                        draft = eng.mtp_draft(t, pos, max_draft)
                    _prof["mtp"] += time.perf_counter() - _p1
                elif not draft and spec_dflash2:
                    max_draft = min(7, eng.n_ctx - pos - 2, max_new - n_gen - 1)
                    if max_draft >= 1:
                        draft = eng.dflash2_draft(t, pos, max_draft)
                elif not draft and spec_dspark:
                    max_draft = min(draft_k, 7, eng.n_ctx - pos - 2, max_new - n_gen - 1)
                    if max_draft >= 1:
                        if temp <= 0:
                            draft = eng.dspark_draft_greedy(t, pos, max_draft)
                        else:
                            eng.dspark_backbone(t, pos, max_draft)
                            draft_q = []
                            prev = t
                            for s_i in range(max_draft):
                                dlogits = eng.dspark_markov_step(s_i, prev)
                                idx_q, q_p = filtered_probs(dlogits, temp, top_p, top_k)
                                prev = int(rng.choice(idx_q, p=q_p))
                                draft.append(prev)
                                draft_q.append((idx_q, q_p))
                if not draft:
                    if temp <= 0:
                        next_tok = eng.step_argmax(t, pos)
                    elif gpu:
                        next_tok = eng.step_sample(t, pos, temp, int(rng.integers(1 << 63)))
                    else:
                        eng.step(t, pos)
                        next_tok = sample(eng.logits, temp, top_p, top_k, rng)
                    eng.drafter_inject(1, pos)
                    eng.tokens.append(t)
                    pos += 1
                else:
                    batch = [t] + draft
                    if temp <= 0:
                        _p2 = time.perf_counter()
                        pred = eng.verify_argmax(batch, pos)
                        _prof["verify"] += time.perf_counter() - _p2
                        a, next_tok = verify_accept_greedy(draft, pred)
                    elif gpu:
                        _p2 = time.perf_counter()
                        a, next_tok = eng.verify_sample(batch, pos, temp, int(rng.integers(1 << 63)))
                        _prof["verify"] += time.perf_counter() - _p2
                    else:
                        vlogits = eng.verify(batch, pos)
                        if spec_dspark:
                            a, next_tok = verify_accept_spec_probabilistic(draft, draft_q, vlogits, temp, top_p, top_k, rng)
                        else:
                            a, next_tok = verify_accept_probabilistic(draft, vlogits, temp, top_p, top_k, rng)
                    spec_steps += 1
                    spec_drafted += len(draft)
                    spec_accepted += a
                    if copy_draft:
                        copy_cur = copy_long if a == len(draft) else copy_k if 2 * a < len(draft) else copy_cur
                    stop_i = next((i for i, dt in enumerate(draft[:a]) if dt == stop_id or dt == eos_id), None)
                    if stop_i is not None:  # an accepted draft ends the answer: keep up to it
                        a = stop_i
                        stop_tok = draft[stop_i]
                    _p3 = time.perf_counter()
                    eng.commit(a + 1)
                    eng.drafter_inject(a + 1, pos)
                    _prof["commit"] += time.perf_counter() - _p3
                    eng.tokens.extend(batch[:a + 1])
                    pos += a + 1
                    kept = draft[:a]
            for dt in kept:
                n_gen += 1
                gen.append(dt)
                if drafter is not None:
                    drafter.append(dt)
                parser.feed(dt)
                for kind, val in parser.take():
                    emit(kind, val)
            if stop_tok is not None:
                n_gen += 1
                gen.append(stop_tok)
                finish = "stop"
                break
        t2 = time.time()
        if os.environ.get("ARCANGEL_PROF"):  # developer aid: where the generation time went
            print("gen profile (s): " + ", ".join(f"{k} {v:.2f}" for k, v in _prof.items()) + f", total {t2 - t1:.2f}", flush=True)
        if os.environ.get("ARCANGEL_TRACE"):  # developer aid: the token ids of every request, one JSON line each
            with open(os.environ["ARCANGEL_TRACE"], "a") as f:
                f.write(json.dumps({"prompt": toks, "gen": gen, "temp": temp}) + "\n")
        if parser.mode in ("think", "text"):
            parser._flush(final=True)
            for kind, val in parser.take():
                emit(kind, val)
        if parser.tool_calls and finish == "stop":
            finish = "tool_calls"
        timing = {"prompt_tokens": len(toks), "prompt_processed": processed, "prompt_s": round(t1 - t0, 3),
                  "completion_tokens": n_gen, "gen_s": round(t2 - t1, 3),
                  "gen_tok_s": round(n_gen / max(t2 - t1, 1e-9), 2)}
        if spec_copy or spec_dspark or spec_dflash2 or spec_mtp:
            timing["spec_steps"] = spec_steps
            timing["spec_drafted"] = spec_drafted
            timing["spec_accepted"] = spec_accepted
        spec_note = ""
        if spec_steps:
            spec_note = f", {spec_accepted} of {spec_drafted} drafted tokens kept in {spec_steps} checks"
        slot_note = f"slot {slot}: " if self.parallel > 1 else ""
        print(f"request: {slot_note}prompt {len(toks)} ({processed} new, {t1 - t0:.2f} s), generated {n_gen} "
              f"at {timing['gen_tok_s']} tok/s{spec_note}, finish {finish}", flush=True)
        with getattr(self, "stats_lock", contextlib.nullcontext()):
            st = self.stats
            st["requests"] += 1
            st["prompt_tokens"] += len(toks)
            st["completion_tokens"] += n_gen
            st["gen_s"] += t2 - t1
            st["last"] = dict(timing, finish=finish)
            st["last_at"] = int(t2)
        if self.metrics is not None:
            self.metrics.request_done(timing, finish, arrived, t_first, t2)
        return {"finish": finish, "tool_calls": parser.tool_calls, "timing": timing}


def make_handler(server, metrics_only=False):
    """The HTTP handler. metrics_only: serve only GET /metrics and /health (for --metrics-port, a listener that can be
    reachable from the network while the API, which has no authentication, stays on localhost)."""
    mx = server.metrics if server.metrics is not None else Metrics()
    known_paths = {"/health", "/stats", "/metrics", "/v1/models", "/v1/chat/completions", "/tokenize", "/v1/tokenize"}

    def gauges():
        g = "arcangel_"
        eng = server.eng
        return [
            (g + "build_info", "The running server: version and model name.", 1,
             {"version": server.version, "model": server.args.name}),
            (g + "requests_running", "Chat completions generating now (at most one a --parallel slot).",
             sum(getattr(server, "slot_busy", None) or [0]), {}),
            (g + "requests_waiting", "Chat completions waiting for a free slot.", mx.waiting, {}),
            (g + "context_size_tokens", "The engine's context length (each slot's, with --parallel).", eng.n_ctx, {}),
            (g + "context_used_tokens", "Tokens of context the engine holds (every slot's conversation).",
             sum(len(sl.tokens) for sl in getattr(eng, "slots", None) or [eng]), {}),
            (g + "kv_cache_bits", "K/V cache precision.", server.args.kv_bits, {}),
            (g + "stashed_conversations", "Conversations stashed in host RAM for a later switch back.", len(getattr(eng, "stash", None) or []), {}),
            (g + "last_request_timestamp_seconds", "When the last chat completion finished (0: none yet).", mx.last_request_at or 0, {}),
            ("process_start_time_seconds", "Start time of the process since the Unix epoch.", float(server.stats["started"]), {}),
        ]

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *a):
            pass

        def send_response(self, code, message=None):
            # path and command are unset when the request line itself is bad (400, 414); both labels stay bounded
            path = (getattr(self, "path", None) or "").split("?", 1)[0].rstrip("/") or "/"
            method = getattr(self, "command", None)
            mx.inc("http_requests_total", method=method if method in ("GET", "POST") else "other",
                   path=path if path in known_paths else "other", code=str(code))
            super().send_response(code, message)

        def gone(self):
            """The client closed the connection (readable with no data = EOF)."""
            try:
                r, _, _ = select.select([self.connection], [], [], 0)
                return bool(r) and self.connection.recv(1, socket.MSG_PEEK) == b""
            except OSError:
                return True

        def _json(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.split("?", 1)[0].rstrip("/") == "/metrics":
                data = mx.render(gauges()).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if self.path == "/health":
                if server.eng.broken():  # honest, even between requests: a dead engine says so here too
                    return self._json(503, {"status": "engine-broken",
                                            "message": "tensor parallel: a shard failed earlier; restart the engine",
                                            "version": server.version})
                return self._json(200, {"status": "ok", "version": server.version})
            if metrics_only:
                return self._json(404, {"error": {"message": "not found"}})
            if self.path.rstrip("/") == "/v1/models":
                return self._json(200, {"object": "list", "data": [server.model_info]})
            if self.path.rstrip("/") == "/stats":
                st = dict(server.stats)
                st["gen_tok_s"] = round(st["completion_tokens"] / st["gen_s"], 2) if st["gen_s"] > 0 else None
                st["gen_s"] = round(st["gen_s"], 3)
                slots = [{"id": sl.id, "busy": server.slot_busy[sl.id], "ctx_used": len(sl.tokens)} for sl in server.eng.slots]
                st.update(busy=server.busy(), n_ctx=server.eng.n_ctx, ctx_used=max(x["ctx_used"] for x in slots),
                          kv_bits=server.args.kv_bits, name=server.args.name, version=server.version, parallel=server.parallel,
                          slots=slots)
                return self._json(200, st)
            self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            path = self.path.rstrip("/")
            if metrics_only:
                return self._json(404, {"error": {"message": "not found"}})
            if path not in ("/v1/chat/completions", "/tokenize", "/v1/tokenize"):
                return self._json(404, {"error": {"message": "not found"}})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except json.JSONDecodeError as e:
                return self._json(400, {"error": {"message": f"bad JSON: {e}"}})
            if path != "/v1/chat/completions":
                # plain text to token ids with the model's tokenizer (no chat template), for clients that count
                # tokens themselves: {"prompt": text} or {"content": text} -> {"tokens": [...], "count": n}
                text = body.get("prompt", body.get("content", ""))
                if not isinstance(text, str):
                    return self._json(400, {"error": {"message": "prompt must be a string"}})
                ids = server.tok.encode(text, add_special_tokens=False).ids
                return self._json(200, {"tokens": ids, "count": len(ids)})
            cid = "chatcmpl-" + uuid.uuid4().hex[:24]
            created = int(time.time())
            stream = bool(body.get("stream"))
            arrived = time.time()
            res = None  # set once generate returns (it records its own metrics)
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                n_tools = [0]

                def send(obj):
                    data = ("data: " + (obj if isinstance(obj, str) else json.dumps(obj)) + "\n\n").encode()
                    self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
                    self.wfile.flush()

                def chunk(delta, finish=None, usage=None):
                    c = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": server.args.name,
                         "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                    if usage is not None:
                        c["usage"] = usage
                    send(c)

                def emit(kind, val):
                    if kind == "content":
                        chunk({"content": val})
                    elif kind == "reasoning":
                        chunk({"reasoning_content": val})
                    elif kind == "tool":
                        chunk({"tool_calls": [{"index": n_tools[0], **val}]})
                        n_tools[0] += 1

                try:
                    chunk({"role": "assistant", "content": ""})
                    res = server.generate(body, emit, self.gone, arrived)
                    if res["finish"] == "cancelled":
                        print("client went away: generation stopped", flush=True)
                        return
                    t = res["timing"]
                    usage = {"prompt_tokens": t["prompt_tokens"], "completion_tokens": t["completion_tokens"],
                             "total_tokens": t["prompt_tokens"] + t["completion_tokens"]}
                    chunk({}, res["finish"], usage if (body.get("stream_options") or {}).get("include_usage") else None)
                    send("[DONE]")
                    self.wfile.write(b"0\r\n\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    print("client went away", flush=True)
                    if res is None:
                        mx.inc("requests_total", finish="cancelled")
                except Exception as e:  # report inside the stream
                    print(f"error: {e}", flush=True)
                    if res is None:
                        mx.inc("requests_total", finish="error")
                    try:
                        send({"error": {"message": str(e)}})
                        self.wfile.write(b"0\r\n\r\n")
                    except Exception:
                        pass
                    server.exit_if_broken()
                return
            parts = {"content": [], "reasoning": []}

            def emit(kind, val):
                if kind in parts:
                    parts[kind].append(val)

            try:
                res = server.generate(body, emit, self.gone, arrived)
                if res["finish"] == "cancelled":
                    print("client went away: generation stopped", flush=True)
                    return
            except Exception as e:
                mx.inc("requests_total", finish="error")
                self._json(500, {"error": {"message": str(e)}})
                server.exit_if_broken()
                return
            msg = {"role": "assistant", "content": "".join(parts["content"]) or None}
            if parts["reasoning"]:
                msg["reasoning_content"] = "".join(parts["reasoning"])
            if res["tool_calls"]:
                msg["tool_calls"] = res["tool_calls"]
            t = res["timing"]
            self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": server.args.name,
                             "choices": [{"index": 0, "message": msg, "finish_reason": res["finish"]}],
                             "usage": {"prompt_tokens": t["prompt_tokens"], "completion_tokens": t["completion_tokens"],
                                       "total_tokens": t["prompt_tokens"] + t["completion_tokens"]},
                             "timings": t})

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lib", default=None, help="libinkling.so (default: ../build/libinkling.so)")
    ap.add_argument("--assets", default=None, help="directory with tokenizer.json and chat_template.jinja (default: next to this file)")
    ap.add_argument("--n-ctx", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=0, help="prompt chunk size (0: the largest of 1024/512/256/128 that fits the free VRAM)")
    ap.add_argument("--kv-bits", type=int, default=8, choices=(8, 4), help="K/V cache precision")
    ap.add_argument("--parallel", type=int, default=int(os.environ.get("ARCANGEL_PARALLEL", "1") or 1),
                    help="requests served at the same time (like llama.cpp's --parallel): N slots of n-ctx / N tokens each, "
                         "taking turns at the GPU (default: ARCANGEL_PARALLEL or 1)")
    ap.add_argument("--prompt-slice", type=int, default=0,
                    help="with --parallel: prompt tokens read per turn while other requests wait (0: one prompt chunk)")
    ap.add_argument("--stash-ram-gb", type=float, default=None,
                    help="host RAM for stashed conversations (default: a quarter of the machine's RAM)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8082)
    ap.add_argument("--metrics-port", type=int, default=int(os.environ.get("ARCANGEL_METRICS_PORT", "0") or 0),
                    help="also serve GET /metrics (and /health) alone on this port, e.g. for a Prometheus on another "
                         "machine while the API stays on localhost; 0: off (default: ARCANGEL_METRICS_PORT). "
                         "/metrics is always on the API port too")
    ap.add_argument("--metrics-host", default=os.environ.get("ARCANGEL_METRICS_HOST") or None,
                    help="address for --metrics-port (default: --host; default: ARCANGEL_METRICS_HOST)")
    ap.add_argument("--name", default="inkling-2-mini")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=32768)
    # speculative decoding defaults from the environment (ARCANGEL_SPEC: copy or a DSpark GGUF; ARCANGEL_DFLASH2: the
    # drafter's folder or off), so a container's env file can set them; run.sh passes them as flags
    env_spec = os.environ.get("ARCANGEL_SPEC", "")
    env_d2 = os.environ.get("ARCANGEL_DFLASH2", "")
    env_d2 = None if env_d2.lower() in ("", "off", "none", "0", "no", "false") else env_d2
    ap.add_argument("--spec-copy", action="store_true", default=env_spec == "copy",
                    help="enable prompt-lookup copy-drafting speculative decoding (default: ARCANGEL_SPEC=copy)")
    ap.add_argument("--spec-dspark", default=env_spec if env_spec.endswith(".gguf") else None,
                    help="path to dspark-Inkling-2-Mini GGUF for native speculative decoding")
    ap.add_argument("--spec-dflash2", default=env_d2,
                    help="folder with the DFlash2 drafter (config.json + model.safetensors of incoai/Inkling-2-Mini-DFlash2); "
                         "combines with --spec-copy (copy matches first); default: ARCANGEL_DFLASH2")
    ap.add_argument("--no-spec-dflash2", action="store_true", help="do not use the DFlash2 drafter (overrides --spec-dflash2)")
    ap.add_argument("--spec-draft-k", type=int, default=int(os.environ.get("ARCANGEL_SPEC_K", "3")), choices=range(1, 8), help="max draft tokens per speculative step (1..7)")
    ap.add_argument("--spec-min-match", type=int, default=8, help="minimum suffix match length for copy drafting")
    args = ap.parse_args()
    server = Server(args)
    class Quiet(ThreadingHTTPServer):
        def handle_error(self, request, client_address):
            if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
                return  # a client hung up mid-request: nothing to report
            super().handle_error(request, client_address)

    httpd = Quiet((args.host, args.port), make_handler(server))
    print(f"listening on http://{args.host}:{args.port}", flush=True)
    if args.metrics_port:
        mhost = args.metrics_host or args.host
        mhttpd = Quiet((mhost, args.metrics_port), make_handler(server, metrics_only=True))
        threading.Thread(target=mhttpd.serve_forever, name="metrics", daemon=True).start()
        print(f"metrics on http://{mhost}:{args.metrics_port}/metrics", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
