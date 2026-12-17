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
sys.path.insert(0, str(HERE))
from card_worker import CardLib, CardLost, Experts  # noqa: E402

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

class Engine:
    SNAP_PROMPT, SNAP_ZERO = 0, 9

    def __init__(self, lib_path, model, n_ctx, chunk, kv_bits=8, stash_ram_gb=None, dspark_path=None, dflash2_dir=None,
                 handle=None, device=None, lib=None):
        """handle: an engine ink_open_shared already opened (one of several cards); device: its card, for the logs;
        lib: a CardLib instead of the library itself (the card's engine runs in a process of its own)."""
        self.lib = lib if lib is not None else ctypes.CDLL(str(lib_path))
        L = self.lib
        L.ink_open.restype = ctypes.c_void_p
        L.ink_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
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
        L.ink_close.argtypes = [ctypes.c_void_p]
        L.ink_close.restype = None
        if hasattr(L, "ink_free_mb"):
            L.ink_free_mb.argtypes = [ctypes.c_void_p]
            L.ink_free_mb.restype = ctypes.c_int
        if hasattr(L, "ink_kv_layout"):  # session cache on disk (server/session_cache.py)
            vp = ctypes.c_void_p
            L.ink_kv_layout.argtypes = [vp, ctypes.POINTER(ctypes.c_longlong)]
            L.ink_rows_read.argtypes = [vp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, vp]
            L.ink_rows_write.argtypes = [vp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, vp]
            L.ink_state_save.argtypes = [vp, ctypes.c_int, vp]
            L.ink_state_load.argtypes = [vp, ctypes.c_int, i32p, ctypes.c_int, vp]
        self.metrics = None  # the server's Metrics (stash counters), set by the Server
        self.reuse_source = None  # where the last prompt's reused tokens came from: live, stash or disk
        self.cache = None  # a SessionCache, set by the Server when the session cache is on
        self.layout = None  # ink_kv_layout, with the cache
        self.checkpoint_tokens = 0
        # what reopening needs after a sleep (release / attach)
        self.model, self.chunk_arg, self.kv_bits = model, chunk, kv_bits
        self.dspark_path, self.dflash2_dir = dspark_path, dflash2_dir
        self.device = device
        self.n_ctx = n_ctx
        # host RAM per stashed prompt token: 8 full-attention slots x K and V x 8 heads x 128 dims (+1 slot if dspark),
        # plus the f16 scale per 32 values (the sliding-window slots add a fixed ~10-20 MB per stash)
        n_full_stash = 8 + (1 if dspark_path else 0)
        self.stash_bpt = n_full_stash * 2 * 1024 * (kv_bits / 8 + 2 / 32)
        if stash_ram_gb is None:  # default: a quarter of the machine's RAM
            try:
                kb = int(next(l for l in open("/proc/meminfo") if l.startswith("MemTotal")).split()[1])
                stash_ram_gb = kb / 2**20 / 4
            except (OSError, StopIteration, ValueError):
                stash_ram_gb = 4.0
        self.stash_budget = stash_ram_gb * 2**30
        self.h = None
        self.attach(handle or self.open_handle())

    def open_handle(self):
        """A new engine handle with this engine's settings (ink_open); raises with the engine's reason."""
        L = self.lib
        if self.dflash2_dir:  # the drafter's needs while the engine plans (265 MiB of weights, 91 MiB of state, ~57 MiB of
            os.environ["INK_RESERVE_MB"] = "420"  # the engine's tap buffers); the safety margin is the engine's (vram_margin_bytes)
        try:
            h = L.ink_open(self.model.encode(), self.n_ctx, self.chunk_arg, self.kv_bits)
        finally:
            os.environ.pop("INK_RESERVE_MB", None)
        if not h:
            raise RuntimeError("engine: " + L.ink_error().decode())
        return h

    def attach(self, handle):
        """Take an open handle (at start, or again after a sleep): its sizes, the drafters, an empty prompt cache."""
        L = self.lib
        f32p = ctypes.POINTER(ctypes.c_float)
        i32p = ctypes.POINTER(ctypes.c_int32)
        self.h = handle
        dspark_path, dflash2_dir = self.dspark_path, self.dflash2_dir
        self.n_vocab = L.ink_n_vocab(self.h)
        # 0: Inkling 2 Mini, 1: Qwen4 (its own engine: MTP drafts, host sampling)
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
            self._mtp_out = (ctypes.c_int32 * 16)()
        # host RAM a stashed token takes, from the engine when it knows (Qwen4: K/V of its attention layers and the
        # indexer's pooled keys, ~13.4 KB with 8-bit K/V); else the Inkling estimate made in __init__
        if hasattr(L, "ink_stash_bytes_per_token"):
            L.ink_stash_bytes_per_token.argtypes = [ctypes.c_void_p]
            L.ink_stash_bytes_per_token.restype = ctypes.c_longlong
            bpt = L.ink_stash_bytes_per_token(self.h)
            if bpt > 0:
                self.stash_bpt = bpt
                self.keep_replies = True
        L.ink_chunk.argtypes = [ctypes.c_void_p]
        self.chunk = L.ink_chunk(self.h)
        self.max_check = 8  # tokens a check runs on the fast path (older libraries: 8)
        if hasattr(L, "ink_max_check"):
            L.ink_max_check.argtypes = [ctypes.c_void_p]
            self.max_check = L.ink_max_check(self.h)
        self.logits = np.zeros(self.n_vocab, dtype=np.float32)
        self.lp = self.logits.ctypes.data_as(f32p)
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
        self.tokens = []  # what the engine has processed, in order
        self.stash, self.prompt_len = None, 0
        self.stash_replies = None
        self.check(L.ink_save(self.h, self.SNAP_ZERO, 0))  # the empty state (zero convolution history)

    def free_mb(self):
        """Free VRAM on this engine's card now (MiB, other processes included); None if unknown or closed."""
        if self.h is None or not hasattr(self.lib, "ink_free_mb"):
            return None
        return self.lib.ink_free_mb(self.h)

    def release(self):
        """Close the handle (ink_close: the model, K/V cache and drafters leave the card) and forget the prompt cache.
        attach(open_handle()) brings it back."""
        if self.h is not None:
            self.lib.ink_close(self.h)
            self.h = None
        self.tokens, self.stash, self.prompt_len = [], None, 0
        self.stash_replies = None

    # ----------------------------------------------------------------------------------------------
    # session cache on disk (server/session_cache.py)
    SNAP_DISK = 8  # the snapshot a conversation loaded from disk passes through
    SPLIT_MIN = 16384  # another version of a saved conversation is saved once it has this many tokens of its own
    DISK_MIN_GAIN = 4096  # a saved conversation is loaded when it saves reading at least this many more tokens

    def session_layout(self):
        """The engine's layout for saved conversations (ink_kv_layout), or None where there is none."""
        if self.h is None or not hasattr(self.lib, "ink_kv_layout"):
            return None
        out = (ctypes.c_longlong * 8)()
        if self.lib.ink_kv_layout(self.h, out) < 0:
            return None
        return [int(v) for v in out]

    def rows_read(self, p0, p1, b0, b1):
        lay = self.layout
        buf = np.empty((p1 - p0) * lay[2] + (b1 - b0) * lay[3], dtype=np.uint8)
        self.check(self.lib.ink_rows_read(self.h, p0, p1, b0, b1, buf.ctypes.data_as(ctypes.c_void_p)))
        return buf

    def rows_write(self, p0, p1, b0, b1, buf):
        if buf.nbytes != (p1 - p0) * self.layout[2] + (b1 - b0) * self.layout[3]:
            raise ValueError("saved rows of the wrong size")
        self.check(self.lib.ink_rows_write(self.h, p0, p1, b0, b1, ctypes.c_void_p(buf.ctypes.data)))

    def state_save(self):
        buf = np.empty(self.layout[5], dtype=np.uint8)
        self.check(self.lib.ink_state_save(self.h, self.SNAP_PROMPT, buf.ctypes.data_as(ctypes.c_void_p)))
        return buf

    def state_load(self, snap_id, toks, buf):
        t = np.ascontiguousarray(toks, dtype=np.int32)
        self.check(self.lib.ink_state_load(self.h, snap_id, t.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(t),
                                           ctypes.c_void_p(buf.ctypes.data)))

    def save_to_disk(self, why, split_min=0, restoring=None):
        """Save the live conversation (its prompt, up to the prompt snapshot) to the session cache. Never raises: a
        failed save is logged and the conversation is simply not saved. split_min: not while it is another version of
        a saved or stashed conversation with fewer than this many tokens of its own (see _split). restoring: the
        prompt of a stash about to be brought back, already out of the list."""
        if self.cache is None or self.h is None or self.prompt_len < self.cache.min_tokens:
            return
        try:
            toks = np.asarray(self.tokens[:self.prompt_len], dtype=np.int32)
            if split_min and self._split(toks, split_min, restoring):
                return
            self.cache.save(self, toks, why, self._card())
        except Exception as e:
            print(f"cache: {self._card()}saving a conversation to disk failed: {e}", flush=True)
            if self.cache.metrics is not None:
                self.cache.metrics.inc("session_cache_errors_total", op="save")

    def _split(self, toks, split_min, restoring=None):
        """True when the live conversation (toks) left another version of itself fewer than split_min tokens ago, and
        nothing on disk is its own yet. Agents fork a long conversation for one reply (a summary, say) and go on with
        the original: saving the fork would write all of it again (~2 GB at 160k tokens), or add it to the original's
        files, so that the original is the one written again."""
        saved = self.cache.committed(toks)
        if not saved:
            s = self.cache.shared(toks)
            if s >= self.cache.min_tokens and len(toks) - s < split_min:
                return True
        for p in [p for _, p in self.stash or []] + ([restoring] if restoring else []):
            s = self.lcp(p, self.tokens[:len(toks)])
            if s < min(len(p), len(toks)) and s >= max(saved, self.cache.min_tokens) and len(toks) - s < split_min:
                return True
        return False

    def checkpoint(self):
        """After a request: save the live conversation if it grew by checkpoint_tokens since its last save (a crash
        then loses at most that much)."""
        if self.cache is None or self.checkpoint_tokens <= 0 or self.prompt_len < self.cache.min_tokens:
            return
        if self.prompt_len - self.cache.committed(np.asarray(self.tokens[:self.prompt_len], dtype=np.int32)) >= self.checkpoint_tokens:
            self.save_to_disk("checkpoint", self.SPLIT_MIN)

    def _load_from_disk(self, e):
        """Make saved conversation e live (rows, state, prompt snapshot). True on success; on failure the entry is
        dropped and the engine is back at the empty state (the prompt is then read in full)."""
        try:
            self.cache.load(e, self, self.SNAP_DISK, self._card())
            pos = self.check(self.lib.ink_restore(self.h, self.SNAP_DISK))
            self.lib.ink_drop(self.h, self.SNAP_DISK)
            if pos != e.p:
                raise RuntimeError(f"restored {pos} tokens, expected {e.p}")
            self.check(self.lib.ink_save(self.h, self.SNAP_PROMPT, pos))
            self.tokens, self.prompt_len = e.tokens.tolist(), pos
            self.prompt_logits = None
            return True
        except CardLost:  # nothing wrong with the saved conversation
            raise
        except Exception as ex:
            print(f"cache: {self._card()}loading a saved conversation failed: {ex}", flush=True)
            if self.cache.metrics is not None:
                self.cache.metrics.inc("session_cache_errors_total", op="load")
            self.cache.drop(e, f"could not be loaded ({ex})")
            self.check(self.lib.ink_restore(self.h, self.SNAP_ZERO))
            self.tokens, self.prompt_len = [], 0
            self.prompt_logits = None
            return False

    def forget(self):
        """The card was lost, with everything it and its process held."""
        self.h = None
        self.tokens, self.stash, self.prompt_len = [], None, 0
        self.stash_replies = self.prompt_logits = self.stash_logits = None

    def check(self, rc):
        if rc < 0:
            raise RuntimeError("engine: " + self.lib.ink_error().decode())
        return rc

    def broken(self):
        """True once the engine reports it is permanently broken ("tensor parallel: a shard failed earlier;
        restart the engine" -- no retry heals it). Libraries without ink_alive are never "broken" (old behavior)."""
        if not self.has_alive or self.h is None:
            return False
        try:
            return self.lib.ink_alive(self.h) <= 0
        except Exception:
            return False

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
    STASH_MAX = 6  # three conversations with the previous copy of each (see _outdated), RAM budget permitting
    stash: list | None = None  # [(id, prompt tokens)], made on first stash (see _stash_active)
    # A stash also keeps the reply written after its prompt, when it is worth it: the next turn then goes on from the
    # reply's end, and from the prompt's end when the reply comes back changed (a client that rewrites tool calls).
    # stash id -> (snapshot of the state at the prompt's end, prompt + reply tokens); stash `id` is at the reply's end.
    stash_replies: dict | None = None
    keep_replies = False  # the engine takes snapshots right after generating (Qwen4)
    REPLY_MIN = 128  # tokens; a shorter reply is read again faster than its second state is worth (~65 MB of RAM)
    SNAP_END = 7  # the snapshot a reply's end passes through on its way to a stash
    prompt_len = 0
    # The snapshots hold the engine state at a prompt's end but not the logits there, which the first sampled token
    # needs: a copy is kept beside each, so a request that is exactly a snapshotted prompt reads nothing again.
    prompt_logits = None  # beside SNAP_PROMPT
    stash_logits: dict | None = None  # stash id -> logits
    reread = 0  # tokens the last load_prompt read again although the card or a stash held them
    device = None  # the card, in log lines, when there are several
    cache = None  # the session cache on disk (SessionCache), when --session-cache is on

    @staticmethod
    def lcp(a, b):
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return i

    def _stash_active(self, save=True, restoring=None):
        if save:
            # on disk too, before it leaves the card
            self.save_to_disk("switching conversations", self.SPLIT_MIN, restoring)
        if self.stash is None:
            self.stash, self.next_id = [], 10
        if self.prompt_len < self.STASH_MIN:
            return
        ptoks = self.tokens[:self.prompt_len]
        reply = self.keep_replies and len(self.tokens) - self.prompt_len >= self.REPLY_MIN
        same = next((i for i, (_, p) in enumerate(self.stash) if p == ptoks), None)
        if same is not None:
            if not reply or self._stash_tokens(*self.stash[same]) == self.tokens:
                return
            self._drop_stash(same)  # the same prompt with another reply (or none): the new one is what goes on
        sid = self.next_id
        self.next_id += 1
        t0 = time.time()
        full = self._stash_reply(sid, ptoks) if reply else None
        if full is None:
            full = ptoks
            self.check(self.lib.ink_stash(self.h, self.SNAP_PROMPT, sid))
        self.stash.append((sid, ptoks))
        if self.stash_logits is None:
            self.stash_logits = {}
        if self.prompt_logits is not None:
            self.stash_logits[sid] = self.prompt_logits
        self._count("stashes_total")
        note = f", {len(full) - len(ptoks)} of them its last reply" if len(full) > len(ptoks) else ""
        print(f"cache: {self._card()}stashed a conversation in RAM ({len(full)} tokens{note}, "
              f"{self._stash_size(sid, ptoks) / 2**30:.2f} GiB, {time.time() - t0:.2f} s); {self._stash_note()}", flush=True)
        self._trim_stash()

    def _stash_reply(self, sid, ptoks):
        """Stash the live conversation up to the end of its reply as sid, with the state at its prompt's end beside it.
        Leaves the card at the prompt's end. Returns the tokens stashed, or None when the engine is not at the reply's
        end (a generation that failed): the caller then stashes the prompt alone."""
        full = list(self.tokens)
        if self.lib.ink_save(self.h, self.SNAP_END, len(full)) < 0:
            return None
        psid = self.next_id
        self.next_id += 1
        self.check(self.lib.ink_stash(self.h, self.SNAP_END, sid))
        self.lib.ink_drop(self.h, self.SNAP_END)
        # there is no call that copies a snapshot: make it live (its K/V rows are still in place) and save it again
        self.check(self.lib.ink_restore(self.h, self.SNAP_PROMPT))
        self.tokens = list(ptoks)
        self.check(self.lib.ink_save(self.h, psid, len(ptoks)))
        if self.stash_replies is None:
            self.stash_replies = {}
        self.stash_replies[sid] = (psid, full)
        return full

    def _stash_tokens(self, sid, ptoks):
        """All the tokens a stash holds: its prompt and, when kept, the reply after it."""
        kept = (self.stash_replies or {}).get(sid)
        return kept[1] if kept is not None else ptoks

    def _stash_size(self, sid, ptoks):
        """Host RAM of one stash: its K/V rows, and the second state a kept reply costs."""
        kept = (self.stash_replies or {}).get(sid)
        if kept is None:
            return len(ptoks) * self.stash_bpt
        layout = getattr(self, "layout", None)
        return len(kept[1]) * self.stash_bpt + (layout[5] if layout else 0)

    def _drop_stash(self, i):
        """Forget stash i and free its RAM. Returns its prompt tokens."""
        sid, p = self.stash.pop(i)
        self.lib.ink_drop(self.h, sid)
        kept = (self.stash_replies or {}).pop(sid, None)
        if kept is not None:
            self.lib.ink_drop(self.h, kept[0])
        if self.stash_logits:
            self.stash_logits.pop(sid, None)
        return p

    def _card(self):
        return f"device {self.device}: " if self.device is not None else ""

    def _count(self, name, value=1, **labels):
        """A stash counter or histogram for this card (no-op without the server's metrics)."""
        m = getattr(self, "metrics", None)
        if m is None:
            return
        dev = device_label(self)
        if dev is not None:
            labels["device"] = dev
        if name.endswith("_seconds"):
            m.observe(name, value, **labels)
        else:
            m.inc(name, value, **labels)

    def stash_bytes(self):
        """Host RAM the stashed conversations take now (the budget's measure)."""
        return sum(self._stash_size(sid, p) for sid, p in self.stash or [])

    def _stash_note(self):
        return f"{len(self.stash or [])} stashed, {self.stash_bytes() / 2**30:.2f} of {self.stash_budget / 2**30:.1f} GiB"

    def _trim_stash(self, keep=0):
        """Keep at most STASH_MAX stashes and within the host RAM budget; never drops the newest `keep` entries.
        Outdated copies go first, so they do not push another conversation out; then the oldest."""
        if not self.stash:
            return
        while len(self.stash) > keep and (len(self.stash) > self.STASH_MAX or
                              self.stash_bytes() > self.stash_budget):
            i = next((i for i in range(len(self.stash) - keep) if self._outdated(i)), None)
            outdated = i is not None
            p = self._drop_stash(i if outdated else 0)
            over_count = len(self.stash) >= self.STASH_MAX
            why = "more than " + str(self.STASH_MAX) if over_count else "over the RAM budget"
            self._count("stash_drops_total", reason="outdated" if outdated else "count" if over_count else "budget")
            what = "an outdated copy of a" if outdated else "the oldest"
            print(f"cache: {self._card()}dropped {what} stashed conversation ({len(p)} tokens, {why}); "
                  f"{self._stash_note()}", flush=True)

    def _outdated(self, i):
        """True when stash i is an older copy of a conversation that is also stashed at two later points. The latest copy
        before the newest is not outdated: when the newest one's last tokens change (a request the client gave up on
        and sent again a little different, say), only that one can still be resumed."""
        def later(p):
            return [q for _, q in self.stash if len(q) > len(p) and q[:len(p)] == p]
        return any(later(q) for q in later(self.stash[i][1]))

    @staticmethod
    def _resume(shared, plen, n, logits):
        """Where a prompt of n tokens can go on from the state at a prompt's end (plen tokens, of which it shares the
        first `shared`): plen or, when that end is not inside the new prompt, 0. The recurrent state cannot be rewound,
        so sharing all but the last few tokens is worth nothing. At the very end only with the logits kept there."""
        return plen if 0 < plen <= shared and (plen < n or (plen == n and logits)) else 0

    def load_prompt(self, toks):
        """Bring the engine to the state after `toks`, reusing what it holds. Returns tokens processed."""
        if len(toks) >= self.n_ctx:
            raise ValueError(f"prompt of {len(toks)} tokens does not fit the {self.n_ctx}-token context")
        lcp = self.lcp(self.tokens, toks)
        # What each state saves is where reading can go on from it, not how much it shares (see _resume): the live
        # conversation goes on from its last token, or from its prompt snapshot; a stash from the end of the
        # reply it keeps, or from its prompt's end.
        if lcp == len(self.tokens) and lcp < len(toks):
            live = lcp
        else:
            live = self._resume(lcp, self.prompt_len, len(toks), self.prompt_logits is not None)
        best, best_at, best_reply, shared = None, 0, False, lcp
        for i, (sid, ptoks) in enumerate(self.stash or []):
            full = self._stash_tokens(sid, ptoks)
            l = self.lcp(full, toks)
            shared = max(shared, l)
            reply = len(full) > len(ptoks) and l == len(full) < len(toks)
            at = l if reply else self._resume(min(l, len(ptoks)), len(ptoks), len(toks), sid in (self.stash_logits or {}))
            if at > best_at:
                best, best_at, best_reply = i, at, reply
        switch = best_at > live
        held = max(live, best_at)
        disk = None
        source = "live"
        if self.cache is not None and len(toks) > self.cache.min_tokens:
            e = self.cache.lookup(np.asarray(toks, dtype=np.int32), self.n_ctx)
            if e is not None and e.p >= held + self.DISK_MIN_GAIN:
                disk = e
            elif len(toks) - held >= self.DISK_MIN_GAIN and self.cache.metrics is not None:
                # a long prompt mostly read again: neither the card, RAM nor disk held it
                self.cache.metrics.inc("session_cache_misses_total")
        if disk is not None:
            # a saved conversation holds much more of this prompt: the live one goes to RAM (and disk), that one loads.
            # Not to disk when it continues the saved one itself (the new prompt left it near its end): that save would
            # move the saved state past the point to load.
            self._stash_active(save=self.lcp(self.tokens[:self.prompt_len], disk.tokens.tolist()) < disk.p)
            self._trim_stash()
            lcp = disk.p if self._load_from_disk(disk) else 0
            source = "disk"
        elif switch and best_at >= self.STASH_MIN:
            # an earlier conversation fits better: stash the live one, bring that one back
            sid, ptoks = self.stash.pop(best)  # take it out first so stashing cannot evict it
            self._stash_active(restoring=ptoks)
            self.stash.append((sid, ptoks))  # most recently used last
            self._trim_stash(keep=1)  # it is restored next
            t_sw = time.time()
            pos = self.check(self.lib.ink_restore(self.h, sid))
            have = self._stash_tokens(sid, ptoks)
            if len(have) > len(ptoks) and not best_reply:
                # its reply came back changed: the rows are in place now, the state goes back to the prompt's end
                pos, have = self.check(self.lib.ink_restore(self.h, self.stash_replies[sid][0])), ptoks
            self.check(self.lib.ink_save(self.h, self.SNAP_PROMPT, pos))
            self.tokens, self.prompt_len = list(have), pos
            self.prompt_logits = None if best_reply else (self.stash_logits or {}).get(sid)
            lcp = self.lcp(self.tokens, toks)
            source = "stash"
            self._count("stash_restores_total")
            self._count("stash_restore_seconds", time.time() - t_sw)
            print(f"cache: {self._card()}switched to a stashed conversation ({pos} tokens, restored in "
                  f"{time.time() - t_sw:.2f} s)", flush=True)
        elif self.prompt_len >= self.STASH_MIN and self.prompt_len - lcp >= self.STASH_MIN:
            # about to overwrite a long conversation (also when the two share a long start, e.g. an agent's system
            # prompt and tools: what matters is how much of the live one would be lost)
            self._stash_active()
        have = self.tokens
        if lcp == len(have) and lcp < len(toks):
            start = lcp  # the prompt extends what the engine holds
        else:
            # diverged (or nothing new): roll back to the prompt snapshot if it lies inside the shared prefix
            # (strictly before the prompt end, so there is a token to process and logits come out; at the end only
            # with the logits kept from when it was read), else start over
            pos = self.lib.ink_restore(self.h, self.SNAP_PROMPT)  # -1: no snapshot yet
            exact = pos == len(toks) == self.prompt_len and self.prompt_logits is not None
            if 0 < pos <= lcp and (pos < len(toks) or exact):
                start = pos
            else:
                self.check(self.lib.ink_restore(self.h, self.SNAP_ZERO))
                start = 0
        self.reuse_source = source if start > 0 else None
        self.reread = max(0, shared - start)  # held on the card or in RAM, but with no state to go on from
        if start < len(toks):
            self.prefill(toks[start:], start)
            self.prompt_logits = self.logits.copy()
        else:
            self.logits[:] = self.prompt_logits  # the request is exactly the snapshotted prompt
        self.tokens = list(toks)
        self.prompt_len = len(toks)
        if start < len(toks):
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

def device_label(eng):
    """The metrics' device label of an engine: its card (ARCANGEL_DEVICE numbering) with several cards, ARCANGEL_DEVICE
    with one engine when it is set, else None (no label: the one card the library picked)."""
    dev = getattr(eng, "device", None)
    if dev is None:
        dev = os.environ.get("ARCANGEL_DEVICE") or None
    return None if dev is None else str(dev)


class Metrics:
    """Counters and histograms for GET /metrics, written in the Prometheus text format (0.0.4) here so the server
    needs no prometheus_client. Thread-safe: scrapes run on their own threads while a request generates.
    The per-request families carry a device label (the card that ran it) when the server knows its cards' numbers."""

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
        "sleeps_total": ("counter", "Times the engines were closed after --sleep-idle-seconds without requests.", None),
        "wakes_total": ("counter", "Times a request opened the engines again after a sleep.", None),
        "prompt_reused_tokens_total": ("counter", "Prompt tokens not read again, by where their state came from: live (the card "
                                       "held it), stash (a conversation stashed in RAM), disk (the session cache).", None),
        "prompt_reread_tokens_total": ("counter", "Prompt tokens read again although the card or a RAM stash held them: the "
                                       "prompt changed before the point their state was kept at.", None),
        "card_losses_total": ("counter", "Times the driver lost a card (a hang or a fault) and its process was replaced.", None),
        "card_reopens_total": ("counter", "Times a lost card was opened again.", None),
        "stashes_total": ("counter", "Conversations stashed in RAM when the card switched away from them.", None),
        "stash_restores_total": ("counter", "Switches back to a conversation stashed in RAM.", None),
        "stash_drops_total": ("counter", "Stashed conversations dropped: an outdated copy of one stashed again twice "
                              "since (outdated), over the RAM budget (--stash-ram-gb) or over the count (six a card).", None),
        "stash_restore_seconds": ("histogram", "Time to bring a stashed conversation back from RAM.", SECONDS),
        "session_cache_misses_total": ("counter", "Long prompts (session cache minimum) with 4,096+ tokens to read that "
                                       "neither the card, a RAM stash nor the session cache could save.", None),
        "session_cache_evictions_total": ("counter", "Saved conversations deleted to stay within the session cache budget.", None),
        "session_cache_errors_total": ("counter", "Session cache saves or loads that failed (logged; the server serves on).", None),
        "session_cache_save_seconds": ("histogram", "Time to save a conversation (or its new part) to the session cache.", SECONDS),
        "session_cache_saves_total": ("counter", "Conversations (or their new part) saved to the session cache on disk.", None),
        "session_cache_written_bytes_total": ("counter", "Bytes written to the session cache (SSD wear).", None),
        "session_cache_hits_total": ("counter", "Conversations loaded from the session cache instead of read again.", None),
        "session_cache_load_seconds": ("histogram", "Time to load a conversation from the session cache.", SECONDS),
        "wake_seconds": ("histogram", "Time to open the engines again after a sleep (part of that request's time to first token).", SECONDS),
        "queue_wait_seconds": ("histogram", "Time a chat completion waited for an engine (for a free card with several).", SECONDS),
        "time_to_first_token_seconds": ("histogram", "From the request's arrival to its first generated token: queue wait plus prefill.", SECONDS),
        "prompt_seconds": ("histogram", "Prefill time per request.", SECONDS),
        "request_duration_seconds": ("histogram", "From the request's arrival to its last token.", SECONDS),
        "generation_tokens_per_second": ("histogram", "Decode speed per request.", DECODE_TOK_S),
        "prefill_tokens_per_second": ("histogram", "Prefill speed per request (requests that ran at least 64 prompt tokens).", PREFILL_TOK_S),
        "prompt_tokens": ("histogram", "Prompt length per request.", TOKENS),
        "completion_tokens": ("histogram", "Tokens generated per request.", TOKENS),
    }

    # the families request_done writes, so the ones it labels by device (queue_wait_seconds is shared by the cards)
    REUSE_SOURCES = ("live", "stash", "disk")
    PER_REQUEST = ("requests_total", "prompt_tokens_total", "prompt_tokens_processed_total", "completion_tokens_total",
                   "prompt_seconds_total", "generation_seconds_total", "spec_checks_total", "spec_drafted_tokens_total",
                   "spec_accepted_tokens_total", "time_to_first_token_seconds", "prompt_seconds", "request_duration_seconds",
                   "generation_tokens_per_second", "prefill_tokens_per_second", "prompt_tokens", "completion_tokens")

    def __init__(self, devices=()):
        """devices: the cards' device labels (device_label), to have every card's series from the start."""
        self._lock = threading.Lock()
        self._counters = {}  # (name, ((label, value), ...)) -> value
        self._hists = {}     # (name, ((label, value), ...)) -> [bucket counts, sum, count]
        self.waiting = 0
        self.last_request_at = None
        # present from the start, so rate() and increase() see each card's first request
        for dev in [d for d in devices if d is not None] or [None]:
            lb = () if dev is None else (("device", dev),)
            for name in self.PER_REQUEST:
                kind, _, buckets = self.FAMILIES[name]
                if name == "requests_total":
                    for f in self.FINISH:
                        self._counters[(name, tuple(sorted(lb + (("finish", f),))))] = 0
                elif kind == "counter":
                    self._counters[(name, lb)] = 0
                else:
                    self._hists[(name, lb)] = [[0] * len(buckets), 0.0, 0]
            for src in self.REUSE_SOURCES:
                self._counters[("prompt_reused_tokens_total", tuple(sorted(lb + (("source", src),))))] = 0
            for name in ("prompt_reread_tokens_total", "stashes_total", "stash_restores_total", "card_losses_total",
                         "card_reopens_total"):
                self._counters[(name, lb)] = 0
            for why in ("budget", "count", "outdated"):
                self._counters[("stash_drops_total", tuple(sorted(lb + (("reason", why),))))] = 0
            self._hists[("stash_restore_seconds", lb)] = [[0] * len(self.SECONDS), 0.0, 0]
        for op in ("save", "load"):
            self._counters[("session_cache_errors_total", (("op", op),))] = 0

    def inc(self, name, value=1, **labels):
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            self._counters[key] = self._counters.get(key, 0) + value

    def observe(self, name, value, **labels):
        buckets = self.FAMILIES[name][2]
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            h = self._hists.get(key)
            if h is None:
                h = self._hists[key] = [[0] * len(buckets), 0.0, 0]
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

    def request_done(self, timing, finish, arrived, t_first, t_end, device=None):
        """Record a finished chat completion (timing as Server.generate returns it); device: its card's label."""
        lb = {} if device is None else {"device": device}
        self.inc("requests_total", finish=finish, **lb)
        self.inc("prompt_tokens_total", timing["prompt_tokens"], **lb)
        self.inc("prompt_tokens_processed_total", timing["prompt_processed"], **lb)
        self.inc("completion_tokens_total", timing["completion_tokens"], **lb)
        self.inc("prompt_seconds_total", timing["prompt_s"], **lb)
        self.inc("generation_seconds_total", timing["gen_s"], **lb)
        if "spec_steps" in timing:
            self.inc("spec_checks_total", timing["spec_steps"], **lb)
            self.inc("spec_drafted_tokens_total", timing["spec_drafted"], **lb)
            self.inc("spec_accepted_tokens_total", timing["spec_accepted"], **lb)
        self.observe("time_to_first_token_seconds", t_first - arrived, **lb)
        self.observe("prompt_seconds", timing["prompt_s"], **lb)
        self.observe("request_duration_seconds", t_end - arrived, **lb)
        self.observe("prompt_tokens", timing["prompt_tokens"], **lb)
        self.observe("completion_tokens", timing["completion_tokens"], **lb)
        if timing["completion_tokens"] > 1 and timing["gen_s"] > 0:
            self.observe("generation_tokens_per_second", timing["completion_tokens"] / timing["gen_s"], **lb)
        if timing["prompt_processed"] >= 64 and timing["prompt_s"] > 0:
            self.observe("prefill_tokens_per_second", timing["prompt_processed"] / timing["prompt_s"], **lb)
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
        empty = lambda b: ([0] * len(b), 0.0, 0)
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
                series = sorted((k[1], v) for k, v in hists.items() if k[0] == name) or [((), empty(buckets))]
                for lb, (counts, total, n) in series:
                    for le, c in zip(buckets, counts):
                        out.append(f"{full}_bucket{self._labels(lb + (('le', le),))} {c}")
                    out.append(f"{full}_bucket{self._labels(lb + (('le', '+Inf'),))} {n}")
                    out.append(f"{full}_sum{self._labels(lb)} {self._num(float(total))}")
                    out.append(f"{full}_count{self._labels(lb)} {n}")
        seen = set()
        for name, help_, value, labels in gauges:
            if name not in seen:
                seen.add(name)
                out.append(f"# HELP {name} {help_}")
                out.append(f"# TYPE {name} gauge")
            out.append(f"{name}{self._labels(sorted(labels.items()))} {self._num(value)}")
        return "\n".join(out) + "\n"


def prompt_reuse(eng, toks):
    """Prompt tokens of toks an engine would not have to read: what it holds, or a stashed conversation, shares."""
    best = Engine.lcp(eng.tokens, toks)
    replies = getattr(eng, "stash_replies", None) or {}
    for sid, p in getattr(eng, "stash", None) or []:
        best = max(best, Engine.lcp(replies[sid][1] if sid in replies else p, toks))
    return best


def open_shared_handles(lib_path, model, devices, n_ctxs, chunk, kv_bits):
    """ink_open_shared: one engine handle a card (devices: ARCANGEL_DEVICE numbers; n_ctxs, kv_bits: one each)."""
    L = ctypes.CDLL(str(lib_path))
    if not hasattr(L, "ink_open_shared"):
        raise RuntimeError(f"{lib_path} has no ink_open_shared: rebuild libinkling.so for --devices")
    n = len(devices)
    ints = lambda xs: (ctypes.c_int * n)(*xs)
    out = (ctypes.c_void_p * n)()
    L.ink_open_shared.restype = ctypes.c_int
    L.ink_open_shared.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                                  ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p)]
    L.ink_error.restype = ctypes.c_char_p
    if L.ink_open_shared(str(model).encode(), n, ints(devices), ints(n_ctxs), chunk, ints(kv_bits), out) < 0:
        raise RuntimeError("engine: " + L.ink_error().decode())
    return [out[i] for i in range(n)]


def open_shared_engines(lib_path, model, devices, n_ctxs, chunk, kv_bits, stash_ram_gb):
    """Qwen4 on several cards in one process (ink_open_shared): one Engine a card, all reading one pinned host copy of
    the experts and one mapping of the n-gram table. devices: ARCANGEL_DEVICE numbers; n_ctxs, kv_bits: one each."""
    hs = open_shared_handles(lib_path, model, devices, n_ctxs, chunk, kv_bits)
    return [Engine(lib_path, model, n_ctxs[i], chunk, kv_bits[i], stash_ram_gb, handle=hs[i], device=devices[i])
            for i in range(len(devices))]


def reopen_shared_engines(lib_path, engines):
    """After a sleep: open the cards again together (they share the lead model's host copies) and attach each new
    handle to its Engine. On a failure every handle is closed again and the error raised."""
    e0 = engines[0]
    hs = open_shared_handles(lib_path, e0.model, [e.device for e in engines], [e.n_ctx for e in engines], e0.chunk_arg,
                             [e.kv_bits for e in engines])
    try:
        for e, h in zip(engines, hs):
            e.attach(h)
    except Exception:
        for e, h in zip(engines, hs):
            e.h = h
            e.release()
        raise


def open_card_engines(lib_path, model, devices, n_ctxs, chunk, kv_bits, stash_ram_gb):
    """As open_shared_engines, with each card's engine in a process of its own (card_worker.py), so that losing a card
    ends that process and not this one. Returns the engines and the memory they share."""
    experts, engines = Experts(), []
    try:
        for i, dev in enumerate(devices):
            lib = CardLib(lib_path, dev)
            h = lib.start(model, n_ctxs[i], chunk, kv_bits[i], experts)
            engines.append(Engine(lib_path, model, n_ctxs[i], chunk, kv_bits[i], stash_ram_gb, handle=h, device=dev, lib=lib))
    except Exception:
        for e in engines:
            e.lib.kill()
        experts.close()
        raise
    return engines, experts


def card_processes(lib_path):
    """Whether several cards run in a process each: yes, unless ARCANGEL_CARD_PROCESSES=0 or the library is older."""
    return os.environ.get("ARCANGEL_CARD_PROCESSES", "1") != "0" and hasattr(ctypes.CDLL(str(lib_path)), "ink_open_card")


# --------------------------------------------------------------------------------------------------
# HTTP

class EngineAsleep(RuntimeError):
    """The engines slept and could not be opened again (e.g. another program took the card's memory meanwhile)."""


class Server:
    qwen4 = False  # set by __init__ for a Qwen4 GGUF (tests build a Server without it)
    metrics = None  # set by __init__ (tests build a Server without it)
    # Several cards (--devices a,b): one engine a card, requests run side by side, each on one card. pool is the
    # condition guarding busy / used; None with one engine (requests then take turns under self.lock).
    pool = None
    down, losses = {}, []  # (several cards) see card_lost
    GONE_POLL = 0.5  # seconds between checks that a request waiting for a card still has its client
    MIN_REUSE = 64  # prompt tokens a card must already hold to win the request over an empty / idle one
    _tl = threading.local()  # the request thread's engine (and its prompt's thinking flag)

    @property
    def eng(self):
        """The engine the calling request runs on (the first card outside a request)."""
        return getattr(self._tl, "eng", None) or self.engines[0]

    @eng.setter
    def eng(self, e):
        self.engines = [e]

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
        self.lib_path = lib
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
        t0 = time.time()
        devices = list(getattr(args, "devices", None) or [])
        self.version = version_string()
        if len(devices) > 1:
            if not self.qwen4:
                raise ValueError("--devices: several cards in one process are for Qwen4 models")
            if dspark_path or dflash2_dir:
                raise ValueError("--devices: DSpark / DFlash2 are Inkling drafters, not used with Qwen4")
            if os.environ.get("ARCANGEL_TP", "") not in ("", "0", "1"):
                raise ValueError("--devices runs one engine a card; ARCANGEL_TP splits one engine over two: pick one")
            stash = args.stash_ram_gb
            if stash is None:  # default: a quarter of the machine's RAM, split between the cards
                try:
                    kb = int(next(l for l in open("/proc/meminfo") if l.startswith("MemTotal")).split()[1])
                    stash = kb / 2**20 / 4 / len(devices)
                except (OSError, StopIteration, ValueError):
                    stash = 4.0 / len(devices)
            if card_processes(lib):
                self.engines, self.experts = open_card_engines(lib, args.model, devices, args.n_ctxs, args.chunk,
                                                               args.kv_bits_list, stash)
            else:
                self.engines = open_shared_engines(lib, args.model, devices, args.n_ctxs, args.chunk, args.kv_bits_list, stash)
            self.pool = threading.Condition()
            self.down, self.losses = {}, []  # card -> when it was lost; (time, card) of the last hour's losses
            self.busy = [False] * len(devices)
            self.used = [0.0] * len(devices)  # when each card last finished a request (the least recently used goes first)
            cards = ", ".join(f"device {e.device}: context {e.n_ctx}, {b}-bit KV cache, prompt chunk {e.chunk}"
                              for e, b in zip(self.engines, args.kv_bits_list))
            print(f"ArcAngel {self.version}: {len(devices)} engines ready in {time.time() - t0:.1f} s, one copy of the "
                  f"experts and the n-gram table in host RAM ({cards}), vocab {self.eng.n_vocab}", flush=True)
        else:
            self.eng = Engine(lib, args.model, args.n_ctx, args.chunk, args.kv_bits, args.stash_ram_gb, dspark_path=dspark_path,
                              dflash2_dir=dflash2_dir)
            tp = os.environ.get("ARCANGEL_TP", "")
            tp_note = f", tensor parallel over devices {os.environ.get('ARCANGEL_TP_DEVS') or 'auto'} (EXPERIMENTAL)" if tp not in ("", "0", "1") else ""
            print(f"ArcAngel {self.version}: engine ready in {time.time() - t0:.1f} s: context {args.n_ctx}, {args.kv_bits}-bit KV cache, prompt chunk {self.eng.chunk}, vocab {self.eng.n_vocab}{tp_note}", flush=True)
        self.model_info = {
            "id": args.name,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "arcangel",
            "aliases": [args.name],
            "tags": [],
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            "context_length": max(e.n_ctx for e in self.engines),
            "meta": {"n_ctx": max(e.n_ctx for e in self.engines), "n_vocab": self.eng.n_vocab},
        }
        self.lock = threading.Lock()
        self.stats_lock = threading.Lock()
        self.rng = np.random.default_rng()
        # running totals for GET /stats (the Omarchy panel's speed line); written under self.stats_lock
        self.stats = {"started": int(time.time()), "requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
                      "gen_s": 0.0, "last": None, "last_at": None}
        self.metrics = Metrics(devices=[device_label(e) for e in self.engines])
        for e in self.engines:
            e.metrics = self.metrics
        self.cache = self.open_session_cache(args, lib)
        self.residency = threading.Condition()
        self.last_active = time.time()

    # --sleep-idle-seconds: after that long with no chat completion the engines close (ink_close: the card's VRAM, and
    # pinned host RAM, go back to the system); the next chat completion opens them again first. /health, /metrics,
    # /stats, /v1/models and /tokenize neither wake the server nor count as activity.
    asleep = False
    active = 0  # chat completions inside resident() (queued ones included): the server never sleeps under them
    residency = None  # the condition guarding asleep / active / last_active (None: tests building a bare Server)

    @contextlib.contextmanager
    def resident(self):
        """The scope a chat completion needs the engines in: wakes them first if asleep (one load for every request
        arriving meanwhile). Raises EngineAsleep if they cannot be opened again (the server stays asleep)."""
        cond = self.residency
        if cond is None:
            yield
            return
        with cond:
            self.active += 1
            self.last_active = time.time()
            if self.asleep:
                try:
                    self._wake()
                except Exception as e:
                    self.active -= 1
                    raise EngineAsleep(f"the model could not be loaded again after sleeping: {e}") from e
        try:
            yield
        finally:
            with cond:
                self.active -= 1
                self.last_active = time.time()

    def maybe_sleep(self, idle_s, now=None):
        """Close the engines if no chat completion has run or waited for idle_s seconds. True if it slept now."""
        cond = self.residency
        if cond is None or idle_s <= 0:
            return False
        with cond:
            now = time.time() if now is None else now
            if self.asleep or self.active or now - self.last_active < idle_s:
                return False
            self._sleep(now - self.last_active)
            return True

    def _sleep(self, idle):
        """Under residency: close every engine."""
        before = self.engines[0].free_mb()
        self.save_all("going to sleep")
        for e in self.engines:
            e.release()
        if self.experts is not None:
            self.experts.close()
        self.asleep = True
        if self.metrics is not None:
            self.metrics.inc("sleeps_total")
        note = ""
        if before is not None:
            note = f" (card had {before} MiB free)"
        print(f"sleep: idle {idle:.0f} s, engines closed{note}", flush=True)

    def _wake(self):
        """Under residency: open every engine again, as at start (the prompt cache starts empty)."""
        t0 = time.time()
        if len(self.engines) > 1:
            if self.experts is not None:
                self._open_cards()
            else:
                reopen_shared_engines(self.lib_path, self.engines)
            if self.pool is not None:
                with self.pool:
                    self.down.clear()
                    self.busy = [False] * len(self.engines)
                    self.used = [0.0] * len(self.engines)
        else:
            e = self.engines[0]
            h = e.open_handle()
            try:
                e.attach(h)
            except Exception:
                e.h = h
                e.release()
                raise
        self.asleep = False
        dt = time.time() - t0
        if self.metrics is not None:
            self.metrics.inc("wakes_total")
            self.metrics.observe("wake_seconds", dt)
        free = self.engines[0].free_mb()
        note = f", {free} MiB free on the card" if free is not None else ""
        print(f"wake: engines ready in {dt:.1f} s{note}", flush=True)

    # Several cards, each in its own process (experts is the memory they share; None otherwise). A card its driver loses
    # is taken out of the pool, its process ended, and opened again in a new one in the background (reopen_card).
    experts = None
    closing = False
    DOWN_WAIT = 120.0  # seconds a request waits for a lost card to come back when no other card fits it
    REOPEN_DELAYS = (0.0, 30.0, 120.0, 600.0)  # before opening a card again: longer each time it was lost within the hour

    def _open_cards(self):
        """Under residency: a new process for every card (after a sleep)."""
        self.experts = Experts()
        try:
            for e in self.engines:
                e.attach(e.lib.start(e.model, e.n_ctx, e.chunk_arg, e.kv_bits, self.experts))
        except Exception:
            for e in self.engines:
                e.lib.kill()
                e.forget()
            self.experts.close()
            raise

    def card_lost(self, i):
        """Card i was lost while the caller held it: end its process and open it again in the background."""
        e = self.engines[i]
        with self.pool:
            if i in self.down:
                return
            now = time.time()
            self.losses = [(t, c) for t, c in self.losses if now - t < 3600] + [(now, i)]
            n = sum(c == i for _, c in self.losses)
            self.down[i] = now
            self.pool.notify_all()
        delay = self.REOPEN_DELAYS[min(n, len(self.REOPEN_DELAYS)) - 1]
        print(f"card: device {e.device} was lost ({e.lib.lost}); the other cards serve on"
              f"{f', opening it again in {delay:.0f} s (lost {n} times within the hour)' if delay else ', opening it again'}",
              flush=True)
        if self.metrics is not None:
            self.metrics.inc("card_losses_total", device=device_label(e))
        e.lib.kill()
        e.forget()
        threading.Thread(target=self.reopen_card, args=(i, delay), name=f"reopen-{e.device}", daemon=True).start()

    def reopen_card(self, i, delay):
        e = self.engines[i]
        mark = self.down.get(i)
        while True:
            time.sleep(delay)
            with self.residency:
                # asleep: the next wake opens every card; another mark: that already happened
                if self.asleep or self.closing or mark is None or self.down.get(i) != mark:
                    return
                self.active += 1  # no sleep while it opens
            t0 = time.time()
            try:
                e.attach(e.lib.start(e.model, e.n_ctx, e.chunk_arg, e.kv_bits, self.experts))
                with self.pool:
                    self.down.pop(i, None)
                    self.busy[i], self.used[i] = False, 0.0
                    self.pool.notify_all()
                print(f"card: device {e.device} is back ({time.time() - t0:.1f} s)", flush=True)
                if self.metrics is not None:
                    self.metrics.inc("card_reopens_total", device=device_label(e))
                return
            except Exception as ex:
                e.lib.kill()
                e.forget()
                delay = max(30.0, min(600.0, 2 * delay))
                print(f"card: device {e.device} could not be opened again ({ex}); next try in {delay:.0f} s", flush=True)
            finally:
                with self.residency:
                    self.active -= 1

    def sleep_watchdog(self, idle_s):
        """A daemon thread closing the engines after idle_s seconds without chat completions."""
        tick = max(0.5, min(5.0, idle_s / 2))

        def run():
            while True:
                time.sleep(tick)
                try:
                    self.maybe_sleep(idle_s)
                except Exception as e:  # never let the thread die: the server keeps serving awake
                    print(f"sleep: failed ({e}); staying awake", flush=True)
                    with self.residency:
                        self.last_active = time.time()

        t = threading.Thread(target=run, name="sleep-watchdog", daemon=True)
        t.start()
        return t

    def open_session_cache(self, args, lib):
        """--session-cache: the SessionCache the engines share (None when off or not possible here)."""
        root = getattr(args, "session_cache", None)
        if not root:
            return None
        if os.environ.get("ARCANGEL_TP", "") not in ("", "0", "1"):
            print("cache: session cache: off with tensor parallel (ARCANGEL_TP)", flush=True)
            return None
        lay = self.engines[0].session_layout()
        if lay is None:
            print("cache: session cache: not available for this model (Qwen4 only for now)", flush=True)
            return None
        from session_cache import CacheNotWritable, SessionCache, file_sha256, model_identity
        t0 = time.time()
        identity = {"layout": lay[:7], "model": model_identity(args.model), "library": file_sha256(lib)}
        # conversations saved by these builds of the library too: their engine computes the same (see docs/usage.md)
        also = [x for x in re.split(r"[,\s]+", os.environ.get("ARCANGEL_SESSION_CACHE_ALSO", "")) if x]
        try:
            cache = SessionCache(root, float(args.session_cache_gb) * 2**30, args.session_cache_min_tokens, identity,
                                 metrics=self.metrics, also_libraries=also)
        except (CacheNotWritable, PermissionError) as e:
            print(f"cache: session cache: OFF: {e}", flush=True)
            if self.metrics is not None:
                self.metrics.inc("session_cache_errors_total", op="save")
            return None
        for e in self.engines:
            el = e.session_layout()
            if el is not None and el[:7] == lay[:7]:
                e.cache, e.layout, e.checkpoint_tokens = cache, el, int(args.session_checkpoint_tokens)
            else:
                print(f"cache: {e._card()}session cache: off for this card (another K/V layout)", flush=True)
        print(f"cache: session cache ready in {time.time() - t0:.1f} s (saving conversations of "
              f"{args.session_cache_min_tokens}+ tokens; a checkpoint every {args.session_checkpoint_tokens} new tokens)",
              flush=True)
        return cache

    def save_all(self, why):
        """Save every card's live conversation to the session cache (the caller holds every engine)."""
        if getattr(self, "cache", None) is None:
            return
        for e in self.engines:
            e.save_to_disk(why)

    def shutdown(self, wait_s=45.0):
        """SIGTERM: take every engine (letting the running requests finish, up to wait_s), save the live
        conversations to the session cache, and exit. Requests arriving meanwhile get 503."""
        self.closing = True
        deadline = time.time() + wait_s
        got = False
        try:
            if self.pool is not None:
                with self.pool:
                    while any(self.busy) and time.time() < deadline:
                        self.pool.wait(0.5)
                    if not any(self.busy):
                        self.busy = [True] * len(self.engines)
                        got = True
            else:
                got = self.lock.acquire(timeout=max(0.0, deadline - time.time()))
            if got and not self.asleep:
                self.save_all("shutting down")
            elif not got:
                print("shutdown: a request still running; conversations not saved", flush=True)
        finally:
            print("shutdown: exiting", flush=True)
            os._exit(0)

    def exit_if_broken(self):
        """The engine declares itself permanently broken ("tensor parallel: a shard failed earlier; restart
        the engine" -- no retry heals it): exit non-zero so a supervisor (Restart=on-failure, an init
        container) restarts us, instead of answering /health 200 and 500ing every request forever."""
        if any(e.broken() for e in self.engines):
            print("engine: permanently broken (a shard failed earlier); exiting 70 so the supervisor restarts us",
                  flush=True)
            os._exit(70)

    def broken(self):
        return any(e.broken() for e in self.engines)

    def n_busy(self):
        """Chat completions running now."""
        if self.pool is not None:
            return sum(self.busy)
        lock = getattr(self, "lock", None)
        return int(lock.locked()) if lock is not None else 0

    @contextlib.contextmanager
    def admit(self, mx, arrived):
        """One engine: requests take turns (waiting here counts as queueing). Several cards: no wait here; generate
        waits for a card once it knows the prompt."""
        if self.pool is not None:
            yield
            return
        mx.queue_enter()
        with self.lock:
            mx.queue_leave(time.time() - arrived)
            yield

    def disk_reuse(self, toks, cards):
        """Prompt tokens a saved conversation (session cache) would bring back on each of these cards: {card: tokens}.
        The cache is shared, but each card only loads what fits its context."""
        out, t = {}, None
        for i in cards:
            c = getattr(self.engines[i], "cache", None)
            if c is None or len(toks) <= c.min_tokens:
                continue
            if t is None:
                t = np.asarray(toks, dtype=np.int32)
            e = c.lookup(t, self.engines[i].n_ctx)
            if e is not None:
                out[i] = e.p
        return out

    def acquire_card(self, toks, gone=None):
        """A free card for a prompt (waits while every card that fits it is busy): the one holding most of it (live or
        stashed, at least MIN_REUSE tokens), else an empty one, else the least recently used. The cards listed first
        go first on ties (list the main card first). None when the client left during the wait (gone()): no card is
        taken, as the whole prompt would be read before generation notices.

        A conversation the session cache holds much more of than any free card (Engine.DISK_MIN_GAIN) loads from disk
        on whichever card takes it, so it goes where it displaces least: an empty card, else one whose live
        conversation this prompt simply continues, else the least recently used. Without this, a card holding another
        conversation that only shares the start (an agent's system prompt and tools) would win on reuse and have its
        conversation pushed out while the other card sat idle."""
        n = len(self.engines)
        fits = [i for i in range(n) if len(toks) < self.engines[i].n_ctx] or list(range(n))
        disk = self.disk_reuse(toks, fits)  # outside the pool lock: lookups compare token arrays
        with self.pool:
            while all(self.busy[i] or i in self.down for i in fits):
                if all(i in self.down and time.time() - self.down[i] > self.DOWN_WAIT for i in fits):
                    raise RuntimeError("the card this prompt fits was lost and has not come back yet; try again later")
                self.pool.wait(self.GONE_POLL if gone is not None or self.down else None)
                if gone is not None and gone():
                    return None
            free = [i for i in fits if not self.busy[i] and i not in self.down]
            reuse = {i: prompt_reuse(self.engines[i], toks) for i in free}
            best = max(free, key=lambda i: (reuse[i], -i))
            from_disk = [i for i in free if disk.get(i, 0) >= reuse[best] + Engine.DISK_MIN_GAIN]
            if from_disk:
                e = self.engines
                empty = [i for i in from_disk if not e[i].tokens and not getattr(e[i], "stash", None)]
                # its live prompt is all inside this one (an older turn of the same conversation): nothing is lost
                continued = [i for i in from_disk if getattr(e[i], "prompt_len", 0) and
                             Engine.lcp(e[i].tokens[:e[i].prompt_len], toks) == e[i].prompt_len]
                best = (empty or continued or [min(from_disk, key=lambda i: (self.used[i], i))])[0]
            elif reuse[best] < self.MIN_REUSE:
                empty = [i for i in free if not self.engines[i].tokens and not getattr(self.engines[i], "stash", None)]
                best = empty[0] if empty else min(free, key=lambda i: (self.used[i], i))
            self.busy[best] = True
            return best

    def release_card(self, i):
        with self.pool:
            self.busy[i] = False
            self.used[i] = time.time()
            self.pool.notify_all()

    def render(self, body):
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
            self._tl.thinking = effort != "off"
            return self.tmpl.render(messages=normalise_messages(body.get("messages", [])), tools=tools,
                                    reasoning_effort=effort, add_generation_prompt=True)
        prompt = self.tmpl.render(messages=normalise_messages(body.get("messages", [])), tools=tools,
                                  reasoning_effort=effort, add_generation_prompt=True)
        return prompt

    def generate(self, body, emit, gone=None, arrived=None):
        """Run one chat completion; emit(kind, value) for streaming. Returns the final result dict.
        gone(): True when the client has disconnected (checked every 16 tokens; generation stops).
        arrived: time.time() when the request came in (before waiting for the engine), for the metrics."""
        arrived = time.time() if arrived is None else arrived
        prompt = self.render(body)
        thinking = self._tl.__dict__.pop("thinking", True)
        toks = self.tok.encode(prompt, add_special_tokens=False).ids
        if self.pool is None:
            return self._generate(body, emit, gone, arrived, toks, thinking)
        sent = False

        def out(kind, val):
            nonlocal sent
            sent = True
            emit(kind, val)

        mx = self.metrics
        waiting_since = arrived
        while True:
            if mx is not None:
                mx.queue_enter()
            try:
                card = self.acquire_card(toks, gone)
            finally:
                if mx is not None:
                    mx.queue_leave(time.time() - waiting_since)
            if card is None:  # nothing ran: only the cancelled request is counted
                if mx is not None:
                    mx.inc("requests_total", finish="cancelled")
                return {"finish": "cancelled", "tool_calls": [], "timing": None}
            e = self._tl.eng = self.engines[card]
            try:
                return self._generate(body, out, gone, arrived, toks, thinking)
            except CardLost:
                if sent:  # the client has part of an answer: it cannot be taken back
                    raise
                print(f"card: device {e.device}: its request starts over (nothing was sent yet)", flush=True)
                waiting_since = time.time()
            finally:
                self._tl.eng = None
                if getattr(getattr(e, "lib", None), "lost", None):  # also when a save after the reply found out
                    self.card_lost(card)
                self.release_card(card)

    def _generate(self, body, emit, gone, arrived, toks, thinking):
        max_new = int(body.get("max_completion_tokens") or body.get("max_tokens") or self.args.max_tokens)
        max_new = max(1, min(max_new, self.eng.n_ctx - len(toks) - 1))
        temp = float(body.get("temperature", self.args.temperature))
        top_p = float(body.get("top_p", 1.0))
        top_k = int(body.get("top_k", 0) or 0)
        rng = np.random.default_rng(body["seed"]) if body.get("seed") is not None else self.rng
        parser = Qwen4Parser(self.tok, thinking) if self.qwen4 else OutputParser(self.tok, self.ids)
        t0 = time.time()
        processed = self.eng.load_prompt(toks)
        source = getattr(self.eng, "reuse_source", None)
        if source and self.metrics is not None and len(toks) > processed:
            dev = device_label(self.eng)
            self.metrics.inc("prompt_reused_tokens_total", len(toks) - processed, source=source,
                             **({} if dev is None else {"device": dev}))
        reread = getattr(self.eng, "reread", 0)
        if reread and self.metrics is not None:
            dev = device_label(self.eng)
            self.metrics.inc("prompt_reread_tokens_total", reread, **({} if dev is None else {"device": dev}))
        t1 = time.time()
        pos = len(toks)
        stop_id = self.ids[T_STOP]
        eos_id = self.eos_id
        spec_copy = bool(getattr(self.args, "spec_copy", False))
        spec_dspark = bool(getattr(self.args, "spec_dspark", None)) or bool(getattr(self.eng, "has_dspark", False))
        spec_dflash2 = bool(getattr(self.eng, "has_dflash2", False))
        spec_mtp = bool(getattr(self.eng, "has_mtp", False)) and os.environ.get("ARCANGEL_MTP", "1") != "0"
        draft_k = int(getattr(self.args, "spec_draft_k", 3))
        mtp_k = int(os.environ.get("ARCANGEL_MTP_K", "1"))
        copy_k = 7 if spec_dflash2 else draft_k  # with DFlash2 the copy matches get a full check of 8
        # a copy run that was kept whole earns a long draft next (a check of up to 16 tokens), a poor one goes back to
        # copy_k (an edited file copies long stretches; elsewhere matches end soon and a long check costs more)
        copy_long = min(15, getattr(self.eng, "max_check", 8) - 1)
        copy_k = min(copy_k, copy_long)  # --spec-draft-k past the engine's check limit (8 with CPU experts)
        copy_cur = copy_k
        min_match = int(getattr(self.args, "spec_min_match", 8))
        drafter = PromptLookupDrafter(toks, min_match=min_match) if spec_copy else None
        spec_steps = spec_drafted = spec_accepted = 0
        last_gone_check = 0
        n_gen, finish = 0, "length"
        gen = []
        next_tok = sample(self.eng.logits, temp, top_p, top_k, rng)
        t_first = time.time()
        # sampling on the GPU (temperature only): only token ids cross to the host
        gpu = temp > 0 and not (0 < top_p < 1) and top_k <= 0 and getattr(self.eng, "gpu_sample", False) and not spec_dspark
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
            if pos + 1 >= self.eng.n_ctx or n_gen >= max_new:
                break
            if gone is not None and n_gen - last_gone_check >= 16:
                last_gone_check = n_gen
                if gone():
                    finish = "cancelled"
                    break
            draft = []
            draft_q = None
            copy_draft = False
            _p0 = time.perf_counter()
            if drafter is not None:
                drafter.append(t)
                max_draft = min(copy_cur, self.eng.n_ctx - pos - 2, max_new - n_gen - 1)
                draft = drafter.propose(max_draft)
                copy_draft = bool(draft)
            _p1 = time.perf_counter()
            _prof["copy"] += _p1 - _p0
            if not draft and spec_mtp:
                max_draft = min(mtp_k, getattr(self.eng, "max_check", 4) - 1, self.eng.n_ctx - pos - 2, max_new - n_gen - 1)
                if max_draft >= 1:
                    draft = self.eng.mtp_draft(t, pos, max_draft)
                _prof["mtp"] += time.perf_counter() - _p1
            elif not draft and spec_dflash2:
                max_draft = min(7, self.eng.n_ctx - pos - 2, max_new - n_gen - 1)
                if max_draft >= 1:
                    draft = self.eng.dflash2_draft(t, pos, max_draft)
            elif not draft and spec_dspark:
                max_draft = min(draft_k, 7, self.eng.n_ctx - pos - 2, max_new - n_gen - 1)
                if max_draft >= 1:
                    if temp <= 0:
                        draft = self.eng.dspark_draft_greedy(t, pos, max_draft)
                    else:
                        self.eng.dspark_backbone(t, pos, max_draft)
                        draft_q = []
                        prev = t
                        for s_i in range(max_draft):
                            dlogits = self.eng.dspark_markov_step(s_i, prev)
                            idx_q, q_p = filtered_probs(dlogits, temp, top_p, top_k)
                            prev = int(rng.choice(idx_q, p=q_p))
                            draft.append(prev)
                            draft_q.append((idx_q, q_p))
            if not draft:
                if temp <= 0:
                    next_tok = self.eng.step_argmax(t, pos)
                elif gpu:
                    next_tok = self.eng.step_sample(t, pos, temp, int(rng.integers(1 << 63)))
                else:
                    self.eng.step(t, pos)
                    next_tok = sample(self.eng.logits, temp, top_p, top_k, rng)
                self.eng.drafter_inject(1, pos)
                self.eng.tokens.append(t)
                pos += 1
            else:
                batch = [t] + draft
                if temp <= 0:
                    _p2 = time.perf_counter()
                    pred = self.eng.verify_argmax(batch, pos)
                    _prof["verify"] += time.perf_counter() - _p2
                    a, next_tok = verify_accept_greedy(draft, pred)
                elif gpu:
                    _p2 = time.perf_counter()
                    a, next_tok = self.eng.verify_sample(batch, pos, temp, int(rng.integers(1 << 63)))
                    _prof["verify"] += time.perf_counter() - _p2
                else:
                    vlogits = self.eng.verify(batch, pos)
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
                if stop_i is not None:
                    self.eng.commit(stop_i + 1)
                    self.eng.drafter_inject(stop_i + 1, pos)
                    self.eng.tokens.extend(batch[:stop_i + 1])
                    pos += stop_i + 1
                    for dt in draft[:stop_i]:
                        n_gen += 1
                        gen.append(dt)
                        if drafter is not None:
                            drafter.append(dt)
                        parser.feed(dt)
                        for kind, val in parser.take():
                            emit(kind, val)
                    n_gen += 1
                    gen.append(draft[stop_i])
                    finish = "stop"
                    break
                _p3 = time.perf_counter()
                self.eng.commit(a + 1)
                self.eng.drafter_inject(a + 1, pos)
                _prof["commit"] += time.perf_counter() - _p3
                self.eng.tokens.extend(batch[:a + 1])
                pos += a + 1
                for dt in draft[:a]:
                    n_gen += 1
                    gen.append(dt)
                    if drafter is not None:
                        drafter.append(dt)
                    parser.feed(dt)
                    for kind, val in parser.take():
                        emit(kind, val)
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
        card = f"device {self.eng.device}: " if self.pool is not None else ""
        print(f"request: {card}prompt {len(toks)} ({processed} new, {t1 - t0:.2f} s), generated {n_gen} "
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
            self.metrics.request_done(timing, finish, arrived, t_first, t2, device=device_label(self.eng))
        checkpoint = getattr(self.eng, "checkpoint", None)
        if checkpoint is not None:
            checkpoint()
        return {"finish": finish, "tool_calls": parser.tool_calls, "timing": timing}


def make_handler(server, metrics_only=False):
    """The HTTP handler. metrics_only: serve only GET /metrics and /health (for --metrics-port, a listener that can be
    reachable from the network while the API, which has no authentication, stays on localhost)."""
    mx = server.metrics if server.metrics is not None else Metrics()
    known_paths = {"/health", "/stats", "/metrics", "/v1/models", "/v1/chat/completions", "/tokenize", "/v1/tokenize"}

    def gauges():
        g = "arcangel_"
        engines = server.engines
        busy = server.busy if server.pool is not None else [server.n_busy()]
        kv_bits = getattr(server.args, "kv_bits_list", None) or [server.args.kv_bits] * len(engines)
        cards = []  # (labels, engine, running, kv bits): one a card
        for i, e in enumerate(engines):
            dev = device_label(e)
            cards.append(({} if dev is None else {"device": dev}, e, int(busy[i]), kv_bits[i]))
        out = [(g + "build_info", "The running server: version and model name.", 1,
                {"version": server.version, "model": server.args.name})]
        out += [(g + "requests_running", "Chat completions generating now (at most one a card).", r, lb) for lb, _, r, _ in cards]
        out.append((g + "requests_waiting", "Chat completions waiting for an engine (for a free card with several).", mx.waiting, {}))
        down = getattr(server, "down", None) or {}
        out += [(g + "card_up", "1 while the card serves; 0 after it was lost, until it is opened again.", int(i not in down), lb)
                for i, (lb, _, _, _) in enumerate(cards)]
        out += [(g + "context_size_tokens", "Each card's context length.", e.n_ctx, lb) for lb, e, _, _ in cards]
        out += [(g + "context_used_tokens", "Tokens of context each card holds (its last conversation).", len(e.tokens), lb)
                for lb, e, _, _ in cards]
        out += [(g + "kv_cache_bits", "Each card's K/V cache precision.", b, lb) for lb, _, _, b in cards]
        out += [(g + "stash_bytes", "Host RAM each card's stashed conversations take.",
                 e.stash_bytes() if hasattr(e, "stash_bytes") else 0, lb) for lb, e, _, _ in cards]
        out += [(g + "stash_budget_bytes", "Each card's RAM budget for stashed conversations (--stash-ram-gb).",
                 getattr(e, "stash_budget", 0), lb) for lb, e, _, _ in cards]
        out += [(g + "stashed_conversations", "Conversations each card has stashed in host RAM for a later switch back.",
                 len(getattr(e, "stash", None) or []), lb) for lb, e, _, _ in cards]
        out.append((g + "sleeping", "1 while the engines are closed after --sleep-idle-seconds idle (the next chat completion "
                    "opens them again), else 0.", int(bool(getattr(server, "asleep", False))), {}))
        cache = getattr(server, "cache", None)
        if cache is not None:
            out.append((g + "session_cache_bytes", "Bytes of conversations saved in the session cache.", cache.total_bytes(), {}))
            out.append((g + "session_cache_entries", "Conversations saved in the session cache.", len(cache.entries), {}))
        out += [(g + "last_request_timestamp_seconds", "When the last chat completion finished (0: none yet).", mx.last_request_at or 0, {}),
                ("process_start_time_seconds", "Start time of the process since the Unix epoch.", float(server.stats["started"]), {})]
        return out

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
                if server.broken():  # honest, even between requests: a dead engine says so here too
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
                st.update(busy=server.n_busy() > 0, n_ctx=server.eng.n_ctx, ctx_used=len(server.eng.tokens),
                          kv_bits=server.args.kv_bits, name=server.args.name, version=server.version,
                          sleeping=bool(getattr(server, "asleep", False)))
                if server.pool is not None:  # one entry a card
                    st["cards"] = [{"device": e.device, "busy": b, "n_ctx": e.n_ctx, "ctx_used": len(e.tokens), "kv_bits": kb}
                                   for e, b, kb in zip(server.engines, server.busy, server.args.kv_bits_list)]
                    # the top-level ones: the card that finished a request last (the first card before any)
                    last = st["cards"][max(range(len(server.used)), key=server.used.__getitem__)]
                    st.update({k: last[k] for k in ("n_ctx", "ctx_used", "kv_bits")})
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
            if getattr(server, "closing", False):
                return self._json(503, {"error": {"message": "the server is shutting down"}})
            cid = "chatcmpl-" + uuid.uuid4().hex[:24]
            created = int(time.time())
            stream = bool(body.get("stream"))
            arrived = time.time()
            try:
                with server.resident():  # wakes the engines first after a sleep
                    self._chat(body, cid, created, stream, arrived)
            except EngineAsleep as e:  # only resident() raises it, before anything was sent
                print(f"wake: failed: {e}", flush=True)
                mx.inc("requests_total", finish="error")
                self._json(503, {"error": {"message": str(e), "type": "engine_asleep"}})

        def _chat(self, body, cid, created, stream, arrived):
            res = None  # set once generate returns (it records its own metrics)
            with server.admit(mx, arrived):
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


def parse_card_args(ap, args):
    """--devices, and --n-ctx / --kv-bits as one value or one a card: args.devices, n_ctxs, kv_bits_list (lists) and
    args.n_ctx, kv_bits (the first card's, what the one-card code reads)."""
    def ints(name, text):
        try:
            return [int(x) for x in str(text).split(",") if x.strip()]
        except ValueError:
            ap.error(f"{name}: integers separated by commas, got {text!r}")
    args.devices = ints("--devices", args.devices) if args.devices else []
    n = max(1, len(args.devices))
    for name, attr, lst in (("--n-ctx", "n_ctx", "n_ctxs"), ("--kv-bits", "kv_bits", "kv_bits_list")):
        v = ints(name, getattr(args, attr))
        if len(v) == 1:
            v = v * n
        if len(v) != n:
            ap.error(f"{name}: one value, or one for each of the {n} --devices")
        setattr(args, lst, v)
        setattr(args, attr, v[0])
    if any(b not in (8, 4) for b in args.kv_bits_list):
        ap.error("--kv-bits: 8 or 4")
    if len(set(args.devices)) != len(args.devices):
        ap.error("--devices: a card listed twice")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lib", default=None, help="libinkling.so (default: ../build/libinkling.so)")
    ap.add_argument("--assets", default=None, help="directory with tokenizer.json and chat_template.jinja (default: next to this file)")
    ap.add_argument("--devices", default=os.environ.get("ARCANGEL_DEVICES") or None,
                    help="Qwen4 on several cards in one process, e.g. 1,0 (ARCANGEL_DEVICE numbers; the main card first): "
                         "one engine a card sharing one copy of the experts and the n-gram table in host RAM, requests "
                         "side by side (default: ARCANGEL_DEVICES; unset: one card)")
    ap.add_argument("--n-ctx", default="32768", help="context length; with --devices, one for all or one a card (a,b)")
    ap.add_argument("--chunk", type=int, default=0, help="prompt chunk size (0: the largest of 1024/512/256/128 that fits the free VRAM)")
    ap.add_argument("--kv-bits", default="8", help="K/V cache precision, 8 or 4; with --devices, one for all or one a card")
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
    ap.add_argument("--sleep-idle-seconds", type=float,
                    default=float(os.environ.get("ARCANGEL_SLEEP_IDLE_SECONDS", "0") or 0),
                    help="close the engines after this many seconds without chat completions, giving the card's VRAM "
                         "(and pinned host RAM) back; the next chat completion loads the model again first. "
                         "0: never (default: ARCANGEL_SLEEP_IDLE_SECONDS)")
    ap.add_argument("--session-cache", default=os.environ.get("ARCANGEL_SESSION_CACHE") or None,
                    help="directory to save conversations' engine state in, so they continue without being read again "
                         "after a restart, a sleep, or when more are in use than fit in RAM (Qwen4; off when unset; "
                         "default: ARCANGEL_SESSION_CACHE). The files hold the conversations: keep it private")
    ap.add_argument("--session-cache-gb", type=float, default=float(os.environ.get("ARCANGEL_SESSION_CACHE_GB", "50") or 50),
                    help="disk budget of the session cache; least recently used conversations go first (default 50)")
    ap.add_argument("--session-cache-min-tokens", type=int,
                    default=int(os.environ.get("ARCANGEL_SESSION_CACHE_MIN_TOKENS", "20000") or 20000),
                    help="save only conversations at least this long (default 20000)")
    ap.add_argument("--session-checkpoint-tokens", type=int,
                    default=int(os.environ.get("ARCANGEL_SESSION_CHECKPOINT_TOKENS", "16384") or 16384),
                    help="also save the live conversation after it grows this much (a crash loses at most that); "
                         "0: only when switching, sleeping or stopping (default 16384)")
    args = ap.parse_args()
    parse_card_args(ap, args)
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
    import signal

    def on_term(signum, frame):  # docker stop / systemctl stop: save the live conversations first (session cache)
        print("shutdown: SIGTERM", flush=True)
        threading.Thread(target=server.shutdown, name="shutdown", daemon=True).start()

    if server.cache is not None:  # without it, SIGTERM keeps its default (exit at once)
        signal.signal(signal.SIGTERM, on_term)
    if args.sleep_idle_seconds > 0:
        server.sleep_watchdog(args.sleep_idle_seconds)
        print(f"sleep: the engines close after {args.sleep_idle_seconds:g} s without requests", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
