"""Session cache on disk (docs/session_cache_design.md): conversations' engine state saved to files, so a conversation
comes back in about a second after a restart, a sleep, or when more conversations are in use than fit in RAM.

One directory per conversation under the cache root (named by a 32-hex uuid; nothing else there is touched):
  meta.json       the committed state: identity, p (tokens), segments of rows.bin, the state file; replaced atomically
  tokens.bin      int32 tokens [0, p), appended
  rows.bin        K/V rows and pooled indexer blocks, appended in segments [p0, p1) x [b0, b1) (engine blob layout)
  state-<p>.bin   the recurrent state at p, and the one of the commit before it (rows and tokens below that p are the
                  same files): when the last tokens of a prompt change, the conversation goes on from there
A save appends only what the conversation gained since its last save (rows never change once written), writes the
new state file, then meta.json last: a crash leaves the previous commit, and the next scan cuts what is beyond it.

The engine side (Engine in inkling_server.py) provides: layout (ink_kv_layout), rows_read / rows_write, state_save /
state_load. Thread-safe: one lock for the index and the files (several cards share one cache).
"""
import hashlib
import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

import numpy as np

FILE_FORMAT = 1  # this module's files (meta.json keys, file names); the engine's blobs have their own (layout[0])
_ID = re.compile(r"^[0-9a-f]{32}$")


def file_sha256(path, limit=None):
    """sha256 of a file, or of its first `limit` bytes."""
    h = hashlib.sha256()
    left = limit
    with open(path, "rb") as f:
        while left is None or left > 0:
            b = f.read(1 << 20 if left is None else min(1 << 20, left))
            if not b:
                break
            h.update(b)
            if left is not None:
                left -= len(b)
    return h.hexdigest()


def model_identity(path):
    """What makes a model file the same model: its name, size, and the sha256 of its first 4 MiB (the header and
    tensor table). Not its path, which differs between the host and a container."""
    st = os.stat(path)
    return {"name": os.path.basename(str(path)), "size": st.st_size, "head_sha256": file_sha256(path, 4 << 20)}


class CacheNotWritable(OSError):
    """The cache folder cannot be written by this process."""


class Entry:
    __slots__ = ("id", "dir", "tokens", "p", "segments", "state_file", "nbytes", "last_used", "created", "prev")

    def __init__(self, id_, dir_, tokens, p, segments, state_file, nbytes, last_used, created, prev=None):
        self.id, self.dir, self.tokens, self.p = id_, dir_, tokens, p
        self.segments, self.state_file, self.nbytes = segments, state_file, nbytes
        self.last_used, self.created = last_used, created
        self.prev = prev  # (p, state file) of the commit before this one, or None

    def before(self):
        """This conversation as its previous commit left it (to load, not to index), or None."""
        if self.prev is None:
            return None
        p, sf = self.prev
        segs = [s for s in self.segments if s[1] <= p]  # a save's segments start where the one before it ended
        nbytes = self.nbytes - 4 * (self.p - p) - sum(s[5] for s in self.segments[len(segs):])
        return Entry(self.id, self.dir, self.tokens[:p], p, segs, sf, nbytes, self.last_used, self.created)


def _fsync_dir(d):
    try:
        fd = os.open(str(d), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_atomic(path, data):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _truncate(path, size):
    if path.exists() and path.stat().st_size > size:
        with open(path, "r+b") as f:
            f.truncate(size)


def _gib(n):
    return n / 2**30


def _age(seconds):
    if seconds < 3600:
        return f"{seconds / 60:.0f} min"
    if seconds < 86400:
        return f"{seconds / 3600:.0f} h"
    return f"{seconds / 86400:.0f} d"


class SessionCache:
    CHUNK = 8192  # tokens a rows segment: bounds the host buffer a save needs

    def __init__(self, root, budget_bytes, min_tokens, identity, metrics=None, log=None, also_libraries=()):
        """identity: everything a saved conversation must match to be used (the engine's layout without n_ctx,
        model_identity, the engine library's sha256), JSON types only. Entries that do not match are deleted.
        also_libraries: sha256 of other builds of the library whose entries are this engine's too; they become its own."""
        self.root = Path(root)
        self.budget = int(budget_bytes)
        self.min_tokens = int(min_tokens)
        self.identity = json.loads(json.dumps(identity))  # as it reads back from meta.json
        self.also = set(also_libraries)
        self.pool = int(identity["layout"][4])
        self.state_bytes = int(identity["layout"][5])
        self.metrics = metrics
        self.log = log or (lambda msg: print(msg, flush=True))
        self.lock = threading.RLock()
        self.entries = {}
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.root, 0o700)
        except OSError:
            pass
        self._check_writable()
        self._scan()

    def _check_writable(self):
        """Fail at start, once and clearly, when this process cannot create the files a save needs (e.g. a Docker bind
        mount the server's user does not own), instead of failing every save."""
        probe = self.root / f".probe-{uuid.uuid4().hex}"
        try:
            probe.mkdir(mode=0o700)
            (probe / "f").write_bytes(b"x")
            (probe / "f").unlink()
            probe.rmdir()
        except OSError as e:
            shutil.rmtree(probe, ignore_errors=True)
            uid, gid = os.getuid(), os.getgid()
            raise CacheNotWritable(f"{self.root} is not writable by the server (uid {uid}): {e.strerror}. On the host: "
                                   f"chown {uid}:{gid} the folder (Docker: the folder mounted there) and chmod 700") from e

    # ----------------------------------------------------------------------------------------------
    # index

    def _scan(self):
        dropped = []
        for d in sorted(self.root.iterdir()):
            if not d.is_dir() or not _ID.match(d.name):
                continue
            try:
                meta = json.loads((d / "meta.json").read_text())
                theirs = meta.get("identity")
                if isinstance(theirs, dict) and theirs != self.identity and theirs.get("library") in self.also and \
                        dict(theirs, library=self.identity["library"]) == self.identity:
                    meta["identity"] = self.identity
                    _write_atomic(d / "meta.json", json.dumps(meta).encode())
                if meta.get("file_format") != FILE_FORMAT or meta.get("identity") != self.identity:
                    raise ValueError("saved by another engine, model or K/V setting")
                p, segs, sf = int(meta["p"]), [list(map(int, s)) for s in meta["segments"]], meta["state_file"]
                rows_len = sum(s[5] for s in segs)
                if (d / "tokens.bin").stat().st_size < 4 * p or (d / "rows.bin").stat().st_size < rows_len:
                    raise ValueError("files shorter than their commit")
                if (d / sf).stat().st_size != self.state_bytes:
                    raise ValueError("state file of the wrong size")
                prev = meta.get("prev")
                if prev is not None:
                    prev = (int(prev[0]), str(prev[1]))
                    f = d / prev[1]
                    if not (0 < prev[0] < p and f.is_file() and f.stat().st_size == self.state_bytes):
                        prev = None  # the last commit is whole without it
                _truncate(d / "tokens.bin", 4 * p)  # anything past the commit is a save that never finished
                _truncate(d / "rows.bin", rows_len)
                for f in d.iterdir():
                    if f.name not in ("meta.json", "tokens.bin", "rows.bin", sf, prev and prev[1]):
                        f.unlink()
                toks = np.fromfile(d / "tokens.bin", dtype=np.int32, count=p)
                self.entries[d.name] = Entry(d.name, d, toks, p, segs, sf,
                                             rows_len + 4 * p + self.state_bytes * (1 if prev is None else 2),
                                             float(meta.get("last_used", 0)), float(meta.get("created", 0)), prev)
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
                dropped.append(f"{d.name[:8]} ({e})")
                shutil.rmtree(d, ignore_errors=True)
        note = f"; dropped {len(dropped)}: " + ", ".join(dropped[:4]) if dropped else ""
        self.log(f"cache: session cache {self.root}: {len(self.entries)} conversations, "
                 f"{_gib(self.total_bytes()):.1f} of {_gib(self.budget):.0f} GiB{note}")
        self._evict()

    def total_bytes(self):
        with self.lock:
            return sum(e.nbytes for e in self.entries.values())

    def lookup(self, toks, n_ctx):
        """The saved conversation to continue `toks` from: the longest whose tokens are all a prefix of toks (and
        shorter than it, so something is left to read), within n_ctx; as its last commit or the one before left it
        (Entry.before). toks: int32 array."""
        with self.lock:
            points = [e for x in self.entries.values() for e in (x, x.before()) if e is not None]
            for e in sorted(points, key=lambda e: -e.p):
                if e.p < len(toks) and e.p < n_ctx and np.array_equal(e.tokens, toks[:e.p]):
                    return e
            return None

    def committed(self, toks):
        """Tokens of toks already saved (the longest entry that is a prefix of toks, or 0)."""
        e = self._base(toks)
        return e.p if e is not None else 0

    def shared(self, toks):
        """The most tokens any saved conversation shares with the start of toks."""
        best = 0
        with self.lock:
            for e in self.entries.values():
                n = min(e.p, len(toks))
                if n > best:
                    d = np.flatnonzero(e.tokens[:n] != toks[:n])
                    best = max(best, int(d[0]) if len(d) else n)
        return best

    def _base(self, toks):
        with self.lock:
            for e in sorted(self.entries.values(), key=lambda e: -e.p):
                if e.p <= len(toks) and np.array_equal(e.tokens, toks[:e.p]):
                    return e
            return None

    # ----------------------------------------------------------------------------------------------
    # save / load

    def save(self, eng, toks, why="", card=""):
        """Save a live conversation: toks (int32) are its prompt tokens, eng holds their K/V rows below len(toks)
        and their recurrent state in its prompt snapshot. Appends to the entry it continues, else makes a new one.
        Returns the bytes written (0: nothing new or too short)."""
        plen = len(toks)
        if plen < self.min_tokens:
            return 0
        with self.lock:
            base = self._base(toks)
            if base is not None and base.p == plen:
                return 0
            t0 = time.time()
            new = base is None
            id_ = uuid.uuid4().hex if new else base.id
            d = self.root / id_
            p0 = 0 if new else base.p
            segs = [] if new else [list(s) for s in base.segments]
            off = sum(s[5] for s in segs)
            created = time.time() if new else base.created
            prev = None if new else (base.p, base.state_file)
            if new:
                d.mkdir(mode=0o700)
            written = 0
            try:
                with open(d / "rows.bin", "ab") as f:
                    c0 = p0
                    while c0 < plen:
                        c1 = min(plen, c0 + self.CHUNK)
                        b0, b1 = c0 // self.pool, c1 // self.pool
                        buf = eng.rows_read(c0, c1, b0, b1)
                        f.write(memoryview(buf))
                        segs.append([c0, c1, b0, b1, off, int(buf.nbytes)])
                        off += int(buf.nbytes)
                        written += int(buf.nbytes)
                        c0 = c1
                    f.flush()
                    os.fsync(f.fileno())
                with open(d / "tokens.bin", "ab") as f:
                    f.write(np.ascontiguousarray(toks[p0:plen], dtype=np.int32).tobytes())
                    f.flush()
                    os.fsync(f.fileno())
                state = eng.state_save()
                if state.nbytes != self.state_bytes:
                    raise ValueError(f"engine state of {state.nbytes} bytes, expected {self.state_bytes}")
                sf = f"state-{plen}.bin"
                _write_atomic(d / sf, memoryview(state))
                written += self.state_bytes + 4 * (plen - p0)
                now = time.time()
                meta = {"file_format": FILE_FORMAT, "identity": self.identity, "p": plen, "segments": segs,
                        "state_file": sf, "prev": prev, "created": created, "last_used": now}
                _write_atomic(d / "meta.json", json.dumps(meta).encode())
                _fsync_dir(d)
                for path in (d / "rows.bin", d / "tokens.bin"):
                    os.chmod(path, 0o600)
            except Exception:
                if new:
                    shutil.rmtree(d, ignore_errors=True)
                else:  # back to the last commit
                    _truncate(d / "rows.bin", sum(s[5] for s in base.segments))
                    _truncate(d / "tokens.bin", 4 * base.p)
                    for f in d.iterdir():
                        if f.name.endswith(".tmp") or (f.name.startswith("state-") and
                                                       f.name not in (base.state_file, base.prev and base.prev[1])):
                            f.unlink(missing_ok=True)
                raise
            if not new and base.prev is not None:
                (d / base.prev[1]).unlink(missing_ok=True)
            self.entries[id_] = Entry(id_, d, np.ascontiguousarray(toks, dtype=np.int32).copy(), plen, segs, sf,
                                      off + 4 * plen + self.state_bytes * (1 if new else 2), now, created, prev)
            dt = time.time() - t0
            what = f"+{plen - p0} tokens, now {plen}" if not new else f"{plen} tokens, new"
            self.log(f"cache: {card}saved a conversation to disk ({what}; {written / 2**20:.0f} MB, {dt:.2f} s"
                     f"{', ' + why if why else ''})")
            if self.metrics is not None:
                self.metrics.inc("session_cache_saves_total")
                self.metrics.observe("session_cache_save_seconds", dt)
                self.metrics.inc("session_cache_written_bytes_total", written)
            self._evict(keep=id_)
            return written

    def load(self, e, eng, snap_id, card=""):
        """Write a saved conversation into the engine: its rows, and its state into snapshot snap_id (the caller
        restores that snapshot). Raises on any failure; the caller then drops the entry and reads the prompt."""
        with self.lock:
            t0 = time.time()
            rows = np.memmap(e.dir / "rows.bin", dtype=np.uint8, mode="r")
            try:
                for c0, c1, b0, b1, off, n in e.segments:
                    eng.rows_write(c0, c1, b0, b1, rows[off:off + n])
            finally:
                del rows
            state = np.fromfile(e.dir / e.state_file, dtype=np.uint8)
            if state.nbytes != self.state_bytes:
                raise ValueError("state file of the wrong size")
            eng.state_load(snap_id, e.tokens, state)
            dt = time.time() - t0
            e.last_used = time.time()
            if e.id in self.entries:
                self.entries[e.id].last_used = e.last_used  # e may be its previous commit (Entry.before)
            try:
                meta = json.loads((e.dir / "meta.json").read_text())
                meta["last_used"] = e.last_used
                _write_atomic(e.dir / "meta.json", json.dumps(meta).encode())
            except (OSError, ValueError):
                pass
            self.log(f"cache: {card}loaded a conversation from disk ({e.p} tokens, {_gib(e.nbytes):.2f} GiB, {dt:.2f} s)")
            if self.metrics is not None:
                self.metrics.inc("session_cache_hits_total")
                self.metrics.observe("session_cache_load_seconds", dt)
            return dt

    def drop(self, e, why):
        with self.lock:
            self.entries.pop(e.id, None)
            shutil.rmtree(e.dir, ignore_errors=True)
            self.log(f"cache: dropped a saved conversation ({e.p} tokens): {why}")

    def _evict(self, keep=None):
        with self.lock:
            total = self.total_bytes()
            now = time.time()
            for e in sorted(self.entries.values(), key=lambda e: e.last_used):
                if total <= self.budget:
                    break
                if e.id == keep:
                    continue
                self.entries.pop(e.id, None)
                shutil.rmtree(e.dir, ignore_errors=True)
                total -= e.nbytes
                if self.metrics is not None:
                    self.metrics.inc("session_cache_evictions_total")
                self.log(f"cache: evicted a conversation from disk ({e.p} tokens, {_gib(e.nbytes):.2f} GiB, last used "
                         f"{_age(now - e.last_used)} ago; {_gib(total):.1f} of {_gib(self.budget):.0f} GiB)")
