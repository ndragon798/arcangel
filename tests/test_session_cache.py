#!/usr/bin/env python3
"""Unit tests for server/session_cache.py (no GPU): a mock engine keeps K/V rows, pooled blocks and the state in numpy."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "server"))

import session_cache as sc  # noqa: E402

POOL, ROWB, BLKB, STATEB = 4, 24, 8, 64
LAYOUT = [1, 2, ROWB, BLKB, POOL, STATEB, 8]


class MockEngine:
    """The engine surface the cache uses. Rows of token i hold bytes derived from (seed, i); blocks likewise."""

    def __init__(self, n_ctx=1 << 16):
        self.rows = np.zeros((n_ctx, ROWB), np.uint8)
        self.blocks = np.zeros((n_ctx // POOL + 1, BLKB), np.uint8)
        self.state = np.zeros(STATEB, np.uint8)
        self.loaded = None  # (snap id, tokens) from state_load
        self.reads = 0

    def fill(self, toks, seed):
        """The state after reading toks (as a real engine would have it)."""
        for i in range(len(toks)):
            self.rows[i] = (np.arange(ROWB) + toks[i] * 7 + i + seed) % 251
        for b in range(len(toks) // POOL):
            self.blocks[b] = (np.arange(BLKB) + b * 3 + seed) % 241
        self.state[:] = (np.arange(STATEB) + len(toks) + seed) % 239

    # the blob layout of one "layer": K|V rows (ROWB a token, here together) then pooled blocks
    def rows_read(self, p0, p1, b0, b1):
        self.reads += 1
        return np.concatenate([self.rows[p0:p1].ravel(), self.blocks[b0:b1].ravel()])

    def rows_write(self, p0, p1, b0, b1, buf):
        n = (p1 - p0) * ROWB
        self.rows[p0:p1] = np.asarray(buf[:n]).reshape(-1, ROWB)
        self.blocks[b0:b1] = np.asarray(buf[n:]).reshape(-1, BLKB)

    def state_save(self):
        return self.state.copy()

    def state_load(self, snap, toks, buf):
        self.state[:] = buf
        self.loaded = (snap, np.asarray(toks).copy())


def identity(**kw):
    d = {"layout": LAYOUT, "model": {"name": "m.gguf", "size": 1, "head_sha256": "x"}, "library": "lib"}
    d.update(kw)
    return d


def make(tmp_path, budget=1 << 30, min_tokens=100, **kw):
    logs = []
    c = sc.SessionCache(tmp_path / "cache", budget, min_tokens, identity(**kw), log=logs.append)
    c.CHUNK = 1000  # several segments a save
    return c, logs


def toks_of(n, seed=0):
    return np.asarray([(i * 7919 + seed) % 30000 + 1000 for i in range(n)], np.int32)


def test_round_trip_across_a_restart(tmp_path):
    c, _ = make(tmp_path)
    a = MockEngine()
    t = toks_of(5003)
    a.fill(t, 1)
    assert c.save(a, t) > 0
    # a new process: scan the directory, continue a longer prompt
    c2, logs = make(tmp_path)
    assert "1 conversations" in logs[0]
    prompt = np.concatenate([t, toks_of(50, 9)])
    e = c2.lookup(prompt, 1 << 16)
    assert e is not None and e.p == 5003
    b = MockEngine()
    c2.load(e, b, 8)
    assert np.array_equal(b.rows[:5003], a.rows[:5003])
    assert np.array_equal(b.blocks[:5003 // POOL], a.blocks[:5003 // POOL])
    assert np.array_equal(b.state, a.state)
    assert b.loaded[0] == 8 and np.array_equal(b.loaded[1], t)
    assert c2.lookup(t, 1 << 16) is None  # nothing left to read: not a candidate
    assert c2.lookup(prompt, 5003) is None  # does not fit this card's context


def test_append_writes_only_the_new_part(tmp_path):
    c, _ = make(tmp_path)
    a = MockEngine()
    t1 = toks_of(3001)
    a.fill(t1, 1)
    w1 = c.save(a, t1)
    t2 = np.concatenate([t1, toks_of(2002, 5)])
    a.fill(t2, 1)  # rows below 3001 unchanged (same tokens, same seed)
    w2 = c.save(a, t2)
    assert len(c.entries) == 1
    assert w2 < w1  # only rows [3001, 5003) and the state
    assert c.save(a, t2) == 0  # nothing new
    e = next(iter(c.entries.values()))
    assert e.p == 5003 and [s[0] for s in e.segments][:1] == [0]
    assert sorted(f.name for f in e.dir.glob("state-*.bin")) == ["state-3001.bin", "state-5003.bin"]
    b = MockEngine()
    c.load(c.lookup(np.concatenate([t2, [5]]).astype(np.int32), 1 << 16), b, 8)
    assert np.array_equal(b.rows[:5003], a.rows[:5003])
    assert np.array_equal(b.blocks[:5003 // POOL], a.blocks[:5003 // POOL])  # incl. the block straddling 3001


def test_the_commit_before_the_last_can_be_continued(tmp_path):
    c, _ = make(tmp_path)
    a = MockEngine()
    t = toks_of(6000)
    states = {}
    for n in (3001, 4002, 5003):
        a.fill(t[:n], 1)
        c.save(a, t[:n])
        states[n] = a.state.copy()
    e = next(iter(c.entries.values()))
    assert sorted(f.name for f in e.dir.glob("state-*.bin")) == ["state-4002.bin", "state-5003.bin"]  # the last two
    on_disk = sum(f.stat().st_size for f in e.dir.iterdir() if f.name != "meta.json")
    assert e.nbytes == on_disk
    changed = np.concatenate([t[:4990], [5] * 30]).astype(np.int32)  # leaves the conversation before its last commit
    for cache in (c, make(tmp_path)[0]):  # in this process, and after a restart
        got = cache.lookup(changed, 1 << 16)
        assert got.p == 4002 and cache.lookup(np.append(t[:5003], 5).astype(np.int32), 1 << 16).p == 5003
        assert next(iter(cache.entries.values())).nbytes == on_disk
        b = MockEngine()
        cache.load(got, b, 8)
        assert np.array_equal(b.rows[:4002], a.rows[:4002]) and not b.rows[4002:].any()
        assert np.array_equal(b.blocks[:4002 // POOL], a.blocks[:4002 // POOL])
        assert np.array_equal(b.state, states[4002]) and len(b.loaded[1]) == 4002
        assert next(iter(cache.entries.values())).last_used == got.last_used
    # a save that fails keeps both
    a.state_save = lambda: (_ for _ in ()).throw(RuntimeError("engine gone"))
    with pytest.raises(RuntimeError):
        c.save(a, t)
    assert c.lookup(changed, 1 << 16).p == 4002
    assert sorted(f.name for f in e.dir.glob("state-*.bin")) == ["state-4002.bin", "state-5003.bin"]
    (e.dir / "state-4002.bin").unlink()  # lost: the last commit is still good
    c3, _ = make(tmp_path)
    assert c3.lookup(changed, 1 << 16) is None and next(iter(c3.entries.values())).p == 5003


def test_divergence_makes_a_new_entry_and_lookup_takes_the_longest_prefix(tmp_path):
    c, _ = make(tmp_path)
    a = MockEngine()
    base = toks_of(2000)
    t1 = np.concatenate([base, toks_of(1000, 1)])
    t2 = np.concatenate([base, toks_of(1500, 2)])
    a.fill(t1, 1)
    c.save(a, t1)
    a.fill(t2, 2)
    c.save(a, t2)
    assert len(c.entries) == 2
    e = c.lookup(np.concatenate([t2, [7, 8]]).astype(np.int32), 1 << 16)
    assert e.p == len(t2)
    assert c.lookup(np.concatenate([base, [1, 2, 3]]).astype(np.int32), 1 << 16) is None


def test_short_conversations_are_not_saved(tmp_path):
    c, _ = make(tmp_path, min_tokens=20000)
    a = MockEngine()
    t = toks_of(19999)
    a.fill(t, 1)
    assert c.save(a, t) == 0 and not c.entries and a.reads == 0


def test_eviction_least_recently_used_first(tmp_path):
    c, logs = make(tmp_path)
    a = MockEngine()
    sizes = []
    for k in range(3):
        t = toks_of(2000, 100 * k)
        a.fill(t, k)
        c.save(a, t)
        sizes.append(next(e.nbytes for e in c.entries.values() if e.p == 2000 and e.tokens[0] == t[0]))
    first = [e for e in c.entries.values() if e.tokens[0] == toks_of(1, 0)[0]][0]
    c.load(first, MockEngine(), 8)  # used again: now the most recent
    c.budget = sum(sizes) - 1
    c._evict()
    kept = {int(e.tokens[0]) for e in c.entries.values()}
    assert int(toks_of(1, 0)[0]) in kept and int(toks_of(1, 100)[0]) not in kept and len(kept) == 2
    assert any("evicted a conversation" in l for l in logs)


def test_torn_save_is_cut_back_to_the_last_commit(tmp_path):
    c, _ = make(tmp_path)
    a = MockEngine()
    t = toks_of(3000)
    a.fill(t, 1)
    c.save(a, t)
    d = next(iter(c.entries.values())).dir
    rows_len, toks_len = (d / "rows.bin").stat().st_size, (d / "tokens.bin").stat().st_size
    with open(d / "rows.bin", "ab") as f:  # a save that died before its commit
        f.write(b"\xff" * 777)
    with open(d / "tokens.bin", "ab") as f:
        f.write(b"\x01" * 40)
    (d / "state-9999.bin").write_bytes(b"x" * STATEB)
    (d / "meta.json.tmp").write_text("{")
    c2, _ = make(tmp_path)
    assert len(c2.entries) == 1
    assert (d / "rows.bin").stat().st_size == rows_len and (d / "tokens.bin").stat().st_size == toks_len
    assert sorted(f.name for f in d.iterdir()) == sorted(["meta.json", "tokens.bin", "rows.bin", "state-3000.bin"])
    b = MockEngine()
    c2.load(c2.lookup(np.concatenate([t, [3]]).astype(np.int32), 1 << 16), b, 8)
    assert np.array_equal(b.rows[:3000], a.rows[:3000])


def test_a_save_that_fails_leaves_the_last_commit(tmp_path):
    c, _ = make(tmp_path)
    a = MockEngine()
    t1 = toks_of(2000)
    a.fill(t1, 1)
    c.save(a, t1)
    t2 = np.concatenate([t1, toks_of(1500, 3)])
    a.fill(t2, 1)
    a.state_save = lambda: (_ for _ in ()).throw(RuntimeError("engine gone"))
    with pytest.raises(RuntimeError):
        c.save(a, t2)
    e = next(iter(c.entries.values()))
    assert e.p == 2000
    c2, _ = make(tmp_path)
    e2 = next(iter(c2.entries.values()))
    assert e2.p == 2000 and (e2.dir / "rows.bin").stat().st_size == sum(s[5] for s in e2.segments)


def test_other_engine_model_or_settings_are_dropped(tmp_path):
    c, _ = make(tmp_path)
    a = MockEngine()
    t = toks_of(2000)
    a.fill(t, 1)
    c.save(a, t)
    (tmp_path / "cache" / "notes").mkdir()  # not ours: left alone
    c2, logs = make(tmp_path, library="another build")
    assert not c2.entries and "dropped 1" in logs[0]
    assert (tmp_path / "cache" / "notes").exists()


def test_files_are_private(tmp_path):
    c, _ = make(tmp_path)
    a = MockEngine()
    t = toks_of(2000)
    a.fill(t, 1)
    c.save(a, t)
    d = next(iter(c.entries.values())).dir
    assert (tmp_path / "cache").stat().st_mode & 0o777 == 0o700
    assert d.stat().st_mode & 0o777 == 0o700
    assert all(f.stat().st_mode & 0o077 == 0 for f in d.iterdir())
    meta = json.loads((d / "meta.json").read_text())
    assert meta["p"] == 2000 and meta["state_file"] == "state-2000.bin"


class Recorder:
    """Stands in for the server's Metrics: what the cache counts."""

    def __init__(self):
        self.counts, self.observed = {}, {}

    def inc(self, name, value=1, **labels):
        self.counts[name] = self.counts.get(name, 0) + value

    def observe(self, name, value, **labels):
        self.observed.setdefault(name, []).append(value)


def test_metrics_saves_loads_and_evictions(tmp_path):
    c, _ = make(tmp_path)
    c.metrics = rec = Recorder()
    a = MockEngine()
    for k in range(2):
        t = toks_of(2000, 100 * k)
        a.fill(t, k)
        c.save(a, t)
    assert rec.counts["session_cache_saves_total"] == 2
    assert rec.counts["session_cache_written_bytes_total"] > 0
    assert len(rec.observed["session_cache_save_seconds"]) == 2
    e = next(iter(c.entries.values()))
    c.load(e, MockEngine(), 8)
    assert rec.counts["session_cache_hits_total"] == 1 and len(rec.observed["session_cache_load_seconds"]) == 1
    c.budget = 1
    c._evict()
    assert rec.counts["session_cache_evictions_total"] == 2


def test_an_unwritable_folder_fails_at_start_with_the_fix(tmp_path, monkeypatch):
    import os
    root = tmp_path / "cache"
    root.mkdir()
    os.chmod(root, 0o500)  # readable, not writable (as a root-owned Docker bind mount for the server's user)

    def not_owner(*a, **k):  # the server's own chmod 700 fails too: it does not own the folder
        raise PermissionError(1, "Operation not permitted")
    monkeypatch.setattr(sc.os, "chmod", not_owner)
    try:
        if os.access(root, os.W_OK):
            pytest.skip("running as root: the folder stays writable")
        with pytest.raises(sc.CacheNotWritable) as exc:
            sc.SessionCache(root, 1 << 30, 100, identity(), log=lambda m: None)
        msg = str(exc.value)
        assert "not writable" in msg and f"chown {os.getuid()}:{os.getgid()}" in msg
        assert not any(p.name.startswith(".probe") for p in root.iterdir())
    finally:
        monkeypatch.undo()
        os.chmod(root, 0o700)
