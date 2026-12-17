"""One process a card (server/card_worker.py) and what the server does when a card is lost: real processes on a fake
engine library (tests/fake_card.c), no GPU."""
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_spec_server import StubTokenizer, make_pool_server, make_specials, parse_metrics, srv  # noqa: E402

import card_worker as cw  # noqa: E402
import session_cache as sc  # noqa: E402

CC = shutil.which("cc") or shutil.which("gcc")
pytestmark = pytest.mark.skipif(CC is None, reason="needs a C compiler")


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    out = tmp_path_factory.mktemp("lib") / "libfake.so"
    subprocess.run([CC, "-shared", "-fPIC", "-O1", "-w", "-o", str(out), str(Path(__file__).with_name("fake_card.c"))], check=True)
    return out


@pytest.fixture
def fault(tmp_path, monkeypatch):
    """fault("0 lost"): card 0 is lost at its next use (hang: it never answers again; die: its process crashes)."""
    f = tmp_path / "fault"
    monkeypatch.setenv("FAKE_CARD_FAULT", str(f))
    monkeypatch.setenv("FAKE_CARD_NO_OPEN", str(tmp_path / "no-open"))
    return lambda what: f.write_text(what)


@pytest.fixture
def server(lib, fault, tmp_path):
    made = []

    def make(n_ctx=(50000, 50000), cache=False):
        engines, experts = srv.open_card_engines(lib, "model", [1, 0], list(n_ctx), 0, [8, 8], 1.0)
        s = make_pool_server(engines, StubTokenizer({}, make_specials()))
        s.experts, s.down, s.losses = experts, {}, []
        s.residency, s.last_active = threading.Condition(), time.time()
        s.metrics = srv.Metrics(devices=["1", "0"])
        s.render = lambda body: body["p"]
        s.tok.encode = lambda p, add_special_tokens=False: SimpleNamespace(ids=list(p))
        s.args.max_tokens = 30
        if cache:
            lay = engines[0].session_layout()
            s.cache = sc.SessionCache(tmp_path / "cache", 1 << 30, 100, {"layout": lay[:7], "library": "a"},
                                      metrics=s.metrics, log=lambda m: None)
            for e in engines:
                e.cache, e.layout, e.checkpoint_tokens = s.cache, lay, 1
        for e in engines:
            e.metrics, e.device = s.metrics, e.lib.device
        made.append(s)
        return s

    yield make
    for s in made:
        s.closing = True
        for e in s.engines:
            e.lib.kill()


def ask(s, p, out=None):
    """One request; the engine that ran it and the tokens it holds then."""
    used = []
    real = s._generate

    def spy(*a):
        used.append(s.eng.device)
        r = real(*a)
        used.append(list(s.eng.tokens))
        return r

    s._generate = spy
    try:
        r = s.generate({"messages": [], "temperature": 0.0, "p": tuple(p)}, (lambda k, v: out.append(v)) if out is not None
                       else lambda k, v: None)
    finally:
        del s._generate
    return r, used


def wait_back(s, t=20):
    end = time.time() + t
    while s.down and time.time() < end:
        time.sleep(0.02)
    assert not s.down


def right(toks, n_prompt):
    """Each generated token is the model's next one (tests/fake_card.c: next)."""
    for i in range(n_prompt, len(toks)):
        h = 42
        for t in toks[:i]:
            h = (h * 31 + t) % 2**32
        assert toks[i] == 10 + h % 50


def pids(s):
    return {e.device: e.lib.proc.pid for e in s.engines}


def test_the_library_calls_cross_the_process_boundary(server):
    s = server()
    e = s.engines[0]
    assert e.n_vocab == 64 and e.has_mtp and e.keep_replies and e.session_layout()[5] == 64
    p = list(range(1, 2000))
    assert e.load_prompt(p) == len(p)
    nxt = int(e.logits.argmax())
    logits = e.verify([nxt, 5], len(p))
    right(p + [nxt, int(logits[0].argmax())], len(p))
    e.commit(1)
    e.tokens.append(nxt)
    t = int(logits[0].argmax())
    pred = e.verify_argmax([t, 9, 9], len(p) + 1)
    right(p + [nxt, t, pred[0]], len(p))
    e.commit(1)
    assert e.verify_sample([pred[0], 9], len(p) + 2, 1.0, 1)[0] in (0, 1)
    e.commit(1)
    a, b = s.engines[0].lib.arena, s.engines[1].lib.arena
    assert a.fd != b.fd
    with pytest.raises(RuntimeError, match="end of the sequence"):  # an engine error is not a lost card
        e.prefill([1, 2], 5)
    assert e.lib.lost is None


def test_the_second_card_uses_the_experts_the_first_one_loaded(server):
    s = server()
    assert s.experts.filled
    (_, a), (_, b) = ask(s, range(1, 300)), ask(s, range(5, 400))
    right(a[1], 299)
    right(b[1], 395)


@pytest.mark.parametrize("how", ["lost", "hang", "die"])
def test_a_lost_card_is_replaced_and_its_request_runs_on_the_other(server, fault, how, monkeypatch):
    monkeypatch.setattr(cw.CardLib, "CALL_S", 1.0)
    s = server()
    before = pids(s)
    p = list(range(1, 300))
    _, used = ask(s, p)
    assert used[0] == 1  # the main card
    fault(f"1 {how}")
    out = []
    r, used = ask(s, p + [7] * 50, out)
    assert r["finish"] in ("length", "stop") and used[0] == 1 and used[1] == 0  # started over on the other card
    right(used[2], 349)
    wait_back(s)
    after = pids(s)
    assert after[1] != before[1] and after[0] == before[0]  # only the lost card's process was replaced
    s.engines[1].tokens = [3] * 2000  # (the other card is taken by something else)
    _, used = ask(s, [4] * 300)
    assert used[0] == 1
    right(used[1], 300)
    m = parse_metrics(s.metrics.render())
    assert m['arcangel_card_losses_total{device="1"}'] == 1 and m['arcangel_card_reopens_total{device="1"}'] == 1
    assert m['arcangel_card_losses_total{device="0"}'] == 0


def test_the_other_card_s_request_goes_on_while_a_card_is_lost(server, fault):
    s = server()
    ask(s, range(1, 300))
    other = s.engines[1]
    other.load_prompt(list(range(5, 400)))
    tokens = list(other.tokens)
    fault("1 lost")
    ask(s, list(range(1, 300)) + [9])  # lost, then run on the other card, which stashed nothing of value or kept it
    assert other.lib.lost is None and other.h is not None
    assert other.load_prompt(tokens + [8]) >= 1
    wait_back(s)


def test_a_reply_already_started_is_not_started_over(server, fault):
    s = server()
    out = []

    class Parser:  # every token is sent at once; the card goes after the fifth
        mode, tool_calls = "text", []

        def __init__(self, *a):
            self.ev = []

        def feed(self, t):
            self.ev.append(("content", str(t)))

        def take(self):
            ev, self.ev = self.ev, []
            return ev

        def _flush(self, final=False):
            pass

    def emit(k, v):
        out.append(v)
        if len(out) == 5:
            fault("1 lost")

    old, srv.OutputParser = srv.OutputParser, Parser
    try:
        with pytest.raises(cw.CardLost):
            s.generate({"messages": [], "temperature": 0.0, "p": tuple(range(1, 300))}, emit)
    finally:
        srv.OutputParser = old
    wait_back(s)
    assert not any(s.busy)
    ask(s, range(1, 300))


def test_a_conversation_saved_on_disk_survives_its_card(server, fault):
    s = server(n_ctx=(50000, 1000), cache=True)  # the other card is too small for it
    p = list(range(1, 6000))
    _, used = ask(s, p)
    assert used[0] == 1
    fault("1 lost")
    r, used = ask(s, p + [7] * 20)  # waits for the card, then goes on from the saved conversation
    assert used[0] == 1 and used[1] == 1 and r["timing"]["prompt_processed"] == 20
    right(used[2], len(p) + 20)
    assert len(s.cache.entries) == 1


def test_a_card_lost_while_a_saved_conversation_loads_does_not_delete_it(server):
    s = server(cache=True)
    p = list(range(1, 3000))
    ask(s, p)
    assert len(s.cache.entries) == 1
    for e in s.engines:
        e.lib.kill()
        e.lib.lost = "test"
    e = s.engines[1]
    e.tokens, e.prompt_len = [], 0
    with pytest.raises(cw.CardLost):
        e.load_prompt(p + [5])
    assert len(s.cache.entries) == 1


def test_a_card_that_does_not_open_again_is_tried_later(server, fault, tmp_path, monkeypatch):
    s = server()
    real = time.sleep
    waits = []

    def sleep(t):
        if threading.current_thread().name.startswith("reopen") and t >= 1:
            waits.append(t)
            (tmp_path / "no-open").unlink(missing_ok=True)
            t = 0.2
        real(t)

    monkeypatch.setattr(srv.time, "sleep", sleep)
    (tmp_path / "no-open").write_text("")
    fault("1 lost")
    ask(s, range(1, 300))
    wait_back(s)
    assert waits == [30.0]
    assert s.active == 0


def test_a_card_lost_again_and_again_waits_longer_each_time(server, fault, monkeypatch):
    s = server()
    delays = []
    monkeypatch.setattr(s, "reopen_card", lambda i, d: delays.append(d))
    for _ in range(5):
        s.engines[0].lib.lost = "test"
        s.card_lost(0)
        s.card_lost(0)  # counted once
        s.down.clear()
    time.sleep(0.2)
    assert sorted(delays) == [0.0, 30.0, 120.0, 600.0, 600.0]


def test_a_prompt_no_other_card_fits_gives_up_after_a_while(server):
    s = server(n_ctx=(50000, 100))
    s.down = {0: time.time() - 1000}
    with pytest.raises(RuntimeError, match="lost"):
        s.acquire_card(list(range(500)))


def test_sleep_gives_the_shared_memory_back_and_wake_opens_every_card(server, fault):
    s = server()
    ask(s, range(1, 300))
    old = pids(s)
    s.last_active = 0
    assert s.maybe_sleep(1)
    assert s.experts.fd is None and all(e.lib.proc is None for e in s.engines)
    for p in old.values():
        assert not os.path.exists(f"/proc/{p}")
    s.down = {1: 5.0}  # lost just before the sleep
    with s.resident():
        _, used = ask(s, range(1, 300))
    right(used[1], 299)
    assert not s.down and all(e.lib.proc is not None for e in s.engines)


def test_the_card_processes_end_with_the_server(lib, fault):
    code = ("import sys, os, time; sys.path.insert(0, sys.argv[1]); import inkling_server as srv\n"
            "es, x = srv.open_card_engines(sys.argv[2], 'model', [1, 0], [1000, 1000], 0, [8, 8], 1.0)\n"
            "print(*[e.lib.proc.pid for e in es], flush=True); os._exit(0)")
    r = subprocess.run([sys.executable, "-c", code, str(Path(srv.__file__).parent), str(lib)], stdout=subprocess.PIPE, text=True)
    end = time.time() + 10
    while time.time() < end and any(os.path.exists(f"/proc/{p}") for p in r.stdout.split()):
        time.sleep(0.1)
    assert r.stdout.split() and not any(os.path.exists(f"/proc/{p}") for p in r.stdout.split())


def test_conversations_of_a_named_earlier_library_are_kept(tmp_path):
    lay = [1, 1, 4, 4, 4, 64, 8]
    eng = SimpleNamespace(rows_read=lambda p0, p1, b0, b1: np.zeros((p1 - p0) * 4 + (b1 - b0) * 4, np.uint8),
                          state_save=lambda: np.zeros(64, np.uint8))
    make = lambda library, **kw: sc.SessionCache(tmp_path / "c", 1 << 30, 100, {"layout": lay, "library": library},
                                                 log=lambda m: None, **kw)
    make("old").save(eng, np.arange(500, dtype=np.int32))
    assert len(make("new", also_libraries=["old"]).entries) == 1
    assert len(make("new").entries) == 1  # they are its own now
    assert len(make("other", also_libraries=["old"]).entries) == 0
