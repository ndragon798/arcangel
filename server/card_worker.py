"""One process a card (--devices with several cards).

The GPU driver does not let a process use a card again once it has lost it (a hang or a fault: UR_RESULT_ERROR_DEVICE_LOST):
every later call on that card hangs, even from a new queue or context. A new process can. So each card's engine runs in a
process of its own, and a lost card costs that process only: it is killed, another one opens the card, and the other
cards never notice. The processes share one copy of the experts (shared memory, imported by the driver: ink_open_card)
and, through the page cache, one n-gram table.

CardLib stands in for the ctypes library in Engine: the same ink_* calls (the Qwen4 ones), each run by the card's process.
Small values travel over a socket, arrays through shared memory. Run as a program, this file is that process.
"""
import ctypes
import mmap
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Connection

PAGE = 4096


class CardLost(RuntimeError):
    """The card's process is gone or its card is (the driver lost it, or a call never returned)."""


def _lost(message):
    return "DEVICE_LOST" in message


def _address(p):
    """The address a ctypes pointer, array or c_void_p holds."""
    return ctypes.cast(p, ctypes.c_void_p).value


def _memfd(name):
    """Anonymous shared memory (some Python builds lack os.memfd_create)."""
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name)
    fd = ctypes.CDLL(None, use_errno=True).memfd_create(name.encode(), 1)  # MFD_CLOEXEC
    if fd < 0:
        raise OSError(ctypes.get_errno(), "memfd_create")
    return fd


class _Arena:
    """Shared memory for the arrays of one call; grows as needed (both sides map it again)."""

    def __init__(self, fd=None):
        self.fd = _memfd("arcangel-card") if fd is None else fd
        self.size, self.map = 0, None

    def grow(self, size):
        size = -(-size // PAGE) * PAGE
        if os.fstat(self.fd).st_size < size:
            os.ftruncate(self.fd, size)
        self.resize(size)

    def resize(self, size):
        self.map = mmap.mmap(self.fd, size)
        self.size = size
        self.addr = ctypes.addressof(ctypes.c_char.from_buffer(self.map))


class Experts:
    """The memory the card processes share for the experts; `filled` once one of them has loaded it."""

    def __init__(self):
        self.fd = _memfd("arcangel-experts")
        self.filled = False
        self.lock = threading.Lock()  # the first process loads it while the others wait

    def close(self):
        """Give the RAM back (once the processes are gone)."""
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


# ----------------------------------------------------------------------------------------------------------------------
# the server's side

class _Fn:
    """A library function; ctypes attributes (argtypes, restype) can be set on it and mean nothing."""

    def __init__(self, f):
        self.f = f

    def __call__(self, *a):
        return self.f(*a)


class CardLib:
    CALL_S = 60.0  # a call that takes longer than this is stuck (plus the time reading its tokens could take)
    TOKENS_S = 50.0  # tokens a second: far below the slowest card's prompt reading
    OPEN_S = 300.0

    def __init__(self, lib_path, device):
        self.lib_path, self.device = str(lib_path), device
        self.proc = self.conn = self.arena = None
        self.lost = None  # why the card is lost, until the next open
        self.error = ""
        self.lock = threading.Lock()
        self.free = -1
        for name in dir(self):
            if name.startswith("_ink_"):
                setattr(self, name[1:], _Fn(getattr(self, name)))

    # -- the process

    def start(self, model, n_ctx, chunk, kv_bits, experts):
        """Start a process and open the card in it. Returns the handle (1); raises with the engine's reason."""
        self.kill()
        a, b = socket.socketpair()
        self.arena = _Arena()
        seen = [x for x in os.environ.get("ZE_AFFINITY_MASK", "").split(",") if x]  # device numbers count these cards
        mask = seen[self.device] if self.device < len(seen) else str(self.device)
        env = dict(os.environ, ZE_AFFINITY_MASK=mask, PYTHONUNBUFFERED="1")
        env.pop("ARCANGEL_DEVICE", None)
        fds = (b.fileno(), self.arena.fd, experts.fd)
        self.proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), *map(str, fds), str(os.getpid()), self.lib_path],
                                     pass_fds=fds, env=env, stdin=subprocess.DEVNULL)
        b.close()
        self.conn = Connection(a.detach())
        self.lost = None
        rc = -1
        try:
            with experts.lock:
                rc = self.call("open", model, n_ctx, chunk, kv_bits, int(experts.filled), limit=self.OPEN_S)
                if rc > 0:
                    experts.filled = True
        finally:
            if rc <= 0:
                self.kill()
        if rc <= 0:
            raise RuntimeError("engine: " + self.error)
        self.nv, self.layout = self.call("sizes")
        return 1

    def kill(self):
        """End the process, whatever it is doing. Its card's memory and stashes go with it."""
        p, self.proc = self.proc, None
        if p is not None:
            p.kill()
            try:
                p.wait(20)
            except subprocess.TimeoutExpired:  # stuck in the driver; it goes when the driver lets go
                print(f"device {self.device}: the old process has not ended yet (pid {p.pid})", flush=True)
        c, self.conn = self.conn, None
        if c is not None:
            c.close()
        if self.arena is not None:
            os.close(self.arena.fd)
            self.arena = None

    def _fail(self, why):
        self.lost = self.error = why
        raise CardLost(f"device {self.device}: the card was lost ({why})")

    def call(self, name, *a, limit=None, size=0, put=(), get=None):
        """Run one call in the process. size: bytes its arrays need; put: [(offset, address, bytes)] copied in first;
        get: (address, bytes) copied out of the start of the shared memory after."""
        with self.lock:
            if self.lost is not None or self.conn is None:
                raise CardLost(f"device {self.device}: the card was lost ({self.lost or 'closed'})")
            try:
                if size > self.arena.size:
                    self.arena.grow(size)
                for off, addr, n in put:
                    ctypes.memmove(self.arena.addr + off, addr, n)
                self.conn.send((name, self.arena.size, a))
                if not self.conn.poll(limit or self.CALL_S):
                    self.proc.kill()
                    self._fail(f"{name} did not return within {limit or self.CALL_S:.0f} s")
                rc, err = self.conn.recv()
            except (EOFError, OSError) as e:
                code = self.proc.poll() if self.proc else None
                self._fail(f"its process ended{f' with code {code}' if code is not None else ''}: {e or 'no answer'}")
            if err:
                self.error = err
                if _lost(err):
                    self._fail(err)
            elif get is not None:
                ctypes.memmove(get[0], self.arena.addr, get[1])
            return rc

    def _tokens(self, name, toks, n, *a, out=0, get=None):
        return self.call(name, n, *a, size=max(4 * n, out), put=[(0, _address(toks), 4 * n)], get=get,
                         limit=self.CALL_S + n / self.TOKENS_S)

    # -- the library's calls, as Engine makes them

    def _ink_open(self, *a):
        raise RuntimeError("a card process is opened with CardLib.start")

    def _ink_error(self):
        return self.error.encode()

    def _ink_close(self, h):
        try:
            self.call("close", limit=20)
        except CardLost:
            pass
        self.kill()

    def _ink_alive(self, h):
        return 1  # a lost card is replaced (Server.card_lost), not a reason to end the server

    def _ink_free_mb(self, h):
        # /stats and the logs ask while a prompt is being read: the last value then
        if self.lock.acquire(blocking=False):
            self.lock.release()
            try:
                self.free = self.call("free_mb")
            except CardLost:
                pass
        return self.free

    def _ink_n_vocab(self, h):
        return self.nv

    def _ink_arch(self, h):
        return 1

    def _ink_chunk(self, h):
        return self.call("chunk")

    def _ink_max_check(self, h):
        return self.call("max_check")

    def _ink_stash_bytes_per_token(self, h):
        return self.call("stash_bytes_per_token")

    def _ink_prefill(self, h, toks, n, pos0, logits):
        return self._tokens("prefill", toks, n, pos0, out=4 * self.nv, get=(_address(logits), 4 * self.nv))

    def _ink_step(self, h, tok, pos, logits):
        return self.call("step", tok, pos, size=4 * self.nv, get=(_address(logits), 4 * self.nv))

    def _ink_step_argmax(self, h, tok, pos):
        return self.call("step_argmax", tok, pos)

    def _ink_step_sample(self, h, tok, pos, temp, seed):
        return self.call("step_sample", tok, pos, temp, seed)

    def _ink_verify(self, h, toks, n, pos0, logits):
        return self._tokens("verify", toks, n, pos0, out=4 * n * self.nv, get=(_address(logits), 4 * n * self.nv))

    def _ink_verify_argmax(self, h, toks, n, pos0, out):
        return self._tokens("verify_argmax", toks, n, pos0, get=(_address(out), 4 * n))

    def _ink_verify_sample(self, h, toks, n, pos0, temp, seed, nxt):
        return self._tokens("verify_sample", toks, n, pos0, temp, seed, get=(ctypes.addressof(nxt._obj), 4))

    def _ink_commit(self, h, keep):
        return self.call("commit", keep)

    def _ink_mtp_draft(self, h, tok, pos, k, out):
        return self.call("mtp_draft", tok, pos, k, size=4 * k, get=(_address(out), 4 * k))

    def _ink_save(self, h, snap, pos):
        return self.call("save", snap, pos)

    def _ink_restore(self, h, snap):
        return self.call("restore", snap)

    def _ink_stash(self, h, src, dst):
        return self.call("stash", src, dst)

    def _ink_drop(self, h, snap):
        return self.call("drop", snap)

    def _ink_kv_layout(self, h, out):
        if self.layout is None:
            return -1
        for i, v in enumerate(self.layout):
            out[i] = v
        return 0

    def _rows(self, p0, p1, b0, b1):
        return (p1 - p0) * self.layout[2] + (b1 - b0) * self.layout[3]

    def _ink_rows_read(self, h, p0, p1, b0, b1, dst):
        n = self._rows(p0, p1, b0, b1)
        return self.call("rows_read", p0, p1, b0, b1, size=n, get=(_address(dst), n))

    def _ink_rows_write(self, h, p0, p1, b0, b1, src):
        n = self._rows(p0, p1, b0, b1)
        return self.call("rows_write", p0, p1, b0, b1, size=n, put=[(0, _address(src), n)])

    def _ink_state_save(self, h, snap, dst):
        n = self.layout[5]
        return self.call("state_save", snap, size=n, get=(_address(dst), n))

    def _ink_state_load(self, h, snap, toks, n, src):
        m = self.layout[5]
        return self.call("state_load", snap, n, size=m + 4 * n, put=[(0, _address(src), m), (m, _address(toks), 4 * n)])


# ----------------------------------------------------------------------------------------------------------------------
# the card's process

def _library(path):
    L = ctypes.CDLL(path)
    vp, i, ll, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_float
    sig = {"error": ([], ctypes.c_char_p), "pool_bytes": ([ctypes.c_char_p], ll), "close": ([vp], None),
           "open_card": ([ctypes.c_char_p, i, i, i, vp, ll, i], vp), "free_mb": ([vp], i), "n_vocab": ([vp], i),
           "chunk": ([vp], i), "max_check": ([vp], i), "stash_bytes_per_token": ([vp], ll), "kv_layout": ([vp, vp], i),
           "prefill": ([vp, vp, i, i, vp], i), "step": ([vp, i, i, vp], i), "step_argmax": ([vp, i, i], i),
           "step_sample": ([vp, i, i, f, ctypes.c_uint64], i), "verify": ([vp, vp, i, i, vp], i),
           "verify_argmax": ([vp, vp, i, i, vp], i), "verify_sample": ([vp, vp, i, i, f, ctypes.c_uint64, vp], i),
           "commit": ([vp, i], i), "mtp_draft": ([vp, i, i, i, vp], i), "save": ([vp, i, i], i), "restore": ([vp, i], i),
           "stash": ([vp, i, i], i), "drop": ([vp, i], i), "rows_read": ([vp, i, i, i, i, vp], i),
           "rows_write": ([vp, i, i, i, i, vp], i), "state_save": ([vp, i, vp], i), "state_load": ([vp, i, vp, i, vp], i)}
    for name, (args, ret) in sig.items():
        fn = getattr(L, "ink_" + name)
        fn.argtypes, fn.restype = args, ret
    return L


class _Card:
    """The calls CardLib sends, on the real library. The shared memory holds a call's arrays going in and coming out."""

    def __init__(self, L, arena, experts_fd):
        self.L, self.arena, self.experts_fd, self.h = L, arena, experts_fd, None

    def open(self, model, n_ctx, chunk, kv_bits, filled):
        n = self.L.ink_pool_bytes(model.encode())
        if n <= 0:
            return -1
        if not filled:
            os.ftruncate(self.experts_fd, n)
        self.experts = mmap.mmap(self.experts_fd, n)
        addr = ctypes.addressof(ctypes.c_char.from_buffer(self.experts))
        self.h = self.L.ink_open_card(model.encode(), n_ctx, chunk, kv_bits, addr, n, filled)
        return 1 if self.h else -1

    def sizes(self):
        lay = (ctypes.c_longlong * 8)()
        ok = self.L.ink_kv_layout(self.h, lay) >= 0
        return self.L.ink_n_vocab(self.h), [int(v) for v in lay] if ok else None

    def _copy(self, n):  # the tokens, out of the way of the results written to the same place
        return ctypes.create_string_buffer(ctypes.string_at(self.arena.addr, 4 * n), 4 * n)

    def prefill(self, n, pos0):
        return self.L.ink_prefill(self.h, self._copy(n), n, pos0, self.arena.addr)

    def step(self, tok, pos):
        return self.L.ink_step(self.h, tok, pos, self.arena.addr)

    def verify(self, n, pos0):
        return self.L.ink_verify(self.h, self._copy(n), n, pos0, self.arena.addr)

    def verify_argmax(self, n, pos0):
        return self.L.ink_verify_argmax(self.h, self._copy(n), n, pos0, self.arena.addr)

    def verify_sample(self, n, pos0, temp, seed):
        return self.L.ink_verify_sample(self.h, self._copy(n), n, pos0, temp, seed, self.arena.addr)

    def mtp_draft(self, tok, pos, k):
        return self.L.ink_mtp_draft(self.h, tok, pos, k, self.arena.addr)

    def rows_read(self, p0, p1, b0, b1):
        return self.L.ink_rows_read(self.h, p0, p1, b0, b1, self.arena.addr)

    def rows_write(self, p0, p1, b0, b1):
        return self.L.ink_rows_write(self.h, p0, p1, b0, b1, self.arena.addr)

    def state_save(self, snap):
        return self.L.ink_state_save(self.h, snap, self.arena.addr)

    def state_load(self, snap, n):
        state = self.sizes()[1][5]
        return self.L.ink_state_load(self.h, snap, self.arena.addr + state, n, self.arena.addr)

    def run(self, name, a):
        own = getattr(self, name, None)
        return own(*a) if own is not None else getattr(self.L, "ink_" + name)(self.h, *a)


def main(conn_fd, arena_fd, experts_fd, parent, lib_path):
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C ends the server, which ends this process

    def orphan():  # the server is gone while this process may be stuck in the driver
        while os.getppid() == parent:
            time.sleep(2)
        os._exit(0)

    threading.Thread(target=orphan, daemon=True).start()
    conn, arena = Connection(conn_fd), _Arena(arena_fd)
    card = _Card(_library(lib_path), arena, experts_fd)
    while True:
        try:
            name, size, a = conn.recv()
        except (EOFError, OSError):
            os._exit(0)
        if size != arena.size:
            arena.resize(size)
        rc = card.run(name, a)
        bad = isinstance(rc, int) and rc < 0
        err = (card.L.ink_error() or b"unknown error").decode(errors="replace") if bad else ""
        conn.send((rc, err))
        if name == "close":
            os._exit(0)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:5]), sys.argv[5])
