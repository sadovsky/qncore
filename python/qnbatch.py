#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""QBatch: n quickerNES consoles (the core BizHawk 2.11 plays NES games on)
with the interface of multitap.Batch, run across CPU threads by
qn/libqnbatch.so. Use it where a movie must sync in BizHawk's QuickNes;
multitap's own core follows Mesen's timing instead.

    b = QBatch(rom_path, n)      # powered on
    b.step(pads)                 # scalar, (n,) or (n, frames); u32 pad1 | pad2 << 8 | reset << 16

Big batches (QN_BIG consoles or more, default 256) take turns: only one process
on the machine holds one at a time, and it starts only once memory has room for
it with QN_RESERVE_MB (default 3000) to spare. QN_NOLOCK=1 turns both off.
"""
import ctypes as C
import fcntl
import os
import sys
import tempfile
import time
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_lib = None


def _load():
    global _lib
    if _lib is None:
        lib = C.CDLL(os.environ.get("QN_LIB") or os.path.join(_here, "..", "qn", "libqnbatch.so"))
        V, I, P = C.c_void_p, C.c_int, C.c_void_p
        for name, res, args in (("qn_new", V, [P, C.c_size_t, I]), ("qn_free", None, [V]), ("qn_size", I, [V]),
                                ("qn_state_size", C.c_size_t, [V]), ("qn_power", None, [V]),
                                ("qn_step", None, [V, P, I]), ("qn_peek", None, [V, P, I, P]), ("qn_ram", None, [V, P]),
                                ("qn_hash", None, [V, P]), ("qn_polled", None, [V, P]), ("qn_gather", None, [V, P]),
                                ("qn_broadcast", None, [V, I]), ("qn_save", None, [V, I, P]), ("qn_load", None, [V, I, P])):
            f = getattr(lib, name)
            f.restype, f.argtypes = res, args
        _lib = lib
    return _lib


KB_PER_CONSOLE = 600    # measured: 16,384 consoles take 9.3 GB
_turn = None            # the open lock file while this process holds the turn
_big = 0                # big batches alive in this process


def _available_kb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])
    return 1 << 40


def _take_turn(n):
    """Wait for the machine's one big-batch turn, then for enough free memory."""
    global _turn, _big
    if not _big:
        path = os.path.join(tempfile.gettempdir(), f"qnbatch-{os.getuid()}.lock")
        f = open(path, "a")     # closed, and so unlocked, if the process dies
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("qnbatch: waiting for another big batch to finish", file=sys.stderr, flush=True)
            fcntl.flock(f, fcntl.LOCK_EX)
        _turn = f
    _big += 1
    need = n * KB_PER_CONSOLE + int(os.environ.get("QN_RESERVE_MB", 3000)) * 1024
    told = False
    try:
        while _available_kb() < need:
            if not told:
                print(f"qnbatch: {n} consoles need {need >> 10} MB available, {_available_kb() >> 10} MB now: waiting",
                      file=sys.stderr, flush=True)
                told = True
            time.sleep(5)
    except BaseException:
        _end_turn()
        raise


def _end_turn():
    global _turn, _big
    _big -= 1
    if not _big:
        _turn.close()
        _turn = None


class QBatch:
    big = False
    h = None

    def __init__(self, rom, n):
        lib = _load()
        if n >= int(os.environ.get("QN_BIG", 256)) and not os.environ.get("QN_NOLOCK"):
            _take_turn(n)
            self.big = True
        data = open(rom, "rb").read() if isinstance(rom, str) else bytes(rom)
        self._rom = C.create_string_buffer(data, len(data))
        self.h = lib.qn_new(self._rom, len(data), n)
        if not self.h:
            raise RuntimeError("quickerNES refused the ROM")
        self.n = n
        self.state_size = lib.qn_state_size(self.h)

    def __del__(self):
        if getattr(self, "h", None) and _lib is not None:
            _lib.qn_free(self.h)
            self.h = None
        if self.big:
            self.big = False
            if _end_turn is not None:   # None while Python shuts down
                _end_turn()

    def power(self):
        _lib.qn_power(self.h)

    def step(self, pads=0):
        p = np.asarray(pads, dtype=np.uint32)
        if p.ndim == 0:
            p = np.full((self.n, 1), p, dtype=np.uint32)
        elif p.ndim == 1:
            p = p.reshape(self.n, 1)
        p = np.ascontiguousarray(p)
        _lib.qn_step(self.h, p.ctypes.data, p.shape[1])

    def peek(self, addrs):
        a = np.ascontiguousarray(addrs, dtype=np.uint16)
        out = np.empty((self.n, len(a)), dtype=np.uint8)
        _lib.qn_peek(self.h, a.ctypes.data, len(a), out.ctypes.data)
        return out

    def ram(self):
        out = np.empty((self.n, 0x800), dtype=np.uint8)
        _lib.qn_ram(self.h, out.ctypes.data)
        return out

    def hash(self):
        out = np.empty(self.n, dtype=np.uint64)
        _lib.qn_hash(self.h, out.ctypes.data)
        return out

    def polled(self):
        out = np.empty(self.n, dtype=np.uint8)
        _lib.qn_polled(self.h, out.ctypes.data)
        return out.astype(bool)

    def gather(self, src):
        s = np.ascontiguousarray(src, dtype=np.int32)
        _lib.qn_gather(self.h, s.ctypes.data)

    def broadcast(self, index=0):
        _lib.qn_broadcast(self.h, index)

    def save(self, index):
        buf = np.empty(self.state_size, dtype=np.uint8)
        _lib.qn_save(self.h, index, buf.ctypes.data)
        return buf

    def load(self, index, state):
        s = np.ascontiguousarray(state, dtype=np.uint8)
        _lib.qn_load(self.h, index, s.ctypes.data)
