#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""GBatch: n quickerNES-exact consoles on the GPU (qn/libqngpu.so), with the
interface of qnbatch.QBatch. Saved states are quickerNES's: load one made by
QBatch, broadcast it, search, and replay the pads on quickerNES.

    b = GBatch(rom_path, 32768)
    b.load(0, qbatch.save(0)); b.broadcast(0); b.step(pads)

Only MMC1 cartridges with CHR ROM so far. qn/qncore_test.cpp and
`python/qngpu.py ROM movie.pads` compare it with quickerNES itself.
"""
import ctypes as C
import os
import sys
import time
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
_lib = None


def _load():
    global _lib
    if _lib is None:
        lib = C.CDLL(os.environ.get("QG_LIB") or os.path.join(_here, "..", "qn", "libqngpu.so"))
        V, I = C.c_void_p, C.c_int
        for name, res, args in (("qg_new", V, [V, C.c_size_t, I]), ("qg_free", None, [V]), ("qg_state_size", C.c_size_t, [V]),
                                ("qg_step", I, [V, V, I]), ("qg_peek", I, [V, V, I, V]), ("qg_ram", I, [V, V]), ("qg_hash", I, [V, V]),
                                ("qg_polled", I, [V, V]), ("qg_gather", I, [V, V]), ("qg_broadcast", I, [V, I]),
                                ("qg_save", I, [V, I, V]), ("qg_load", I, [V, I, V])):
            f = getattr(lib, name)
            f.restype, f.argtypes = res, args
        _lib = lib
    return _lib


def _ok(code):
    if code:
        raise RuntimeError("GPU call failed (see stderr)")


class GBatch:
    h = None

    def __init__(self, rom, n):
        lib = _load()
        self._data = open(rom, "rb").read() if isinstance(rom, str) else bytes(rom)
        self.h = lib.qg_new(self._data, len(self._data), n)
        if not self.h:
            raise RuntimeError("no GPU batch (see stderr)")
        self.n = n
        self.state_size = lib.qg_state_size(self.h)
        self.power()

    def __del__(self):
        if self.h and _lib is not None:
            _lib.qg_free(self.h)
            self.h = None

    def power(self):
        from qnbatch import QBatch
        q = QBatch(self._data, 1)
        q.power()
        self.load(0, q.save(0))
        self.broadcast(0)

    def step(self, pads=0):
        p = np.asarray(pads, dtype=np.uint32)
        if p.ndim == 0:
            p = np.full((self.n, 1), p, dtype=np.uint32)
        elif p.ndim == 1:
            p = p.reshape(self.n, 1)
        p = np.ascontiguousarray(p)
        _ok(_lib.qg_step(self.h, p.ctypes.data, p.shape[1]))

    def peek(self, addrs):
        a = np.ascontiguousarray(addrs, dtype=np.uint16)
        out = np.empty((self.n, len(a)), dtype=np.uint8)
        _ok(_lib.qg_peek(self.h, a.ctypes.data, len(a), out.ctypes.data))
        return out

    def ram(self):
        out = np.empty((self.n, 0x800), dtype=np.uint8)
        _ok(_lib.qg_ram(self.h, out.ctypes.data))
        return out

    def hash(self):
        out = np.empty(self.n, dtype=np.uint64)
        _ok(_lib.qg_hash(self.h, out.ctypes.data))
        return out

    def polled(self):
        out = np.empty(self.n, dtype=np.uint8)
        _ok(_lib.qg_polled(self.h, out.ctypes.data))
        return out.astype(bool)

    def gather(self, src):
        s = np.ascontiguousarray(src, dtype=np.int32)
        _ok(_lib.qg_gather(self.h, s.ctypes.data))

    def broadcast(self, index=0):
        _ok(_lib.qg_broadcast(self.h, index))

    def save(self, index):
        buf = np.empty(self.state_size, dtype=np.uint8)
        _ok(_lib.qg_save(self.h, index, buf.ctypes.data))
        return buf

    def load(self, index, state):
        s = np.ascontiguousarray(state, dtype=np.uint8)
        _ok(_lib.qg_load(self.h, index, s.ctypes.data))


def new_batch(rom, n):
    """The batch a search should use: the GPU with QG=1, else quickerNES on the CPU."""
    if os.environ.get("QG") == "1":
        return GBatch(rom, n)
    from qnbatch import QBatch
    return QBatch(rom, n)


# sound generator phases, which no program can read: not compared
def _compared():
    keep = np.ones(14750, dtype=bool)
    apu = 68
    keep[apu + 26:apu + 60] = False
    keep[[apu + 31, apu + 41, apu + 48, apu + 57]] = True       # the length counters
    keep[[apu + 2, apu + 3, apu + 6, apu + 7, apu + 0x11, apu + 68, apu + 70]] = False
    return keep


def main():
    """Compare with quickerNES from several points of a movie, every console
    with its own random pads; then time the batch."""
    import argparse
    from qnbatch import QBatch
    ap = argparse.ArgumentParser()
    ap.add_argument("rom"), ap.add_argument("movie")
    ap.add_argument("--n", type=int, default=192)
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--points", type=int, default=6)
    ap.add_argument("--bench", type=int, nargs="*", default=[1024, 8192, 16384, 32768, 65536])
    a = ap.parse_args()
    movie = np.frombuffer(open(a.movie, "rb").read(), dtype=np.uint8).astype(np.uint32)
    rng, keep = np.random.default_rng(1), _compared()

    def pads(n, frames):       # buttons held 8 frames, never Start or Select
        return np.repeat(rng.integers(0, 256, (n, (frames + 7) // 8), dtype=np.uint32) & 0xCF, 8, axis=1)[:, :frames]
    one = QBatch(a.rom, 1)
    one.power()
    at, points = 0, [len(movie) * (k + 1) // (a.points + 1) for k in range(a.points)]
    if a.points:
        g, q = GBatch(a.rom, a.n), QBatch(a.rom, a.n)
    for p in points:
        one.step(movie[at:p].reshape(1, -1))
        at = p
        s = one.save(0)
        for b in (g, q):
            b.load(0, s)
            b.broadcast(0)
        bad = 0
        for f in range(0, a.frames, 50):
            x = pads(a.n, 50)
            g.step(x)
            q.step(x)
            bad += sum(int((g.save(i)[keep] != q.save(i)[keep]).any()) for i in range(a.n)) if f + 50 >= a.frames else int((g.ram() != q.ram()).any(axis=1).sum())
        print(f"from frame {p}: {a.n} consoles, {a.frames} frames each: {bad} differences", flush=True)
    if not a.points:
        one.step(movie[:len(movie) // 2].reshape(1, -1))
        s = one.save(0)
    for n in a.bench:
        g = None
        g = GBatch(a.rom, n)
        g.load(0, s)
        g.broadcast(0)
        g.step(pads(n, 40))
        x = pads(n, 120)
        t = time.time()
        for k in range(0, 120, 40):
            g.step(x[:, k:k + 40])
        dt = time.time() - t
        t = time.time()
        g.gather(rng.permutation(n).astype(np.int32))
        print(f"{n} consoles: {n * 120 / dt:,.0f} frames/s; shuffling them takes {(time.time() - t) * 1000:.0f} ms", flush=True)


if __name__ == "__main__":
    main()
