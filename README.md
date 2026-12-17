# qncore

quickerNES's emulation on a GPU: thousands of NES consoles at once that behave
exactly like quickerNES, so inputs found in a search replay in BizHawk's
QuickNes core unchanged. Made for tool-assisted speedrun (TAS) searches.

It limits itself to what a search needs. There is no picture and no sound, and
**only MMC1 cartridges with CHR ROM (mapper 1) work so far**. It has been
tested with one game.

## What is here

| File | What it does |
|---|---|
| `qn/qncore.h` | quickerNES's rules as plain data and functions; one source for g++ and nvcc |
| `qn/qngpu.cu` | a batch of those consoles on the GPU, one thread each (CUDA) |
| `qn/qnbatch.cpp` | the same interface on quickerNES itself, across CPU threads |
| `qn/qncore_test.cpp` | compares `qncore.h` with quickerNES after every frame |
| `python/qngpu.py`, `python/qnbatch.py` | `GBatch` and `QBatch`, the Python sides |

Saved states are quickerNES's own and move between the two batches.

## Build

You need a checkout of [quickerNES](https://github.com/TASEmulators/quickerNES)
with its `extern/jaffarCommon` submodule (developed against commit `4c2a9f9`),
g++, Python with NumPy, and nvcc for the GPU part.

    QUICKERNES=/path/to/quickerNES NVCC=/path/to/nvcc sh qn/build.sh

## Use

    from qnbatch import QBatch
    from qngpu import GBatch
    one = QBatch(rom, 1); one.power(); one.step(pads)     # play up to the start
    b = GBatch(rom, 32768)
    b.load(0, one.save(0)); b.broadcast(0)
    b.step(pads)            # (n, frames) of u32: pad 1 | pad 2 << 8
    b.peek([0x18c, 0x22])   # RAM of every console
    b.gather(src)           # console i becomes a copy of console src[i]

Pad bits: A 80, B 40, Select 20, Start 10, Up 08, Down 04, Left 02, Right 01.
`QBatch` also takes Reset (`1 << 16`); the GPU batch ignores it.

## Accuracy

Compared on *Godzilla: Monster of Monsters!* (USA):

- `qncore.h` on the CPU: two movies of 431,134 and 371,519 frames, and about
  540,000 frames of random input, whole saved state after every frame: no
  differences.
- The GPU batch: 192 consoles, 600 frames of random input each, from six points
  of a movie: no differences.

Not compared: the parts of the sound channels no program can read.

    qn/qncore_test ROM movie.pads [random frames] [seed]
    python3 python/qngpu.py ROM movie.pads

`movie.pads` is one pad byte per frame from power-on.

## Speed

Frames per second in total, all consoles on different random input, same game,
RTX 5070 12 GB:

| Consoles | Frames/s |
|---|---|
| 1,024 | 61,949 |
| 8,192 | 416,616 |
| 16,384 | 770,078 |
| 32,768 | 738,944 |
| 65,536 | 907,490 |

The machine was shared with other work, so these are rough. A later run with
the GPU free gave 204,677 for 1,024 consoles; the rest were not measured again.

## License and credits

GNU General Public License, version 2: see `LICENSE`.

`qncore.h` follows the source of
[quickerNES](https://github.com/TASEmulators/quickerNES) by Sergio Martin and
contributors closely, and that descends from QuickNES / Nes_Emu by Shay Green
(Blargg). `qn/optab.inc` comes from
[multitap](https://github.com/sadovsky/multitap) (MIT). No ROMs or other game
data are included.
