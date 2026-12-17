#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
# Build libqnbatch.so, the test and, with nvcc, libqngpu.so. QUICKERNES = a checkout of github.com/TASEmulators/quickerNES
# with its extern/jaffarCommon submodule.
set -e
cd "$(dirname "$0")"
Q=${QUICKERNES:?set QUICKERNES to a quickerNES checkout}
S=$Q/source/quickerNES/core
g++ -O3 -std=c++20 -march=native -fPIC -shared -fopenmp -fno-strict-aliasing \
  '-D__JAFFAR_COMMON_INLINE__=__attribute__((__used__)) inline' \
  -I"$Q/source/quickerNES" -I"$S" -I"$Q/extern/jaffarCommon/include" \
  qnbatch.cpp "$S"/apu/apu.cpp "$S"/apu/oscs.cpp "$S"/apu/buffer.cpp "$S"/apu/blipBuffer.cpp \
  "$S"/apu/NESEffectsBuffer.cpp "$S"/apu/effectsBuffer.cpp "$S"/apu/multiBuffer.cpp \
  "$S"/apu/namco/apu_namco.cpp "$S"/apu/vrc6/apu_vrc6.cpp "$S"/apu/vrc7/emu2413.cpp \
  "$S"/apu/vrc7/emu2413_state.cpp "$S"/apu/vrc7/apu_vrc7.cpp "$S"/apu/fme7/apu_fme7.cpp \
  "$S"/ppu/ppu.cpp "$S"/ppu/ppuImpl.cpp "$S"/ppu/ppuRendering.cpp "$S"/mappers/mapper.cpp \
  "$S"/emu.cpp "$S"/cpuPaged.cpp "$S"/cpuFlat.cpp -o libqnbatch.so.new
mv libqnbatch.so.new libqnbatch.so   # running searches keep the old file

g++ -O2 -std=c++17 -fno-strict-aliasing qncore_test.cpp -o qncore_test -L. -l:libqnbatch.so '-Wl,-rpath,$ORIGIN'

# GPU version (libqngpu.so), when nvcc is there
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
if [ -x "$NVCC" ]; then
  "$NVCC" -O3 -std=c++17 -Xcompiler -fPIC,-fno-strict-aliasing -shared qngpu.cu -o libqngpu.so.new
  mv libqngpu.so.new libqngpu.so
fi
