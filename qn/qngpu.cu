// SPDX-License-Identifier: GPL-2.0-only
// qngpu: thousands of quickerNES-exact consoles (qncore.h) on the GPU, one
// thread per console, behind the same C interface as qnbatch.cpp. Saved states
// are quickerNES's own, so a batch starts from a state qnbatch made.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include "qncore.h"

static const int BLOCK = 128;
#define OK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { fprintf(stderr, "qngpu: %s: %s\n", #call, cudaGetErrorString(e_)); return -1; } } while (0)

struct qg_batch {
    int n = 0;
    std::vector<u8> rom;
    QRom host{}, dev{};
    QState *st = nullptr, *st2 = nullptr;
    void* io = nullptr;
    size_t cap = 0;
};

// The same work as qn_frame, flattened: every thread goes round one loop and
// either runs an instruction or does what comes between two runs, so threads
// whose runs end at different times do not wait for each other.
__global__ void k_step(QState* st, QRom rom, const u32* pads, int frames, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    QNes nes{&st[i], &rom};
    QState& s = st[i];
    QCpu c = s.c;
    for (int f = 0; f < frames; f++) {
        s.c = c;
        int last = RES_CYCLES, extra = 0;
        frame_start(nes, pads[(size_t)i * frames + f]);
        bool go = between_runs(nes, last, extra);
        c = s.c;
        last = RES_CYCLES;
        while (go) {
            if (c.t < c.limit && !last) {
                last = step(nes, c);
            } else {
                s.c = c;
                go = between_runs(nes, last, extra);
                c = s.c;
                last = RES_CYCLES;
            }
        }
        frame_end(nes);
        c = s.c;
    }
}

__global__ void k_gather(QState* dst, const QState* src, const i32* idx, int fixed, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const u64* a = (const u64*)&src[idx ? idx[i] : fixed];
    u64* b = (u64*)&dst[i];
    for (size_t k = 0; k < sizeof(QState) / 8; k++) b[k] = a[k];
}

__global__ void k_peek(const QState* st, QRom rom, const u16* addrs, int count, u8* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int k = 0; k < count; k++) {
        u32 a = addrs[k];
        out[(size_t)i * count + k] = a < 0x2000 ? st[i].ram[a & 0x7FF] : a >= 0x6000 && a < 0x8000 ? st[i].sram[a & 0x1FFF] : 0;
    }
}

__global__ void k_ram(const QState* st, u64* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const u64* r = (const u64*)st[i].ram;
    for (int k = 0; k < 0x100; k++) out[(size_t)i * 0x100 + k] = r[k];
}

__global__ void k_polled(const QState* st, u8* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = st[i].polled;
}

// What decides a console's future: everything kept between frames but the sound
__global__ void k_hash(const QState* st, u64* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const QState& s = st[i];
    u64 h = 1469598103934665603ull;
    auto mix = [&](u64 v) { h ^= v; h *= 0x9E3779B97F4A7C15ull; h ^= h >> 29; };
    mix(s.c.pc | (u64)s.c.a << 16 | (u64)s.c.x << 24 | (u64)s.c.y << 32 | (u64)s.c.p << 40 | (u64)s.c.sp << 48);
    mix(s.timestamp | (u64)(s.frame_count & 1) << 32 | (u64)s.w4016 << 40);
    mix(s.joy[0] | (u64)s.joy[1] << 32);
    mix(s.mreg[0] | (u64)s.mreg[1] << 8 | (u64)s.mreg[2] << 16 | (u64)s.mreg[3] << 24 | (u64)s.mbit << 32 | (u64)s.mbuf << 40);
    mix(s.w2000 | (u64)s.w2001 << 8 | (u64)s.r2002 << 16 | (u64)s.w2003 << 24 | (u64)s.r2007 << 32 | (u64)s.second_write << 40 | (u64)s.pixel_x << 48);
    mix(s.vram_addr | (u64)s.vram_temp << 16);
    const u64* w = (const u64*)s.spr;          // sprites, RAM, nametables, cartridge RAM lie together
    for (int k = 0; k < (0x100 + 0x800 + 0x800 + 0x2000) / 8; k++) mix(w[k]);
    out[i] = h;
}

static int room(qg_batch* b, size_t bytes) {
    if (bytes <= b->cap) return 0;
    cudaFree(b->io);
    b->io = nullptr;
    b->cap = 0;
    OK(cudaMalloc(&b->io, bytes));
    b->cap = bytes;
    return 0;
}
static int done(const char* what) {
    OK(cudaGetLastError());
    OK(cudaDeviceSynchronize());
    return 0;
}
#define GRID (b->n + BLOCK - 1) / BLOCK, BLOCK

static int make(qg_batch* b) {
    OK(cudaDeviceSetLimit(cudaLimitStackSize, 4096));
    OK(cudaMalloc((void**)&b->dev.prg, b->host.prg_size));
    OK(cudaMemcpy((void*)b->dev.prg, b->host.prg, b->host.prg_size, cudaMemcpyHostToDevice));
    OK(cudaMalloc((void**)&b->dev.chr, b->host.chr_size));
    OK(cudaMemcpy((void*)b->dev.chr, b->host.chr, b->host.chr_size, cudaMemcpyHostToDevice));
    OK(cudaMalloc(&b->st, (size_t)b->n * sizeof(QState)));
    OK(cudaMalloc(&b->st2, (size_t)b->n * sizeof(QState)));
    return 0;
}

extern "C" {

void qg_free(qg_batch* b) {
    if (!b) return;
    cudaFree((void*)b->dev.prg);
    cudaFree((void*)b->dev.chr);
    cudaFree(b->st);
    cudaFree(b->st2);
    cudaFree(b->io);
    delete b;
}

qg_batch* qg_new(const uint8_t* rom, size_t len, int n) {
    static_assert(sizeof(QState) % 8 == 0 && offsetof(QState, spr) % 8 == 0, "QState must be whole 8-byte words");
    int mapper = len > 16 ? (rom[6] >> 4 | (rom[7] & 0xF0)) : -1;
    if (mapper != 1 || !rom[5] || (rom[6] & 4) || len < 16 + rom[4] * 0x4000u + rom[5] * 0x2000u ||
        (rom[4] & (rom[4] - 1)) || (rom[5] & (rom[5] - 1))) {
        fprintf(stderr, "qngpu: only MMC1 cartridges with CHR ROM so far (this one: mapper %d)\n", mapper);
        return nullptr;
    }
    qg_batch* b = new qg_batch;
    b->n = n;
    b->rom.assign(rom, rom + len);
    b->host.prg_size = b->dev.prg_size = rom[4] * 0x4000u;
    b->host.chr_size = b->dev.chr_size = rom[5] * 0x2000u;
    b->host.prg = b->rom.data() + 16;
    b->host.chr = b->host.prg + b->host.prg_size;
    if (make(b)) { qg_free(b); return nullptr; }
    return b;
}

size_t qg_state_size(qg_batch*) { return QN_STATE; }

int qg_step(qg_batch* b, const uint32_t* pads, int frames) {
    size_t bytes = (size_t)b->n * frames * 4;
    if (room(b, bytes)) return -1;
    OK(cudaMemcpy(b->io, pads, bytes, cudaMemcpyHostToDevice));
    k_step<<<GRID>>>(b->st, b->dev, (const u32*)b->io, frames, b->n);
    return done("step");
}

int qg_peek(qg_batch* b, const uint16_t* addrs, int na, uint8_t* out) {
    size_t a = ((size_t)na * 2 + 7) & ~(size_t)7, o = (size_t)b->n * na;
    if (room(b, a + o)) return -1;
    OK(cudaMemcpy(b->io, addrs, (size_t)na * 2, cudaMemcpyHostToDevice));
    k_peek<<<GRID>>>(b->st, b->dev, (const u16*)b->io, na, (u8*)b->io + a, b->n);
    if (done("peek")) return -1;
    OK(cudaMemcpy(out, (u8*)b->io + a, o, cudaMemcpyDeviceToHost));
    return 0;
}

#define FETCH(kernel, type, each) \
    if (room(b, (size_t)b->n * (each))) return -1; \
    kernel<<<GRID>>>(b->st, (type*)b->io, b->n); \
    if (done(#kernel)) return -1; \
    OK(cudaMemcpy(out, b->io, (size_t)b->n * (each), cudaMemcpyDeviceToHost)); \
    return 0;
int qg_ram(qg_batch* b, uint8_t* out) { FETCH(k_ram, u64, 0x800) }
int qg_hash(qg_batch* b, uint64_t* out) { FETCH(k_hash, u64, 8) }
int qg_polled(qg_batch* b, uint8_t* out) { FETCH(k_polled, u8, 1) }

static int gather(qg_batch* b, const i32* idx, int fixed) {
    k_gather<<<GRID>>>(b->st2, b->st, idx, fixed, b->n);
    if (done("gather")) return -1;
    QState* t = b->st; b->st = b->st2; b->st2 = t;
    return 0;
}
int qg_gather(qg_batch* b, const int32_t* src) {
    if (room(b, (size_t)b->n * 4)) return -1;
    OK(cudaMemcpy(b->io, src, (size_t)b->n * 4, cudaMemcpyHostToDevice));
    return gather(b, (const i32*)b->io, 0);
}
int qg_broadcast(qg_batch* b, int i) { return gather(b, nullptr, i); }

int qg_save(qg_batch* b, int i, uint8_t* out) {
    std::vector<QState> s(1);
    OK(cudaMemcpy(s.data(), b->st + i, sizeof(QState), cudaMemcpyDeviceToHost));
    state_to_qn(s[0], out);
    return 0;
}
int qg_load(qg_batch* b, int i, const uint8_t* in) {
    std::vector<QState> s(1);
    QNes n{s.data(), &b->host};
    state_from_qn(n, in);
    OK(cudaMemcpy(b->st + i, s.data(), sizeof(QState), cudaMemcpyHostToDevice));
    return 0;
}

}
