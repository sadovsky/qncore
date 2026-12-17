// SPDX-License-Identifier: GPL-2.0-only
// qnbatch: a batch of quickerNES consoles (the QuickNES fork BizHawk 2.11
// plays NES games on) behind the same C interface as multitap's mt_* batch,
// run across CPU threads. Movies found with it replay in BizHawk's QuickNes
// unchanged, which multitap's own (Mesen-timed) core cannot promise.
#include "core/emu.hpp"
#include <jaffarCommon/serializers/contiguous.hpp>
#include <jaffarCommon/deserializers/contiguous.hpp>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include <omp.h>

using quickerNES::Emu;
using quickerNES::Apu;

struct qn_batch {
    std::vector<Emu*> e;
    std::vector<uint8_t> rom;
    std::vector<uint8_t> polled;
    std::vector<uint8_t> tmp;          // n states, for gather
    size_t ssize = 0;
    int n = 0;
};

// multitap's pads are A=80 B=40 Select=20 Start=10 Up=08 Down=04 Left=02 Right=01;
// quickerNES wants them in the order the joypad shifts them out (A first, bit 0).
static inline uint32_t rev8(uint32_t v) {
    v = ((v & 0xF0) >> 4) | ((v & 0x0F) << 4);
    v = ((v & 0xCC) >> 2) | ((v & 0x33) << 2);
    v = ((v & 0xAA) >> 1) | ((v & 0x55) << 1);
    return v;
}

static size_t state_size(const Emu* e) {
    jaffarCommon::serializer::Contiguous s;
    e->serializeState(s);
    return s.getOutputSize();
}

static void save_to(const Emu* e, uint8_t* out, size_t size) {
    jaffarCommon::serializer::Contiguous s(out, size);
    e->serializeState(s);
    // ppu_state_t's unused bytes are never initialised; zero them so equal
    // consoles have equal states and hashes.
    const size_t ppu = sizeof(quickerNES::nes_state_t) + sizeof(quickerNES::cpu_state_t);
    out[ppu + offsetof(quickerNES::ppu_state_t, unused)] = 0;
    memset(out + ppu + offsetof(quickerNES::ppu_state_t, unused2), 0, 3);
    const size_t apu = ppu + sizeof(quickerNES::ppu_state_t);
    memset(out + apu + offsetof(Apu::apu_state_t, square1) + offsetof(Apu::square_t, unused2), 0, 1);
    memset(out + apu + offsetof(Apu::apu_state_t, square2) + offsetof(Apu::square_t, unused2), 0, 1);
}

static void load_from(Emu* e, const uint8_t* in, size_t size) {
    jaffarCommon::deserializer::Contiguous d(in, size);
    e->deserializeState(d);
}

extern "C" {

qn_batch* qn_new(const uint8_t* rom, size_t len, int n) {
    qn_batch* b = new qn_batch;
    b->rom.assign(rom, rom + len);
    b->n = n;
    b->e.resize(n);
    for (int i = 0; i < n; i++) {
        Emu* e = new Emu;
        e->setControllerType(quickerNES::Core::controllerType_t::joypad_t);
        if (e->load_ines(b->rom.data(), (uint32_t)len)) { delete b; return nullptr; }
        b->e[i] = e;
    }
    b->ssize = state_size(b->e[0]);
    b->polled.assign(n, 0);
    b->tmp.resize((size_t)n * b->ssize);
    return b;
}

void qn_free(qn_batch* b) {
    for (Emu* e : b->e) delete e;
    delete b;
}

int qn_size(qn_batch* b) { return b->n; }
size_t qn_state_size(qn_batch* b) { return b->ssize; }

void qn_power(qn_batch* b) {
    #pragma omp parallel for schedule(static) if (b->n > 8)
    for (int i = 0; i < b->n; i++) b->e[i]->reset(true);
}

// pads: n rows of `frames` u32 (pad1 | pad2 << 8 | reset << 16)
void qn_step(qn_batch* b, const uint32_t* pads, int frames) {
    #pragma omp parallel for schedule(dynamic, 16) if (b->n > 8)
    for (int i = 0; i < b->n; i++) {
        Emu* e = b->e[i];
        int polled = 0;
        for (int f = 0; f < frames; f++) {
            uint32_t p = pads[(size_t)i * frames + f];
            if (p & 0x10000) e->reset(false);
            e->emulate_skip_frame(rev8(p & 0xff), rev8((p >> 8) & 0xff), 0, 0);
            polled = e->get_joypad_read_count() > 0;
        }
        b->polled[i] = (uint8_t)polled;
    }
}

void qn_peek(qn_batch* b, const uint16_t* addrs, int na, uint8_t* out) {
    for (int i = 0; i < b->n; i++) {
        const uint8_t* lo = b->e[i]->get_low_mem();
        const uint8_t* hi = b->e[i]->high_mem();
        for (int k = 0; k < na; k++) {
            uint16_t a = addrs[k];
            out[(size_t)i * na + k] = a < 0x2000 ? lo[a & 0x7ff] : (a >= 0x6000 && a < 0x8000 && hi) ? hi[a - 0x6000] : 0;
        }
    }
}

void qn_ram(qn_batch* b, uint8_t* out) {
    for (int i = 0; i < b->n; i++) memcpy(out + (size_t)i * 0x800, b->e[i]->get_low_mem(), 0x800);
}

// FNV-1a over the whole saved state: equal hashes mean equal consoles
void qn_hash(qn_batch* b, uint64_t* out) {
    #pragma omp parallel if (b->n > 8)
    {
        std::vector<uint8_t> buf(b->ssize);
        #pragma omp for schedule(static)
        for (int i = 0; i < b->n; i++) {
            save_to(b->e[i], buf.data(), b->ssize);
            uint64_t h = 1469598103934665603ull;
            for (size_t k = 0; k < b->ssize; k++) { h ^= buf[k]; h *= 1099511628211ull; }
            out[i] = h;
        }
    }
}

void qn_polled(qn_batch* b, uint8_t* out) { memcpy(out, b->polled.data(), b->n); }

void qn_gather(qn_batch* b, const int32_t* src) {
    #pragma omp parallel for schedule(static) if (b->n > 8)
    for (int i = 0; i < b->n; i++) save_to(b->e[i], b->tmp.data() + (size_t)i * b->ssize, b->ssize);
    #pragma omp parallel for schedule(static) if (b->n > 8)
    for (int i = 0; i < b->n; i++) load_from(b->e[i], b->tmp.data() + (size_t)src[i] * b->ssize, b->ssize);
}

void qn_broadcast(qn_batch* b, int idx) {
    std::vector<uint8_t> s(b->ssize);
    save_to(b->e[idx], s.data(), b->ssize);
    #pragma omp parallel for schedule(static) if (b->n > 8)
    for (int i = 0; i < b->n; i++) if (i != idx) load_from(b->e[i], s.data(), b->ssize);
}

void qn_save(qn_batch* b, int i, uint8_t* out) { save_to(b->e[i], out, b->ssize); }
void qn_load(qn_batch* b, int i, const uint8_t* in) { load_from(b->e[i], in, b->ssize); }

}
