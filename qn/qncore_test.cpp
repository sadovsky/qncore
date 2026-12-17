// SPDX-License-Identifier: GPL-2.0-only
// Plays a movie (or random pads) on quickerNES and on qncore and compares the
// whole saved state after every frame.
//   qncore_test ROM movie.pads [extra random frames] [seed]
#include "qncore.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <fstream>
struct qn_batch;
extern "C" {
qn_batch* qn_new(const uint8_t*, size_t, int);
size_t qn_state_size(qn_batch*);
void qn_power(qn_batch*);
void qn_step(qn_batch*, const uint32_t*, int);
void qn_save(qn_batch*, int, uint8_t*);
}
static std::vector<u8> slurp(const char* p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<u8>(std::istreambuf_iterator<char>(f), {});
}
static const char* part(int k) {
    static const struct { int end; const char* name; } t[] = {{8, "time"}, {16, "cpu"}, {68, "ppu"}, {140, "apu"}, {152, "pads"}, {158, "mapper"},
        {158 + 0x800, "ram"}, {158 + 0x900, "sprites"}, {158 + 0x1900, "nametables"}, {QN_STATE, "sram"}};
    for (auto& e : t) if (k < e.end) return e.name;
    return "?";
}
int main(int argc, char** argv) {
    auto rom = slurp(argv[1]), movie = slurp(argv[2]);
    int extra = argc > 3 ? atoi(argv[3]) : 0;
    srand(argc > 4 ? atoi(argv[4]) : 1);
    qn_batch* q = qn_new(rom.data(), rom.size(), 1);
    if (qn_state_size(q) != QN_STATE) { printf("state size %zu, expected %d\n", qn_state_size(q), QN_STATE); return 1; }
    qn_power(q);
    std::vector<u8> a(QN_STATE), b(QN_STATE);
    QRom r{rom.data() + 16, rom.data() + 16 + rom[4] * 0x4000, rom[4] * 0x4000u, rom[5] * 0x2000u};
    static QState st;
    QNes n{&st, &r};
    qn_save(q, 0, a.data());
    state_from_qn(n, a.data());
    // sound generator phases nobody can read: skipped (but not the length counters)
    std::vector<char> skip(QN_STATE, 0);
    for (int k = 68 + 26; k < 68 + 60; k++) skip[k] = 1;
    for (int k : {26 + 5, 36 + 5, 46 + 2, 52 + 5}) skip[68 + k] = 0;
    skip[68 + 0x11] = skip[68 + 2] = skip[68 + 3] = skip[68 + 6] = skip[68 + 7] = 1;     // the DAC; periods the sweep unit rewrites
    skip[68 + 60 + 8] = skip[68 + 60 + 10] = 1;                                           // DMC shift register, silence flag
    int total = (int)movie.size() + extra, bad = 0;
    u32 hold = 0;
    for (int f = 0; f < total; f++) {
        if (f >= (int)movie.size() && f % 7 == 0) hold = rand() & 0xCF & rand();
        u32 p = f < (int)movie.size() ? movie[f] : hold;
        qn_step(q, &p, 1);
        qn_frame(n, p);
        qn_save(q, 0, a.data());
        state_to_qn(st, b.data());
        int shown = 0;
        for (int k = 0; k < QN_STATE; k++) if (a[k] != b[k] && !skip[k]) {
            if (!shown) printf("frame %d (pad %02x):", f, p);
            if (shown++ < 12) printf(" %s+%x %02x/%02x", part(k), k < 158 ? k : k < 158 + 0x800 ? k - 158 : k - 158 - 0x800, a[k], b[k]);
        }
        if (shown) { printf("  (%d bytes; quickerNES/qncore)\n", shown); if (++bad >= 3) return 1; }
    }
    printf("%d frames, %d different\n", total, bad);
    return bad != 0;
}
