// SPDX-License-Identifier: GPL-2.0-only
// Derived from quickerNES (Sergio Martin and contributors), itself from QuickNES
// and Nes_Emu (Copyright (C) 2004-2006 Shay Green, GNU LGPL 2.1 or later).
// Rewritten December 2026; see README.md and LICENSE.
//
// qncore: quickerNES's emulation rules, rewritten as plain data and plain
// functions so one source builds for the CPU (g++) and the GPU (nvcc).
//
// quickerNES (the QuickNES fork BizHawk 2.11 plays NES games on) keeps its own
// idea of time: whole instructions, a frame of 29780 or 29781 clocks, and a few
// events that cut the CPU's run short. This file follows it rule by rule,
// shortcuts and oddities included, because a movie must sync on that core.
// Names in comments are quickerNES's. Not kept: pixels, sound waves and the
// parts of the sound channels no program can read back.
//
// Cartridges: MMC1 with CHR ROM (mapper 1).
#pragma once
#include <stdint.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t i32;

#ifdef __CUDACC__
#define QF __host__ __device__ __forceinline__
#define QC __host__ __device__ __noinline__
#else
#define QF static inline __attribute__((always_inline))
#define QC static __attribute__((noinline))
#endif

#include "optab.inc"

enum { FN = 0x80, FV = 0x40, FR = 0x20, FB = 0x10, FD = 8, FI = 4, FZ = 2, FC = 1 };
#define QINF 0x3FFFFFFF          // "never" (LONG_MAX / 2 + 1 there)
#define LINE 341                 // PPU clocks in a scanline

struct QRom {
    const u8* prg;
    const u8* chr;
    u32 prg_size, chr_size;
};

// Registers of the CPU; the run loop keeps them in a local copy.
struct QCpu {
    i32 t;          // clock of the last finished instruction (cpu_time_offset + clock_count)
    i32 limit;      // instructions start while t < limit
    u32 pc;
    u8 a, x, y, p, sp, pad[3];
};

struct QState {
    QCpu c;
    i32 end_t, irq_t;            // end_time_, irq_time_
    i32 clk;                     // clock_
    i32 next_2002;               // ppu_2002_time
    u32 pad_now[2];

    // kept between frames
    i32 timestamp;
    u32 frame_count;
    u32 joy[2];
    u8 w4016, polled;
    u8 mreg[4], mbit, mbuf;
    u8 w2000, w2001, r2002, w2003, r2007, second_write, pixel_x, open_bus;
    u16 vram_addr, vram_temp, decay_low, decay_high;
    u8 palette[32];

    // banks, worked out from mreg
    u32 prg_off[2];              // $8000, $C000
    u32 chr_off[2];              // $0000, $1000
    u8 nt_bank[4];

    // PPU, set up by begin_frame
    i32 extra_clocks, nmi_time, end_vbl_mask, frame_length, frame_length_extra;
    i32 next_bg_time, scanline_time, hblank_time, scanline_count, frame_phase;
    i32 next_sprites_time, next_status_event, next_sprite_hit_check, sprite_hit_found;
    i32 next_sprite_max_run, sprite_max_set_time, next_sprite_max_scanline;
    i32 addr_inc, frame_ended;

    // APU: what a program can notice (length counters, IRQs, DMC fetches)
    i32 last_time, last_dmc_time, earliest_irq, next_irq, frame_delay, frame;
    i32 dmc_next_irq, dmc_period, dmc_delay, dmc_length, dmc_address, dmc_bits_remain;
    u8 dmc_buf, dmc_bits, dmc_buf_full, dmc_silence, dmc_irq_flag, dmc_irq_enabled;
    u8 irq_flag, osc_enables, frame_mode, length[4], pad1[3];
    u8 w40xx[0x14];
    u8 waves[28];                // square, square, triangle, noise as loaded: never run here, handed back on save

    alignas(8) u8 spr[0x100];   // from here on: hashed as 8-byte words
    u8 ram[0x800];
    u8 nt[0x800];                // MMC1 only ever maps two pages
    u8 sram[0x2000];
};

struct QNes {
    QState* s;
    const QRom* r;
};

QC void render_bg_until_(QNes& n, i32 cpu_time);
QF i32 imin(i32 a, i32 b) { return a < b ? a : b; }
QF i32 imax(i32 a, i32 b) { return a > b ? a : b; }

// --------------------------------------------------------------- CPU limits

QF void update_limit(QState& s) {
    i32 t = s.end_t;
    if (t > s.irq_t && !(s.c.p & FI)) t = s.irq_t;
    s.c.limit = t;
}
QF void set_irq_time(QState& s, i32 t) { s.irq_t = t - 1; update_limit(s); }
QF void set_end_time(QState& s, i32 t) { s.end_t = t - 1; update_limit(s); }

// -------------------------------------------------------------- APU and DMC

QF void apu_irq_changed(QState& s) {
    i32 v = s.dmc_next_irq;
    if (s.dmc_irq_flag | s.irq_flag) v = 0;
    else if (v > s.next_irq) v = s.next_irq;
    if (v != s.earliest_irq) {
        s.earliest_irq = v;
        set_irq_time(s, v);
    }
}

QF i32 next_dmc_read_time(QState& s) {
    if (s.dmc_length == 0) return QINF;
    return s.last_dmc_time + s.dmc_delay + (s.dmc_bits_remain - 1) * s.dmc_period;
}

QF void dmc_recalc_irq(QState& s) {
    i32 irq = QINF;
    if (s.dmc_irq_enabled && s.dmc_length)
        irq = s.last_dmc_time + s.dmc_delay + ((s.dmc_length - 1) * 8 + s.dmc_bits_remain - 1) * s.dmc_period + 1;
    if (irq != s.dmc_next_irq) {
        s.dmc_next_irq = irq;
        apu_irq_changed(s);
    }
}

QF void dmc_reload(QState& s) {
    s.dmc_address = 0x4000 + s.w40xx[0x12] * 0x40;
    s.dmc_length = s.w40xx[0x13] * 0x10 + 1;
}

QF u8 code_byte(QNes& n, u32 a) {
    QState& s = *n.s;
    a &= 0xFFFF;
    if (a >= 0x8000) return n.r->prg[s.prg_off[(a >> 14) & 1] + (a & 0x3FFF)];
    if (a < 0x2000) return s.ram[a & 0x7FF];
    if (a >= 0x6000) return s.sram[a & 0x1FFF];
    return 0xF2;                 // unmapped_fill
}

QC void dmc_fill_buffer(QNes& n) {
    QState& s = *n.s;
    if (s.dmc_buf_full || !s.dmc_length) return;
    s.dmc_buf = code_byte(n, 0x8000u + s.dmc_address);
    s.c.t += 4;                  // the fetch stalls the CPU
    s.dmc_address = (s.dmc_address + 1) & 0x7FFF;
    s.dmc_buf_full = 1;
    if (--s.dmc_length == 0) {
        if (s.w40xx[0x10] & 0x40) {
            dmc_reload(s);
        } else {
            s.osc_enables &= ~0x10;
            s.dmc_irq_flag = s.dmc_irq_enabled;
            s.dmc_next_irq = QINF;
            apu_irq_changed(s);
        }
    }
}

QC void dmc_run(QNes& n, i32 time, i32 end) {
    QState& s = *n.s;
    s.dmc_silence = 1;           // no sound output is attached
    time += s.dmc_delay;
    if (time < end) {
        i32 left = s.dmc_bits_remain;
        if (!s.dmc_buf_full) {
            i32 count = (end - time + s.dmc_period - 1) / s.dmc_period;
            left = (left - 1 + 8 - (count % 8)) % 8 + 1;
            time += count * s.dmc_period;
        } else {
            i32 period = s.dmc_period;
            do {
                time += period;
                if (--left == 0) {
                    left = 8;
                    if (s.dmc_buf_full) {
                        s.dmc_bits = s.dmc_buf;
                        s.dmc_buf_full = 0;
                        dmc_fill_buffer(n);
                    }
                }
            } while (time < end);
        }
        s.dmc_bits_remain = left;
    }
    s.dmc_delay = time - end;
}

// Apu::run_until: the DMC only, when a fetch falls due
QF void apu_run_dmc(QNes& n, i32 end) {
    QState& s = *n.s;
    if (end > next_dmc_read_time(s)) {
        i32 start = s.last_dmc_time;
        s.last_dmc_time = end;
        dmc_run(n, start, end);
    }
}

QF void clock_length(QState& s, int osc, u8 halt) {
    if (s.length[osc] && !(s.w40xx[osc * 4] & halt)) s.length[osc]--;
}

// Apu::run_until_
QC void apu_run_until(QNes& n, i32 end) {
    QState& s = *n.s;
    if (end == s.last_time) return;
    if (s.last_dmc_time < end) {
        i32 start = s.last_dmc_time;
        s.last_dmc_time = end;
        dmc_run(n, start, end);
    }
    const i32 period = 7458;
    while (true) {
        i32 time = s.last_time + s.frame_delay;
        if (time > end) time = end;
        s.frame_delay -= time - s.last_time;
        s.last_time = time;
        if (time == end) break;
        s.frame_delay = period;
        int f = s.frame++;
        if (f == 0 && !(s.frame_mode & 0xC0)) {
            s.next_irq = time + period * 4 + 1;
            s.irq_flag = 1;
        }
        if (f == 0 || f == 2) {
            clock_length(s, 0, 0x20);
            clock_length(s, 1, 0x20);
            clock_length(s, 3, 0x20);
            clock_length(s, 2, 0x80);
        } else if (f == 1) {
            s.frame_delay -= 2;
        } else if (f == 3) {
            s.frame = 0;
            if (s.frame_mode & 0x80) s.frame_delay += period - 6;
        }
    }
}

QF void apu_end_frame(QNes& n, i32 end) {
    QState& s = *n.s;
    if (end > s.last_time) apu_run_until(n, end);
    s.last_time -= end;
    s.last_dmc_time -= end;
    if (s.next_irq != QINF) s.next_irq -= end;
    if (s.dmc_next_irq != QINF) s.dmc_next_irq -= end;
    if (s.earliest_irq != QINF) s.earliest_irq = imax(s.earliest_irq - end, 0);
}

QF u8 length_load(int i) {
    static const u8 t[32] = {0x0A, 0xFE, 0x14, 0x02, 0x28, 0x04, 0x50, 0x06, 0xA0, 0x08, 0x3C, 0x0A, 0x0E, 0x0C, 0x1A, 0x0E,
                             0x0C, 0x10, 0x18, 0x12, 0x30, 0x14, 0x60, 0x16, 0xC0, 0x18, 0x48, 0x1A, 0x10, 0x1C, 0x20, 0x1E};
    return t[i];
}
QF i32 dmc_period_of(int i) {
    static const u16 t[16] = {0x1ac, 0x17c, 0x154, 0x140, 0x11e, 0x0fe, 0x0e2, 0x0d6,
                              0x0be, 0x0a0, 0x08e, 0x080, 0x06a, 0x054, 0x048, 0x036};
    return t[i];
}

QC void apu_write(QNes& n, i32 time, u32 addr, u8 data) {
    QState& s = *n.s;
    apu_run_until(n, time);
    if (addr < 0x4014) {
        int osc = (addr - 0x4000) >> 2, reg = addr & 3;
        s.w40xx[addr - 0x4000] = data;
        if (osc == 4) {
            if (reg == 0) {
                s.dmc_period = dmc_period_of(data & 15);
                s.dmc_irq_enabled = (data & 0xC0) == 0x80;
                s.dmc_irq_flag &= s.dmc_irq_enabled;
                dmc_recalc_irq(s);
            }
        } else if (reg == 3 && ((s.osc_enables >> osc) & 1)) {
            s.length[osc] = length_load(data >> 3);
        }
    } else if (addr == 0x4015) {
        for (int i = 0; i < 4; i++) if (!((data >> i) & 1)) s.length[i] = 0;
        if (!(data & 0x10)) s.dmc_length = 0;
        bool recalc = s.dmc_irq_flag;
        s.dmc_irq_flag = 0;
        u8 old = s.osc_enables;
        s.osc_enables = data;
        if (!(data & 0x10)) {
            s.dmc_next_irq = QINF;
            recalc = true;
        } else if (!(old & 0x10)) {
            dmc_reload(s);
            dmc_fill_buffer(n);
            dmc_recalc_irq(s);
        }
        if (recalc) apu_irq_changed(s);
    } else if (addr == 0x4017) {
        s.frame_mode = data;
        bool en = !(data & 0x40);
        s.irq_flag &= en;
        s.next_irq = QINF;
        s.frame_delay &= 1;
        s.frame = 0;
        if (!(data & 0x80)) {
            s.frame = 1;
            s.frame_delay += 7458;
            if (en) s.next_irq = time + s.frame_delay + 7458 * 3;
        }
        apu_irq_changed(s);
    }
}

QC u8 apu_status(QNes& n, i32 time) {
    QState& s = *n.s;
    apu_run_until(n, time - 1);
    u8 v = s.dmc_irq_flag << 7 | s.irq_flag << 6;
    for (int i = 0; i < 4; i++) if (s.length[i]) v |= 1 << i;
    if (s.dmc_length) v |= 0x10;
    apu_run_until(n, time);
    if (s.irq_flag) {
        s.irq_flag = 0;
        apu_irq_changed(s);
    }
    return v;
}

// ------------------------------------------------------------ PPU: picture

QF i32 ppu_time(QState& s, i32 t) { return t * 3 + s.extra_clocks; }
QF i32 nes_time(QState& s, i32 t) { return (t - s.extra_clocks) / 3; }
QF void render_bg_until(QNes& n, i32 t) { if (t > n.s->next_bg_time) render_bg_until_(n, t); }
QF void render_until(QNes& n, i32 t) {
    QState& s = *n.s;
    if (t > s.next_sprites_time) {
        render_bg_until(n, t);
        s.next_sprites_time = nes_time(s, s.scanline_time);
    }
}

QF u8 chr_byte(QNes& n, u32 a) { return n.r->chr[(n.s->chr_off[(a >> 12) & 1] + (a & 0xFFF)) & (n.r->chr_size - 1)]; }

QF u32 run_hblank(QState& s, u32 vram, i32 count) {
    if (!(s.w2001 & 8)) return vram;
    i32 addr = (i32)(vram & 0x7BE0) + (s.vram_temp & 0x41F) + count * 0x1000;
    while (addr >= 0x8000) {
        i32 y = (addr + 0x20) & 0x3E0;
        addr = (addr - 0x8000) & ~0x3E0;
        if (y == 30 * 0x20) y = 0x800;
        addr ^= y;
    }
    return (u32)addr;
}

QF int sprite_height(QState& s) { return (s.w2000 >> 2 & 8) + 8; }

QF u32 sprite0_chr(QState& s) {
    int tile = s.spr[1] + (s.w2000 << 5 & 0x100);
    if (s.w2000 & 0x20) tile = (tile & 1) * 0x100 + (tile & 0xFE);
    return tile * 16;
}

// draw_scanlines for a screen nobody sees: the only thing left of it is
// check_sprite_hit on scanlines begin .. begin + count - 1.
QC void check_sprite_hit(QNes& n, u32 vram, i32 begin, i32 count) {
    QState& s = *n.s;
    i32 end = begin + count;
    i32 top = s.spr[0] + 1;
    i32 skip = imax(begin - top, 0);
    top += skip;
    i32 visible = end - top;
    if (visible <= 0) return;
    i32 height = sprite_height(s);
    if (visible >= height) {
        visible = height;
        s.sprite_hit_found = -1;
    }
    i32 sx = s.spr[3], start_x = 0;
    if (sx < 8 && (s.w2001 & 0x1E) != 0x1E) {
        if (sx == 0) return;
        start_x = 8 - sx;
    }
    i32 step = 1;
    if (s.spr[2] & 0x80) {
        skip += height - 1;
        step = -1;
    }
    u32 tile = sprite0_chr(s);
    u32 base = s.chr_off[(tile >> 12) & 1] + (tile & 0xFFF), mask = n.r->chr_size - 1;

    // address of the first line looked at: line 0 keeps vram's own horizontal
    // bits, the lines after it take vram_temp's
    u32 addr = vram & 0x7FFF;
    for (i32 k = 0; k < top - begin; k++) {
        addr = (addr & ~0x41Fu) | (s.vram_temp & 0x41F);
        addr += 0x1000;
        if (addr & 0x8000) {
            u32 y = (addr + 0x20) & 0x3E0;
            addr &= 0x7FFF & ~0x3E0;
            if (y == 30 * 0x20) y = 0x800;
            addr ^= y;
        }
    }
    u32 bg_bank = (s.w2000 << 8) & 0x1000;
    for (i32 k = 0; k < visible; k++, skip += step) {
        u32 o = base + (skip >> 3) * 16 + (skip & 7);
        u8 line = n.r->chr[o & mask] | n.r->chr[(o + 8) & mask];
        if (s.spr[2] & 0x40) {
            line = (line & 0xF0) >> 4 | (line & 0x0F) << 4;
            line = (line & 0xCC) >> 2 | (line & 0x33) << 2;
            line = (line & 0xAA) >> 1 | (line & 0x55) << 1;
        }
        if (line) {
            // the two background tiles under the sprite
            u32 col = sx + s.pixel_x, pix = 0;
            u32 fine = addr >> 12;
            for (u32 j = 0; j < 2; j++) {
                u32 cx = (addr & 31) + (col >> 3) + j, a = addr & 0xFE0;
                if (cx >= 32) a ^= 0x400;
                a |= cx & 31;
                u8 t = s.nt[s.nt_bank[a >> 10 & 3] * 0x400 + (a & 0x3FF)];
                u32 p = bg_bank + t * 16 + fine;
                pix = pix << 8 | chr_byte(n, p) | chr_byte(n, p + 8);
            }
            u8 bg = (u8)(pix >> (8 - (col & 7)));
            for (i32 x = start_x; x < 8; x++) {
                if ((line & bg) >> (7 - x) & 1) {
                    if (x + sx >= 255) break;
                    i32 row = (s.spr[2] & 0x80) ? height - 1 - skip : skip;
                    s.sprite_hit_found = (s.spr[0] + 1 + row) * LINE + x + sx;
                    return;
                }
            }
        }
        addr = (addr & ~0x41Fu) | (s.vram_temp & 0x41F);
        addr += 0x1000;
        if (addr & 0x8000) {
            u32 y = (addr + 0x20) & 0x3E0;
            addr &= 0x7FFF & ~0x3E0;
            if (y == 30 * 0x20) y = 0x800;
            addr ^= y;
        }
    }
}

QF void draw_background(QNes& n, i32 start, i32 count) {
    QState& s = *n.s;
    if (s.sprite_hit_found || s.spr[0] > start + count || (s.w2001 & 0x18) != 0x18) return;
    i32 y = s.spr[0] + 1;
    i32 skip = imin(count, imax(y - start, 0));
    i32 visible = imin(count - skip, sprite_height(s));
    if (visible > 0 && s.spr[0] <= start + skip + visible) check_sprite_hit(n, run_hblank(s, s.vram_addr, skip), start + skip, visible);
}

QC void render_bg_until_(QNes& n, i32 cpu_time) {
    QState& s = *n.s;
    i32 time = imin(ppu_time(s, cpu_time), LINE * 261);
    const i32 even_odd = 20 * LINE + 328;
    if (s.frame_phase <= 1) {
        if (s.frame_phase < 1) {
            s.frame_phase = 1;
            if (s.w2001 & 8) s.vram_addr = s.vram_temp;
        }
        if (time <= even_odd) {
            s.next_bg_time = nes_time(s, even_odd);
            return;
        }
        s.frame_phase = 2;
        if (!(s.w2001 & 8) || (s.frame_count & 1)) {
            if (--s.frame_length_extra < 0) {
                s.frame_length_extra = 2;
                s.frame_length++;
            }
        }
    }
    if (s.scanline_time < time) {
        i32 count = (time - s.scanline_time + LINE) / LINE;
        if (s.hblank_time < s.scanline_time) {
            s.hblank_time += LINE;
            s.vram_addr = run_hblank(s, s.vram_addr, 1);
        }
        s.scanline_time += count * LINE;
        s.hblank_time += LINE * (count - 1);
        i32 start = s.scanline_count;
        s.scanline_count += count;
        draw_background(n, start, count);
        s.vram_addr = run_hblank(s, s.vram_addr, count - 1);
    }
    i32 next = s.hblank_time;
    if (s.hblank_time < time) {
        s.hblank_time += LINE;
        s.vram_addr = run_hblank(s, s.vram_addr, 1);
        next = s.scanline_time;
    }
    s.next_bg_time = nes_time(s, next);
}

// ------------------------------------------------------------- PPU: status

QF void end_vblank(QState& s) {
    s.r2002 &= s.end_vbl_mask;
    s.end_vbl_mask = ~0;
}

QF void run_end_frame(QNes& n, i32 time) {
    QState& s = *n.s;
    if (s.frame_ended) return;
    render_bg_until(n, time);
    i32 len = s.frame_length;
    if (time >= len) {
        s.r2002 |= 0x80;
        s.frame_ended = 1;
        if (s.w2000 & 0x80) s.nmi_time = len + 2 - (s.frame_length_extra >> 1);
    }
}

#define SPR_MAX_OFFSET (2420 + 3)

// The time the ninth sprite of a line is found, or 0 (recalc_sprite_max).
QC i32 recalc_sprite_max(QState& s, i32 scanline) {
    u32 height = sprite_height(s);
    u8 hits[240];
    for (int i = 0; i < 240; i++) hits[i] = 0;
    for (int i = 0; i < 64; i++) {
        u32 top = s.spr[i * 4];
        for (u32 k = top; k < top + height && k < 240; k++) hits[k]++;
    }
    for (; scanline < 240; scanline++) {
        if (hits[scanline] < 8) continue;
        int remain = 8, i = 0;
        do {
            u32 rel = scanline - s.spr[i];
            i += 4;
            if (rel < height && !--remain) {
                int off = 0;
                while (i < 0x100) {
                    u32 r2 = scanline - s.spr[i + off];
                    i += 4;
                    off = (off + 1) & 3;
                    if (r2 < height) return scanline * LINE + i / 2;
                }
                break;
            }
        } while (i < 0x100);
    }
    return 0;
}

QC void run_sprite_max_(QState& s, i32 t) {
    end_vblank(s);
    i32 start = s.next_sprite_max_scanline;
    s.next_sprite_max_scanline = (u32)((t - SPR_MAX_OFFSET) * 577) / 0x10000u;
    if (!s.sprite_max_set_time) {
        if (!(s.w2001 & 0x18)) return;
        i32 v = recalc_sprite_max(s, start);
        s.sprite_max_set_time = QINF;
        if (v > 0) s.sprite_max_set_time = v / 3 + SPR_MAX_OFFSET;
        s.next_sprite_max_run = s.sprite_max_set_time;
    }
    if (t > s.sprite_max_set_time) {
        s.r2002 |= 0x20;
        s.next_sprite_max_run = QINF;
    }
}
QF void run_sprite_max(QState& s, i32 t) { if (t > s.next_sprite_max_run) run_sprite_max_(s, t); }
QF void invalidate_sprite_max_(QState& s) {
    s.next_sprite_max_run = SPR_MAX_OFFSET;
    s.sprite_max_set_time = 0;
}
QF void invalidate_sprite_max(QState& s, i32 t) {
    if (!(s.r2002 & 0x20)) {
        run_sprite_max(s, t);
        invalidate_sprite_max_(s);
    }
}

QC void update_sprite_hit(QNes& n, i32 cpu_time) {
    QState& s = *n.s;
    const i32 first = 21 * LINE + 339;
    i32 earliest = first + s.spr[0] * LINE + s.spr[3];
    // first_opaque_sprite_line
    {
        u32 tile = sprite0_chr(s);
        u32 o = s.chr_off[(tile >> 12) & 1] + (tile & 0xFFF), mask = n.r->chr_size - 1;
        i32 line = 0, lines = (s.w2000 & 0x20) ? 16 : 8;
        for (; line < lines; line++) {
            u32 a = o + (line >> 3) * 16 + (line & 7);
            if (n.r->chr[a & mask] | n.r->chr[(a + 8) & mask]) break;
        }
        earliest += line * LINE;
    }
    i32 time = ppu_time(s, cpu_time);
    s.next_sprite_hit_check = QINF;
    if (time < earliest) {
        s.next_sprite_hit_check = nes_time(s, earliest);
        return;
    }
    i32 need = imin(2 + (time - first - s.spr[3]) / LINE, 240);
    while (s.scanline_count < need) render_bg_until(n, imax(cpu_time, s.next_bg_time + 1));
    if (s.sprite_hit_found < 0) return;
    if (!s.sprite_hit_found) {
        s.next_sprite_hit_check = nes_time(s, first + s.spr[3] + (s.scanline_count - 1) * LINE);
    } else {
        i32 hit = first + s.sprite_hit_found - LINE;
        if (time < hit) {
            s.next_sprite_hit_check = nes_time(s, hit);
            return;
        }
        s.r2002 |= 0x40;
    }
}

QF void query_until(QNes& n, i32 t) {
    QState& s = *n.s;
    end_vblank(s);
    if (t > s.next_sprite_hit_check) update_sprite_hit(n, t);
    run_sprite_max(s, t);
}

QF void update_open_bus(QState& s, i32 t) {
    if (t >= s.decay_low) s.open_bus &= ~0x1F;
    if (t >= s.decay_high) s.open_bus &= ~0xE0;
}
QF void poke_open_bus(QState& s, i32 t, u8 data, u8 mask) {
    s.open_bus = (s.open_bus & ~mask) | (data & mask);
    if (mask & 0x1F) s.decay_low = (u16)(t + LINE * 100 / 3);
    if (mask & 0xE0) s.decay_high = (u16)(t + LINE * 100 / 3);
}

QC u8 read_2002(QNes& n, i32 t) {
    QState& s = *n.s;
    const i32 vbl_end = 2272, earliest_vbl_end = 262 * LINE / 3 - 10;
    i32 next = s.next_status_event;
    s.next_status_event = vbl_end;
    i32 extra = s.extra_clocks ? ((s.extra_clocks - 1) >> 2 & 1) : 0;
    if (t > next && t > vbl_end + extra) {
        query_until(n, t);
        s.next_status_event = imin(s.next_sprite_hit_check, s.next_sprite_max_run);
        i32 decay = s.decay_low < s.decay_high ? s.decay_low : s.decay_high;
        if (t > decay) {
            s.next_status_event = decay;
            update_open_bus(s, t);
        }
        if (t > earliest_vbl_end) {
            if (s.next_status_event > earliest_vbl_end) s.next_status_event = earliest_vbl_end;
            run_end_frame(n, t);
            if (s.extra_clocks != 1) {
                if (t == s.frame_length) s.nmi_time = QINF;
            } else if (t == s.frame_length - 1) {
                s.r2002 &= ~0x80;
                s.frame_ended = 1;
                s.nmi_time = QINF;
            }
        }
    }
    s.next_2002 = s.next_status_event - 1;
    u8 v = s.r2002;
    s.second_write = 0;
    s.r2002 = v & ~0x80;
    poke_open_bus(s, t, v, 0xE0);
    update_open_bus(s, t);
    return (v & 0xE0) | (s.open_bus & 0x1F);
}

// ---------------------------------------------------------- PPU: registers

QF u32 map_palette(u32 a) {
    if ((a & 3) == 0) a &= 0x0F;
    return a & 0x1F;
}
QF u8& nt_at(QState& s, u32 a) { return s.nt[s.nt_bank[a >> 10 & 3] * 0x400 + (a & 0x3FF)]; }

QC u8 ppu_read(QNes& n, u32 addr, i32 t) {
    QState& s = *n.s;
    switch (addr & 7) {
        case 2: return read_2002(n, t);
        case 4: {
            u8 v = s.spr[s.w2003];
            if ((s.w2003 & 3) == 2) v &= 0xE3;
            poke_open_bus(s, t, v, 0xFF);
            return v;
        }
        case 7: {
            render_bg_until(n, t);
            u32 a = s.vram_addr;
            s.vram_addr = (u16)(a + s.addr_inc);
            a &= 0x3FFF;
            u8 v = s.r2007;
            if (a < 0x2000) {
                s.r2007 = chr_byte(n, a);
            } else {
                s.r2007 = nt_at(s, a);
                if (a >= 0x3F00) v = s.palette[map_palette(a)] | (s.open_bus & 0xC0);
            }
            poke_open_bus(s, t, v, a >= 0x3F00 ? 0x3F : 0xFF);
            return v;
        }
    }
    update_open_bus(s, t);
    return s.open_bus;
}

QF i32 ppu_frame_length(QNes& n, i32 present) {
    QState& s = *n.s;
    if (s.frame_length > present) return s.frame_length;
    render_bg_until(n, s.clk);
    return s.frame_length;
}
QF i32 earliest_event(QNes& n, i32 present) {
    QState& s = *n.s;
    i32 t = ppu_frame_length(n, present);
    t = imin(t, next_dmc_read_time(s) + 1);
    return imin(t, s.nmi_time);
}
QF void event_changed(QNes& n) { set_end_time(*n.s, earliest_event(n, n.s->clk + 1)); }

QC void ppu_write(QNes& n, i32 t, u32 addr, u8 data) {
    QState& s = *n.s;
    switch (addr & 7) {
        case 0: {
            u8 changed = s.w2000 ^ data;
            if (changed & 0x28) render_until(n, t);
            else if (changed & 0x10) render_bg_until(n, t);
            else if (((data << 10) ^ s.vram_temp) & 0x0C00) render_bg_until(n, t);
            if (changed & 0x80) {
                if (t > 2272 + ((s.extra_clocks - 1) >> 2 & 1)) end_vblank(s);
                if (data & 0x80 & s.r2002) {
                    s.nmi_time = t + 2;
                    event_changed(n);
                }
                if (t >= 262 * LINE / 3 - 10) run_end_frame(n, t - 1 + (s.extra_clocks & 1));
            }
            s.vram_temp = (s.vram_temp & ~0x0C00) | (data & 3) * 0x400;
            if (changed & 0x20) invalidate_sprite_max(s, t);
            s.w2000 = data;
            s.addr_inc = data & 4 ? 32 : 1;
        } break;
        case 1: {
            u8 changed = s.w2001 ^ data;
            if (changed & 0xE1) render_until(n, t + 1);
            if (changed & 0x14) render_until(n, t + 1);
            else if (changed & 0x0A) render_bg_until(n, t + 1);
            if (!(s.w2001 & 0x18) != !(data & 0x18)) invalidate_sprite_max(s, t);
            s.w2001 = data;
            if (changed & 8) set_irq_time(s, s.earliest_irq);
        } break;
        case 3: s.w2003 = data; break;
        case 4:
            if (t > (21 * LINE + 60) / 3) {
                render_until(n, t);
                invalidate_sprite_max(s, t);
            }
            s.spr[s.w2003++] = data;
            break;
        case 5:
            render_bg_until(n, t);
            if ((s.second_write ^= 1)) {
                s.pixel_x = data & 7;
                s.vram_temp = (s.vram_temp & ~0x1F) | data >> 3;
            } else {
                s.vram_temp = (s.vram_temp & ~0x73E0) | (data << 12 & 0x7000) | (data << 2 & 0x03E0);
            }
            break;
        case 6:
            render_bg_until(n, t);
            if ((s.second_write ^= 1)) s.vram_temp = (s.vram_temp & 0xFF) | (data << 8 & 0x3F00);
            else s.vram_addr = s.vram_temp = (s.vram_temp & 0xFF00) | data;
            break;
        case 7: {
            u32 a = s.vram_addr;
            s.vram_addr = (u16)(a + s.addr_inc);
            a &= 0x3FFF;
            if (a >= 0x3F00) s.palette[map_palette(a)] = data & 0x3F;
            else if (a >= 0x2000) nt_at(s, a) = data;
            return;                              // leaves the open bus alone
        }
    }
    poke_open_bus(s, t, data, 0xFF);
}

QC void dma_sprites(QNes& n, i32 t, u32 page) {
    QState& s = *n.s;
    render_until(n, t);
    invalidate_sprite_max(s, t);
    for (u32 k = 0; k < 0x100; k++) s.spr[(s.w2003 + k) & 0xFF] = code_byte(n, page * 0x100 + k);
}

// ------------------------------------------------------------- MMC1

QF void mapper_banks(QNes& n) {
    QState& s = *n.s;
    static const u8 nt[4][4] = {{0, 0, 0, 0}, {1, 1, 1, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}};
    for (int i = 0; i < 4; i++) s.nt_bank[i] = nt[s.mreg[0] & 3][i];
    u32 cm = n.r->chr_size - 1, pm = n.r->prg_size - 1;
    if (s.mreg[0] & 0x10) {
        s.chr_off[0] = s.mreg[1] * 0x1000u & cm;
        s.chr_off[1] = s.mreg[2] * 0x1000u & cm;
    } else {
        s.chr_off[0] = (s.mreg[1] >> 1) * 0x2000u & cm;
        s.chr_off[1] = s.chr_off[0] + 0x1000;
    }
    u32 bank = (s.mreg[1] & 0x10) | (s.mreg[3] & 0x0F), b0, b1;
    if (!(s.mreg[0] & 8)) { b0 = bank & ~1u; b1 = b0 + 1; }
    else if (s.mreg[0] & 4) { b0 = bank; b1 = bank | 0x0F; }
    else { b0 = bank & ~0x0Fu; b1 = bank; }
    s.prg_off[0] = b0 * 0x4000 & pm;
    s.prg_off[1] = b1 * 0x4000 & pm;
}

QC void mapper_write(QNes& n, u32 addr, u8 data) {
    QState& s = *n.s;
    int reg;
    if (!(data & 0x80)) {
        s.mbuf |= (data & 1) << s.mbit;
        if (++s.mbit < 5) return;
        reg = addr >> 13 & 3;
        // quickerNES draws up to now before it changes the picture's banks
        if (reg == 0) render_bg_until(n, s.clk);
        if (reg < 3) render_until(n, s.clk);
        s.mreg[reg] = s.mbuf & 0x1F;
    } else {
        render_bg_until(n, s.clk);
        render_until(n, s.clk);
        s.mreg[0] |= 0x0C;
    }
    s.mbit = s.mbuf = 0;
    mapper_banks(n);
}

// ------------------------------------------------------------------- bus

// Reads of $2000-$7FFF. `quick` is cpu_read_ppu: LDA abs and BIT abs only.
QC u8 io_read(QNes& n, u32 addr, bool quick) {
    QState& s = *n.s;
    i32 t = s.c.t;
    if (addr < 0x4000) {
        if (quick && addr == 0x2002) {
            s.second_write = 0;
            return t >= s.next_2002 ? read_2002(n, t) : s.r2002;
        }
        return ppu_read(n, addr, t);
    }
    s.clk = t;
    if (addr < 0x6000) {
        if ((addr & 0xFFFE) == 0x4016) {
            s.polled = 1;
            if (s.w4016 & 1) return 0;
            u8 v = s.joy[addr & 1] & 1;
            s.joy[addr & 1] >>= 1;
            return v;
        }
        if (addr == 0x4015) return apu_status(n, t);
        return addr >> 8;
    }
    return s.sram[addr & 0x1FFF];
}

// Writes outside RAM
QC void io_write(QNes& n, u32 addr, u8 data) {
    QState& s = *n.s;
    i32 t = s.c.t;
    if (addr < 0x4000) {
        ppu_write(n, t, addr, data);
        return;
    }
    s.clk = t;
    if (addr >= 0x8000) {
        mapper_write(n, addr, data);
    } else if (addr >= 0x6000) {
        s.sram[addr & 0x1FFF] = data;
    } else if (addr == 0x4014) {
        dma_sprites(n, t, data);
        s.c.t += 513;
    } else if (addr == 0x4016) {
        if (s.w4016 & 1 & ~data) {
            s.joy[0] = s.pad_now[0];
            s.joy[1] = s.pad_now[1];
        }
        s.w4016 = data;
    } else if (addr < 0x4018) {
        apu_write(n, t, addr, data);
        if (addr == 0x4010 || (addr == 0x4015 && (data & 0x10))) {
            apu_run_dmc(n, t + 1);
            event_changed(n);
        }
    }
}

// ------------------------------------------------------------------- CPU

QF u8 fetch(QNes& n, u32 a) {
    if (a >= 0x8000) return n.r->prg[n.s->prg_off[(a >> 14) & 1] + (a & 0x3FFF)];
    return code_byte(n, a);
}
QF u8 rd(QNes& n, QCpu& c, u32 a, bool quick = false) {
    if (a < 0x2000) return n.s->ram[a & 0x7FF];
    if (a >= 0x8000) return n.r->prg[n.s->prg_off[(a >> 14) & 1] + (a & 0x3FFF)];
    n.s->c = c;
    u8 v = io_read(n, a, quick);
    c.t = n.s->c.t;
    c.limit = n.s->c.limit;
    return v;
}
QF void wr(QNes& n, QCpu& c, u32 a, u8 v) {
    if (a < 0x2000) { n.s->ram[a & 0x7FF] = v; return; }
    n.s->c = c;
    io_write(n, a, v);
    c.t = n.s->c.t;
    c.limit = n.s->c.limit;
}
QF void push(QNes& n, QCpu& c, u8 v) { n.s->ram[0x100 | c.sp--] = v; }
QF u8 pop(QNes& n, QCpu& c) { return n.s->ram[0x100 | ++c.sp]; }
QF void nz(QCpu& c, u8 v) { c.p = (c.p & ~(FN | FZ)) | (v & FN) | (v == 0 ? FZ : 0); }
QF void op_adc(QCpu& c, u8 v) {
    u32 sum = c.a + v + (c.p & FC);
    u8 r = (u8)sum;
    c.p = (c.p & ~(FC | FV | FN | FZ)) | (sum > 0xFF ? FC : 0) | ((~(c.a ^ v) & (c.a ^ r) & 0x80) ? FV : 0) | (r & FN) | (r == 0 ? FZ : 0);
    c.a = r;
}
QF void op_cmp(QCpu& c, u8 reg, u8 v) {
    u8 r = reg - v;
    c.p = (c.p & ~(FC | FN | FZ)) | (reg >= v ? FC : 0) | (r & FN) | (r == 0 ? FZ : 0);
}
QF u8 op_asl(QCpu& c, u8 v) { u8 r = v << 1; c.p = (c.p & ~FC) | (v >> 7); nz(c, r); return r; }
QF u8 op_lsr(QCpu& c, u8 v) { u8 r = v >> 1; c.p = (c.p & ~FC) | (v & 1); nz(c, r); return r; }
QF u8 op_rol(QCpu& c, u8 v) { u8 r = v << 1 | (c.p & FC); c.p = (c.p & ~FC) | (v >> 7); nz(c, r); return r; }
QF u8 op_ror(QCpu& c, u8 v) { u8 r = v >> 1 | (c.p & FC) << 7; c.p = (c.p & ~FC) | (v & 1); nz(c, r); return r; }
QF u8 op_inc(QCpu& c, u8 v) { u8 r = v + 1; nz(c, r); return r; }
QF u8 op_dec(QCpu& c, u8 v) { u8 r = v - 1; nz(c, r); return r; }

QF u8 clocks_of(u8 op) {
    static const u8 t[256] = {
        7, 6, 2, 8, 3, 3, 5, 5, 3, 2, 2, 2, 4, 4, 6, 6, 3, 5, 2, 8, 4, 4, 6, 6, 2, 4, 2, 7, 4, 4, 7, 7,
        6, 6, 2, 8, 3, 3, 5, 5, 4, 2, 2, 2, 4, 4, 6, 6, 3, 5, 2, 8, 4, 4, 6, 6, 2, 4, 2, 7, 4, 4, 7, 7,
        6, 6, 2, 8, 3, 3, 5, 5, 3, 2, 2, 2, 3, 4, 6, 6, 3, 5, 2, 8, 4, 4, 6, 6, 2, 4, 2, 7, 4, 4, 7, 7,
        6, 6, 2, 8, 3, 3, 5, 5, 4, 2, 2, 2, 5, 4, 6, 6, 3, 5, 2, 8, 4, 4, 6, 6, 2, 4, 2, 7, 4, 4, 7, 7,
        2, 6, 2, 6, 3, 3, 3, 3, 2, 2, 2, 2, 4, 4, 4, 4, 3, 6, 2, 6, 4, 4, 4, 4, 2, 5, 2, 5, 5, 5, 5, 5,
        2, 6, 2, 6, 3, 3, 3, 3, 2, 2, 2, 2, 4, 4, 4, 4, 3, 5, 2, 5, 4, 4, 4, 4, 2, 4, 2, 4, 4, 4, 4, 4,
        2, 6, 2, 8, 3, 3, 5, 5, 2, 2, 2, 2, 4, 4, 6, 6, 3, 5, 2, 8, 4, 4, 6, 6, 2, 4, 2, 7, 4, 4, 7, 7,
        2, 6, 2, 8, 3, 3, 5, 5, 2, 2, 2, 2, 4, 4, 6, 6, 3, 5, 2, 8, 4, 4, 6, 6, 2, 4, 2, 7, 4, 4, 7, 7};
    return t[op];
}

enum { RES_CYCLES = 0, RES_SEI = 1, RES_CLI = 2 };

// The I flag changed by RTI or BRK
QF void i_changed(QNes& n, QCpu& c) {
    QState& s = *n.s;
    c.limit = (s.end_t <= s.irq_t || (c.p & FI)) ? s.end_t : s.irq_t;
}
// CLI and PLP clearing I: an IRQ waits for one more instruction
QF int do_cli(QNes& n, QCpu& c) {
    QState& s = *n.s;
    if (c.t >= s.end_t) return RES_CLI;
    if (s.end_t <= s.irq_t) return 0;        // the limit is end_t already
    if (c.t >= s.irq_t) s.irq_t = c.t + 1;
    c.limit = s.irq_t;
    return 0;
}
QF int do_sei(QNes& n, QCpu& c) {
    QState& s = *n.s;
    c.limit = s.end_t;
    return c.t < s.irq_t ? 0 : RES_SEI;
}

// One instruction. Staged decoding (see multitap's core.h) keeps GPU threads
// that run different opcodes in step. Returns RES_* when the run must stop.
QF int step(QNes& n, QCpu& c) {
    static const u8 mode_tab[256] = OPTAB_MODE;
    static const u8 op_tab[256] = OPTAB_OP;
    u8* ram = n.s->ram;
    u8 opcode = fetch(n, c.pc & 0xFFFF);
    c.pc = (c.pc + 1) & 0xFFFF;
    u8 mc = mode_tab[opcode], m = mc & 15, cls = mc >> 4, o = op_tab[opcode];
    u8 t1 = fetch(n, c.pc);
    c.t += clocks_of(opcode);
    if (m >= M_IMM) c.pc = (c.pc + 1) & 0xFFFF;
    u32 addr = t1;
    u8 v = t1, r = 0;
    bool cross = false;

    if (m >= M_ZPX) {
        if (m <= M_ZPY) {
            addr = (u8)(t1 + (m == M_ZPX ? c.x : c.y));
        } else if (m == M_IZX) {
            u8 z = t1 + c.x;
            addr = ram[z] | ram[(u8)(z + 1)] << 8;
        } else {
            u32 base;
            u8 idx = 0;
            if (m >= M_IZY) {
                base = ram[t1] | ram[(u8)(t1 + 1)] << 8;
                idx = c.y;
            } else {
                base = t1 | fetch(n, c.pc) << 8;
                c.pc = (c.pc + 1) & 0xFFFF;
                if (m != M_ABS) idx = (m == M_ABX || m == M_ABXW) ? c.x : c.y;
            }
            addr = (base + idx) & 0xFFFF;
            cross = ((base ^ addr) & 0xFF00) != 0;
            bool always = m == M_ABXW || m == M_ABYW || m == M_IZYW;
            if (!always) c.t += cross;
            if (always || cross) {              // the read at the address before the carry
                u32 d = (base & 0xFF00) | (addr & 0xFF);
                // quickerNES's STA abs,X and abs,Y test the wrong bit for the carry
                if (opcode == 0x9D || opcode == 0x99) d = addr & ~0x100u;
                if (d >= 0x2000 && d < 0x8000) rd(n, c, d);
            }
        }
    }

    if (m >= M_ZP && (cls == 1 || cls == 3)) {
        if (opcode != 0x0C) v = rd(n, c, addr, opcode == 0xAD || opcode == 0x2C);
    } else if (cls == 4) v = c.a;
    if (cls == 3 && addr >= 0x2000) wr(n, c, addr, v);

    switch (o) {
        case O_ORA: c.a |= v; nz(c, c.a); break;
        case O_AND: c.a &= v; nz(c, c.a); break;
        case O_EOR: c.a ^= v; nz(c, c.a); break;
        case O_ADC: op_adc(c, v); break;
        case O_SBC: op_adc(c, (u8)~v); break;
        case O_CMP: op_cmp(c, c.a, v); break;
        case O_CPX: op_cmp(c, c.x, v); break;
        case O_CPY: op_cmp(c, c.y, v); break;
        case O_BIT: c.p = (c.p & ~(FN | FV | FZ)) | (v & (FN | FV)) | ((c.a & v) == 0 ? FZ : 0); break;
        case O_LDA: c.a = v; nz(c, v); break;
        case O_LDX: c.x = v; nz(c, v); break;
        case O_LDY: c.y = v; nz(c, v); break;
        case O_LAX: c.a = v; c.x = v; nz(c, v); break;
        case O_NOP: case O_NOPI: break;
        case O_ANC: c.a &= v; nz(c, c.a); c.p = (c.p & ~FC) | (c.a >> 7); break;
        case O_ALR: c.a = op_lsr(c, c.a & v); break;
        case O_ARR: {
            u8 t = ((c.a & v) >> 1) | (c.p & FC) << 7;
            c.a = t;
            nz(c, t);
            c.p = (c.p & ~(FC | FV)) | ((t >> 6) & 1) | ((((t >> 6) ^ (t >> 5)) & 1) ? FV : 0);
        } break;
        case O_AXS: {
            u8 t = c.a & c.x;
            c.p = (c.p & ~FC) | (t >= v ? FC : 0);
            c.x = t - v;
            nz(c, c.x);
        } break;
        case O_LAS: r = v & c.sp; c.a = r; c.x = r; c.sp = r; nz(c, r); break;
        case O_STA: r = c.a; break;
        case O_STX: r = c.x; break;
        case O_STY: r = c.y; break;
        case O_SAX: r = c.a & c.x; break;
        case O_SHY: r = c.y & ((addr >> 8) + 1); if (cross) cls = 0; break;
        case O_SHX: r = c.x & ((addr >> 8) + 1); if (cross) cls = 0; break;
        case O_TAS: c.sp = c.a & c.x;   // fall through
        case O_SHA: r = c.a & c.x & ((addr >> 8) + 1); break;
        case O_ASL: r = op_asl(c, v); break;
        case O_LSR: r = op_lsr(c, v); break;
        case O_ROL: r = op_rol(c, v); break;
        case O_ROR: r = op_ror(c, v); break;
        case O_INC: r = op_inc(c, v); break;
        case O_DEC: r = op_dec(c, v); break;
        case O_SLO: r = op_asl(c, v); c.a |= r; nz(c, c.a); break;
        case O_RLA: r = op_rol(c, v); c.a &= r; nz(c, c.a); break;
        case O_SRE: r = op_lsr(c, v); c.a ^= r; nz(c, c.a); break;
        case O_RRA: r = op_ror(c, v); op_adc(c, r); break;
        case O_DCP: r = v - 1; op_cmp(c, c.a, r); break;
        case O_ISB: r = v + 1; op_adc(c, (u8)~r); break;
        case O_INX: c.x++; nz(c, c.x); break;
        case O_INY: c.y++; nz(c, c.y); break;
        case O_DEX: c.x--; nz(c, c.x); break;
        case O_DEY: c.y--; nz(c, c.y); break;
        case O_TAX: c.x = c.a; nz(c, c.x); break;
        case O_TAY: c.y = c.a; nz(c, c.y); break;
        case O_TXA: c.a = c.x; nz(c, c.a); break;
        case O_TYA: c.a = c.y; nz(c, c.a); break;
        case O_TSX: c.x = c.sp; nz(c, c.x); break;
        case O_TXS: c.sp = c.x; break;
        case O_CLC: c.p &= ~FC; break;
        case O_SEC: c.p |= FC; break;
        case O_CLV: c.p &= ~FV; break;
        case O_CLD: c.p &= ~FD; break;
        case O_SED: c.p |= FD; break;
        case O_CLI:
            if (c.p & FI) {
                c.p &= ~FI;
                return do_cli(n, c);
            }
            break;
        case O_SEI:
            if (!(c.p & FI)) {
                c.p |= FI;
                return do_sei(n, c);
            }
            break;
        case O_PHA: push(n, c, c.a); break;
        case O_PHP: push(n, c, c.p | FB | FR); break;
        case O_PLA: c.a = pop(n, c); nz(c, c.a); break;
        case O_PLP: {
            u8 old = c.p;
            c.p = pop(n, c) & ~(FB | FR);
            if ((old ^ c.p) & FI) return (c.p & FI) ? do_sei(n, c) : do_cli(n, c);
        } break;
        case O_RTS: {
            u32 lo = pop(n, c), hi = pop(n, c);
            c.pc = ((lo | hi << 8) + 1) & 0xFFFF;
        } break;
        case O_RTI: {
            u8 old = c.p;
            c.p = pop(n, c) & ~(FB | FR);
            u32 lo = pop(n, c), hi = pop(n, c);
            c.pc = lo | hi << 8;
            if ((old ^ c.p) & FI) i_changed(n, c);
        } break;
        case O_BRK: {
            u32 pc = c.pc + 1;
            push(n, c, pc >> 8);
            push(n, c, (u8)pc);
            push(n, c, c.p | FB | FR);
            c.pc = fetch(n, 0xFFFE) | fetch(n, 0xFFFF) << 8;
            c.p |= FI;
            i_changed(n, c);
        } break;
        case O_JMP: c.pc = addr; break;
        case O_JMPI: {
            u32 lo = rd(n, c, addr), hi = rd(n, c, (addr & 0xFF00) | ((addr + 1) & 0xFF));
            c.pc = lo | hi << 8;
        } break;
        case O_JSR: {
            u32 pc = c.pc - 1;
            push(n, c, pc >> 8);
            push(n, c, (u8)pc);
            c.pc = addr;
        } break;
        case O_BR: {
            static const u8 flag[4] = {FN, FV, FC, FZ};
            bool take = ((c.p & flag[opcode >> 6]) != 0) == (((opcode >> 5) & 1) != 0);
            if (take) {
                u32 t = (c.pc + (i32)(int8_t)v) & 0xFFFF;
                if ((c.pc ^ t) & 0xFF00) c.t++;
                c.pc = t;
            } else {
                c.t--;
            }
        } break;
        default: c.pc = (c.pc - 1) & 0xFFFF; return 0;      // KIL: the same opcode again, forever
    }

    if (cls == 2 || cls == 3) wr(n, c, addr, r);
    else if (cls == 4) c.a = r;
    return 0;
}

// ------------------------------------------------------------------ frame

QF void vector_interrupt(QNes& n, u32 vec) {
    QCpu& c = n.s->c;
    push(n, c, c.pc >> 8);
    push(n, c, (u8)c.pc);
    push(n, c, c.p | FR);
    c.t += 7;
    c.p |= FI;
    c.pc = fetch(n, vec) | fetch(n, vec + 1) << 8;
}

QC i32 begin_frame(QState& s) {
    i32 stamp = s.timestamp / 3;
    s.extra_clocks = s.timestamp - stamp * 3;
    i32 frame_end = 262 * LINE - 1 - s.extra_clocks;
    s.frame_length = (frame_end + 2) / 3;
    s.frame_length_extra = s.frame_length * 3 - frame_end;
    s.nmi_time = QINF;
    if (s.w2000 & 0x80 & s.r2002) s.nmi_time = 2 - (s.extra_clocks >> 1);
    s.frame_phase = 0;
    s.scanline_count = 0;
    s.hblank_time = 21 * LINE + 252;
    s.scanline_time = 21 * LINE + 60;
    s.next_bg_time = nes_time(s, 20 * LINE + 302);
    s.next_sprites_time = 0;
    s.frame_ended = 0;
    s.end_vbl_mask = ~0xE0;
    s.next_status_event = 0;
    s.sprite_hit_found = 0;
    s.next_sprite_hit_check = 0;
    s.next_sprite_max_scanline = 0;
    invalidate_sprite_max_(s);
    s.decay_low += stamp;
    s.decay_high += stamp;
    s.addr_inc = s.w2000 & 4 ? 32 : 1;
    return stamp;
}

QC i32 ppu_end_frame(QNes& n, i32 end) {
    QState& s = *n.s;
    render_bg_until(n, end);
    render_until(n, end);
    query_until(n, end);
    run_end_frame(n, end);
    update_open_bus(s, end);
    s.decay_low -= end;
    s.decay_high -= end;
    if (s.w2001 & 8) {
        u32 a = s.vram_addr + 2;
        if ((s.vram_addr & 0xFF) >= 0xFE) a = (s.vram_addr ^ 0x400) - 0x1E;
        s.vram_addr = (u16)a;
    }
    if (s.w2001 & 0x10) s.w2003 = 0;
    return (end - s.frame_length) * 3 + s.frame_length_extra;
}

// What happens between two runs of the CPU (the loop of emulate_frame_).
// Returns false when the frame is over.
QC bool between_runs(QNes& n, int& last, int& extra) {
    QState& s = *n.s;
    s.irq_t = QINF;
    apu_run_dmc(n, s.c.t + 1);
    s.clk = s.c.t;
    i32 present = s.c.t + 1;
    if (present >= ppu_frame_length(n, present)) {
        if (s.nmi_time <= present) {
            if (!(s.w2000 & 0x80 & s.r2002)) vector_interrupt(n, 0xFFFA);
            return false;
        }
        if (extra > 2) return false;
        if (last == RES_CYCLES && (s.nmi_time >= 0x10000 || (s.w2000 & 0x80 & s.r2002))) return false;
        extra++;
    }
    if (present >= s.nmi_time) {
        s.nmi_time = QINF;
        vector_interrupt(n, 0xFFFA);
        last = RES_CYCLES;
    }
    i32 irq = s.earliest_irq;
    set_irq_time(s, irq);
    if (present >= irq && (!(s.c.p & FI) || last == RES_SEI)) {
        if (last != RES_CLI) vector_interrupt(n, 0xFFFE);
        else set_irq_time(s, present + 1);
    }
    i32 end = earliest_event(n, present);
    if (extra) end = present + 1;
    set_end_time(s, end);
    return true;
}

QF u32 rev8(u32 v) {
    v = ((v & 0xF0) >> 4) | ((v & 0x0F) << 4);
    v = ((v & 0xCC) >> 2) | ((v & 0x33) << 2);
    return ((v & 0xAA) >> 1) | ((v & 0x55) << 1);
}

// One frame: frame_start, runs of the CPU with between_runs before each, then
// frame_end. pads = pad 1 | pad 2 << 8 in multitap's order (A = $80).
QF void frame_start(QNes& n, u32 pads) {
    QState& s = *n.s;
    s.pad_now[0] = rev8(pads & 0xFF);
    s.pad_now[1] = rev8(pads >> 8 & 0xFF);
    s.polled = 0;
    s.c.t = begin_frame(s) - 1;
    s.clk = s.next_2002 = s.c.t;
}

QC void frame_end(QNes& n) {
    QState& s = *n.s;
    apu_run_until(n, s.c.t + 1);
    s.clk = s.c.t;
    apu_run_until(n, s.c.t + 1);
    i32 len = s.frame_length;
    s.timestamp = ppu_end_frame(n, s.c.t + 1);
    apu_end_frame(n, len);
    s.clk = 0;
    s.frame_count++;
}

QF void qn_frame(QNes& n, u32 pads) {
    QState& s = *n.s;
    int last = RES_CYCLES, extra = 0;
    frame_start(n, pads);
    while (between_runs(n, last, extra)) {
        QCpu c = s.c;
        last = RES_CYCLES;
        while (c.t < c.limit) {
            last = step(n, c);
            if (last) break;
        }
        s.c = c;
    }
    frame_end(n);
}

// ------------------------------------------------- quickerNES's saved state

#define QN_STATE (8 + 8 + 52 + 72 + 12 + 6 + 0x800 + 0x100 + 0x1000 + 0x2000)

QF u32 get16(const u8* p) { return p[0] | p[1] << 8; }
QF void put16(u8* p, u32 v) { p[0] = (u8)v; p[1] = (u8)(v >> 8); }

static inline void state_from_qn(QNes& n, const u8* b) {
    QState& s = *n.s;
    memset(&s, 0, sizeof s);
    s.timestamp = get16(b) / 5;
    s.frame_count = get16(b + 4) | get16(b + 6) << 16;
    b += 8;
    s.c.pc = get16(b); s.c.sp = b[2]; s.c.p = b[3]; s.c.a = b[4]; s.c.x = b[5]; s.c.y = b[6];
    b += 8;
    s.w2000 = b[0]; s.w2001 = b[1]; s.r2002 = b[2]; s.w2003 = b[3]; s.r2007 = b[4]; s.second_write = b[5];
    s.vram_addr = get16(b + 6); s.vram_temp = get16(b + 8); s.pixel_x = b[10];
    memcpy(s.palette, b + 12, 32);
    s.decay_low = get16(b + 44); s.decay_high = get16(b + 46); s.open_bus = b[48];
    b += 52;
    memcpy(s.w40xx, b, 0x14);
    s.osc_enables = b[0x14]; s.frame_mode = b[0x15];
    s.frame_delay = get16(b + 0x16); s.frame = b[0x18]; s.irq_flag = b[0x19];
    memcpy(s.waves, b + 0x1A, 28);
    // Offsets inside apu_state_t: apu_t 26, square_t 10 + 10, triangle_t 6, noise_t 8, dmc_t 12
    s.length[0] = b[26 + 5]; s.length[1] = b[36 + 5]; s.length[2] = b[46 + 2]; s.length[3] = b[52 + 5];
    const u8* d = b + 60;
    s.dmc_delay = get16(d); s.dmc_length = get16(d + 2); s.dmc_address = get16(d + 4) & 0x7FFF;
    s.dmc_buf = d[6]; s.dmc_bits_remain = d[7]; s.dmc_bits = d[8]; s.dmc_buf_full = d[9]; s.dmc_silence = d[10]; s.dmc_irq_flag = d[11];
    s.dmc_period = dmc_period_of(s.w40xx[0x10] & 15);
    s.dmc_irq_enabled = (s.w40xx[0x10] & 0xC0) == 0x80;
    i32 stamp = s.timestamp / 3;
    s.last_time = s.last_dmc_time = stamp;
    s.next_irq = s.dmc_next_irq = QINF;
    if (!(s.frame_mode & 0xC0)) s.next_irq = 1 + 7458 * 4 + stamp;
    if (s.dmc_irq_enabled && s.dmc_length)
        s.dmc_next_irq = stamp + s.dmc_delay + ((s.dmc_length - 1) * 8 + s.dmc_bits_remain - 1) * s.dmc_period + 1;
    s.earliest_irq = (s.dmc_irq_flag | s.irq_flag) ? 0 : imin(s.next_irq, s.dmc_next_irq);
    s.irq_t = QINF;
    b += 72;
    s.joy[0] = get16(b) | get16(b + 2) << 16;
    s.joy[1] = get16(b + 4) | get16(b + 6) << 16;
    s.w4016 = b[8];
    b += 12;
    memcpy(s.mreg, b, 4); s.mbit = b[4]; s.mbuf = b[5];
    b += 6;
    memcpy(s.ram, b, 0x800); b += 0x800;
    memcpy(s.spr, b, 0x100); b += 0x100;
    memcpy(s.nt, b, 0x800); b += 0x1000;
    memcpy(s.sram, b, 0x2000);
    mapper_banks(n);
}

static inline void state_to_qn(const QState& s, u8* b) {
    memset(b, 0, QN_STATE);
    put16(b, s.timestamp * 5);
    put16(b + 4, s.frame_count); put16(b + 6, s.frame_count >> 16);
    b += 8;
    put16(b, s.c.pc); b[2] = s.c.sp; b[3] = s.c.p; b[4] = s.c.a; b[5] = s.c.x; b[6] = s.c.y;
    b += 8;
    b[0] = s.w2000; b[1] = s.w2001; b[2] = s.r2002; b[3] = s.w2003; b[4] = s.r2007; b[5] = s.second_write;
    put16(b + 6, s.vram_addr); put16(b + 8, s.vram_temp); b[10] = s.pixel_x;
    memcpy(b + 12, s.palette, 32);
    put16(b + 44, s.decay_low); put16(b + 46, s.decay_high); b[48] = s.open_bus;
    b += 52;
    memcpy(b, s.w40xx, 0x14);
    b[0x14] = s.osc_enables; b[0x15] = s.frame_mode;
    put16(b + 0x16, s.frame_delay); b[0x18] = s.frame; b[0x19] = s.irq_flag;
    memcpy(b + 0x1A, s.waves, 28);
    b[26 + 5] = s.length[0]; b[36 + 5] = s.length[1]; b[46 + 2] = s.length[2]; b[52 + 5] = s.length[3];
    u8* d = b + 60;
    put16(d, s.dmc_delay); put16(d + 2, s.dmc_length); put16(d + 4, s.dmc_address | 0x8000);
    d[6] = s.dmc_buf; d[7] = s.dmc_bits_remain; d[8] = s.dmc_bits; d[9] = s.dmc_buf_full; d[10] = s.dmc_silence; d[11] = s.dmc_irq_flag;
    b += 72;
    put16(b, s.joy[0]); put16(b + 2, s.joy[0] >> 16); put16(b + 4, s.joy[1]); put16(b + 6, s.joy[1] >> 16);
    b[8] = s.w4016;
    b += 12;
    memcpy(b, s.mreg, 4); b[4] = s.mbit; b[5] = s.mbuf;
    b += 6;
    memcpy(b, s.ram, 0x800); b += 0x800;
    memcpy(b, s.spr, 0x100); b += 0x100;
    memcpy(b, s.nt, 0x800); memset(b + 0x800, 0xFF, 0x800); b += 0x1000;
    memcpy(b, s.sram, 0x2000);
}
