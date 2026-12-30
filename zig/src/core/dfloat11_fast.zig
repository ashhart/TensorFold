//! Fast zero-allocation DFloat11 decoder: 4-way gap-interleaved multi-symbol LUT, 64-bit bitbuf, and SIMD BF16.

const std = @import("std");

pub const DecodeError = error{
    BlockCount,
    GapMismatch,
    CodeLength,
    CodeDepth,
    StreamEnd,
};

pub const Input = struct {
    luts: []const u8,
    encoded_exponent: []const u8,
    sign_mantissa: []const u8,
    output_positions: []const u8,
    gaps: []const u8,
    threads_per_block: u32,
};

pub const Mode = enum { auto, single, multi };

const pointer: u8 = 240;
const thread_bits: u64 = 64;
const multi_threshold: usize = 16_384;
const lut_bits: comptime_int = 11;
const lut_extra: comptime_int = lut_bits - 8;
const lut_size: comptime_int = 1 << lut_bits;
const lut_mask: u16 = lut_size - 1;
const max_syms: comptime_int = 6;
const batch_cap: comptime_int = 512;

/// Packed u64 multi-symbol entry: bytes 0..5 hold up to 6 symbols, byte 6 holds bits, byte 7 holds count.
const MultiEntry = u64;
const SymLen = struct { sym: u8, len: u8 };

/// Decodes a validated DFloat11 group into `out` (2 * N little-endian BF16 bytes).
pub fn decodeChecked(g: Input, out: []u8) DecodeError!void {
    return decodeWithMode(g, out, .auto);
}

/// Decodes a validated group using the requested LUT strategy (used directly by parity tests).
pub fn decodeWithMode(g: Input, out: []u8, mode: Mode) DecodeError!void {
    const k = g.luts.len / 256 - 1;
    const lengths = g.luts[256 * k ..][0..256];
    const blocks = g.output_positions.len / 4 - 1;
    const use_multi = switch (mode) {
        .auto => g.sign_mantissa.len >= multi_threshold,
        .single => false,
        .multi => true,
    };
    var single: [256]u16 = undefined;
    buildSingleLut(g.luts[0..256], lengths, &single);
    if (use_multi) {
        var multi: [lut_size]MultiEntry = undefined;
        buildMultiLut(g.luts, k, lengths, &single, &multi);
        for (0..blocks) |b| try decodeBlock(true, g, lengths, &single, &multi, b, blocks, out);
    } else {
        for (0..blocks) |b| try decodeBlock(false, g, lengths, &single, undefined, b, blocks, out);
    }
}

fn buildSingleLut(t0: []const u8, lengths: []const u8, single: *[256]u16) void {
    for (0..256) |b| {
        const e = t0[b];
        if (e < pointer) {
            const len = lengths[e];
            if (len >= 1 and len <= 8) {
                single[b] = @as(u16, e) | (@as(u16, len) << 8);
                continue;
            }
        }
        single[b] = 0;
    }
}

/// Builds a prefix-exact multi-symbol LUT without assuming `luts` is canonical or uncorrupted.
fn buildMultiLut(
    luts: []const u8,
    k: usize,
    lengths: []const u8,
    single: *const [256]u16,
    multi: *[lut_size]MultiEntry,
) void {
    var lvl: [8][128]u16 = undefined;
    for (0..128) |p| {
        const a = single[2 * p];
        const b = single[2 * p + 1];
        lvl[7][p] = if (a != 0 and a == b and (a >> 8) <= 7) a else 0;
    }
    var r: usize = 6;
    while (r >= 1) : (r -= 1) {
        const half = @as(usize, 1) << @intCast(r);
        for (0..half) |p| {
            const a = lvl[r + 1][2 * p];
            const b = lvl[r + 1][2 * p + 1];
            lvl[r][p] = if (a != 0 and a == b and (a >> 8) <= r) a else 0;
        }
    }

    const extra_count: usize = 1 << lut_extra;
    const child_span: usize = 1 << (8 - lut_extra);
    var t1_fast: [17][extra_count]u16 = @splat(@splat(0));
    var seen_child: [17]bool = @splat(false);
    for (luts[0..256]) |e| {
        if (e < pointer) continue;
        const c = 256 - @as(usize, e);
        if (c >= k or seen_child[c]) continue;
        seen_child[c] = true;
        const table = luts[256 * c ..][0..256];
        for (0..extra_count) |hi| {
            const slice = table[hi * child_span ..][0..child_span];
            const first = slice[0];
            if (first >= pointer) continue;
            const len = lengths[first];
            if (len < 9 or len > lut_bits) continue;
            var uniform = true;
            for (slice[1..]) |v| {
                if (v != first) {
                    uniform = false;
                    break;
                }
            }
            if (uniform) t1_fast[c][hi] = @as(u16, first) | (@as(u16, len) << 8);
        }
    }

    for (0..256) |b0| {
        const base = b0 << lut_extra;
        const hit0 = single[b0];
        if (hit0 != 0) {
            const sym0: u64 = @as(u8, @truncate(hit0));
            const len0: u8 = @truncate(hit0 >> 8);
            const rem0: u5 = lut_bits - @as(u5, @intCast(len0));
            for (0..extra_count) |lo| {
                const w: u16 = @intCast(base | lo);
                multi[w] = packRemaining(single, &lvl, sym0, len0, 1, (w << @intCast(len0)) & lut_mask, rem0);
            }
            continue;
        }
        const e0 = luts[b0];
        if (e0 >= pointer) {
            const c = 256 - @as(usize, e0);
            if (c < k) {
                for (0..extra_count) |lo| {
                    const hit1 = t1_fast[c][lo];
                    if (hit1 == 0) {
                        multi[base | lo] = 0;
                        continue;
                    }
                    const sym0: u64 = @as(u8, @truncate(hit1));
                    const len0: u8 = @truncate(hit1 >> 8);
                    const rem0: u5 = lut_bits - @as(u5, @intCast(len0));
                    const w: u16 = @intCast(base | lo);
                    multi[w] = packRemaining(single, &lvl, sym0, len0, 1, (w << @intCast(len0)) & lut_mask, rem0);
                }
                continue;
            }
        }
        @memset(multi[base..][0..extra_count], 0);
    }
}

inline fn packRemaining(
    single: *const [256]u16,
    lvl: *const [8][128]u16,
    syms_in: u64,
    bits_in: u8,
    cnt_in: u8,
    cur_in: u16,
    rem_in: u5,
) MultiEntry {
    var syms = syms_in;
    var bits = bits_in;
    var cnt = cnt_in;
    var cur = cur_in;
    var rem = rem_in;
    while (rem > 0 and cnt < max_syms) {
        const hit: u16 = if (rem >= 8)
            single[cur >> (lut_bits - 8)]
        else
            lvl[rem][cur >> @intCast(lut_bits - @as(u5, rem))];
        if (hit == 0) break;
        const len: u8 = @truncate(hit >> 8);
        const sym: u64 = @as(u8, @truncate(hit));
        syms |= sym << @as(u6, @intCast(cnt * 8));
        cnt += 1;
        bits += len;
        rem -= @intCast(len);
        cur = (cur << @intCast(len)) & lut_mask;
    }
    return syms | (@as(u64, bits) << 48) | (@as(u64, cnt) << 56);
}

inline fn position(p: []const u8, b: usize) u32 {
    return std.mem.readInt(u32, p[4 * b ..][0..4], .little);
}

inline fn gap(gaps: []const u8, j: u64) u64 {
    const bit = 5 * j;
    const q: usize = @intCast(bit >> 3);
    const pair: u16 = if (q + 1 < gaps.len)
        std.mem.readInt(u16, gaps[q..][0..2], .big)
    else
        @as(u16, if (q < gaps.len) gaps[q] else 0) << 8;
    return (pair >> @intCast(11 - (bit & 7))) & 31;
}

inline fn byteAt(s: []const u8, bit: u64) u8 {
    const q = bit >> 3;
    const hi: u16 = if (q < s.len) s[@intCast(q)] else 0;
    const lo: u16 = if (q + 1 < s.len) s[@intCast(q + 1)] else 0;
    return @truncate((hi << 8 | lo) >> @intCast(8 - (bit & 7)));
}

inline fn loadWord(s: []const u8, pos: u64) u64 {
    const byte_idx: usize = @intCast(pos >> 3);
    const bit_off: u6 = @intCast(pos & 7);
    return std.mem.readInt(u64, s[byte_idx..][0..8], .big) << bit_off;
}

/// Assembles little-endian BF16 from separated exponent and sign-mantissa byte runs via 16- and 8-lane SIMD.
inline fn assembleBf16(exps: []const u8, sm: []const u8, out: []u8) void {
    const n = exps.len;
    var j: usize = 0;
    const V16 = @Vector(16, u8);
    const S16 = @Vector(16, u3);
    const lo16 = @Vector(16, i32){ 0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8 };
    const hi16 = @Vector(16, i32){ 8, -9, 9, -10, 10, -11, 11, -12, 12, -13, 13, -14, 14, -15, 15, -16 };
    while (j + 16 <= n) : (j += 16) {
        const e: V16 = exps[j..][0..16].*;
        const s: V16 = sm[j..][0..16].*;
        const lo: V16 = (e << @as(S16, @splat(7))) | (s & @as(V16, @splat(0x7f)));
        const hi: V16 = (s & @as(V16, @splat(0x80))) | (e >> @as(S16, @splat(1)));
        out[2 * j ..][0..16].* = @shuffle(u8, lo, hi, lo16);
        out[2 * j + 16 ..][0..16].* = @shuffle(u8, lo, hi, hi16);
    }
    if (j + 8 <= n) {
        const V8 = @Vector(8, u8);
        const S8 = @Vector(8, u3);
        const idx8 = @Vector(16, i32){ 0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8 };
        const e: V8 = exps[j..][0..8].*;
        const s: V8 = sm[j..][0..8].*;
        const lo: V8 = (e << @as(S8, @splat(7))) | (s & @as(V8, @splat(0x7f)));
        const hi: V8 = (s & @as(V8, @splat(0x80))) | (e >> @as(S8, @splat(1)));
        out[2 * j ..][0..16].* = @shuffle(u8, lo, hi, idx8);
        j += 8;
    }
    while (j < n) : (j += 1) {
        const e = exps[j];
        const s = sm[j];
        out[2 * j] = (e << 7) | (s & 0x7f);
        out[2 * j + 1] = (s & 0x80) | (e >> 1);
    }
}

inline fn decodeMultiTableFromWord(luts: []const u8, lengths: []const u8, word: u64) DecodeError!SymLen {
    var e: u8 = luts[@intCast(word >> 56)];
    var d: u64 = 1;
    var shift: u6 = 48;
    while (e >= pointer) : (d += 1) {
        const b: u8 = @truncate(word >> shift);
        e = luts[256 * (256 - @as(usize, e)) + b];
        shift -%= 8;
    }
    const len = lengths[e];
    if (len == 0) return error.CodeLength;
    if ((@as(u64, len) + 7) / 8 != d) return error.CodeDepth;
    return .{ .sym = e, .len = len };
}

fn decodeSlowSymbol(
    luts: []const u8,
    lengths: []const u8,
    single: *const [256]u16,
    s: []const u8,
    pos: u64,
    safe_s_bits: u64,
) DecodeError!SymLen {
    if (pos < safe_s_bits) {
        const word = loadWord(s, pos);
        const hit = single[@intCast(word >> 56)];
        if (hit != 0) return .{ .sym = @truncate(hit), .len = @truncate(hit >> 8) };
        return decodeMultiTableFromWord(luts, lengths, word);
    }
    const b0 = byteAt(s, pos);
    const hit = single[b0];
    if (hit != 0) return .{ .sym = @truncate(hit), .len = @truncate(hit >> 8) };
    var e = luts[b0];
    var d: u64 = 1;
    while (e >= pointer) : (d += 1) e = luts[256 * (256 - @as(usize, e)) + byteAt(s, pos + 8 * d)];
    const len = lengths[e];
    if (len == 0) return error.CodeLength;
    if ((@as(u64, len) + 7) / 8 != d) return error.CodeDepth;
    return .{ .sym = e, .len = len };
}

/// Decodes four consecutive 64-bit threads in lockstep with zero Phase-1 refills; returns null on any mismatch/error.
fn decode4Threads(
    comptime use_multi: bool,
    g: Input,
    lengths: []const u8,
    single: *const [256]u16,
    multi: if (use_multi) *const [lut_size]MultiEntry else void,
    thread: u64,
    pos: u64,
    buf: *[4][72]u8,
    cnts: *[4]usize,
) ?u64 {
    const s = g.encoded_exponent;
    const lim = [4]u64{ (thread + 1) * 64, (thread + 2) * 64, (thread + 3) * 64, (thread + 4) * 64 };
    const want = [4]u64{
        lim[0] + gap(g.gaps, thread + 1),
        lim[1] + gap(g.gaps, thread + 2),
        lim[2] + gap(g.gaps, thread + 3),
        lim[3] + gap(g.gaps, thread + 4),
    };
    const start = [4]u64{ pos, want[0], want[1], want[2] };
    // Initial 64-bit load covers all bits through lim[m] + (g_m & ~7) >= lim[m], so Phase 1 needs no refills.
    var bb: [4]u64 = undefined;
    var rem: [4]u64 = undefined;
    inline for (0..4) |m| {
        bb[m] = loadWord(s, start[m]);
        rem[m] = lim[m] - start[m];
    }
    cnts.* = .{ 0, 0, 0, 0 };

    if (use_multi) {
        while (rem[0] >= lut_bits and rem[1] >= lut_bits and rem[2] >= lut_bits and rem[3] >= lut_bits) {
            var r: [4]MultiEntry = undefined;
            inline for (0..4) |m| r[m] = multi[@intCast(bb[m] >> (64 - lut_bits))];
            var c: [4]u8 = undefined;
            inline for (0..4) |m| c[m] = @truncate(r[m] >> 56);
            if ((c[0] == 0) or (c[1] == 0) or (c[2] == 0) or (c[3] == 0)) break;
            inline for (0..4) |m| {
                const b_len: u8 = @truncate(r[m] >> 48);
                std.mem.writeInt(u64, buf[m][cnts[m]..][0..8], r[m], .little);
                cnts[m] += c[m];
                rem[m] -= b_len;
                bb[m] <<= @intCast(b_len);
            }
        }
    } else {
        while (rem[0] >= 8 and rem[1] >= 8 and rem[2] >= 8 and rem[3] >= 8) {
            var h: [4]u16 = undefined;
            inline for (0..4) |m| h[m] = single[@intCast(bb[m] >> 56)];
            if ((h[0] == 0) or (h[1] == 0) or (h[2] == 0) or (h[3] == 0)) break;
            inline for (0..4) |m| {
                const len: u8 = @truncate(h[m] >> 8);
                buf[m][cnts[m]] = @truncate(h[m]);
                cnts[m] += 1;
                rem[m] -= len;
                bb[m] <<= @intCast(len);
            }
        }
    }

    inline for (0..4) |m| {
        var p_m = lim[m] - rem[m];
        if (p_m < lim[m]) {
            var w_m = loadWord(s, p_m);
            var av_m: u64 = 64 - (p_m & 7);
            while (p_m < lim[m]) {
                if (use_multi and p_m + lut_bits <= lim[m]) {
                    if (av_m < lut_bits) {
                        w_m = loadWord(s, p_m);
                        av_m = 64 - (p_m & 7);
                    }
                    const raw = multi[@intCast(w_m >> (64 - lut_bits))];
                    const c: u8 = @truncate(raw >> 56);
                    if (c != 0) {
                        const b_len: u8 = @truncate(raw >> 48);
                        std.mem.writeInt(u64, buf[m][cnts[m]..][0..8], raw, .little);
                        cnts[m] += c;
                        p_m += b_len;
                        w_m <<= @intCast(b_len);
                        av_m -= b_len;
                        continue;
                    }
                }
                if (av_m < 8) {
                    w_m = loadWord(s, p_m);
                    av_m = 64 - (p_m & 7);
                }
                const hit = single[@intCast(w_m >> 56)];
                if (hit != 0) {
                    const len: u8 = @truncate(hit >> 8);
                    buf[m][cnts[m]] = @truncate(hit);
                    cnts[m] += 1;
                    p_m += len;
                    w_m <<= @intCast(len);
                    av_m -= len;
                } else {
                    if (av_m < 32) {
                        w_m = loadWord(s, p_m);
                        av_m = 64 - (p_m & 7);
                    }
                    const sl = decodeMultiTableFromWord(g.luts, lengths, w_m) catch return null;
                    buf[m][cnts[m]] = sl.sym;
                    cnts[m] += 1;
                    p_m += sl.len;
                    w_m <<= @intCast(sl.len);
                    av_m -= sl.len;
                }
            }
        }
        if (p_m != want[m]) return null;
    }
    return want[3];
}

fn decodeBlock(
    comptime use_multi: bool,
    g: Input,
    lengths: []const u8,
    single: *const [256]u16,
    multi: if (use_multi) *const [lut_size]MultiEntry else void,
    b: usize,
    blocks: usize,
    out: []u8,
) DecodeError!void {
    const s = g.encoded_exponent;
    const s_bits: u64 = 8 * @as(u64, s.len);
    const safe_s_bits: u64 = if (s.len >= 8) (@as(u64, s.len - 7) << 3) else 0;
    const n = g.sign_mantissa.len;
    const last = b + 1 == blocks;
    const first: u64 = @as(u64, b) * @as(u64, g.threads_per_block);
    const block_end_thread: u64 = first + g.threads_per_block;
    const end: u64 = block_end_thread * thread_bits;
    const stop: usize = position(g.output_positions, b + 1);
    var i: usize = position(g.output_positions, b);
    if (b == 0 and gap(g.gaps, 0) != 0) return error.GapMismatch;
    var pos: u64 = first * thread_bits + gap(g.gaps, first);
    var thread: u64 = first;
    var lane_buf: [4][72]u8 = undefined;
    var lane_cnts: [4]usize = undefined;
    var exps: [batch_cap]u8 = undefined;
    var staged: usize = 0;

    const fast_end_thread = if (last) block_end_thread -| 1 else block_end_thread;
    const commit_limit = if (stop < n) stop else stop -| 1;
    while (thread + 4 <= fast_end_thread and (thread + 4) * 64 + 32 <= safe_s_bits and i + staged < commit_limit) {
        const next_pos = decode4Threads(use_multi, g, lengths, single, multi, thread, pos, &lane_buf, &lane_cnts) orelse break;
        const total = lane_cnts[0] + lane_cnts[1] + lane_cnts[2] + lane_cnts[3];
        if (i + staged + total > commit_limit) break;
        inline for (0..4) |m| {
            @memcpy(exps[staged..][0..lane_cnts[m]], lane_buf[m][0..lane_cnts[m]]);
            staged += lane_cnts[m];
        }
        thread += 4;
        pos = next_pos;
        if (staged + 256 > batch_cap) {
            assembleBf16(exps[0..staged], g.sign_mantissa[i..][0..staged], out[2 * i ..][0 .. 2 * staged]);
            i += staged;
            staged = 0;
        }
    }
    if (staged > 0) {
        assembleBf16(exps[0..staged], g.sign_mantissa[i..][0..staged], out[2 * i ..][0 .. 2 * staged]);
        i += staged;
    }

    while (pos < end) {
        if (i == stop) {
            if (last) break;
            return error.BlockCount;
        }
        const at = pos >> 6;
        if (at != thread) {
            if (pos - (at << 6) != gap(g.gaps, at)) return error.GapMismatch;
            thread = at;
        }
        const sl = try decodeSlowSymbol(g.luts, lengths, single, s, pos, safe_s_bits);
        const sm = g.sign_mantissa[i];
        out[2 * i] = (sl.sym << 7) | (sm & 0x7f);
        out[2 * i + 1] = (sm & 0x80) | (sl.sym >> 1);
        pos += sl.len;
        i += 1;
        if (i == n and (pos > s_bits or pos + 8 <= s_bits)) return error.StreamEnd;
    }
    if (i != stop) return error.BlockCount;
    if (!last and pos != end + gap(g.gaps, first + g.threads_per_block)) return error.GapMismatch;
}
