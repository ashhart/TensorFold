//! Independent FITQ 2.0 file-tile and FP32 execution mirror matching fitq2_kernels.metal rounding order.
const std = @import("std");
const plan = @import("fitq2_plan.zig");

const k0 = [_]u32{ 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 };
const k1 = [_]u32{ 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 };

const tile_words = [_]usize{ 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48 };
const coarse_words = [_]usize{ 4, 6, 8, 10, 12, 14, 16, 20, 16, 12, 16, 20, 16, 12, 16 };
const step_bits = [_]usize{ 8, 12, 8, 10, 12, 7, 8, 10, 8, 6, 8, 10, 8, 6, 8 };
const fine_bits = [_]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 2, 2, 3, 4, 4 };
const coarse_scale = [_]u32{ 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4, 3, 3 };
const fine_delta = [_]u32{ 0, 0, 0, 0, 0, 0, 0, 0, 8, 4, 4, 4, 7, 4, 4 };

pub const centres = [_]f32{
    1.5,  1.0,  7.5,  15.0, 15.0,  15.0, 22.5,  22.5,
    19.0, 21.0, 28.5, 28.5, 114.5, 97.5, 120.0, 128.0,
};

fn readU32(bytes: []const u8, word_idx: usize) u32 {
    return std.mem.readInt(u32, bytes[word_idx * 4 ..][0..4], .little);
}

fn readF32(bytes: []const u8, elem_idx: usize) f32 {
    return @bitCast(readU32(bytes, elem_idx));
}

fn readU16(bytes: []const u8, elem_idx: usize) u16 {
    return std.mem.readInt(u16, bytes[elem_idx * 2 ..][0..2], .little);
}

fn nibSum(u: u32) u32 {
    return (u & 0x0F0F0F0F) +% ((u >> 4) & 0x0F0F0F0F);
}

fn store4(dst: []u8, w: u32) void {
    dst[0] = @truncate(w);
    dst[1] = @truncate(w >> 8);
    dst[2] = @truncate(w >> 16);
    dst[3] = @truncate(w >> 24);
}

/// Bit-by-bit MSB-first circular window ending at bit `end` inside `wc` little-endian U32 words.
fn window(tile: []const u8, wc: usize, end: usize, bits: usize) u32 {
    const nbits = wc * 32;
    var x: u32 = 0;
    for (0..bits) |i| {
        const b = (end + nbits - bits + i) % nbits;
        const w = readU32(tile, b / 32);
        x = (x << 1) | ((w >> @as(u5, @intCast(31 - (b % 32)))) & 1);
    }
    return x;
}

/// Unpacks 4 per-lane fine refinement values (one per byte) for step `t` from the tile's fine words.
fn finePack(fine: []const u8, t: usize, fb: u8) u32 {
    var out: u32 = 0;
    for (0..4) |lane| {
        const shift: u5 = @intCast(8 * lane);
        const raw: u32 = switch (fb) {
            1 => (readU32(fine, t / 8) >> @as(u5, @intCast(8 * lane + (t % 8)))) & 1,
            2 => (readU32(fine, t / 4) >> @as(u5, @intCast(8 * lane + 2 * (t % 4)))) & 3,
            4 => (readU32(fine, t / 2) >> @as(u5, @intCast(8 * lane + 4 * (t % 2)))) & 15,
            3 => blk: {
                const j = 3 * (t / 8);
                const a = (readU32(fine, j) >> shift) & 255;
                const d = (readU32(fine, j + 1) >> shift) & 255;
                const e = (readU32(fine, j + 2) >> shift) & 255;
                break :blk switch (t % 8) {
                    0 => a & 7,
                    1 => (a >> 3) & 7,
                    2 => d & 7,
                    3 => (d >> 3) & 7,
                    4 => e & 7,
                    5 => (e >> 3) & 7,
                    6 => ((a >> 6) & 3) | ((d >> 4) & 4),
                    else => ((d >> 7) & 1) | ((e >> 5) & 6),
                };
            },
            else => unreachable,
        };
        out |= raw << shift;
    }
    return out;
}

/// Decodes 16 consecutive input weights (`rk = 0..15`) for matrix row `row` and input tile `tk`.
pub fn decodeRow16(weights: []const u8, desc: plan.Desc, tk: usize, row: usize) [16]u8 {
    var q16: [16]u8 = undefined;
    if (desc.code == plan.plain8_code) {
        const off = @as(usize, @intCast(desc.payload_off)) + row * desc.k + tk * 16;
        @memcpy(&q16, weights[off..][0..16]);
        return q16;
    }
    const c: usize = desc.code;
    const w = tile_words[c];
    const wc = coarse_words[c];
    const ks = step_bits[c];
    const tn = @as(usize, desc.n) / 16;
    const tile_off = @as(usize, @intCast(desc.payload_off)) + (tk * tn + (row / 16)) * w * 4;
    const tile = weights[tile_off..][0 .. w * 4];
    const rn = row % 16;

    if (c <= 1) {
        const t = rn;
        const a = window(tile, wc, (t + 1) * ks, 32) *% k0[t % 4];
        const u = if (c == 0) a else (a -% ((a >> 1) & 0x55555555));
        for (0..4) |q| store4(q16[4 * q ..][0..4], (u >> @as(u5, @intCast(2 * q))) & 0x03030303);
        return q16;
    }
    if (c <= 4) {
        for (0..2) |s| {
            const t = 2 * rn + s;
            const x = window(tile, wc, (t + 1) * ks, 32);
            const a = x *% k0[t % 4];
            const w0 = if (c == 2) (a & 0x0F0F0F0F) else nibSum(a);
            const w1 = if (c == 2) ((a >> 4) & 0x0F0F0F0F) else nibSum(x *% k1[t % 4]);
            store4(q16[8 * s ..][0..4], w0);
            store4(q16[8 * s + 4 ..][0..4], w1);
        }
        return q16;
    }

    const fb = fine_bits[c];
    const sc = coarse_scale[c];
    const delta = fine_delta[c];
    const win_bits: usize = if (c == 9 or c == 13) 24 else 32;
    const is_q2 = (c == 5 or c == 8 or c == 9);
    const fine = tile[wc * 4 ..];
    for (0..4) |s| {
        const t = 4 * rn + s;
        const x = window(tile, wc, (t + 1) * ks, win_bits);
        var cv = nibSum(x *% k0[t % 4]);
        if (!is_q2) {
            const b = x *% k1[t % 4];
            cv +%= if (c == 14) nibSum(b) else (b & 0x0F0F0F0F);
        }
        const word = if (fb != 0) (sc *% cv +% delta *% finePack(fine, t, fb)) else cv;
        store4(q16[4 * s ..][0..4], word);
    }
    return q16;
}

pub fn integer(weights: []const u8, desc: plan.Desc, row: usize, col: usize) u8 {
    return decodeRow16(weights, desc, col / 16, row)[col % 16];
}

pub fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

pub fn bf16(f: f32) u16 {
    const u: u32 = @bitCast(f);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

pub fn sign(bits: []const u8, i: usize) u32 {
    return (readU32(bits, i / 32) >> @as(u5, @intCast(i % 32))) & 1;
}

pub fn neg(x: f32, s: u32) f32 {
    return @bitCast(@as(u32, @bitCast(x)) ^ (s << 31));
}

pub fn root(b: usize) f32 {
    return switch (b) {
        128 => @bitCast(@as(u32, 0x413504F3)),
        256 => 16.0,
        512 => @bitCast(@as(u32, 0x41B504F3)),
        else => 1.0,
    };
}

/// Exact `tf_fitq2_scale`: `(acc * unit) * s_row` for trellis codes `0..14`, `acc * s_row` for `plain8`.
pub fn scale(acc: f32, code: u32, unit: f32, s_row: f32) f32 {
    @setFloatMode(.strict);
    if (code == plan.plain8_code) return acc * s_row;
    const scaled: f32 = acc * unit;
    return scaled * s_row;
}

/// Ascending Sylvester FWHT stages in strict FP32, matching `tf_fitq2_fwht`.
pub fn fwht(x: []f32, block: usize) void {
    @setFloatMode(.strict);
    var h: usize = 1;
    while (h < block) : (h <<= 1) {
        for (0..block / 2) |p| {
            const j = 2 * h * (p / h) + (p % h);
            const a = x[j];
            const c = x[j + h];
            x[j] = a + c;
            x[j + h] = a - c;
        }
    }
}

/// Blockwise sign flip + ascending Sylvester FWHT + division by rounded FP32 root.
pub fn rotate(x: []f32, block: usize, signs: []const u8, after: bool) void {
    @setFloatMode(.strict);
    std.debug.assert(block == 1 or block == 128 or block == 256 or block == 512);
    std.debug.assert(x.len % block == 0);
    if (block == 1) return;
    if (!after) {
        for (x, 0..) |*v, i| v.* = neg(v.*, sign(signs, i));
    }
    var base: usize = 0;
    while (base < x.len) : (base += block) fwht(x[base..][0..block], block);
    const rt = root(block);
    for (x, 0..) |*v, i| {
        v.* = v.* / rt;
        if (after) v.* = neg(v.*, sign(signs, i));
    }
}

/// 1. Exact mirror of `tf_metal_fitq2_dequant` for all 16 codes (`0..15`).
pub fn dequant(weights: []const u8, desc: plan.Desc, q_out: []u8, w_out: []f32) void {
    @setFloatMode(.strict);
    const n: usize = desc.n;
    const k: usize = desc.k;
    const centre = centres[desc.code];
    const s_row_bytes = weights[@intCast(desc.s_row_off)..];
    for (0..n) |r| {
        const sr = readF32(s_row_bytes, r);
        for (0..k / 16) |tk| {
            const q16 = decodeRow16(weights, desc, tk, r);
            const row_off = r * k + tk * 16;
            for (0..16) |rk| {
                const q = q16[rk];
                q_out[row_off + rk] = q;
                w_out[row_off + rk] = scale(@as(f32, @floatFromInt(q)) - centre, desc.code, desc.unit, sr);
            }
        }
    }
}

/// 2. Exact mirror of `tf_metal_fitq2_rot_in_bf16`.
pub fn rotInBf16(x_bf16: []const u16, signs_u32: []const u8, call: plan.RotCall, y_f32: []f32) void {
    @setFloatMode(.strict);
    const k: usize = call.k;
    const stride: usize = call.x_stride;
    for (0..call.tokens) |tok| {
        const dst = y_f32[tok * k ..][0..k];
        const src = x_bf16[tok * stride ..][0..k];
        for (dst, src) |*v, h| v.* = bf16ToF32(h);
        rotate(dst, call.rot_in, signs_u32, false);
    }
}

fn projectRow(
    weights: []const u8,
    desc: plan.Desc,
    x_buf: []const u8,
    x_elem_off: usize,
    y_row: []u16,
    scratch: []f32,
) void {
    @setFloatMode(.strict);
    const n: usize = desc.n;
    const k: usize = desc.k;
    const centre = centres[desc.code];
    const x_rot = scratch[0..k];
    const out_f = scratch[k..][0..n];
    const pre_rot = (desc.flags & plan.flag_input_rotated) != 0;

    if (pre_rot) {
        for (x_rot, 0..) |*v, j| v.* = readF32(x_buf, x_elem_off + j);
    } else {
        for (x_rot, 0..) |*v, j| v.* = bf16ToF32(readU16(x_buf, x_elem_off + j));
        if (desc.rot_in > 1) rotate(x_rot, desc.rot_in, weights[@intCast(desc.sign_in_off)..], false);
    }

    const s_row_bytes = weights[@intCast(desc.s_row_off)..];
    for (0..n) |row| {
        var sum: f32 = 0.0;
        for (0..k / 16) |tk| {
            const q16 = decodeRow16(weights, desc, tk, row);
            const xp = x_rot[tk * 16 ..][0..16];
            for (0..16) |rk| {
                const w: f32 = @as(f32, @floatFromInt(q16[rk])) - centre;
                const prod: f32 = w * xp[rk];
                sum = sum + prod;
            }
        }
        out_f[row] = scale(sum, desc.code, desc.unit, readF32(s_row_bytes, row));
    }

    if (desc.rot_out > 1) rotate(out_f, desc.rot_out, weights[@intCast(desc.sign_out_off)..], true);
    for (y_row[0..n], out_f) |*dst, v| dst.* = bf16(v);
}

/// 3. Exact mirror of `tf_metal_fitq2_dense_bf16` (inline BF16 or pre-rotated FP32); scratch needs `K + N` floats.
pub fn denseBf16(
    weights: []const u8,
    descs: []const plan.Desc,
    x_buf: []const u8,
    call: plan.Call,
    y_bf16: []u16,
    scratch: []f32,
) void {
    const desc = descs[call.desc_base];
    const n: usize = desc.n;
    const xs: usize = call.x_stride;
    const ys: usize = call.y_stride;
    for (0..call.tokens) |tok| {
        projectRow(weights, desc, x_buf, tok * xs, y_bf16[tok * ys ..][0..n], scratch);
    }
}

/// 4. Exact mirror of `tf_metal_fitq2_moe_bf16`; scratch needs `K + N` floats.
pub fn moeBf16(
    weights: []const u8,
    descs: []const plan.Desc,
    x_buf: []const u8,
    routes: []const u32,
    call: plan.Call,
    y_bf16: []u16,
    scratch: []f32,
) void {
    const d0 = descs[call.desc_base];
    const n: usize = d0.n;
    const xs: usize = call.x_stride;
    const ys: usize = call.y_stride;
    for (0..call.tokens) |tok| {
        for (0..call.topk) |slot| {
            const out_row = tok * call.topk + slot;
            const y_row = y_bf16[out_row * ys ..][0..n];
            const e = routes[out_row];
            if (e == plan.inactive_route or e >= call.num_experts) {
                @memset(y_row, 0);
                continue;
            }
            const desc = descs[call.desc_base + e * call.desc_stride];
            const x_row = if ((desc.flags & plan.flag_slot_input) != 0) out_row else tok;
            projectRow(weights, desc, x_buf, x_row * xs, y_row, scratch);
        }
    }
}

/// Mirrors Metal `precise::exp` on Apple GPUs, where subnormal FP32 exp outputs (`< 2^-126`) flush to +0.0.
fn expMetal(x: f32) f32 {
    @setFloatMode(.strict);
    const e: f32 = @exp(x);
    return if ((@as(u32, @bitCast(e)) & 0x7F800000) == 0) 0.0 else e;
}

/// 5. Exact mirror of `tf_metal_fitq2_moe_gu_swiglu_bf16`; scratch needs `2 * N` floats.
pub fn moeGuSwigluBf16(
    weights: []const u8,
    descs: []const plan.Desc,
    x_rot_f32: []const f32,
    routes: []const u32,
    call: plan.Call,
    y_bf16: []u16,
    scratch: []f32,
) void {
    @setFloatMode(.strict);
    const d0 = descs[call.desc_base];
    const n: usize = d0.n;
    const k: usize = d0.k;
    const xs: usize = call.x_stride;
    const ys: usize = call.y_stride;
    const out_g = scratch[0..n];
    const out_u = scratch[n..][0..n];

    for (0..call.tokens) |tok| {
        const x_row = x_rot_f32[tok * xs ..][0..k];
        for (0..call.topk) |slot| {
            const out_row = tok * call.topk + slot;
            const y_row = y_bf16[out_row * ys ..][0..n];
            const e = routes[out_row];
            if (e == plan.inactive_route or e >= call.num_experts) {
                @memset(y_row, 0);
                continue;
            }
            const g_desc = descs[call.desc_base + e * call.desc_stride];
            const u_desc = descs[call.up_desc_base + e * call.desc_stride];
            const cg = centres[g_desc.code];
            const cu = centres[u_desc.code];
            const g_srow = weights[@intCast(g_desc.s_row_off)..];
            const u_srow = weights[@intCast(u_desc.s_row_off)..];
            for (0..n) |row| {
                var sg: f32 = 0.0;
                var su: f32 = 0.0;
                for (0..k / 16) |tk| {
                    const qg = decodeRow16(weights, g_desc, tk, row);
                    const qu = decodeRow16(weights, u_desc, tk, row);
                    const xp = x_row[tk * 16 ..][0..16];
                    for (0..16) |rk| {
                        const xv = xp[rk];
                        const wg: f32 = @as(f32, @floatFromInt(qg[rk])) - cg;
                        const wu: f32 = @as(f32, @floatFromInt(qu[rk])) - cu;
                        sg = sg + (wg * xv);
                        su = su + (wu * xv);
                    }
                }
                out_g[row] = scale(sg, g_desc.code, g_desc.unit, readF32(g_srow, row));
                out_u[row] = scale(su, u_desc.code, u_desc.unit, readF32(u_srow, row));
            }
            if (g_desc.rot_out > 1) {
                rotate(out_g, g_desc.rot_out, weights[@intCast(g_desc.sign_out_off)..], true);
                rotate(out_u, u_desc.rot_out, weights[@intCast(u_desc.sign_out_off)..], true);
            }
            for (0..n) |row| {
                const g_bf = bf16ToF32(bf16(out_g[row]));
                const u_bf = bf16ToF32(bf16(out_u[row]));
                const ex: f32 = expMetal(-@abs(g_bf));
                const num: f32 = if (g_bf < 0.0) g_bf * ex else g_bf;
                const silu_f: f32 = num / (1.0 + ex);
                const silu_bf = bf16ToF32(bf16(silu_f));
                y_row[row] = bf16(silu_bf * u_bf);
            }
        }
    }
}

/// 6. Exact mirror of `tf_metal_fitq2_moe_mix_bf16`.
pub fn moeMixBf16(
    experts: []const u16,
    weights: []const u16,
    shared: []const u16,
    gate: []const u16,
    call: plan.MixCall,
    out: []u16,
) void {
    @setFloatMode(.strict);
    const hidden: usize = call.hidden;
    const topk: usize = call.topk;
    for (0..call.tokens) |tok| {
        const sig_f: f32 = 1.0 / (1.0 + expMetal(-bf16ToF32(gate[tok])));
        const sig_bf = bf16ToF32(bf16(sig_f));
        for (0..hidden) |d| {
            var sum: f32 = 0.0;
            const row_base = tok * topk;
            for (0..topk) |j| {
                const slot = row_base + j;
                const prod: f32 = bf16ToF32(experts[slot * hidden + d]) * bf16ToF32(weights[slot]);
                sum = sum + bf16ToF32(bf16(prod));
            }
            const idx = tok * hidden + d;
            const gated = bf16ToF32(bf16(bf16ToF32(shared[idx]) * sig_bf));
            const sum_bf = bf16ToF32(bf16(sum));
            out[idx] = bf16(sum_bf + gated);
        }
    }
}
