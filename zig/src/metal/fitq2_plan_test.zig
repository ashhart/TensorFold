//! Host ABI, refusal, oracle-parity, and Metal source/record contracts for FITQ 2.0 Metal kernels.
const std = @import("std");
const p = @import("fitq2_plan.zig");
const o = p.oracle;
const sources = @import("kernel_sources");
const records = @import("records");

const expect = std.testing.expect;
const equal = std.testing.expectEqual;
const expectError = std.testing.expectError;

const k0 = [_]u32{ 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 };
const k1 = [_]u32{ 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 };
const ref_centres = [16]f32{ 1.5, 1.0, 7.5, 15.0, 15.0, 15.0, 22.5, 22.5, 19.0, 21.0, 28.5, 28.5, 114.5, 97.5, 120.0, 128.0 };

fn nib(u: u32) u32 {
    return (u & 0x0F0F0F0F) +% ((u >> 4) & 0x0F0F0F0F);
}

fn refWin(tile: []const u32, wc: usize, end: usize) u32 {
    const nbits = wc * 32;
    const b = (end + nbits - 32) % nbits;
    const j = b >> 5;
    const r: u5 = @intCast(b & 31);
    const a = tile[j];
    if (r == 0) return a;
    const j1 = (j + 1) % wc;
    return (a << r) | (tile[j1] >> @intCast(32 - @as(u6, r)));
}

fn refFineWord(fine: []const u32, t: usize, fbits: u8) u32 {
    return switch (fbits) {
        1 => (fine[t >> 3] >> @intCast(t & 7)) & 0x01010101,
        2 => (fine[t >> 2] >> @intCast(2 * (t & 3))) & 0x03030303,
        4 => (fine[t >> 1] >> @intCast(4 * (t & 1))) & 0x0F0F0F0F,
        3 => blk: {
            const g = 3 * (t >> 3);
            const w0 = fine[g];
            const w1 = fine[g + 1];
            const w2 = fine[g + 2];
            break :blk switch (t & 7) {
                0 => w0 & 0x07070707,
                1 => (w0 >> 3) & 0x07070707,
                2 => w1 & 0x07070707,
                3 => (w1 >> 3) & 0x07070707,
                4 => w2 & 0x07070707,
                5 => (w2 >> 3) & 0x07070707,
                6 => ((w0 >> 6) & 0x03030303) | ((w1 >> 4) & 0x04040404),
                else => ((w1 >> 7) & 0x01010101) | ((w2 >> 5) & 0x06060606),
            };
        },
        else => unreachable,
    };
}

fn refDecodeRow16(tile: []const u32, code: u32, rn: usize) [16]u8 {
    var out: [16]u8 = undefined;
    const spec = p.code_specs[code];
    const wc: usize = spec.w_c;
    const ks: usize = spec.ks;
    if (code <= 1) {
        const a = refWin(tile, wc, (rn + 1) * ks) *% k0[rn & 3];
        const u = if (code == 0) a else (a -% ((a >> 1) & 0x55555555));
        for (0..4) |q| {
            const w = (u >> @intCast(2 * q)) & 0x03030303;
            for (0..4) |e| out[4 * q + e] = @truncate(w >> @intCast(8 * e));
        }
        return out;
    }
    if (code <= 4) {
        for (0..2) |s| {
            const t = 2 * rn + s;
            const x = refWin(tile, wc, (t + 1) * ks);
            const a = x *% k0[t & 3];
            const w0: u32 = if (code == 2) (a & 0x0F0F0F0F) else nib(a);
            const w1: u32 = if (code == 2) ((a >> 4) & 0x0F0F0F0F) else nib(x *% k1[t & 3]);
            for (0..4) |e| out[8 * s + e] = @truncate(w0 >> @intCast(8 * e));
            for (0..4) |e| out[8 * s + 4 + e] = @truncate(w1 >> @intCast(8 * e));
        }
        return out;
    }
    const fine = tile[wc..];
    for (0..4) |s| {
        const t = 4 * rn + s;
        var x = refWin(tile, wc, (t + 1) * ks);
        if (spec.l == 24) x &= 0x00FFFFFF;
        var c = nib(x *% k0[t & 3]);
        if (code != 5 and code != 8 and code != 9) {
            const b = x *% k1[t & 3];
            c +%= if (code == 14) nib(b) else (b & 0x0F0F0F0F);
        }
        const w = if (spec.f_bits != 0) @as(u32, spec.sc) *% c +% @as(u32, spec.delta) *% refFineWord(fine, t, spec.f_bits) else c;
        for (0..4) |e| out[4 * s + e] = @truncate(w >> @intCast(8 * e));
    }
    return out;
}

fn align256(v: u64) u64 {
    return (v + 255) & ~@as(u64, 255);
}

fn makeValidDesc(code: u32, n: u32, k: u32, rot_in: u32, rot_out: u32, flags: u32) struct { desc: p.Desc, total: u64 } {
    const p_bytes = p.payloadBytes(code, n, k) catch unreachable;
    const s_off = align256(p_bytes);
    const si_off = align256(s_off + (p.scaleBytes(n) catch unreachable));
    const so_off = align256(si_off + if (rot_in > 1) p.signBytes(k) else 0);
    const total = align256(so_off + if (rot_out > 1) p.signBytes(n) else 0);
    const unit: f32 = if (code == p.plain8_code) 1.0 else 0.03125;
    return .{
        .desc = .{ .payload_off = 0, .s_row_off = s_off, .sign_in_off = si_off, .sign_out_off = so_off, .n = n, .k = k, .code = code, .rot_in = rot_in, .rot_out = rot_out, .unit = unit, .flags = flags, .pad = 0 },
        .total = total,
    };
}

fn fillPrng(dst: []u8, seed: u32) void {
    var st = seed;
    for (dst) |*v| {
        st = st *% 1664525 +% 1013904223;
        v.* = @truncate(st >> 16);
    }
}

fn populateWeights(buf: []u8, desc: p.Desc, seed: u32) void {
    const pb = p.payloadBytes(desc.code, desc.n, desc.k) catch unreachable;
    fillPrng(buf[@intCast(desc.payload_off)..][0..@intCast(pb)], seed);
    for (0..desc.n) |r| {
        const sr: f32 = 0.25 + @as(f32, @floatFromInt(r % 13)) * 0.0625;
        std.mem.writeInt(u32, buf[@intCast(desc.s_row_off + r * 4)..][0..4], @bitCast(sr), .little);
    }
    if (desc.rot_in > 1) fillPrng(buf[@intCast(desc.sign_in_off)..][0..@intCast(p.signBytes(desc.k))], seed +% 17);
    if (desc.rot_out > 1) fillPrng(buf[@intCast(desc.sign_out_off)..][0..@intCast(p.signBytes(desc.n))], seed +% 31);
}

fn independentRotate(x: []f32, b: usize, signs: []const u8, after: bool) void {
    @setFloatMode(.strict);
    var tmp: [512]f32 = undefined;
    if (!after) for (x, 0..) |*v, i| if (o.sign(signs, i) == 1) {
        v.* = -v.*;
    };
    var base: usize = 0;
    while (base < x.len) : (base += b) {
        var h: usize = 1;
        while (h < b) : (h *= 2) {
            @memcpy(tmp[0..b], x[base..][0..b]);
            for (0..b) |j| x[base + j] = if (j & h == 0) tmp[j] + tmp[j + h] else tmp[j - h] - tmp[j];
        }
    }
    for (x, 0..) |*v, i| {
        v.* /= @sqrt(@as(f32, @floatFromInt(b)));
        if (after and o.sign(signs, i) == 1) v.* = -v.*;
    }
}

test "Metal FITQ2: ABI struct sizes alignments and field offsets match Metal layout" {
    try equal(@as(usize, 64), @sizeOf(p.Desc));
    try equal(@as(usize, 8), @alignOf(p.Desc));
    inline for (.{
        .{ "payload_off", 0 }, .{ "s_row_off", 8 }, .{ "sign_in_off", 16 }, .{ "sign_out_off", 24 },
        .{ "n", 32 },          .{ "k", 36 },        .{ "code", 40 },        .{ "rot_in", 44 },
        .{ "rot_out", 48 },    .{ "unit", 52 },     .{ "flags", 56 },       .{ "pad", 60 },
    }) |f| try equal(@as(usize, f[1]), @offsetOf(p.Desc, f[0]));
    try equal(@as(usize, 32), @sizeOf(p.Call));
    try equal(@as(usize, 4), @alignOf(p.Call));
    inline for (.{
        .{ "tokens", 0 },       .{ "topk", 4 },          .{ "num_experts", 8 }, .{ "desc_base", 12 },
        .{ "desc_stride", 16 }, .{ "up_desc_base", 20 }, .{ "x_stride", 24 },   .{ "y_stride", 28 },
    }) |f| try equal(@as(usize, f[1]), @offsetOf(p.Call, f[0]));
    try equal(@as(usize, 16), @sizeOf(p.RotCall));
    try equal(@as(usize, 12), @offsetOf(p.RotCall, "x_stride"));
    try equal(@as(usize, 16), @sizeOf(p.MixCall));
    try equal(@as(usize, 12), @offsetOf(p.MixCall, "pad"));
}

test "Metal FITQ2: all 16 code specs satisfy word counts ring bits and all-zero invariants" {
    for (0..15) |c| {
        const s = p.code_specs[c];
        const steps: usize = 256 / @as(usize, s.v);
        try equal(@as(usize, s.w_c) * 32, steps * @as(usize, s.ks));
        try equal(@as(usize, s.w_f), 8 * @as(usize, s.f_bits));
        try equal(@as(usize, s.w), @as(usize, s.w_c) + @as(usize, s.w_f));
        try expect(s.l == 24 or s.l == 32);

        const zeros: [48]u32 = @splat(0);
        for (0..16) |rn| try expect(std.mem.allEqual(u8, &refDecodeRow16(zeros[0..s.w], @intCast(c), rn), 0));

        var x: u32 = 0x12345678 +% @as(u32, @intCast(c));
        var tile: [48]u32 = undefined;
        for (0..s.w) |i| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            tile[i] = x;
        }
        const max_val: u8 = ([_]u8{ 3, 2, 15, 30, 30, 30, 45, 45, 38, 42, 57, 57, 229, 195, 240 })[c];
        for (0..16) |rn| for (refDecodeRow16(tile[0..s.w], @intCast(c), rn)) |v| try expect(v <= max_val);

        // Verify branchless Metal window extraction matches 64-bit circular shift across every step.
        const wc: usize = s.w_c;
        const ks: usize = s.ks;
        const nbits: usize = wc * 32;
        const mask_l: u64 = if (s.l == 32) 0xFFFF_FFFF else (@as(u64, 1) << @intCast(s.l)) - 1;
        for (0..steps) |t| {
            const e = (t + 1) * ks;
            const b = if (e >= 32) (e - 32) else (e + nbits - 32);
            const j = b >> 5;
            const r: u5 = @intCast(b & 31);
            const j1 = if (j + 1 == wc) 0 else (j + 1);
            var metal_x = if (r == 0) tile[j] else ((tile[j] << r) | (tile[j1] >> @intCast(32 - @as(u6, r))));
            if (s.l == 24) metal_x &= 0x00FFFFFF;

            const w = (e - 1) >> 5;
            const p_w = tile[(w + wc - 1) % wc];
            const c_w = tile[w];
            const shift: u6 = @intCast(32 * (w + 1) - e);
            const ref_x: u32 = @intCast((((@as(u64, p_w) << 32) | @as(u64, c_w)) >> shift) & mask_l);
            try equal(ref_x, metal_x);
        }
    }
    try equal(@as(f32, 128.0), p.code_specs[p.plain8_code].centre);
}

test "Metal FITQ2: host oracle dequant rot_in dense moe swiglu and mix invariants" {
    const a = std.testing.allocator;
    // 1. Dequant parity across all 16 codes against independent reference decoder and scalar integer().
    for (0..p.code_count) |c| {
        const built = makeValidDesc(@intCast(c), 32, 48, 1, 1, 0);
        const weights = try a.alloc(u8, @intCast(built.total));
        defer a.free(weights);
        populateWeights(weights, built.desc, 101 +% @as(u32, @intCast(c)) * 7);
        var q_out: [32 * 48]u8 = undefined;
        var w_out: [32 * 48]f32 = undefined;
        o.dequant(weights, built.desc, &q_out, &w_out);
        for (0..32) |r| {
            const sr: f32 = @bitCast(std.mem.readInt(u32, weights[@intCast(built.desc.s_row_off + r * 4)..][0..4], .little));
            for (0..3) |tk| {
                var want_row: [16]u8 = undefined;
                if (c == p.plain8_code) {
                    @memcpy(&want_row, weights[r * 48 + tk * 16 ..][0..16]);
                } else {
                    const w_tile = p.code_specs[c].w;
                    const off = (tk * 2 + (r / 16)) * @as(usize, w_tile) * 4;
                    var words: [48]u32 = undefined;
                    for (0..w_tile) |wi| words[wi] = std.mem.readInt(u32, weights[off + wi * 4 ..][0..4], .little);
                    want_row = refDecodeRow16(words[0..w_tile], @intCast(c), r % 16);
                }
                for (0..16) |rk| {
                    const col = tk * 16 + rk;
                    const idx = r * 48 + col;
                    try equal(want_row[rk], q_out[idx]);
                    try equal(want_row[rk], o.integer(weights, built.desc, r, col));
                    const centred: f32 = @as(f32, @floatFromInt(want_row[rk])) - ref_centres[c];
                    const want_w: f32 = if (c == p.plain8_code) centred * sr else (centred * built.desc.unit) * sr;
                    try equal(@as(u32, @bitCast(want_w)), @as(u32, @bitCast(w_out[idx])));
                }
            }
        }
    }
    // 1b. Independent non-dyadic scale expectations (unit=0.3, s_row=0.7) with dropped-s_row negative control.
    {
        const u_nd: f32 = @bitCast(@as(u32, 0x3E99999A));
        const s_nd: f32 = @bitCast(@as(u32, 0x3F333333));
        try equal(@as(u32, 0x3EA147AE), @as(u32, @bitCast(o.scale(1.5, 0, u_nd, s_nd))));
        try equal(@as(u32, 0x40066666), @as(u32, @bitCast(o.scale(3.0, 15, 1.0, s_nd))));
        try expect(@as(u32, @bitCast(o.scale(1.5, 0, u_nd, s_nd))) != @as(u32, 0x3EE66667));
        try expect(@as(u32, @bitCast(o.scale(3.0, 15, 1.0, s_nd))) != @as(u32, 0x40400000));
        const p8 = makeValidDesc(15, 16, 16, 1, 1, 0);
        const wb = try a.alloc(u8, @intCast(p8.total));
        defer a.free(wb);
        @memset(wb[0..256], 131);
        for (0..16) |r| std.mem.writeInt(u32, wb[@intCast(p8.desc.s_row_off + r * 4)..][0..4], 0x3F333333, .little);
        var q_nd: [256]u8 = undefined;
        var w_nd: [256]f32 = undefined;
        o.dequant(wb, p8.desc, &q_nd, &w_nd);
        try equal(@as(u32, 0x40066666), @as(u32, @bitCast(w_nd[0])));
        var x_nd: [16]u16 = @splat(0x3F00);
        var y_nd: [16]u16 = undefined;
        var sc_nd: [32]f32 = undefined;
        const ds = [_]p.Desc{p8.desc};
        o.denseBf16(wb, &ds, std.mem.sliceAsBytes(&x_nd), .{ .tokens = 1, .topk = 1, .num_experts = 1, .desc_base = 0, .desc_stride = 1, .up_desc_base = 0, .x_stride = 16, .y_stride = 16 }, &y_nd, &sc_nd);
        try equal(@as(u16, 0x4186), y_nd[0]);
        try expect(y_nd[0] != 0x41C0);
    }

    // 2. Canonical FP32 rotations 128/256/512 and BF16 RNE/NaN rules.
    for ([_]usize{ 128, 256, 512 }) |b| for ([_]bool{ false, true }) |after| {
        var x: [1024]f32 = undefined;
        var want: [1024]f32 = undefined;
        var bits: [128]u8 = undefined;
        for (&bits, 0..) |*v, i| v.* = @truncate(i * 71 + 13);
        for (&x, 0..) |*v, i| v.* = switch (i % 7) {
            0 => 16777216,
            1 => -16777216,
            2 => 1,
            3 => 0.00000011920928955078125,
            4 => -0.0,
            5 => -3.5,
            else => 7.25,
        };
        @memcpy(&want, &x);
        independentRotate(want[0 .. 2 * b], b, &bits, after);
        o.rotate(x[0 .. 2 * b], b, &bits, after);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want[0 .. 2 * b]), std.mem.sliceAsBytes(x[0 .. 2 * b]));
    };
    try equal(@as(u16, 0x3F80), o.bf16(@bitCast(@as(u32, 0x3F808000))));
    try equal(@as(u16, 0x3F82), o.bf16(@bitCast(@as(u32, 0x3F818000))));
    try equal(@as(u16, 0x8000), o.bf16(-0.0));
    try equal(@as(u16, 0x7FC1), o.bf16(@bitCast(@as(u32, 0x7F810001))));

    // 3. Inline BF16 dense matches standalone rotInBf16 + pre-rotated dense bit-for-bit, and matches moeBf16.
    const d0 = makeValidDesc(9, 128, 128, 128, 128, 0);
    const d1 = makeValidDesc(15, 128, 128, 128, 128, 0);
    const off1 = d0.total;
    const weights = try a.alloc(u8, @intCast(d0.total + d1.total));
    defer a.free(weights);
    const desc0 = d0.desc;
    var desc1 = d1.desc;
    desc1.payload_off += off1;
    desc1.s_row_off += off1;
    desc1.sign_in_off += off1;
    desc1.sign_out_off += off1;
    populateWeights(weights, desc0, 303);
    populateWeights(weights, desc1, 404);
    var desc0_rot = desc0;
    desc0_rot.flags = p.flag_input_rotated;

    var x_bf16: [2 * 128]u16 = undefined;
    for (&x_bf16, 0..) |*v, i| v.* = o.bf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.125);
    var x_rot: [2 * 128]f32 = undefined;
    o.rotInBf16(&x_bf16, weights[@intCast(desc0.sign_in_off)..], .{ .tokens = 2, .k = 128, .rot_in = 128, .x_stride = 128 }, &x_rot);
    var scratch: [256]f32 = undefined;
    var y_inline: [2 * 128]u16 = undefined;
    var y_prerot: [2 * 128]u16 = undefined;
    const descs = [_]p.Desc{ desc0, desc1, desc0_rot };
    const dense_call = p.Call{ .tokens = 2, .topk = 1, .num_experts = 1, .desc_base = 0, .desc_stride = 1, .up_desc_base = 0, .x_stride = 128, .y_stride = 128 };
    o.denseBf16(weights, &descs, std.mem.sliceAsBytes(&x_bf16), dense_call, &y_inline, &scratch);
    var rot_call = dense_call;
    rot_call.desc_base = 2;
    o.denseBf16(weights, &descs, std.mem.sliceAsBytes(&x_rot), rot_call, &y_prerot, &scratch);
    try std.testing.expectEqualSlices(u16, &y_inline, &y_prerot);

    const routes = [_]u32{ 0, 1, p.inactive_route, 1, 0, p.inactive_route };
    var y_moe: [6 * 128]u16 = undefined;
    const moe_call = p.Call{ .tokens = 2, .topk = 3, .num_experts = 2, .desc_base = 0, .desc_stride = 1, .up_desc_base = 0, .x_stride = 128, .y_stride = 128 };
    o.moeBf16(weights, &descs, std.mem.sliceAsBytes(&x_bf16), &routes, moe_call, &y_moe, &scratch);
    try std.testing.expectEqualSlices(u16, y_inline[0..128], y_moe[0..128]);
    try std.testing.expectEqualSlices(u16, y_inline[128..256], y_moe[4 * 128 ..][0..128]);
    try expect(std.mem.allEqual(u16, y_moe[2 * 128 ..][0..128], 0));
    try expect(std.mem.allEqual(u16, y_moe[5 * 128 ..][0..128], 0));

    // 4. Fused gate_up_swiglu and moe_mix finite/inactive checks.
    var desc1_rot = desc1;
    desc1_rot.flags = p.flag_input_rotated;
    const gu_descs = [_]p.Desc{ desc0_rot, desc1_rot, desc1_rot, desc0_rot };
    var gu_call = moe_call;
    gu_call.up_desc_base = 2;
    var y_gu: [6 * 128]u16 = undefined;
    o.moeGuSwigluBf16(weights, &gu_descs, &x_rot, &routes, gu_call, &y_gu, &scratch);
    try expect(std.mem.allEqual(u16, y_gu[2 * 128 ..][0..128], 0));
    try expect(!std.mem.allEqual(u16, y_gu[0..128], 0));

    var exp_bf16: [2 * 16]u16 = @splat(o.bf16(0.5));
    var w_bf16 = [_]u16{ o.bf16(0.25), o.bf16(0.75) };
    var sh_bf16: [16]u16 = @splat(o.bf16(2.0));
    var gate_bf16 = [_]u16{o.bf16(0.0)};
    var mix_out: [16]u16 = undefined;
    o.moeMixBf16(&exp_bf16, &w_bf16, &sh_bf16, &gate_bf16, .{ .hidden = 16, .topk = 2, .tokens = 1 }, &mix_out);
    try expect(std.mem.allEqual(u16, &mix_out, o.bf16(1.5)));
}

test "Metal FITQ2: descriptor validation refuses malformed code shape rotation unit flags alignment and bounds" {
    for (0..p.code_count) |c| {
        for ([_]u32{ 1, 128, 256, 512 }) |rot| {
            const dim: u32 = if (rot == 1) 32 else rot * 2;
            const built = makeValidDesc(@intCast(c), dim, dim, rot, rot, 0);
            const ext = try p.validateDesc(built.desc, built.total);
            try equal(try p.payloadBytes(@intCast(c), dim, dim), ext.payload_bytes);
            try equal(@as(u64, dim) * 4, ext.s_row_bytes);
        }
    }

    const base = makeValidDesc(10, 128, 256, 128, 128, 0);
    var bad = base.desc;
    bad.code = 16;
    try expectError(error.BadCode, p.validateDesc(bad, base.total));
    bad.code = std.math.maxInt(u32);
    try expectError(error.BadCode, p.validateDesc(bad, base.total));

    bad = base.desc;
    bad.n = 0;
    try expectError(error.BadShape, p.validateDesc(bad, base.total));
    bad = base.desc;
    bad.k = 0;
    try expectError(error.BadShape, p.validateDesc(bad, base.total));
    bad = base.desc;
    bad.n = 130;
    bad.rot_out = 1;
    try expectError(error.BadShape, p.validateDesc(bad, base.total));
    bad = base.desc;
    bad.k = 130;
    bad.rot_in = 1;
    try expectError(error.BadShape, p.validateDesc(bad, base.total));

    for ([_]u32{ 0, 2, 16, 64, 1024 }) |r| {
        bad = base.desc;
        bad.rot_in = r;
        try expectError(error.BadRotation, p.validateDesc(bad, base.total));
        bad = base.desc;
        bad.rot_out = r;
        try expectError(error.BadRotation, p.validateDesc(bad, base.total));
    }
    bad = base.desc;
    bad.n = 144;
    bad.rot_out = 128;
    try expectError(error.BadRotation, p.validateDesc(bad, base.total));

    for ([_]f32{ 0.0, -0.0, -1.0, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |u| {
        bad = base.desc;
        bad.unit = u;
        try expectError(error.BadUnit, p.validateDesc(bad, base.total));
    }
    const plain = makeValidDesc(p.plain8_code, 128, 128, 128, 128, 0);
    bad = plain.desc;
    bad.unit = 0.5;
    try expectError(error.BadUnit, p.validateDesc(bad, plain.total));

    bad = base.desc;
    bad.flags = 1 << 2;
    try expectError(error.BadFlags, p.validateDesc(bad, base.total));
    bad = base.desc;
    bad.pad = 1;
    try expectError(error.BadFlags, p.validateDesc(bad, base.total));

    bad = base.desc;
    bad.payload_off = 2;
    try expectError(error.MisalignedBuffer, p.validateDesc(bad, base.total + 64));
    bad = base.desc;
    bad.s_row_off += 2;
    try expectError(error.MisalignedBuffer, p.validateDesc(bad, base.total + 64));
    bad = base.desc;
    bad.sign_in_off += 2;
    try expectError(error.MisalignedBuffer, p.validateDesc(bad, base.total + 64));
    bad = base.desc;
    bad.sign_out_off += 2;
    try expectError(error.MisalignedBuffer, p.validateDesc(bad, base.total + 64));

    const exact_end = base.desc.sign_out_off + p.signBytes(base.desc.n);
    try expectError(error.BufferOutOfBounds, p.validateDesc(base.desc, exact_end - 1));
    bad = base.desc;
    bad.payload_off = std.math.maxInt(u64) - 3;
    try expectError(error.Overflow, p.validateDesc(bad, std.math.maxInt(u64)));
    bad = base.desc;
    bad.s_row_off = std.math.maxInt(u64) - 3;
    try expectError(error.Overflow, p.validateDesc(bad, std.math.maxInt(u64)));
}

test "Metal FITQ2: dequantBytes and dispatch validation catch u64 overflow and short buffers" {
    const base = makeValidDesc(6, 128, 256, 128, 128, 0);
    const dq = try p.dequantBytes(base.desc);
    try equal(@as(u64, 128 * 256), dq.elements);
    try equal(@as(u64, 128 * 256), dq.q_bytes);
    try equal(@as(u64, 128 * 256 * 4), dq.w_bytes);
    try equal([3]u32{ 2, 128, 1 }, dq.groups);
    try equal([3]u32{ 256, 128, 1 }, dq.threads_grid);

    const descs = [_]p.Desc{base.desc};
    _ = try p.validateDequantDispatch(&descs, 0, base.total, dq.q_bytes, dq.w_bytes);
    try expectError(error.DescOutOfRange, p.validateDequantDispatch(&descs, 1, base.total, dq.q_bytes, dq.w_bytes));
    try expectError(error.ShortOutput, p.validateDequantDispatch(&descs, 0, base.total, dq.q_bytes - 1, dq.w_bytes));
    try expectError(error.ShortOutput, p.validateDequantDispatch(&descs, 0, base.total, dq.q_bytes, dq.w_bytes - 1));

    var huge = base.desc;
    huge.n = 0x80000000;
    huge.k = 0x80000000;
    huge.rot_in = 1;
    huge.rot_out = 1;
    try expectError(error.Overflow, p.dequantBytes(huge));
}

test "Metal FITQ2: rot_in dense and mixed-code MoE dispatch contracts enforce fail-closed refusals" {
    const rc = p.RotCall{ .tokens = 3, .k = 256, .rot_in = 128, .x_stride = 256 };
    const rdisp = try p.validateRotDispatch(rc, 3 * 256 * 2, p.signBytes(256), 3 * 256 * 4);
    try equal([3]u32{ 2, 3, 1 }, rdisp.groups);
    try expectError(error.BadDispatch, p.validateRotDispatch(.{ .tokens = 0, .k = 256, .rot_in = 128, .x_stride = 256 }, 1024, 32, 4096));
    try expectError(error.BadStride, p.validateRotDispatch(.{ .tokens = 1, .k = 256, .rot_in = 128, .x_stride = 128 }, 1024, 32, 4096));
    try expectError(error.ShortInput, p.validateRotDispatch(rc, 3 * 256 * 2 - 1, p.signBytes(256), 3 * 256 * 4));
    try expectError(error.ShortSigns, p.validateRotDispatch(rc, 3 * 256 * 2, p.signBytes(256) - 1, 3 * 256 * 4));
    try expectError(error.ShortOutput, p.validateRotDispatch(rc, 3 * 256 * 2, p.signBytes(256), 3 * 256 * 4 - 1));

    const d_bf16 = makeValidDesc(4, 256, 128, 128, 128, 0);
    const d_f32 = makeValidDesc(12, 256, 128, 128, 128, p.flag_input_rotated);
    const d_bad_slot = makeValidDesc(4, 256, 128, 128, 128, p.flag_slot_input);
    const dense_descs = [_]p.Desc{ d_bf16.desc, d_f32.desc, d_bad_slot.desc };
    const w_max = @max(d_bf16.total, d_f32.total);
    const call_bf16 = p.Call{ .tokens = 9, .topk = 1, .num_experts = 1, .desc_base = 0, .desc_stride = 1, .up_desc_base = 0, .x_stride = 128, .y_stride = 256 };
    const ddisp = try p.validateDenseDispatch(&dense_descs, call_bf16, w_max, 9 * 128 * 2, 9 * 256 * 2);
    try equal([3]u32{ 2, 2, 1 }, ddisp.groups);
    try expectError(error.ShortInput, p.validateDenseDispatch(&dense_descs, call_bf16, w_max, 9 * 128 * 2 - 1, 9 * 256 * 2));
    try expectError(error.ShortOutput, p.validateDenseDispatch(&dense_descs, call_bf16, w_max, 9 * 128 * 2, 9 * 256 * 2 - 1));

    var call_f32 = call_bf16;
    call_f32.desc_base = 1;
    _ = try p.validateDenseDispatch(&dense_descs, call_f32, w_max, 9 * 128 * 4, 9 * 256 * 2);
    try expectError(error.ShortInput, p.validateDenseDispatch(&dense_descs, call_f32, w_max, 9 * 128 * 2, 9 * 256 * 2));

    var call_bad = call_bf16;
    call_bad.desc_base = 2;
    try expectError(error.BadFlags, p.validateDenseDispatch(&dense_descs, call_bad, w_max, 9 * 128 * 2, 9 * 256 * 2));
    call_bad.desc_base = 3;
    try expectError(error.DescOutOfRange, p.validateDenseDispatch(&dense_descs, call_bad, w_max, 9 * 128 * 2, 9 * 256 * 2));
    call_bad.desc_base = 0;
    call_bad.tokens = 0;
    try expectError(error.BadDispatch, p.validateDenseDispatch(&dense_descs, call_bad, w_max, 9 * 128 * 2, 9 * 256 * 2));
    call_bad.tokens = 9;
    call_bad.x_stride = 64;
    try expectError(error.BadStride, p.validateDenseDispatch(&dense_descs, call_bad, w_max, 9 * 128 * 2, 9 * 256 * 2));

    const e0_g = makeValidDesc(1, 256, 128, 128, 128, p.flag_input_rotated);
    const e1_g = makeValidDesc(14, 256, 128, 128, 128, p.flag_input_rotated);
    const e0_u = makeValidDesc(8, 256, 128, 128, 128, p.flag_input_rotated);
    const e1_u = makeValidDesc(15, 256, 128, 128, 128, p.flag_input_rotated);
    const moe_descs = [_]p.Desc{ e0_g.desc, e1_g.desc, e0_u.desc, e1_u.desc };
    const mw = @max(@max(e0_g.total, e1_g.total), @max(e0_u.total, e1_u.total));
    const moe_call = p.Call{ .tokens = 2, .topk = 3, .num_experts = 2, .desc_base = 0, .desc_stride = 1, .up_desc_base = 2, .x_stride = 128, .y_stride = 256 };
    const good_routes = [_]u32{ 0, 1, p.inactive_route, 1, 0, 0 };
    const mdisp = try p.validateMoeDispatch(&moe_descs, moe_call, mw, 2 * 128 * 4, 6 * 256 * 2, 6 * 4, &good_routes, true);
    try equal([3]u32{ 2, 2, 3 }, mdisp.groups);

    const bad_routes = [_]u32{ 0, 2, 0, 1, 0, 0 };
    try expectError(error.BadRoutes, p.validateMoeDispatch(&moe_descs, moe_call, mw, 2 * 128 * 4, 6 * 256 * 2, 6 * 4, &bad_routes, true));
    try expectError(error.ShortRoutes, p.validateMoeDispatch(&moe_descs, moe_call, mw, 2 * 128 * 4, 6 * 256 * 2, 6 * 4 - 1, &good_routes, true));
    var bad_moe = moe_call;
    bad_moe.up_desc_base = 3;
    try expectError(error.DescOutOfRange, p.validateMoeDispatch(&moe_descs, bad_moe, mw, 2 * 128 * 4, 6 * 256 * 2, 6 * 4, &good_routes, true));
    bad_moe = moe_call;
    bad_moe.desc_stride = 0;
    try expectError(error.BadDispatch, p.validateMoeDispatch(&moe_descs, bad_moe, mw, 2 * 128 * 4, 6 * 256 * 2, 6 * 4, &good_routes, false));

    var bad_geom = moe_descs;
    bad_geom[1].n = 128;
    try expectError(error.MixedGeometry, p.validateMoeDispatch(&bad_geom, moe_call, mw, 2 * 128 * 4, 6 * 256 * 2, 6 * 4, &good_routes, false));
    bad_geom = moe_descs;
    bad_geom[3].rot_out = 256;
    try expectError(error.MixedGeometry, p.validateMoeDispatch(&bad_geom, moe_call, mw, 2 * 128 * 4, 6 * 256 * 2, 6 * 4, &good_routes, true));

    const d0_slot = makeValidDesc(9, 128, 256, 128, 128, p.flag_slot_input);
    const d1_slot = makeValidDesc(13, 128, 256, 128, 128, p.flag_slot_input);
    const slot_descs = [_]p.Desc{ d0_slot.desc, d1_slot.desc };
    const slot_w = @max(d0_slot.total, d1_slot.total);
    const slot_call = p.Call{ .tokens = 2, .topk = 3, .num_experts = 2, .desc_base = 0, .desc_stride = 1, .up_desc_base = 0, .x_stride = 256, .y_stride = 128 };
    _ = try p.validateMoeDispatch(&slot_descs, slot_call, slot_w, 6 * 256 * 2, 6 * 128 * 2, 6 * 4, &good_routes, false);
    try expectError(error.ShortInput, p.validateMoeDispatch(&slot_descs, slot_call, slot_w, 2 * 256 * 2, 6 * 128 * 2, 6 * 4, &good_routes, false));
    try expectError(error.BadFlags, p.validateMoeDispatch(&slot_descs, slot_call, slot_w, 6 * 256 * 4, 6 * 128 * 2, 6 * 4, &good_routes, true));

    const mix = p.MixCall{ .hidden = 257, .topk = 8, .tokens = 3, .pad = 0 };
    const mix_disp = try p.validateMixDispatch(mix, 3 * 8 * 257 * 2, 3 * 8 * 2, 3 * 257 * 2, 3 * 2, 3 * 257 * 2);
    try equal([3]u32{ 3, 3, 1 }, mix_disp.groups);
    try expectError(error.BadFlags, p.validateMixDispatch(.{ .hidden = 128, .topk = 8, .tokens = 1, .pad = 1 }, 2048, 16, 256, 2, 256));
    try expectError(error.BadDispatch, p.validateMixDispatch(.{ .hidden = 0, .topk = 8, .tokens = 1 }, 2048, 16, 256, 2, 256));
    try expectError(error.ShortInput, p.validateMixDispatch(mix, 3 * 8 * 257 * 2 - 1, 3 * 8 * 2, 3 * 257 * 2, 3 * 2, 3 * 257 * 2));
    try expectError(error.ShortInput, p.validateMixDispatch(mix, 3 * 8 * 257 * 2, 3 * 8 * 2 - 1, 3 * 257 * 2, 3 * 2, 3 * 257 * 2));
    try expectError(error.ShortInput, p.validateMixDispatch(mix, 3 * 8 * 257 * 2, 3 * 8 * 2, 3 * 257 * 2 - 1, 3 * 2, 3 * 257 * 2));
    try expectError(error.ShortInput, p.validateMixDispatch(mix, 3 * 8 * 257 * 2, 3 * 8 * 2, 3 * 257 * 2, 3 * 2 - 1, 3 * 257 * 2));
    try expectError(error.ShortOutput, p.validateMixDispatch(mix, 3 * 8 * 257 * 2, 3 * 8 * 2, 3 * 257 * 2, 3 * 2, 3 * 257 * 2 - 1));
    // Guard against u32 column-loop wrap (col += 128/512) at K near maxInt(u32).
    const wrap_desc = p.Desc{ .payload_off = 0, .s_row_off = 1 << 36, .sign_in_off = 0, .sign_out_off = 0, .n = 16, .k = 0xFFFF_FFF0, .code = 15, .rot_in = 1, .rot_out = 1, .unit = 1.0, .flags = 0, .pad = 0 };
    const wrap_descs = [_]p.Desc{wrap_desc};
    const wrap_call = p.Call{ .tokens = 1, .topk = 1, .num_experts = 1, .desc_base = 0, .desc_stride = 1, .up_desc_base = 0, .x_stride = 0xFFFF_FFF0, .y_stride = 16 };
    try expectError(error.BadShape, p.validateDenseDispatch(&wrap_descs, wrap_call, 1 << 40, 1 << 40, 32));
    try expectError(error.BadShape, p.payloadBytes(15, 16, 0xFFFF_FE00));
    try equal(@as(u64, 16) * p.max_dim, try p.payloadBytes(15, 16, p.max_dim));
    try expectError(error.BadShape, p.validateRotDispatch(.{ .tokens = 1, .k = 0xFFFF_FE00, .rot_in = 512, .x_stride = 0xFFFF_FE00 }, 1 << 40, 1 << 30, 1 << 40));
    try expectError(error.BadDispatch, p.validateMixDispatch(.{ .hidden = 0xFFFF_FF00, .topk = 1, .tokens = 1 }, 1 << 40, 2, 1 << 40, 2, 1 << 40));
}

test "Metal FITQ2: every source entry buffer ABI and threadgroup ceiling is registered" {
    const src = sources.core_fitq2_kernels;
    try expect(std.mem.indexOf(u8, src, "#pragma clang fp contract(off)") != null);
    try expect(std.mem.indexOf(u8, src, "#pragma clang fp reassociate(off)") != null);
    try equal(@as(usize, 0), std.mem.count(u8, src, "\xE2\x80\x94"));
    try equal(@as(usize, 0), std.mem.count(u8, src, "\xE2\x80\x93"));

    try equal(@as(usize, p.entries.len), std.mem.count(u8, src, "[[max_total_threads_per_threadgroup(128)]]\nkernel void tf_metal_fitq2_"));
    try equal(@as(usize, p.entries.len), std.mem.count(u8, src, "max_total_threads_per_threadgroup"));
    try equal(p.entries.len, records.metal.len);

    for (p.entries, records.metal) |entry, launch| {
        try expect(std.mem.endsWith(u8, launch.name, entry.symbol));
        try equal(entry.tg_bytes, launch.tg_memory);
        try equal(p.threads, launch.threads);
        try equal(p.threads, launch.reserved);
        try expect(entry.tg_bytes <= p.max_tg_bytes);
        const head = try std.fmt.allocPrint(std.testing.allocator, "[[max_total_threads_per_threadgroup(128)]]\nkernel void {s}(", .{entry.symbol});
        defer std.testing.allocator.free(head);
        const at = std.mem.indexOf(u8, src, head).?;
        const end = std.mem.indexOfScalarPos(u8, src, at, '{').?;
        const sig = src[at..end];
        try equal(@as(usize, entry.buffers), std.mem.count(u8, sig, "[[buffer("));
        try expect(std.mem.endsWith(u8, std.mem.trim(u8, sig, " \n"), ")"));
    }
}
