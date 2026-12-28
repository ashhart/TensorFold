//! Shared FITQ 2.0 Metal contract specs, fixtures, planted shader faults, and multi-order sum simulator.
const std = @import("std");
const c = @import("contract").spec;
const g = @import("contract").gates;
const plan = @import("fitq2_plan");
const oracle = plan.oracle;

pub const Kind = enum { dequant, rot_in, dense, moe, moe_gu, moe_mix };
pub const Fault = enum { none, drop_s_row, fwht_f16, dense_f16, moe_f16, swiglu_f16, mix_f16 };

fn noDepth(_: c.Shape) usize {
    return 0;
}

fn rotDepth(s: c.Shape) usize {
    return std.math.log2_int(usize, s.n);
}

fn kDepth(s: c.Shape) usize {
    return s.k;
}

const dequant_served = [_]c.Shape{
    .{ .rows = 2, .n = 1, .k = 144 },  .{ .rows = 2, .n = 2, .k = 144 },
    .{ .rows = 2, .n = 3, .k = 144 },  .{ .rows = 2, .n = 4, .k = 144 },
    .{ .rows = 2, .n = 5, .k = 144 },  .{ .rows = 2, .n = 6, .k = 144 },
    .{ .rows = 2, .n = 7, .k = 144 },  .{ .rows = 2, .n = 8, .k = 144 },
    .{ .rows = 2, .n = 9, .k = 144 },  .{ .rows = 2, .n = 10, .k = 144 },
    .{ .rows = 2, .n = 11, .k = 144 }, .{ .rows = 2, .n = 12, .k = 144 },
    .{ .rows = 2, .n = 13, .k = 144 }, .{ .rows = 2, .n = 14, .k = 144 },
    .{ .rows = 2, .n = 15, .k = 144 }, .{ .rows = 2, .n = 16, .k = 256 },
};
const rot_served = [_]c.Shape{
    .{ .rows = 2, .n = 128, .k = 256 },
    .{ .rows = 2, .n = 256, .k = 512 },
    .{ .rows = 2, .n = 512, .k = 512 },
};
const dense_served = [_]c.Shape{
    .{ .rows = 1, .n = 128, .k = 128 },
    .{ .rows = 17, .n = 128, .k = 128 },
    .{ .rows = 2, .n = 64, .k = 64 },
    .{ .rows = 2, .n = 256, .k = 256 },
    .{ .rows = 2, .n = 512, .k = 512 },
};
const moe_served = [_]c.Shape{
    .{ .rows = 2, .n = 128, .k = 128 },
    .{ .rows = 2, .n = 256, .k = 256 },
    .{ .rows = 2, .n = 128, .k = 512 },
};
const moe_gu_served = [_]c.Shape{
    .{ .rows = 2, .n = 128, .k = 128 },
    .{ .rows = 2, .n = 64, .k = 64 },
    .{ .rows = 2, .n = 256, .k = 256 },
    .{ .rows = 2, .n = 512, .k = 512 },
};
const moe_mix_served = [_]c.Shape{
    .{ .rows = 3, .n = 257, .k = 8 },
    .{ .rows = 1, .n = 128, .k = 8 },
    .{ .rows = 2, .n = 512, .k = 8 },
};

pub fn specFor(kind: Kind, fault: Fault) c.Spec {
    const name: []const u8 = switch (kind) {
        .dequant => if (fault == .none) "Metal FITQ2 tf_metal_fitq2_dequant" else "control: Metal FITQ2 tf_metal_fitq2_dequant drops s_row",
        .rot_in => if (fault == .none) "Metal FITQ2 tf_metal_fitq2_rot_in_bf16" else "control: Metal FITQ2 tf_metal_fitq2_rot_in_bf16 fp16 fwht sums",
        .dense => if (fault == .none) "Metal FITQ2 tf_metal_fitq2_dense_bf16" else "control: Metal FITQ2 tf_metal_fitq2_dense_bf16 fp16 dot sums",
        .moe => if (fault == .none) "Metal FITQ2 tf_metal_fitq2_moe_bf16" else "control: Metal FITQ2 tf_metal_fitq2_moe_bf16 fp16 dot sums",
        .moe_gu => if (fault == .none) "Metal FITQ2 tf_metal_fitq2_moe_gu_swiglu_bf16" else "control: Metal FITQ2 tf_metal_fitq2_moe_gu_swiglu_bf16 fp16 up sums",
        .moe_mix => if (fault == .none) "Metal FITQ2 tf_metal_fitq2_moe_mix_bf16" else "control: Metal FITQ2 tf_metal_fitq2_moe_mix_bf16 fp16 expert sums",
    };
    return switch (kind) {
        .dequant => .{
            .name = name,
            .accum = .none,
            .depth = noDepth,
            .out = .raw,
            .nan = .{ .stated = "NaN, +Inf, or -Inf in s_row propagates per row to w_out; finite rows and q_out stay bit-exact" },
            .tiles = .{ .{ .size = 1, .step = 1, .min = 1 }, .{}, .{ .size = 128, .step = 16, .min = 16 } },
            .served = &dequant_served,
        },
        .rot_in => .{
            .name = name,
            .accum = .f32,
            .depth = rotDepth,
            .out = .f32,
            .nan = .{ .stated = "NaN, +Inf, or -Inf propagates through FWHT in FP32; finite tokens stay bit-exact" },
            .tiles = .{ .{ .size = 1, .step = 1, .min = 1 }, .{}, .{} },
            .served = &rot_served,
            .sums = .{ .f16 = 100, .bf16 = 100, .why = "256-point Sylvester FWHT cancellation requires FP32 butterflies" },
        },
        .dense => .{
            .name = name,
            .accum = .f32,
            .depth = kDepth,
            .out = .bf16,
            .nan = .{ .stated = "NaN, +Inf, or -Inf propagates through FP32 dot and BF16 store; finite tokens stay bit-exact" },
            .tiles = .{ .{ .size = 8, .step = 1, .min = 1 }, .{}, .{} },
            .served = &dense_served,
            .sums = .{ .f16 = 100, .bf16 = 100, .why = "512-term dot cancellation is exact in FP32 and misses by 256x in FP16/BF16" },
        },
        .moe => .{
            .name = name,
            .accum = .f32,
            .depth = kDepth,
            .out = .bf16,
            .nan = .{ .stated = "NaN, +Inf, or -Inf propagates on active routes; inactive routes write 0x0000 and finite routes stay bit-exact" },
            .tiles = .{ .{ .size = 1, .step = 1, .min = 1 }, .{}, .{} },
            .served = &moe_served,
            .sums = .{ .f16 = 100, .bf16 = 100, .why = "512-term routed dot cancellation is exact in FP32 and misses by 256x in FP16/BF16" },
        },
        .moe_gu => .{
            .name = name,
            .accum = .f32,
            .depth = kDepth,
            .out = .bf16,
            .nan = .{ .stated = "NaN and signed infinities propagate through gate/up SwiGLU; inactive routes write 0x0000 and finite routes stay bit-exact" },
            .tiles = .{ .{ .size = 1, .step = 1, .min = 1 }, .{}, .{} },
            .served = &moe_gu_served,
            .sums = .{ .f16 = 100, .bf16 = 100, .why = "512-term fused up_proj cancellation is exact in FP32 and misses by 256x in FP16/BF16" },
        },
        .moe_mix => .{
            .name = name,
            .accum = .f32,
            .depth = kDepth,
            .out = .bf16,
            .nan = .{ .stated = "NaN, +Inf, or -Inf in expert slots propagates per channel; finite tokens stay bit-exact" },
            .tiles = .{ .{ .size = 1, .step = 1, .min = 1 }, .{ .size = 128, .step = 1, .min = 1 }, .{} },
            .served = &moe_mix_served,
            .sums = .{ .f16 = 100, .bf16 = 100, .why = "8-expert cancellation is exact in FP32 and misses by 256x in FP16/BF16" },
        },
    };
}

pub fn align256(v: u64) u64 {
    return (v + 255) & ~@as(u64, 255);
}

pub fn fillPrng(dst: []u8, seed: u32) void {
    var st = seed;
    for (dst) |*v| {
        st = st *% 1664525 +% 1013904223;
        v.* = @truncate(st >> 16);
    }
}

pub fn fillBf16Input(dst: []u16, seed: u32) void {
    var st = seed;
    for (dst, 0..) |*v, i| {
        st = st *% 1664525 +% 1013904223;
        const mag = @as(f32, @floatFromInt(@as(i32, @intCast((st >> 16) % 29)) - 14)) * 0.0625;
        v.* = oracle.bf16(if (i % 31 == 0) -0.0 else mag);
    }
}

pub fn matchF32Bits(got: f32, want: f32) bool {
    if (!std.math.isFinite(want)) return c.classOf(got) == c.classOf(want);
    if (!std.math.isFinite(got)) return false;
    return @as(u32, @bitCast(got)) == @as(u32, @bitCast(want));
}

pub fn matchBf16Bits(got: u16, want: u16) bool {
    const gf = oracle.bf16ToF32(got);
    const wf = oracle.bf16ToF32(want);
    if (!std.math.isFinite(wf)) return c.classOf(gf) == c.classOf(wf);
    if (!std.math.isFinite(gf)) return false;
    return got == want;
}

pub fn roundAs(v: f64, acc: c.Accum) f64 {
    return switch (acc) {
        .f32 => @floatCast(@as(f32, @floatCast(v))),
        .f16 => @floatCast(@as(f16, @floatCast(v))),
        .bf16 => @floatCast(c.fromBf16(c.toBf16(@floatCast(v)))),
        .none => v,
    };
}

pub fn sumOrder(vals: []const f64, acc: c.Accum, order: g.Order) f64 {
    if (vals.len == 0) return 0;
    switch (order) {
        .sequential => {
            var s: f64 = 0;
            for (vals) |v| s = roundAs(s + roundAs(v, acc), acc);
            return s;
        },
        .pairwise => {
            if (vals.len == 1) return roundAs(vals[0], acc);
            std.debug.assert(vals.len <= 1024);
            var tmp: [1024]f64 = undefined;
            var n = vals.len;
            for (vals, 0..) |v, i| tmp[i] = roundAs(v, acc);
            while (n > 1) {
                var out: usize = 0;
                var i: usize = 0;
                while (i + 1 < n) : (i += 2) {
                    tmp[out] = roundAs(tmp[i] + tmp[i + 1], acc);
                    out += 1;
                }
                if (i < n) {
                    tmp[out] = tmp[i];
                    out += 1;
                }
                n = out;
            }
            return tmp[0];
        },
        .strided => {
            var s0: f64 = 0;
            var s1: f64 = 0;
            for (vals, 0..) |v, i| {
                if ((i & 1) == 0) {
                    s0 = roundAs(s0 + roundAs(v, acc), acc);
                } else {
                    s1 = roundAs(s1 + roundAs(v, acc), acc);
                }
            }
            return roundAs(s0 + s1, acc);
        },
    }
}

pub fn appendMatrix(a: std.mem.Allocator, weights: *std.ArrayList(u8), code: u32, n: u32, k: u32, rot_in: u32, rot_out: u32, flags: u32, seed: u32) !plan.Desc {
    const p_off = align256(weights.items.len);
    const p_bytes = try plan.payloadBytes(code, n, k);
    const s_off = align256(p_off + p_bytes);
    const s_bytes = try plan.scaleBytes(n);
    const si_off = align256(s_off + s_bytes);
    const si_bytes: u64 = if (rot_in > 1) plan.signBytes(k) else 0;
    const so_off = align256(si_off + si_bytes);
    const so_bytes: u64 = if (rot_out > 1) plan.signBytes(n) else 0;
    const end = align256(so_off + so_bytes);
    const old_len = weights.items.len;
    try weights.resize(a, @intCast(end));
    @memset(weights.items[old_len..], 0);
    fillPrng(weights.items[@intCast(p_off)..][0..@intCast(p_bytes)], seed);
    for (0..n) |r| {
        const sr: f32 = 0.25 + @as(f32, @floatFromInt((r + seed) % 17)) * 0.03125;
        std.mem.writeInt(u32, weights.items[@intCast(s_off + r * 4)..][0..4], @bitCast(sr), .little);
    }
    if (rot_in > 1) fillPrng(weights.items[@intCast(si_off)..][0..@intCast(si_bytes)], seed +% 17);
    if (rot_out > 1) fillPrng(weights.items[@intCast(so_off)..][0..@intCast(so_bytes)], seed +% 31);
    return .{
        .payload_off = p_off,
        .s_row_off = s_off,
        .sign_in_off = si_off,
        .sign_out_off = so_off,
        .n = n,
        .k = k,
        .code = code,
        .rot_in = rot_in,
        .rot_out = rot_out,
        .unit = if (code == plan.plain8_code) 1.0 else (0.03125 + @as(f32, @floatFromInt(code % 5)) * 0.0078125),
        .flags = flags,
        .pad = 0,
    };
}

pub fn appendPlain8Matrix(a: std.mem.Allocator, weights: *std.ArrayList(u8), n: u32, k: u32, q_fill: u8, s_row_val: f32, flags: u32) !plan.Desc {
    const p_off = align256(weights.items.len);
    const p_bytes = try plan.payloadBytes(plan.plain8_code, n, k);
    const s_off = align256(p_off + p_bytes);
    const s_bytes = try plan.scaleBytes(n);
    const end = align256(s_off + s_bytes);
    const old_len = weights.items.len;
    try weights.resize(a, @intCast(end));
    @memset(weights.items[old_len..], 0);
    @memset(weights.items[@intCast(p_off)..][0..@intCast(p_bytes)], q_fill);
    for (0..n) |r| {
        std.mem.writeInt(u32, weights.items[@intCast(s_off + r * 4)..][0..4], @bitCast(s_row_val), .little);
    }
    return .{ .payload_off = p_off, .s_row_off = s_off, .sign_in_off = 0, .sign_out_off = 0, .n = n, .k = k, .code = plan.plain8_code, .rot_in = 1, .rot_out = 1, .unit = 1.0, .flags = flags, .pad = 0 };
}

pub fn setRowScale(weights: []u8, desc: plan.Desc, row: usize, val: f32) void {
    std.mem.writeInt(u32, weights[@intCast(desc.s_row_off + row * 4)..][0..4], @bitCast(val), .little);
}

pub fn fillStressVectorF32(dst: []f32, block: usize) void {
    @memset(dst, 0.0);
    if (block < 130 or dst.len % block != 0) return;
    var base: usize = 0;
    while (base < dst.len) : (base += block) {
        dst[base] = 16384.0;
        for (1..129) |j| dst[base + j] = 0.03125;
        dst[base + block - 1] = -16384.0;
    }
}

pub fn fillStressVectorBf16(dst: []u16, block: usize) void {
    @memset(dst, 0);
    if (block < 130 or dst.len % block != 0) return;
    var base: usize = 0;
    while (base < dst.len) : (base += block) {
        dst[base] = oracle.bf16(16384.0);
        for (1..129) |j| dst[base + j] = oracle.bf16(0.03125);
        dst[base + block - 1] = oracle.bf16(-16384.0);
    }
}

pub fn simRotIn(x_bytes: []const u8, signs: []const u8, call: plan.RotCall, acc: c.Accum, order: g.Order, out: []f64) void {
    var terms: [1024]f64 = undefined;
    const b: usize = call.rot_in;
    const k: usize = call.k;
    const stride: usize = call.x_stride;
    const x_u16 = std.mem.bytesAsSlice(u16, x_bytes);
    const rt: f64 = @floatCast(oracle.root(b));
    for (0..call.tokens) |tok| {
        var base: usize = 0;
        while (base < k) : (base += b) {
            for (0..b) |r| {
                for (0..b) |j| {
                    const v: f64 = @floatCast(oracle.neg(oracle.bf16ToF32(x_u16[tok * stride + base + j]), oracle.sign(signs, base + j)));
                    terms[j] = if ((@popCount(r & j) & 1) != 0) -v else v;
                }
                out[tok * k + base + r] = sumOrder(terms[0..b], acc, order) / rt;
            }
        }
    }
}

pub fn simDot(weights: []const u8, desc: plan.Desc, x_bytes: []const u8, out_rows: usize, topk: usize, acc: c.Accum, order: g.Order, out: []f64) void {
    var terms: [1024]f64 = undefined;
    const n: usize = desc.n;
    const k: usize = desc.k;
    const centre: f64 = @floatCast(oracle.centres[desc.code]);
    const x_u16 = std.mem.bytesAsSlice(u16, x_bytes);
    for (0..out_rows) |row_idx| {
        const tok = row_idx / topk;
        for (0..n) |r| {
            for (0..k) |col| {
                const w: f64 = @as(f64, @floatFromInt(oracle.integer(weights, desc, r, col))) - centre;
                terms[col] = w * @as(f64, @floatCast(oracle.bf16ToF32(x_u16[tok * k + col])));
            }
            out[row_idx * n + r] = @floatCast(oracle.bf16ToF32(oracle.bf16(@floatCast(sumOrder(terms[0..k], acc, order)))));
        }
    }
}

pub fn simMoeGu(weights: []const u8, gd: plan.Desc, ud: plan.Desc, x_bytes: []const u8, out_rows: usize, topk: usize, acc: c.Accum, order: g.Order, out: []f64) void {
    var tg: [1024]f64 = undefined;
    var tu: [1024]f64 = undefined;
    const n: usize = gd.n;
    const k: usize = gd.k;
    const cg: f64 = @floatCast(oracle.centres[gd.code]);
    const cu: f64 = @floatCast(oracle.centres[ud.code]);
    const x_f32 = std.mem.bytesAsSlice(f32, x_bytes);
    for (0..out_rows) |row_idx| {
        const tok = row_idx / topk;
        for (0..n) |r| {
            for (0..k) |col| {
                const xv: f64 = @floatCast(x_f32[tok * k + col]);
                tg[col] = (@as(f64, @floatFromInt(oracle.integer(weights, gd, r, col))) - cg) * xv;
                tu[col] = (@as(f64, @floatFromInt(oracle.integer(weights, ud, r, col))) - cu) * xv;
            }
            const g_sr: f32 = @bitCast(std.mem.readInt(u32, weights[@intCast(gd.s_row_off + r * 4)..][0..4], .little));
            const u_sr: f32 = @bitCast(std.mem.readInt(u32, weights[@intCast(ud.s_row_off + r * 4)..][0..4], .little));
            const g_bf = oracle.bf16ToF32(oracle.bf16(@as(f32, @floatCast(sumOrder(tg[0..k], acc, order))) * g_sr));
            const u_bf = oracle.bf16ToF32(oracle.bf16(@as(f32, @floatCast(sumOrder(tu[0..k], acc, order))) * u_sr));
            const ex: f32 = @exp(-@abs(g_bf));
            const silu_bf = oracle.bf16ToF32(oracle.bf16((if (g_bf < 0.0) g_bf * ex else g_bf) / (1.0 + ex)));
            out[row_idx * n + r] = @floatCast(oracle.bf16ToF32(oracle.bf16(silu_bf * u_bf)));
        }
    }
}

pub fn simMoeMix(mix_exp: []const u16, mix_w: []const u16, call: plan.MixCall, acc: c.Accum, order: g.Order, out: []f64) void {
    var terms: [1024]f64 = undefined;
    const h: usize = call.hidden;
    const topk: usize = call.topk;
    for (0..call.tokens) |tok| for (0..h) |d| {
        for (0..topk) |j| {
            const slot = tok * topk + j;
            const prod = oracle.bf16ToF32(mix_exp[slot * h + d]) * oracle.bf16ToF32(mix_w[slot]);
            terms[j] = @floatCast(oracle.bf16ToF32(oracle.bf16(prod)));
        }
        out[tok * h + d] = @floatCast(oracle.bf16ToF32(oracle.bf16(@floatCast(sumOrder(terms[0..topk], acc, order)))));
    };
}

const Mutation = struct { needle: []const u8, replacement: []const u8, hits: usize };

fn mutationFor(fault: Fault) Mutation {
    return switch (fault) {
        .none => unreachable,
        .drop_s_row => .{
            .needle = "return (code == 15u) ? (acc * s_row) : ((acc * unit) * s_row);",
            .replacement = "return (code == 15u) ? acc : (acc * unit);",
            .hits = 1,
        },
        .fwht_f16 => .{
            .needle = "            x[j] = a + c;\n            x[j + h] = a - c;",
            .replacement = "            x[j] = float(half(a) + half(c));\n            x[j + h] = float(half(a) - half(c));",
            .hits = 1,
        },
        .dense_f16 => .{
            .needle = "for (uint rk = 0u; rk < 16u; ++rk) sum = sum + (w16[rk] * xp[rk]);",
            .replacement = "for (uint rk = 0u; rk < 16u; ++rk) sum = float(half(sum) + half(w16[rk] * xp[rk]));",
            .hits = 2,
        },
        .moe_f16 => .{
            .needle = "for (uint rk = 0u; rk < 16u; ++rk) sum = sum + ((float(q16[rk]) - centre) * xp[rk]);",
            .replacement = "for (uint rk = 0u; rk < 16u; ++rk) sum = float(half(sum) + half((float(q16[rk]) - centre) * xp[rk]));",
            .hits = 2,
        },
        .swiglu_f16 => .{
            .needle = "                    su = su + ((float(qu[rk]) - cu) * xv);",
            .replacement = "                    su = float(half(su) + half((float(qu[rk]) - cu) * xv));",
            .hits = 1,
        },
        .mix_f16 => .{
            .needle = "        sum = sum + tf_fitq2_bf16_to_f32(tf_fitq2_bf16(prod));",
            .replacement = "        sum = float(half(sum) + half(tf_fitq2_bf16_to_f32(tf_fitq2_bf16(prod))));",
            .hits = 1,
        },
    };
}

/// Returns an allocated copy of `source` with one verified planted fault applied.
pub fn faultSource(a: std.mem.Allocator, source: []const u8, fault: Fault) ![]u8 {
    const m = mutationFor(fault);
    if (std.mem.count(u8, source, m.needle) != m.hits) return error.Fitq2FaultAnchorMissing;
    const out = try a.alloc(u8, std.mem.replacementSize(u8, source, m.needle, m.replacement));
    _ = std.mem.replace(u8, source, m.needle, m.replacement, out);
    return out;
}
