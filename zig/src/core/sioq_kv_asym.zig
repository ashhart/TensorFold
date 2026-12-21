//! SiOQ v0.9.8 IntactKV(16) + SWA(64) + ASYM_KV (K:Q8_G32 / V:Q4_G32) and ZenAttention 1-FMA helpers.
const std = @import("std");

pub const sink_tokens: usize = 16;
pub const swa_window: usize = 64;
pub const pin_tokens: usize = sink_tokens + swa_window;
pub const group_size: usize = 32;

/// Bytes per quantized K head in Q8_G32 (8 groups of 2B fp16 scale + 32B int8).
pub fn kQuantHeadBytes(head_dim: usize) usize {
    const groups = head_dim / group_size;
    return head_dim + groups * 2;
}

/// Bytes per quantized V head in ASYM Q4_G32 (8 groups of 2B fp16 scale + 2B fp16 min + 16B packed u4).
pub fn vQuantHeadBytes(head_dim: usize) usize {
    const groups = head_dim / group_size;
    return head_dim / 2 + groups * 4;
}

/// Lossless BF16 pin ring bytes per tensor (K or V) for one layer.
pub fn pinBytes(kv_heads: usize, head_dim: usize) !usize {
    return std.math.mul(usize, try std.math.mul(usize, try std.math.mul(usize, pin_tokens, kv_heads), head_dim), 2);
}

/// Total K buffer bytes for one layer at `capacity` tokens.
pub fn keyBufferBytes(capacity: usize, kv_heads: usize, head_dim: usize) !usize {
    if (head_dim == 0 or head_dim % group_size != 0) return error.InvalidHeadDim;
    const pin = try pinBytes(kv_heads, head_dim);
    const quant = try std.math.mul(usize, try std.math.mul(usize, capacity, kv_heads), kQuantHeadBytes(head_dim));
    return std.math.add(usize, pin, quant);
}

/// Total V buffer bytes for one layer at `capacity` tokens.
pub fn valueBufferBytes(capacity: usize, kv_heads: usize, head_dim: usize) !usize {
    if (head_dim == 0 or head_dim % group_size != 0) return error.InvalidHeadDim;
    const pin = try pinBytes(kv_heads, head_dim);
    const quant = try std.math.mul(usize, try std.math.mul(usize, capacity, kv_heads), vQuantHeadBytes(head_dim));
    return std.math.add(usize, pin, quant);
}

/// Exact ZenAttention 1-FMA softmax stabilization parameters: score' = fma(alpha, dot, beta).
pub const ZenBias = struct {
    alpha: f32,
    beta: f32,
};

/// Return 1-FMA ZenAttention logit scaling and bias for a query head.
pub fn calibrateZen(scale: f32, sink_logit_bias: f32) ZenBias {
    return .{ .alpha = scale, .beta = sink_logit_bias };
}

/// Pack 32 f32 K values into Q8_G32 (2B fp16 scale + 32B int8).
pub fn packKGroup32(src: *const [32]f32, dst_scale: *f16, dst_q: *[32]i8) void {
    var amax: f32 = 0.0;
    for (src) |v| amax = @max(amax, @abs(v));
    const scale_f32: f32 = if (amax > 1e-12) amax / 127.0 else 0.0;
    const scale_f16: f16 = @floatCast(scale_f32);
    dst_scale.* = scale_f16;
    const s: f32 = @floatCast(scale_f16);
    const inv: f32 = if (s > 0.0) 1.0 / s else 0.0;
    for (src, dst_q) |v, *q| {
        const scaled = @round(v * inv);
        const clamped = std.math.clamp(scaled, -127.0, 127.0);
        q.* = @intFromFloat(clamped);
    }
}

/// Unpack 32 Q8_G32 K values back to f32.
pub fn unpackKGroup32(scale: f16, src_q: *const [32]i8, dst: *[32]f32) void {
    const s: f32 = @floatCast(scale);
    for (src_q, dst) |q, *out| out.* = @as(f32, @floatFromInt(q)) * s;
}

/// Pack 32 f32 V values into ASYM Q4_G32 (fp16 scale + fp16 min + 16B packed u4).
pub fn packVGroup32(src: *const [32]f32, dst_scale: *f16, dst_min: *f16, dst_nib: *[16]u8) void {
    var vmin: f32 = src[0];
    var vmax: f32 = src[0];
    for (src[1..]) |v| {
        vmin = @min(vmin, v);
        vmax = @max(vmax, v);
    }
    const min_f16: f16 = @floatCast(vmin);
    const min_rt: f32 = @floatCast(min_f16);
    const span: f32 = @max(0.0, vmax - min_rt);
    const scale_f16: f16 = @floatCast(if (span > 1e-12) span / 15.0 else 0.0);
    dst_scale.* = scale_f16;
    dst_min.* = min_f16;
    const s: f32 = @floatCast(scale_f16);
    const inv: f32 = if (s > 0.0) 1.0 / s else 0.0;
    for (0..16) |i| {
        const q0: u8 = @intFromFloat(std.math.clamp(@round((src[2 * i] - min_rt) * inv), 0.0, 15.0));
        const q1: u8 = @intFromFloat(std.math.clamp(@round((src[2 * i + 1] - min_rt) * inv), 0.0, 15.0));
        dst_nib[i] = q0 | (q1 << 4);
    }
}

/// Unpack 32 ASYM Q4_G32 V values using 1-FMA algebraic dequantization.
pub fn unpackVGroup32(scale: f16, vmin: f16, src_nib: *const [16]u8, dst: *[32]f32) void {
    const s: f32 = @floatCast(scale);
    const m: f32 = @floatCast(vmin);
    for (0..16) |i| {
        const b = src_nib[i];
        dst[2 * i] = @mulAdd(f32, @floatFromInt(b & 0x0F), s, m);
        dst[2 * i + 1] = @mulAdd(f32, @floatFromInt(b >> 4), s, m);
    }
}

test "sioq kv asym: exact RAM savings exceed 17.5% vs Q8_G32 and 57% vs BF16 at 32K/64K" {
    const kv_heads: usize = 2;
    const head_dim: usize = 256;
    for ([_]usize{ 32768, 65536 }) |cap| {
        const asym_bytes = (try keyBufferBytes(cap, kv_heads, head_dim)) + (try valueBufferBytes(cap, kv_heads, head_dim));
        const q8_bytes = cap * kv_heads * kQuantHeadBytes(head_dim) * 2;
        const bf16_bytes = cap * kv_heads * head_dim * 4;
        const ratio_vs_q8 = @as(f64, @floatFromInt(asym_bytes)) / @as(f64, @floatFromInt(q8_bytes));
        const ratio_vs_bf16 = @as(f64, @floatFromInt(asym_bytes)) / @as(f64, @floatFromInt(bf16_bytes));
        try std.testing.expect(ratio_vs_q8 <= 0.825);
        try std.testing.expect(ratio_vs_bf16 <= 0.43);
    }
}

test "sioq kv asym: Q8_G32 K and ASYM Q4_G32 V round-trip accuracy and 1-FMA ZenAttention" {
    var k_in: [32]f32 = undefined;
    var v_in: [32]f32 = undefined;
    for (0..32) |i| {
        const x = (@as(f32, @floatFromInt(i)) - 15.5) * 0.13;
        k_in[i] = x;
        v_in[i] = x * 0.8 + 1.25;
    }
    var ks: f16 = 0;
    var kq: [32]i8 = undefined;
    var k_out: [32]f32 = undefined;
    packKGroup32(&k_in, &ks, &kq);
    unpackKGroup32(ks, &kq, &k_out);

    var vs: f16 = 0;
    var vm: f16 = 0;
    var vq: [16]u8 = undefined;
    var v_out: [32]f32 = undefined;
    packVGroup32(&v_in, &vs, &vm, &vq);
    unpackVGroup32(vs, vm, &vq, &v_out);

    var k_max_err: f32 = 0;
    var v_max_err: f32 = 0;
    for (0..32) |i| {
        k_max_err = @max(k_max_err, @abs(k_in[i] - k_out[i]));
        v_max_err = @max(v_max_err, @abs(v_in[i] - v_out[i]));
    }
    try std.testing.expect(k_max_err < 0.02);
    try std.testing.expect(v_max_err < 0.15);

    const zb = calibrateZen(0.0625, 0.0);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), @mulAdd(f32, zb.alpha, 8.0, zb.beta), 1e-7);
}
