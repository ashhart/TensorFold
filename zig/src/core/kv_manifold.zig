//! ManifoldKV (FWHT-256 + Lloyd-Max 2/3/4/5-bit + exact 4-token FP16 sinks) layout and host reference.
const std = @import("std");

pub const head_dim: usize = 256;
pub const num_sinks: usize = 4;
pub const scale_bytes: usize = 2;

pub const Format = enum(u8) {
    manifold_2b = 2,
    manifold_3b = 3,
    manifold_4b = 4,
    manifold_5b = 5,
    manifold_s4d_2b = 12,

    /// Bits per quantized coordinate (2, 3, 4, or 5).
    pub fn bits(f: Format) u8 {
        return switch (f) {
            .manifold_s4d_2b => 2,
            else => @backingInt(f),
        };
    }

    /// 32B-aligned split-plane payload bytes for one 256-dim head vector (scales stored in a separate FP16 array).
    pub fn payloadBytes(f: Format) usize {
        return switch (f) {
            .manifold_2b, .manifold_s4d_2b => 64,
            .manifold_3b => 96,
            .manifold_4b => 128,
            .manifold_5b => 160,
        };
    }

    /// Payload bytes for one head row of `dim` coordinates (must be a positive multiple of 256).
    pub fn rowPayloadBytes(f: Format, dim: usize) !usize {
        if (dim == 0 or dim % head_dim != 0) return error.InvalidHeadDim;
        return (dim / head_dim) * f.payloadBytes();
    }

    /// FP16 scale bytes for one head row of `dim` coordinates (one FP16 scale per 256-dim block).
    pub fn rowScaleBytes(dim: usize) !usize {
        if (dim == 0 or dim % head_dim != 0) return error.InvalidHeadDim;
        return (dim / head_dim) * scale_bytes;
    }

    /// Exact FP16 attention sink buffer bytes per layer for `kv_heads` heads (K + V, `num_sinks` tokens).
    pub fn sinkBytesPerLayer(kv_heads: usize, dim: usize) !usize {
        if (dim == 0 or dim % head_dim != 0) return error.InvalidHeadDim;
        return try std.math.mul(usize, try std.math.mul(usize, num_sinks * 2, kv_heads), dim * 2);
    }

    /// Total quantized K + V storage bytes (payloads + separate FP16 scales) across `layers`, `kv_heads`, and `cap`.
    pub fn cacheBytes(f: Format, layers: usize, kv_heads: usize, cap: usize, dim: usize) !usize {
        const pb = try f.rowPayloadBytes(dim);
        const sb = try rowScaleBytes(dim);
        const per_row = try std.math.add(usize, pb, sb);
        const per_layer = try std.math.mul(usize, try std.math.mul(usize, 2 * kv_heads, cap), per_row);
        return try std.math.mul(usize, layers, per_layer);
    }

    /// Parse CLI format token (`manifold_2b`, `manifold_s4d_2b`, `manifold_3b`, `manifold_4b`, `manifold_5b`).
    pub fn parse(text: []const u8) ?Format {
        if (std.mem.eql(u8, text, "manifold_2b")) return .manifold_2b;
        if (std.mem.eql(u8, text, "manifold_s4d_2b")) return .manifold_s4d_2b;
        if (std.mem.eql(u8, text, "manifold_3b")) return .manifold_3b;
        if (std.mem.eql(u8, text, "manifold_4b")) return .manifold_4b;
        if (std.mem.eql(u8, text, "manifold_5b")) return .manifold_5b;
        return null;
    }
};

pub const cb2 = [4]f32{ -1.5104176, -0.4527800, 0.4527800, 1.5104176 };

pub const cb3 = [8]f32{
    -2.1519457, -1.3439093, -0.7560053, -0.2450942,
    0.2450942,  0.7560053,  1.3439093,  2.1519457,
};

pub const cb4 = [16]f32{
    -2.7325926, -2.0690169, -1.6180494, -1.2561598,
    -0.9423438, -0.6567580, -0.3880492, -0.1283978,
    0.1283978,  0.3880492,  0.6567580,  0.9423438,
    1.2561598,  1.6180494,  2.0690169,  2.7325926,
};

pub const cb5 = [32]f32{
    -3.2607325, -2.6911196, -2.3177394, -2.0287284,
    -1.7872332, -1.5762281, -1.3863403, -1.2118044,
    -1.0487833, -0.8945651, -0.7471357, -0.6049336,
    -0.4666995, -0.3313783, -0.1980518, -0.0658897,
    0.0658897,  0.1980518,  0.3313783,  0.4666995,
    0.6049336,  0.7471357,  0.8945651,  1.0487833,
    1.2118044,  1.3863403,  1.5762281,  1.7872332,
    2.0287284,  2.3177394,  2.6911196,  3.2607325,
};

/// Return the symmetric N(0, 1) Lloyd-Max codebook slice for `format`.
pub fn codebook(format: Format) []const f32 {
    return switch (format) {
        .manifold_2b, .manifold_s4d_2b => &cb2,
        .manifold_3b => &cb3,
        .manifold_4b => &cb4,
        .manifold_5b => &cb5,
    };
}

/// Signed-4D 16-Shape (S4D-2b) universal N(0, I_4) positive-orthant codebook (16 shapes x 16 signs = 256 codewords).
pub const s4d_shapes16 = [16][4]f32{
    .{ 0.3606643, 0.3606643, 0.3606643, 0.3606643 },
    .{ 1.1860672, 0.4364638, 0.4364638, 0.4364638 },
    .{ 0.4364638, 1.1860672, 0.4364638, 0.4364638 },
    .{ 0.4364638, 0.4364638, 1.1860672, 0.4364638 },
    .{ 0.4364638, 0.4364638, 0.4364638, 1.1860672 },
    .{ 1.4812199, 1.4812199, 0.5284678, 0.5284678 },
    .{ 1.4812199, 0.5284678, 1.4812199, 0.5284678 },
    .{ 1.4812199, 0.5284678, 0.5284678, 1.4812199 },
    .{ 0.5284678, 1.4812199, 1.4812199, 0.5284678 },
    .{ 0.5284678, 1.4812199, 0.5284678, 1.4812199 },
    .{ 0.5284678, 0.5284678, 1.4812199, 1.4812199 },
    .{ 2.3034594, 0.5920911, 0.5920911, 0.5920911 },
    .{ 0.5920911, 2.3034594, 0.5920911, 0.5920911 },
    .{ 0.5920911, 0.5920911, 2.3034594, 0.5920911 },
    .{ 0.5920911, 0.5920911, 0.5920911, 2.3034594 },
    .{ 1.4932555, 1.4932555, 1.4932555, 1.4932555 },
};

pub fn s4dEncode4(x: [4]f32) u8 {
    var sgn: u8 = 0;
    var a: [4]f32 = undefined;
    for (0..4) |j| {
        if (x[j] < 0.0) sgn |= (@as(u8, 1) << @intCast(j));
        a[j] = @abs(x[j]);
    }
    var best_dist: f32 = std.math.inf(f32);
    var best_k: u8 = 0;
    for (0..16) |k| {
        var d2: f32 = 0.0;
        for (0..4) |j| {
            const diff = a[j] - s4d_shapes16[k][j];
            d2 += diff * diff;
        }
        if (d2 < best_dist) {
            best_dist = d2;
            best_k = @intCast(k);
        }
    }
    return (sgn << 4) | best_k;
}

pub fn s4dDecode4(code: u8) [4]f32 {
    const sh: usize = code & 15;
    const sg: u8 = code >> 4;
    var out: [4]f32 = undefined;
    for (0..4) |j| {
        const mag = s4d_shapes16[sh][j];
        out[j] = if (((sg >> @intCast(j)) & 1) != 0) -mag else mag;
    }
    return out;
}

pub fn packScaleWithGate(positive_scale: f32, use_dc: bool) u16 {
    const clamped: f32 = if (!(positive_scale > 0.0)) 0.0 else if (positive_scale > 65504.0) 65504.0 else positive_scale;
    const mag: u16 = @as(u16, @bitCast(@as(f16, @floatCast(clamped)))) & 0x7FFF;
    return if (use_dc) (mag | 0x8000) else mag;
}

pub fn unpackScaleWithGate(packed_u16: u16) struct { scale: f32, use_dc: bool } {
    return .{
        .scale = @floatCast(@as(f16, @bitCast(packed_u16 & 0x7FFF))),
        .use_dc = (packed_u16 & 0x8000) != 0,
    };
}

/// Exact normalized FWHT-256 in place (orthonormal, self-inverse, factor 1/16).
pub fn fwht256(v: *[head_dim]f32) void {
    var stride: usize = 1;
    while (stride < head_dim) : (stride <<= 1) {
        var i: usize = 0;
        while (i < head_dim) : (i += stride * 2) {
            for (0..stride) |j| {
                const a = v[i + j];
                const b = v[i + j + stride];
                v[i + j] = a + b;
                v[i + j + stride] = a - b;
            }
        }
    }
    const inv: f32 = 1.0 / 16.0;
    for (v) |*x| x.* *= inv;
}

/// Nearest Lloyd-Max centroid index in `cb` for standardized scalar `u`.
pub fn nearestCode(cb: []const f32, u: f32) u8 {
    var lo: usize = 0;
    var hi: usize = cb.len - 1;
    while (lo < hi) {
        const mid = (lo + hi) >> 1;
        const thresh = 0.5 * (cb[mid] + cb[mid + 1]);
        if (u > thresh) lo = mid + 1 else hi = mid;
    }
    return @intCast(lo);
}

/// Pack 256 codebook indices into split-plane `qs` and write the FP16 `scale_out` (matching `tf_kv_manifold`).
pub fn packPayload(format: Format, scale: f32, codes: *const [head_dim]u8, qs: []u8, scale_out: *u16) void {
    std.debug.assert(qs.len >= format.payloadBytes());
    const clamped: f32 = if (!(scale > 0.0)) 0.0 else if (scale > 65504.0) 65504.0 else scale;
    scale_out.* = @bitCast(@as(f16, @floatCast(clamped)));
    switch (format) {
        .manifold_s4d_2b => {
            std.debug.assert(qs.len >= 64);
            for (0..64) |i| qs[i] = codes[i];
        },
        .manifold_2b => {
            for (0..32) |g| {
                var p: u16 = 0;
                for (0..8) |m| p |= @as(u16, codes[g * 8 + m] & 3) << @intCast(m * 2);
                std.mem.writeInt(u16, qs[g * 2 ..][0..2], p, .little);
            }
        },
        .manifold_3b => {
            for (0..32) |g| {
                var lo: u16 = 0;
                var hi: u8 = 0;
                for (0..8) |m| {
                    const c = codes[g * 8 + m] & 7;
                    lo |= @as(u16, c & 3) << @intCast(m * 2);
                    hi |= @as(u8, (c >> 2) & 1) << @intCast(m);
                }
                std.mem.writeInt(u16, qs[g * 2 ..][0..2], lo, .little);
                qs[64 + g] = hi;
            }
        },
        .manifold_4b => {
            for (0..32) |g| {
                var p: u32 = 0;
                for (0..8) |m| p |= @as(u32, codes[g * 8 + m] & 15) << @intCast(m * 4);
                std.mem.writeInt(u32, qs[g * 4 ..][0..4], p, .little);
            }
        },
        .manifold_5b => {
            for (0..32) |g| {
                var lo: u32 = 0;
                var hi: u8 = 0;
                for (0..8) |m| {
                    const c = codes[g * 8 + m] & 31;
                    lo |= @as(u32, c & 15) << @intCast(m * 4);
                    hi |= @as(u8, (c >> 4) & 1) << @intCast(m);
                }
                std.mem.writeInt(u32, qs[g * 4 ..][0..4], lo, .little);
                qs[128 + g] = hi;
            }
        },
    }
}

/// Quantize one rotated 256-dim vector into split-plane `qs` + separate FP16 `scale_out`.
pub fn quantizeRotated(
    format: Format,
    is_key: bool,
    rot: *const [head_dim]f32,
    qs: []u8,
    scale_out: *u16,
    pos: ?usize,
    sink_fp16: ?[]u16,
    sink_mask: ?*u32,
) void {
    if (pos) |p| {
        if (p < num_sinks) {
            if (sink_fp16) |sbuf| {
                const off = p * head_dim;
                for (0..head_dim) |d| sbuf[off + d] = @bitCast(@as(f16, @floatCast(rot[d])));
                if (sink_mask) |mask| mask.* |= (@as(u32, 1) << @intCast(p));
            }
        }
    }
    var norm_sq: f64 = 0.0;
    for (rot) |x| norm_sq += @as(f64, x) * @as(f64, x);
    const sigma = @sqrt(norm_sq / @as(f64, head_dim));
    const inv_sigma: f32 = if (sigma > 1e-12) @floatCast(1.0 / sigma) else 0.0;
    if (format == .manifold_s4d_2b) {
        std.debug.assert(qs.len >= 64);
        var dot_xc: f64 = 0.0;
        var dot_cc: f64 = 0.0;
        for (0..64) |b| {
            const off = b * 4;
            const c = s4dEncode4(.{
                rot[off + 0] * inv_sigma,
                rot[off + 1] * inv_sigma,
                rot[off + 2] * inv_sigma,
                rot[off + 3] * inv_sigma,
            });
            qs[b] = c;
            const dec = s4dDecode4(c);
            for (0..4) |j| {
                const cv: f64 = dec[j];
                dot_xc += @as(f64, rot[off + j]) * cv;
                if (!is_key) dot_cc += cv * cv;
            }
        }
        const scale_f64: f64 = if (is_key)
            (if (dot_xc > 1e-12 * norm_sq) norm_sq / dot_xc else (if (norm_sq > 0.0) sigma else 0.0))
        else
            (if (dot_cc > 1e-12) dot_xc / dot_cc else 0.0);
        const clamped_f64: f64 = if (!(scale_f64 > 0.0)) 0.0 else if (scale_f64 > 65504.0) 65504.0 else scale_f64;
        scale_out.* = @bitCast(@as(f16, @floatCast(clamped_f64)));
        return;
    }
    const cb = codebook(format);
    var codes: [head_dim]u8 = undefined;
    var dot_xc: f64 = 0.0;
    var dot_cc: f64 = 0.0;
    for (0..head_dim) |d| {
        const c = nearestCode(cb, rot[d] * inv_sigma);
        codes[d] = c;
        const cv: f64 = cb[c];
        dot_xc += @as(f64, rot[d]) * cv;
        if (!is_key) dot_cc += cv * cv;
    }
    const scale_f64: f64 = if (is_key)
        (if (dot_xc > 1e-12 * norm_sq) norm_sq / dot_xc else (if (norm_sq > 0.0) sigma else 0.0))
    else
        (if (dot_cc > 1e-12) dot_xc / dot_cc else 0.0);
    const clamped_f64: f64 = if (!(scale_f64 > 0.0)) 0.0 else if (scale_f64 > 65504.0) 65504.0 else scale_f64;
    packPayload(format, @floatCast(clamped_f64), &codes, qs, scale_out);
}

/// Dequantize one rotated 256-dim split-plane payload + FP16 scale, reading exact FP16 sinks when set.
pub fn dequantizeRotated(
    format: Format,
    qs: []const u8,
    scale_u16: u16,
    out: *[head_dim]f32,
    pos: ?usize,
    sink_fp16: ?[]const u16,
    sink_mask: u32,
) void {
    if (pos) |p| {
        if (p < num_sinks and ((sink_mask >> @intCast(p)) & 1) != 0) {
            if (sink_fp16) |sbuf| {
                const off = p * head_dim;
                for (0..head_dim) |d| out[d] = @floatCast(@as(f16, @bitCast(sbuf[off + d])));
                return;
            }
        }
    }
    const sc: f32 = @floatCast(@as(f16, @bitCast(scale_u16)));
    const cb = codebook(format);
    switch (format) {
        .manifold_s4d_2b => {
            for (0..64) |b| {
                const dec = s4dDecode4(qs[b]);
                for (0..4) |j| out[b * 4 + j] = sc * dec[j];
            }
        },
        .manifold_2b => {
            for (0..32) |g| {
                const p = std.mem.readInt(u16, qs[g * 2 ..][0..2], .little);
                for (0..8) |m| out[g * 8 + m] = sc * cb[(p >> @intCast(m * 2)) & 3];
            }
        },
        .manifold_3b => {
            for (0..32) |g| {
                const lo = std.mem.readInt(u16, qs[g * 2 ..][0..2], .little);
                const hi = qs[64 + g];
                for (0..8) |m| {
                    const c = ((lo >> @intCast(m * 2)) & 3) | (@as(u16, (hi >> @intCast(m)) & 1) << 2);
                    out[g * 8 + m] = sc * cb[c];
                }
            }
        },
        .manifold_4b => {
            for (0..32) |g| {
                const p = std.mem.readInt(u32, qs[g * 4 ..][0..4], .little);
                for (0..8) |m| out[g * 8 + m] = sc * cb[(p >> @intCast(m * 4)) & 15];
            }
        },
        .manifold_5b => {
            for (0..32) |g| {
                const lo = std.mem.readInt(u32, qs[g * 4 ..][0..4], .little);
                const hi = qs[128 + g];
                for (0..8) |m| {
                    const c = ((lo >> @intCast(m * 4)) & 15) | (@as(u32, (hi >> @intCast(m)) & 1) << 4);
                    out[g * 8 + m] = sc * cb[c];
                }
            }
        },
    }
}

test "ManifoldKV layout sizes, byte budgets, and CLI format parsing" {
    try std.testing.expectEqual(@as(usize, 64), Format.manifold_2b.payloadBytes());
    try std.testing.expectEqual(@as(usize, 96), Format.manifold_3b.payloadBytes());
    try std.testing.expectEqual(@as(usize, 128), Format.manifold_4b.payloadBytes());
    try std.testing.expectEqual(@as(usize, 160), Format.manifold_5b.payloadBytes());
    try std.testing.expectEqual(Format.manifold_2b, Format.parse("manifold_2b").?);
    try std.testing.expectEqual(Format.manifold_3b, Format.parse("manifold_3b").?);
    try std.testing.expectEqual(Format.manifold_4b, Format.parse("manifold_4b").?);
    try std.testing.expectEqual(Format.manifold_5b, Format.parse("manifold_5b").?);
    try std.testing.expect(Format.parse("int4") == null);
    try std.testing.expectError(error.InvalidHeadDim, Format.manifold_4b.rowPayloadBytes(128));
    try std.testing.expectError(error.InvalidHeadDim, Format.rowScaleBytes(128));
    const sink_b = try Format.sinkBytesPerLayer(4, head_dim);
    try std.testing.expectEqual(@as(usize, 4 * 2 * 4 * 256 * 2), sink_b);
    const cache_b = try Format.manifold_2b.cacheBytes(16, 4, 1024, head_dim);
    try std.testing.expectEqual(@as(usize, 16 * 2 * 4 * 1024 * (64 + 2)), cache_b);
}

test "ManifoldKV FWHT-256 is orthonormal and self-inverse" {
    var x: [head_dim]f32 = undefined;
    var norm0: f64 = 0.0;
    for (0..head_dim) |i| {
        x[i] = @sin(@as(f32, @floatFromInt(i)) * 0.37) + 0.5 * @cos(@as(f32, @floatFromInt(i)) * 1.13);
        norm0 += @as(f64, x[i]) * @as(f64, x[i]);
    }
    var y = x;
    fwht256(&y);
    var norm1: f64 = 0.0;
    for (y) |v| norm1 += @as(f64, v) * @as(f64, v);
    try std.testing.expectApproxEqRel(norm0, norm1, 1e-5);
    fwht256(&y);
    for (0..head_dim) |i| try std.testing.expectApproxEqAbs(x[i], y[i], 1e-5);
}

test "ManifoldKV 2/3/4/5-bit unbiased key projection, value MSE, and exact 4-token sinks" {
    var prng = std.Random.DefaultPrng.init(0x5eed1234);
    const rand = prng.random();
    const formats = [_]Format{ .manifold_2b, .manifold_3b, .manifold_4b, .manifold_5b };
    const mse_ceil = [_]f64{ 0.145, 0.045, 0.015, 0.005 };
    for (formats, mse_ceil) |fmt, ceil| {
        var total_proj: f64 = 0.0;
        var total_mse: f64 = 0.0;
        const trials: usize = 64;
        var buf: [160]u8 = undefined;
        var sc: u16 = 0;
        for (0..trials) |_| {
            var k: [head_dim]f32 = undefined;
            var v: [head_dim]f32 = undefined;
            for (0..head_dim) |d| {
                k[d] = rand.floatNorm(f32);
                v[d] = rand.floatNorm(f32);
            }
            var kr = k;
            var vr = v;
            fwht256(&kr);
            fwht256(&vr);
            quantizeRotated(fmt, true, &kr, buf[0..fmt.payloadBytes()], &sc, null, null, null);
            var kh: [head_dim]f32 = undefined;
            dequantizeRotated(fmt, buf[0..fmt.payloadBytes()], sc, &kh, null, null, 0);
            var num: f64 = 0.0;
            var den: f64 = 0.0;
            for (0..head_dim) |d| {
                num += @as(f64, kr[d]) * @as(f64, kh[d]);
                den += @as(f64, kr[d]) * @as(f64, kr[d]);
            }
            total_proj += num / den;
            quantizeRotated(fmt, false, &vr, buf[0..fmt.payloadBytes()], &sc, null, null, null);
            var vh: [head_dim]f32 = undefined;
            dequantizeRotated(fmt, buf[0..fmt.payloadBytes()], sc, &vh, null, null, 0);
            var err_sq: f64 = 0.0;
            var v_sq: f64 = 0.0;
            for (0..head_dim) |d| {
                const diff = @as(f64, vr[d]) - @as(f64, vh[d]);
                err_sq += diff * diff;
                v_sq += @as(f64, vr[d]) * @as(f64, vr[d]);
            }
            total_mse += err_sq / v_sq;
        }
        const mean_proj = total_proj / @as(f64, trials);
        const mean_mse = total_mse / @as(f64, trials);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), mean_proj, 0.005);
        try std.testing.expect(mean_mse < ceil);
    }
    var sink_buf: [num_sinks * head_dim]u16 = @splat(0);
    var sink_mask: u32 = 0;
    var blk: [64]u8 = undefined;
    var sc: u16 = 0;
    var row: [head_dim]f32 = undefined;
    for (0..head_dim) |d| row[d] = @as(f32, @floatFromInt(@as(i32, @intCast(d)) - 128)) * 0.0125;
    quantizeRotated(.manifold_2b, true, &row, &blk, &sc, 2, &sink_buf, &sink_mask);
    try std.testing.expectEqual(@as(u32, 1 << 2), sink_mask);
    var got_sink: [head_dim]f32 = undefined;
    dequantizeRotated(.manifold_2b, &blk, sc, &got_sink, 2, &sink_buf, sink_mask);
    for (0..head_dim) |d| {
        const want: f32 = @floatCast(@as(f16, @floatCast(row[d])));
        try std.testing.expectEqual(want, got_sink[d]);
    }
    var got_quant: [head_dim]f32 = undefined;
    dequantizeRotated(.manifold_2b, &blk, sc, &got_quant, 2, &sink_buf, 0);
    var diff_count: usize = 0;
    for (0..head_dim) |d| if (got_quant[d] != got_sink[d]) {
        diff_count += 1;
    };
    try std.testing.expect(diff_count > 128);
}

test "ManifoldKV S4D-2b strictly beats scalar 2b at identical 64-byte budget + bit-15 DC gate" {
    var prng = std.Random.DefaultPrng.init(0x2026cafe);
    const rand = prng.random();
    var mse_scalar: f64 = 0.0;
    var mse_s4d: f64 = 0.0;
    var proj_s4d: f64 = 0.0;
    const trials: usize = 128;
    var buf: [64]u8 = undefined;
    var sc: u16 = 0;
    for (0..trials) |_| {
        var v: [head_dim]f32 = undefined;
        for (0..head_dim) |d| v[d] = rand.floatNorm(f32);
        fwht256(&v);
        var v_sq: f64 = 0.0;
        for (v) |x| v_sq += @as(f64, x) * @as(f64, x);

        quantizeRotated(.manifold_2b, false, &v, &buf, &sc, null, null, null);
        var h_sc: [head_dim]f32 = undefined;
        dequantizeRotated(.manifold_2b, &buf, sc, &h_sc, null, null, 0);
        var e_sc: f64 = 0.0;
        for (0..head_dim) |d| e_sc += (@as(f64, v[d]) - h_sc[d]) * (@as(f64, v[d]) - h_sc[d]);
        mse_scalar += e_sc / v_sq;

        quantizeRotated(.manifold_s4d_2b, false, &v, &buf, &sc, null, null, null);
        var h_s4d: [head_dim]f32 = undefined;
        dequantizeRotated(.manifold_s4d_2b, &buf, sc, &h_s4d, null, null, 0);
        var e_s4d: f64 = 0.0;
        for (0..head_dim) |d| e_s4d += (@as(f64, v[d]) - h_s4d[d]) * (@as(f64, v[d]) - h_s4d[d]);
        mse_s4d += e_s4d / v_sq;

        quantizeRotated(.manifold_s4d_2b, true, &v, &buf, &sc, null, null, null);
        dequantizeRotated(.manifold_s4d_2b, &buf, sc, &h_s4d, null, null, 0);
        var dot: f64 = 0.0;
        for (0..head_dim) |d| dot += @as(f64, v[d]) * h_s4d[d];
        proj_s4d += dot / v_sq;
    }
    try std.testing.expect(mse_s4d < mse_scalar * 0.90);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), proj_s4d / @as(f64, trials), 0.005);

    for (0..256) |c| try std.testing.expectEqual(@as(u8, @intCast(c)), s4dEncode4(s4dDecode4(@intCast(c))));
    const g1 = unpackScaleWithGate(packScaleWithGate(1.25, true));
    const g0 = unpackScaleWithGate(packScaleWithGate(1.25, false));
    try std.testing.expect(g1.use_dc and !g0.use_dc);
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), g1.scale, 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), g0.scale, 1e-3);
}

test "ManifoldKV FP16 scale clamps extreme, Inf, and NaN inputs without emitting Inf/NaN" {
    const formats = [_]Format{ .manifold_s4d_2b, .manifold_2b, .manifold_3b, .manifold_4b, .manifold_5b };
    var blk: [160]u8 = undefined;
    var out: [head_dim]f32 = undefined;
    var codes: [head_dim]u8 = @splat(0);
    var sc_u16: u16 = 0;

    // Direct packPayload & packScaleWithGate clamp checks
    const bad_scales = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), -10.0, 0.0, 1e6, 65504.0, 65520.0 };
    for (bad_scales) |sc| {
        packPayload(.manifold_4b, sc, &codes, blk[0..128], &sc_u16);
        const h: f16 = @bitCast(sc_u16);
        try std.testing.expect(std.math.isFinite(h));
        try std.testing.expect(@as(f32, @floatCast(h)) >= 0.0);
        try std.testing.expect(@as(f32, @floatCast(h)) <= 65504.0);
        const g = unpackScaleWithGate(packScaleWithGate(sc, true));
        try std.testing.expect(std.math.isFinite(g.scale));
        try std.testing.expect(g.scale >= 0.0 and g.scale <= 65504.0);
    }

    // Extreme magnitude, Inf, and NaN rows across all formats (incl. S4D-2b) for both Key and Value
    var extreme: [head_dim]f32 = undefined;
    var huge_sq: [head_dim]f32 = undefined;
    var with_nan: [head_dim]f32 = @splat(1.0);
    var with_inf: [head_dim]f32 = @splat(1.0);
    for (0..head_dim) |d| {
        const sign: f32 = if ((d & 1) == 0) 1.0 else -1.0;
        extreme[d] = sign * 1.0e5;
        huge_sq[d] = sign * 1.0e20;
    }
    with_nan[7] = std.math.nan(f32);
    with_inf[13] = std.math.inf(f32);

    const cases = [_]*const [head_dim]f32{ &extreme, &huge_sq, &with_nan, &with_inf };
    for (formats) |fmt| {
        const nb = fmt.payloadBytes();
        for ([_]bool{ true, false }) |is_key| {
            for (cases) |row_ptr| {
                quantizeRotated(fmt, is_key, row_ptr, blk[0..nb], &sc_u16, null, null, null);
                const h: f16 = @bitCast(sc_u16);
                try std.testing.expect(std.math.isFinite(h));
                dequantizeRotated(fmt, blk[0..nb], sc_u16, &out, null, null, 0);
                for (out) |v| try std.testing.expect(std.math.isFinite(v));
            }
        }
    }
}
