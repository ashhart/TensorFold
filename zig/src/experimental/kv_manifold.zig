//! ManifoldKV host reference: FWHT-256, 2/3/4/5-bit Lloyd-Max, S4D-2b/2b++, P=16/M=4 anchor DC, NoPE guard.
const std = @import("std");
pub const v4 = @import("kv_manifold_v4.zig");

pub const head_dim: usize = 256;
pub const num_sinks: usize = 4;
pub const scale_bytes: usize = 2;

pub const causal_page_size = v4.causal_page_size;
pub const causal_macro_period = v4.causal_macro_period;
pub const default_high_gain_threshold = v4.default_high_gain_threshold;
pub const s4d_delta = v4.s4d_delta;
pub const NoPEHighGainPolicy = v4.NoPEHighGainPolicy;
pub const detectNoPEHighGainPolicy = v4.detectNoPEHighGainPolicy;
pub const guardFormatForPolicy = v4.guardFormatForPolicy;
pub const erasureZeroingKeyScale = v4.erasureZeroingKeyScale;
pub const erasureZeroingValueScale = v4.erasureZeroingValueScale;
pub const CausalAnchorLayout = v4.CausalAnchorLayout;
pub const dcGateDecision = v4.dcGateDecision;
pub const computeAnchorDcMean = v4.computeAnchorDcMean;
pub const quantizeRotatedS4dPp = v4.quantizeRotatedS4dPp;
pub const quantizeCausalAnchorPage = v4.quantizeCausalAnchorPage;
pub const dequantizeCausalAnchorPage = v4.dequantizeCausalAnchorPage;

pub const Format = enum(u8) {
    manifold_2b = 2,
    manifold_3b = 3,
    manifold_4b = 4,
    manifold_5b = 5,
    manifold_s4d_2b = 12,
    manifold_4b_s4d2b = 42,

    /// Concrete Key-side format (resolves asymmetric presets like `manifold_4b_s4d2b`).
    pub fn keyFormat(f: Format) Format {
        return switch (f) {
            .manifold_4b_s4d2b => .manifold_4b,
            else => f,
        };
    }

    /// Concrete Value-side format (resolves asymmetric presets like `manifold_4b_s4d2b`).
    pub fn valueFormat(f: Format) Format {
        return switch (f) {
            .manifold_4b_s4d2b => .manifold_s4d_2b,
            else => f,
        };
    }

    pub fn isAsymmetric(f: Format) bool {
        return f == .manifold_4b_s4d2b;
    }

    /// Bits per quantized coordinate (mean across K/V for asymmetric `manifold_4b_s4d2b`).
    pub fn bits(f: Format) u8 {
        return switch (f) {
            .manifold_s4d_2b => 2,
            .manifold_4b_s4d2b => 3,
            else => @backingInt(f),
        };
    }

    pub fn keyBits(f: Format) u8 {
        return f.keyFormat().bits();
    }

    pub fn valueBits(f: Format) u8 {
        return f.valueFormat().bits();
    }

    /// 32B-aligned split-plane payload bytes for one 256-dim head vector (mean per side for asymmetric).
    pub fn payloadBytes(f: Format) usize {
        return switch (f) {
            .manifold_2b, .manifold_s4d_2b => 64,
            .manifold_3b, .manifold_4b_s4d2b => 96,
            .manifold_4b => 128,
            .manifold_5b => 160,
        };
    }

    pub fn keyPayloadBytes(f: Format) usize {
        return f.keyFormat().payloadBytes();
    }

    pub fn valuePayloadBytes(f: Format) usize {
        return f.valueFormat().payloadBytes();
    }

    /// Payload bytes for one head row of `dim` coordinates (must be a positive multiple of 256).
    pub fn rowPayloadBytes(f: Format, dim: usize) !usize {
        if (dim == 0 or dim % head_dim != 0) return error.InvalidHeadDim;
        return (dim / head_dim) * f.payloadBytes();
    }

    pub fn keyRowPayloadBytes(f: Format, dim: usize) !usize {
        return f.keyFormat().rowPayloadBytes(dim);
    }

    pub fn valueRowPayloadBytes(f: Format, dim: usize) !usize {
        return f.valueFormat().rowPayloadBytes(dim);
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

    /// Total quantized K + V storage bytes (payloads + separate FP16 scales) across layers, heads, cap.
    pub fn cacheBytes(f: Format, layers: usize, kv_heads: usize, cap: usize, dim: usize) !usize {
        const kpb = try f.keyRowPayloadBytes(dim);
        const vpb = try f.valueRowPayloadBytes(dim);
        const sb = try rowScaleBytes(dim);
        const per_tok_head = try std.math.add(usize, try std.math.add(usize, kpb, sb), try std.math.add(usize, vpb, sb));
        const per_layer = try std.math.mul(usize, try std.math.mul(usize, kv_heads, cap), per_tok_head);
        return try std.math.mul(usize, layers, per_layer);
    }

    /// Parse CLI format token (2b, s4d_2b, 4b_s4d2b, 3b, 4b, 5b).
    pub fn parse(text: []const u8) ?Format {
        if (std.mem.eql(u8, text, "manifold_2b")) return .manifold_2b;
        if (std.mem.eql(u8, text, "manifold_s4d_2b")) return .manifold_s4d_2b;
        if (std.mem.eql(u8, text, "manifold_4b_s4d2b")) return .manifold_4b_s4d2b;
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

/// Return the symmetric N(0, 1) Lloyd-Max codebook slice for `format` (Key codebook for asymmetric).
pub fn codebook(format: Format) []const f32 {
    return switch (format) {
        .manifold_2b, .manifold_s4d_2b => &cb2,
        .manifold_3b => &cb3,
        .manifold_4b, .manifold_4b_s4d2b => &cb4,
        .manifold_5b => &cb5,
    };
}

/// Signed-4D 16-Shape (S4D-2b) universal N(0, I_4) positive-orthant codebook (16 shapes x 16 signs).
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

/// Pre-packed FP8 E4M3FNx4 constants for all 16 S4D-2b positive shapes (matches `kS4dShapes16Fp8`).
pub const s4d_shapes16_fp8 = [16]u32{
    0x2C2C2C2C, 0x2E2E2E39, 0x2E2E392E, 0x2E392E2E,
    0x392E2E2E, 0x30303C3C, 0x303C303C, 0x3C30303C,
    0x303C3C30, 0x3C303C30, 0x3C3C3030, 0x31313141,
    0x31314131, 0x31413131, 0x41313131, 0x3C3C3C3C,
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

/// 2-op SWAR sign-XOR FP8 E4M3FNx4 decode (bit-exact with `WarpLutS4dFp8::decode4_fp8`).
pub fn s4dDecode4Fp8Swar(code: u8) u32 {
    const mag: u32 = s4d_shapes16_fp8[code & 15];
    const sgn: u32 = (@as(u32, code >> 4) *% 0x10204080) & 0x80808080;
    return mag ^ sgn;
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

/// Pack 256 codebook indices into split-plane `qs` and write FP16 `scale_out` (`tf_kv_manifold`).
pub fn packPayload(format: Format, scale: f32, codes: *const [head_dim]u8, qs: []u8, scale_out: *u16) void {
    const eff = format.keyFormat();
    std.debug.assert(qs.len >= eff.payloadBytes());
    const clamped: f32 = if (!(scale > 0.0)) 0.0 else if (scale > 65504.0) 65504.0 else scale;
    scale_out.* = @bitCast(@as(f16, @floatCast(clamped)));
    switch (eff) {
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
        .manifold_4b_s4d2b => unreachable,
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
    const eff = if (is_key) format.keyFormat() else format.valueFormat();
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
    if (eff == .manifold_s4d_2b) {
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
            erasureZeroingKeyScale(norm_sq, dot_xc, sigma)
        else
            erasureZeroingValueScale(dot_xc, dot_cc, 1.0, s4d_delta);
        scale_out.* = @bitCast(@as(f16, @floatCast(scale_f64)));
        return;
    }
    const cb = codebook(eff);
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
        erasureZeroingKeyScale(norm_sq, dot_xc, sigma)
    else
        erasureZeroingValueScale(dot_xc, dot_cc, 1.0, 0.0);
    packPayload(eff, @floatCast(scale_f64), &codes, qs, scale_out);
}

/// Dequantize one rotated 256-dim split-plane payload + FP16 scale, reading exact sinks when set.
pub fn dequantizeRotated(
    format: Format,
    qs: []const u8,
    scale_u16: u16,
    out: *[head_dim]f32,
    pos: ?usize,
    sink_fp16: ?[]const u16,
    sink_mask: u32,
) void {
    const eff: Format = if (format == .manifold_4b_s4d2b)
        (if (qs.len >= 128) .manifold_4b else .manifold_s4d_2b)
    else
        format;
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
    const cb = codebook(eff);
    switch (eff) {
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
        .manifold_4b_s4d2b => unreachable,
    }
}

/// Side-explicit dequantize helper for symmetric or asymmetric (`manifold_4b_s4d2b`) presets.
pub fn dequantizeRotatedSide(
    format: Format,
    is_key: bool,
    qs: []const u8,
    scale_u16: u16,
    out: *[head_dim]f32,
    pos: ?usize,
    sink_fp16: ?[]const u16,
    sink_mask: u32,
) void {
    const eff = if (is_key) format.keyFormat() else format.valueFormat();
    dequantizeRotated(eff, qs, scale_u16, out, pos, sink_fp16, sink_mask);
}
