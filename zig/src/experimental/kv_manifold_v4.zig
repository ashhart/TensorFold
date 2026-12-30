//! ManifoldKV v4/v5 host helpers: S4D-2b++ search, P=16/M=4 Causal Anchor-Page DC, NoPE/high-gain guard.
const std = @import("std");
const base = @import("kv_manifold.zig");

const Format = base.Format;
const head_dim = base.head_dim;
const num_sinks = base.num_sinks;

pub const causal_page_size: usize = 16;
pub const causal_macro_period: usize = 4;
pub const default_high_gain_threshold: f32 = 4.0;
pub const s4d_delta: f32 = 0.0986;

/// ManifoldKV v5 NoPE / High-Gain Erasure-Zeroing Guard policy.
pub const NoPEHighGainPolicy = struct {
    is_nope: bool,
    is_high_gain: bool,
    gain_index: f32,
    skip_fast_band_phase_alu: bool,
    enforce_erasure_zeroing: bool,
    min_key_bits: u8,
};

/// Compute v5 NoPE/high-gain policy: `gain_index = qk_scale^2 * (gqa_ratio / 8) * (128 / dim)`.
pub fn detectNoPEHighGainPolicy(
    rope_theta: ?f32,
    qk_scale_factor: f32,
    gqa_ratio: f32,
    dim: usize,
) NoPEHighGainPolicy {
    const hd: f32 = @floatFromInt(@max(dim, 1));
    const gqa: f32 = @max(gqa_ratio, 1.0);
    const is_nope = if (rope_theta) |theta| theta == 0.0 else false;
    const gain_index = (qk_scale_factor * qk_scale_factor) * (gqa / 8.0) * (128.0 / hd);
    const is_high_gain = gain_index > default_high_gain_threshold;
    const protect_keys = is_nope or is_high_gain;
    return .{
        .is_nope = is_nope,
        .is_high_gain = is_high_gain,
        .gain_index = gain_index,
        .skip_fast_band_phase_alu = is_nope,
        .enforce_erasure_zeroing = protect_keys,
        .min_key_bits = if (protect_keys) 4 else 2,
    };
}

/// Enforce `policy.min_key_bits` on a requested format (protects NoPE/high-gain Keys at >= 4b).
pub fn guardFormatForPolicy(requested: Format, policy: NoPEHighGainPolicy) Format {
    if (!policy.enforce_erasure_zeroing or requested.keyBits() >= policy.min_key_bits) return requested;
    return switch (requested) {
        .manifold_2b, .manifold_s4d_2b => .manifold_4b_s4d2b,
        .manifold_3b => .manifold_4b,
        else => requested,
    };
}

/// Finite FP16-safe erasure-zeroing key scale `s_t* = ||y||^2 / <y, c>` clamped to `[0, 65504]`.
pub fn erasureZeroingKeyScale(norm_sq: f64, dot_xc: f64, sigma: f64) f64 {
    const raw: f64 = if (dot_xc > 1e-12 * norm_sq) norm_sq / dot_xc else (if (norm_sq > 0.0) sigma else 0.0);
    return if (!(raw > 0.0)) 0.0 else if (raw > 65504.0) 65504.0 else raw;
}

/// Finite FP16-safe erasure-zeroing value scale `(<y, c> / ||c||^2) * c_b*` clamped to `[0, 65504]`.
pub fn erasureZeroingValueScale(dot_xc: f64, dot_cc: f64, coherence_scale: f64, delta_b: f64) f64 {
    const ols: f64 = if (dot_cc > 1e-12) dot_xc / dot_cc else 0.0;
    const max_c: f64 = if (delta_b > 0.0 and delta_b < 0.99) 1.0 / (1.0 - delta_b) else 1.0;
    const c_clamped: f64 = if (!(coherence_scale >= 1.0)) 1.0 else if (coherence_scale > max_c) max_c else coherence_scale;
    const raw = ols * c_clamped;
    return if (!(raw > 0.0)) 0.0 else if (raw > 65504.0) 65504.0 else raw;
}

/// ManifoldKV v4 P=16, M=4 Causal Anchor-Page DC layout metadata (100% APC prefix-invariant).
pub const CausalAnchorLayout = struct {
    format: Format,
    page_size: usize = causal_page_size,
    macro_period: usize = causal_macro_period,

    pub fn validate(self: CausalAnchorLayout) !void {
        if (self.page_size == 0 or (self.page_size & (self.page_size - 1)) != 0) return error.InvalidPageSize;
        if (self.macro_period == 0) return error.InvalidMacroPeriod;
    }

    pub fn anchorPageIndex(self: CausalAnchorLayout, logical_page_idx: usize) usize {
        return (logical_page_idx / self.macro_period) * self.macro_period;
    }

    pub fn isAnchorPage(self: CausalAnchorLayout, logical_page_idx: usize) bool {
        return (logical_page_idx % self.macro_period) == 0;
    }

    /// Bytes of one anchor DC sideband entry per head (FP16 `k_mu` + `v_mu`).
    pub fn dcSlabBytes(dim: usize) !usize {
        if (dim == 0 or dim % head_dim != 0) return error.InvalidHeadDim;
        return try std.math.mul(usize, 4, dim);
    }

    /// Homogeneous physical page bytes per head (excluding anchor DC slab).
    pub fn pagePayloadBytes(self: CausalAnchorLayout, dim: usize) !usize {
        try self.validate();
        const kpb = try self.format.keyRowPayloadBytes(dim);
        const vpb = try self.format.valueRowPayloadBytes(dim);
        const sb = try Format.rowScaleBytes(dim);
        const per_tok = try std.math.add(usize, try std.math.add(usize, kpb, vpb), 2 * sb);
        return try std.math.mul(usize, self.page_size, per_tok);
    }

    /// Exact amortized wire rate (bytes/head/token) including anchor DC sideband.
    pub fn amortizedBytesPerHeadTok(self: CausalAnchorLayout, dim: usize) !f64 {
        try self.validate();
        const page_b = try self.pagePayloadBytes(dim);
        const dc_b = try dcSlabBytes(dim);
        const per_tok = @as(f64, @floatFromInt(page_b)) / @as(f64, @floatFromInt(self.page_size));
        const dc_amort = @as(f64, @floatFromInt(dc_b)) / @as(f64, @floatFromInt(self.page_size * self.macro_period));
        return per_tok + dc_amort;
    }
};

/// Exact residual-energy DC gate decision: true iff subtracting `mu` lowers L2 energy.
pub fn dcGateDecision(rot: *const [head_dim]f32, mu: *const [head_dim]f32) bool {
    var e_raw: f64 = 0.0;
    var e_res: f64 = 0.0;
    for (0..head_dim) |d| {
        const r: f64 = rot[d];
        const diff = r - @as(f64, mu[d]);
        e_raw += r * r;
        e_res += diff * diff;
    }
    return e_res < e_raw;
}

/// Compute rotated anchor-page FP16 DC mean strictly from non-sink rows `[skip_sinks..rows.len)`.
pub fn computeAnchorDcMean(rows: []const [head_dim]f32, skip_sinks: usize, mu_out: *[head_dim]f32) void {
    const start = if (skip_sinks < rows.len) skip_sinks else rows.len;
    const count = rows.len - start;
    if (count == 0) {
        @memset(mu_out, 0.0);
        return;
    }
    const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(count));
    for (0..head_dim) |d| {
        var acc: f64 = 0.0;
        for (rows[start..]) |row| {
            const v: f64 = row[d];
            if (std.math.isFinite(v)) acc += v;
        }
        const m: f32 = @floatCast(acc * inv_n);
        const clamped: f32 = if (!std.math.isFinite(m)) 0.0 else if (m > 65504.0) 65504.0 else if (m < -65504.0) -65504.0 else m;
        mu_out[d] = @floatCast(@as(f16, @floatCast(clamped)));
    }
}

/// S4D-2b++ cosine-optimal radial-scale search (5-point gain grid + 2 OLS steps, 0 extra bytes).
pub fn quantizeRotatedS4dPp(
    is_key: bool,
    rot: *const [head_dim]f32,
    qs: []u8,
    scale_out: *u16,
    pos: ?usize,
    sink_fp16: ?[]u16,
    sink_mask: ?*u32,
) void {
    std.debug.assert(qs.len >= 64);
    if (pos) |p| {
        if (p < num_sinks) {
            if (sink_fp16) |sbuf| {
                const off = p * head_dim;
                for (0..head_dim) |d| sbuf[off + d] = @bitCast(@as(f16, @floatCast(rot[d])));
                if (sink_mask) |mask| mask.* |= (@as(u32, 1) << @intCast(p));
            }
        }
    }
    var clean: [head_dim]f32 = undefined;
    var norm_sq: f64 = 0.0;
    for (0..head_dim) |d| {
        const x = if (std.math.isFinite(rot[d])) rot[d] else 0.0;
        clean[d] = x;
        norm_sq += @as(f64, x) * @as(f64, x);
    }
    const sigma = @sqrt(norm_sq / @as(f64, head_dim));
    if (!(sigma > 1e-12)) {
        @memset(qs[0..64], 0);
        scale_out.* = 0;
        return;
    }
    const inv_sigma: f64 = 1.0 / sigma;
    const gain_grid = [_]f64{ 0.85, 0.93, 1.00, 1.08, 1.18 };
    var best_codes: [64]u8 = @splat(0);
    var best_score: f64 = -1.0;
    var best_xc: f64 = 0.0;
    var best_cc: f64 = 0.0;

    const evalCandidate = struct {
        fn run(
            y: *const [head_dim]f32,
            inv_scale: f32,
            best_c: *[64]u8,
            best_s: *f64,
            best_dot_xc: *f64,
            best_dot_cc: *f64,
        ) void {
            var cand: [64]u8 = undefined;
            var dot_xc: f64 = 0.0;
            var dot_cc: f64 = 0.0;
            for (0..64) |b| {
                const off = b * 4;
                const c = base.s4dEncode4(.{
                    y[off + 0] * inv_scale,
                    y[off + 1] * inv_scale,
                    y[off + 2] * inv_scale,
                    y[off + 3] * inv_scale,
                });
                cand[b] = c;
                const dec = base.s4dDecode4(c);
                for (0..4) |j| {
                    const cv: f64 = dec[j];
                    dot_xc += @as(f64, y[off + j]) * cv;
                    dot_cc += cv * cv;
                }
            }
            const score: f64 = if (dot_xc > 0.0 and dot_cc > 1e-12) (dot_xc * dot_xc) / dot_cc else 0.0;
            if (score > best_s.*) {
                best_s.* = score;
                best_c.* = cand;
                best_dot_xc.* = dot_xc;
                best_dot_cc.* = dot_cc;
            }
        }
    }.run;

    for (gain_grid) |lam| {
        evalCandidate(&clean, @floatCast(inv_sigma / lam), &best_codes, &best_score, &best_xc, &best_cc);
    }
    for (0..2) |_| {
        const raw_lam = if (best_cc > 1e-12) (best_xc * inv_sigma) / best_cc else 1.0;
        const lam_opt = @min(@max(raw_lam, 0.25), 4.0);
        evalCandidate(&clean, @floatCast(inv_sigma / lam_opt), &best_codes, &best_score, &best_xc, &best_cc);
    }

    @memcpy(qs[0..64], &best_codes);
    const scale_f64 = if (is_key)
        erasureZeroingKeyScale(norm_sq, best_xc, sigma)
    else
        erasureZeroingValueScale(best_xc, best_cc, 1.0, s4d_delta);
    scale_out.* = @bitCast(@as(f16, @floatCast(scale_f64)));
}

/// Quantize one homogeneous causal anchor/follower page (`P=16` rows) with bit-15 DC gating.
pub fn quantizeCausalAnchorPage(
    format: Format,
    is_key: bool,
    rows: []const [head_dim]f32,
    anchor_mu: *const [head_dim]f32,
    use_s4d_pp: bool,
    qs_out: []u8,
    scales_out: []u16,
) void {
    const eff = if (is_key) format.keyFormat() else format.valueFormat();
    const pb = eff.payloadBytes();
    std.debug.assert(qs_out.len >= rows.len * pb);
    std.debug.assert(scales_out.len >= rows.len);
    for (rows, 0..) |row, t| {
        const use_dc = dcGateDecision(&row, anchor_mu);
        var res: [head_dim]f32 = undefined;
        for (0..head_dim) |d| res[d] = if (use_dc) row[d] - anchor_mu[d] else row[d];
        var raw_sc: u16 = 0;
        if (eff == .manifold_s4d_2b and use_s4d_pp) {
            quantizeRotatedS4dPp(is_key, &res, qs_out[t * pb ..][0..pb], &raw_sc, null, null, null);
        } else {
            base.quantizeRotated(eff, is_key, &res, qs_out[t * pb ..][0..pb], &raw_sc, null, null, null);
        }
        const sc_f32: f32 = @floatCast(@as(f16, @bitCast(raw_sc)));
        scales_out[t] = base.packScaleWithGate(sc_f32, use_dc);
    }
}

/// Dequantize one homogeneous causal anchor/follower page (`P=16` rows) with bit-15 DC gating.
pub fn dequantizeCausalAnchorPage(
    format: Format,
    is_key: bool,
    qs: []const u8,
    scales: []const u16,
    anchor_mu: *const [head_dim]f32,
    rows_out: [][head_dim]f32,
) void {
    const eff = if (is_key) format.keyFormat() else format.valueFormat();
    const pb = eff.payloadBytes();
    std.debug.assert(qs.len >= rows_out.len * pb);
    std.debug.assert(scales.len >= rows_out.len);
    for (rows_out, 0..) |*dst, t| {
        const unpacked = base.unpackScaleWithGate(scales[t]);
        const mag_u16: u16 = scales[t] & 0x7FFF;
        base.dequantizeRotated(eff, qs[t * pb ..][0..pb], mag_u16, dst, null, null, 0);
        if (unpacked.use_dc) {
            for (0..head_dim) |d| dst[d] += anchor_mu[d];
        }
    }
}
