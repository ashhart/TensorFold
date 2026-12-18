//! Ergo's reference math on the CPU: bf16 rounding, the top-k router and interleaved RoPE, as modeling_ergo.py rounds.
const std = @import("std");

pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @truncate((u >> 16) | 0x0040); // NaN
    const lsb: u32 = (u >> 16) & 1;
    const rounding_bias: u32 = 0x7FFF + lsb;
    return @truncate((u +% rounding_bias) >> 16);
}

/// A value through bf16 and back (round to nearest even), as the reference's `.to(bfloat16)` then `.float()`.
pub inline fn bf16Round(x: f32) f32 {
    return bf16ToF32(f32ToBf16(x));
}

/// The global layers' qk_scale: sqrt(global_attention_scale) in f64, an f32 tensor, then bf16 (:206, :247).
pub fn qkScale(global_attention_scale: f64) f32 {
    return bf16Round(@floatCast(@sqrt(global_attention_scale)));
}

/// A rotated Q or K value as the global layers store it: bf16, times qk_scale (bf16), the product rounded to bf16.
pub fn qkScaled(x: f32, qk_scale: f32) f32 {
    return if (qk_scale != 0) bf16Round(bf16Round(x) * qk_scale) else bf16Round(x);
}

/// Exact CPU reference for `ergo_sigmoid_topk_router` selection & renormalization.
pub fn sigmoidTopkRouterCpu(
    logits: []const f32,
    router_bias: ?[]const f32,
    top_k: usize,
    scaling_factor: f32,
    out_ids: []u32,
    out_weights: []f32,
) void {
    const k_cap = @min(top_k, @min(out_ids.len, out_weights.len));
    const n = @min(logits.len, 512);
    const k_eff = @min(k_cap, n);

    var probs: [512]f32 = undefined;
    var scores: [512]f32 = undefined;
    var picked: [512]bool = @splat(false);
    for (logits[0..n], 0..) |l, e| {
        const p: f32 = if (l >= 0.0)
            1.0 / (1.0 + @exp(-l))
        else blk: {
            const ep = @exp(l);
            break :blk ep / (1.0 + ep);
        };
        probs[e] = p;
        scores[e] = if (router_bias) |rb| (if (e < rb.len) p + rb[e] else p) else p;
    }

    var denom: f32 = 0.0;
    for (0..k_eff) |k| {
        var best_v: f32 = -std.math.inf(f32);
        var best_i: usize = 0;
        var have_best = false;
        for (0..n) |e| {
            if (picked[e]) continue;
            if (!have_best or scores[e] > best_v) {
                best_i = e;
                if (scores[e] > best_v) best_v = scores[e];
                have_best = true;
            }
        }
        picked[best_i] = true;
        out_ids[k] = @intCast(best_i);
        out_weights[k] = probs[best_i];
        denom += probs[best_i];
        scores[best_i] = -std.math.inf(f32);
    }

    for (0..k_eff) |k| { // w / (sum + 1e-20) * routed_scaling_factor in fp32, in that order (:404), then bf16 (:405)
        out_weights[k] = bf16Round(out_weights[k] / (denom + 1e-20) * scaling_factor);
    }
    for (k_eff..k_cap) |k| {
        out_ids[k] = 0;
        out_weights[k] = 0.0;
    }
}

/// RoPE's inverse frequency `i` as the reference makes it, in fp32: 1 / theta^(2i / dim) (modeling_ergo.py:105).
pub fn invFreq(i: usize, dim: usize, theta: f64) f32 {
    if (dim == 0) return 0.0;
    const e: f32 = @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(dim));
    const p: f32 = @floatCast(std.math.pow(f64, @as(f32, @floatCast(theta)), e)); // fp32 pow: f64 pow rounded to f32
    return 1.0 / p;
}

/// cos and sin of position `pos` at `inv_freq`: an fp64 angle and fp64 trig, rounded to fp32 (:113-118).
pub fn ropeCosSin(pos: u32, inv_freq: f32) [2]f32 {
    const angle = @as(f64, @floatFromInt(pos)) * @as(f64, inv_freq);
    return .{ @floatCast(@cos(angle)), @floatCast(@sin(angle)) };
}

/// Fill `out[0 .. head_dim / 2]` with RoPE inverse frequencies once per model init.
pub fn fillInvFreq(out: []f32, head_dim: usize, theta: f64) void {
    if (head_dim == 0) return;
    const half = @min(head_dim / 2, out.len);
    for (out[0..half], 0..) |*f, i| f.* = invFreq(i, head_dim, theta);
}

/// Build the per-row cos/sin table using precomputed inverse frequencies (0-ULP identical to `ropeTable`).
pub fn ropeTableWithInvFreq(out: [][2]f32, positions: []const u32, inv_freq: []const f32) void {
    const half = inv_freq.len;
    if (half == 0) return;
    const max_rows = @min(positions.len, out.len / half);
    for (positions[0..max_rows], 0..) |pos, r| for (inv_freq, 0..) |f, i| {
        out[r * half + i] = ropeCosSin(pos, f);
    };
}

/// The per-row table ergo_qk_norm_interleaved_rope reads: each row's cos and sin for pairs 0 .. head_dim / 2.
pub fn ropeTable(out: [][2]f32, positions: []const u32, head_dim: usize, theta: f64) void {
    if (head_dim == 0) return;
    var inv: [256]f32 = undefined; // the frequencies once a call, not once a row
    const half = @min(head_dim / 2, inv.len);
    fillInvFreq(inv[0..half], head_dim, theta);
    ropeTableWithInvFreq(out, positions, inv[0..half]);
}

/// Interleaved-pair `(2i, 2i+1)` RoPE as the reference applies it: fp32 cos/sin, each product rounded, then summed.
pub fn interleavedRopeCpu(vec: []f32, pos: u32, theta: f64) void {
    for (0..vec.len / 2) |i| {
        const cs = ropeCosSin(pos, invFreq(i, vec.len, theta));
        const a = vec[2 * i];
        const b = vec[2 * i + 1];
        vec[2 * i] = a * cs[0] - b * cs[1];
        vec[2 * i + 1] = b * cs[0] + a * cs[1];
    }
}
