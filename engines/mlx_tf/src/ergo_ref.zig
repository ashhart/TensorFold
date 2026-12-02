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

/// The global layers' qk_scale: sqrt(global_attention_scale) in f64, an f32 tensor, then bf16 (modeling_ergo.py:206, :247).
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
    std.debug.assert(logits.len <= 512);
    std.debug.assert(top_k <= out_ids.len and top_k <= out_weights.len);

    var probs: [512]f32 = undefined;
    var scores: [512]f32 = undefined;
    for (logits, 0..) |l, e| {
        const p: f32 = if (l >= 0.0)
            1.0 / (1.0 + @exp(-l))
        else blk: {
            const ep = @exp(l);
            break :blk ep / (1.0 + ep);
        };
        probs[e] = p;
        scores[e] = if (router_bias) |rb| (p + rb[e]) else p;
    }

    var denom: f32 = 0.0;
    for (0..top_k) |k| {
        var best_v: f32 = -std.math.inf(f32);
        var best_i: usize = 0;
        for (0..logits.len) |e| {
            if (scores[e] > best_v) {
                best_v = scores[e];
                best_i = e;
            }
        }
        out_ids[k] = @intCast(best_i);
        out_weights[k] = probs[best_i];
        denom += probs[best_i];
        scores[best_i] = -std.math.inf(f32);
    }

    const scale = if (denom > 0.0) (scaling_factor / denom) else 0.0;
    for (0..top_k) |k| {
        out_weights[k] = bf16Round(out_weights[k] * scale); // to bf16 and back, as the reference (:405)
    }
}

/// Exact CPU reference for interleaved-pair `(2i, 2i+1)` FP32 RoPE (`theta = 1e6`).
pub fn interleavedRopeCpu(vec: []f32, pos: u32, theta: f64) void {
    const hd = vec.len;
    const half = hd / 2;
    const pos_f: f64 = @floatFromInt(pos);
    const hd_f: f64 = @floatFromInt(hd);
    for (0..half) |i| {
        const inv_freq = 1.0 / std.math.pow(f64, theta, (2.0 * @as(f64, @floatFromInt(i))) / hd_f);
        const angle: f32 = @floatCast(pos_f * inv_freq);
        const c = bf16Round(@cos(angle)); // cos and sin to bf16 before the rotate, as the reference (:118)
        const s = bf16Round(@sin(angle));
        const a = vec[2 * i];
        const b = vec[2 * i + 1];
        vec[2 * i] = a * c - b * s;
        vec[2 * i + 1] = a * s + b * c;
    }
}
