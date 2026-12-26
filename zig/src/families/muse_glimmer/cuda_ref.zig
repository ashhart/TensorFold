//! Exact FP32-accumulated CPU reference matching Muse Glimmer CUDA kernels op-for-op, plus FP64 oracle.
const std = @import("std");
const cfg_mod = @import("cuda_config.zig");
const Dtype = cfg_mod.Dtype;

pub fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @intCast((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    return @intCast((bits +% (0x7fff + lsb)) >> 16);
}

pub fn bf16ToF32(raw: u16) f32 {
    return @bitCast(@as(u32, raw) << 16);
}

pub fn f32ToFp16(x: f32) u16 {
    return @bitCast(@as(f16, @floatCast(x)));
}

pub fn fp16ToF32(raw: u16) f32 {
    return @floatCast(@as(f16, @bitCast(raw)));
}

pub fn load16(raw: u16, dtype: Dtype) f32 {
    return switch (dtype) {
        .bf16 => bf16ToF32(raw),
        .fp16 => fp16ToF32(raw),
    };
}

pub fn store16(v: f32, dtype: Dtype) u16 {
    return switch (dtype) {
        .bf16 => f32ToBf16(v),
        .fp16 => f32ToFp16(v),
    };
}

pub fn round16(v: f32, dtype: Dtype) f32 {
    return load16(store16(v, dtype), dtype);
}

/// Op-for-op twin of tf_glue::tf_exp from common/glue_math.cuh.
pub fn tfExp(x: f32) f32 {
    if (std.math.isNan(x)) return x;
    if (x > 104.0) return std.math.inf(f32);
    if (x < -104.0) return 0.0;
    const j = @mulAdd(f32, x, 0x1.715476p+0, 0x1.8p+23) - 0x1.8p+23;
    var f = @mulAdd(f32, j, -0x1.62e4p-1, x);
    f = @mulAdd(f32, j, -0x1.7f7d1cp-20, f);
    var p: f32 = 0x1.a01a02p-13;
    p = @mulAdd(f32, p, f, 0x1.6c16c2p-10);
    p = @mulAdd(f32, p, f, 0x1.111112p-7);
    p = @mulAdd(f32, p, f, 0x1.555556p-5);
    p = @mulAdd(f32, p, f, 0x1.555556p-3);
    p = @mulAdd(f32, p, f, 0.5);
    p = @mulAdd(f32, p, f, 1.0);
    p = @mulAdd(f32, p, f, 1.0);
    const i: i32 = @intFromFloat(j);
    const a_bits: u32 = if (i > 0) 0x7f00_0000 else 0x0200_0000;
    const b_shift: u32 = @bitCast(if (i > 0) i << 23 else (i + 250) << 23);
    const a: f32 = @bitCast(a_bits);
    const b: f32 = @bitCast(b_shift);
    return (p * a) * b;
}

pub fn tfSigmoid(x: f32) f32 {
    return 1.0 / (1.0 + tfExp(-x));
}

pub fn tfSilu(x: f32) f32 {
    return x / (1.0 + tfExp(-x));
}

fn warpSum32(lane_in: [32]f32) f32 {
    var lane = lane_in;
    var off: usize = 16;
    while (off > 0) : (off >>= 1) {
        var next: [32]f32 = undefined;
        for (0..32) |l| next[l] = lane[l] + lane[l ^ off];
        lane = next;
    }
    return lane[0];
}

/// Exact serial-block reduction matching block_sum_serial(256 threads = 8 warps).
fn blockSum256(vals: []const f32) f32 {
    var partials: [256]f32 = @splat(0.0);
    for (vals, 0..) |v, i| {
        const t = i & 255;
        partials[t] = @mulAdd(f32, v, v, partials[t]);
    }
    var total: f32 = 0.0;
    for (0..8) |w| total += warpSum32(partials[w * 32 ..][0..32].*);
    return total;
}

fn blockSum256_16(vals: []const u16, dtype: Dtype) f32 {
    var partials: [256]f32 = @splat(0.0);
    for (vals, 0..) |raw, i| {
        const v = load16(raw, dtype);
        partials[i & 255] = @mulAdd(f32, v, v, partials[i & 255]);
    }
    var total: f32 = 0.0;
    for (0..8) |w| total += warpSum32(partials[w * 32 ..][0..32].*);
    return total;
}

/// Gather embeddings and apply weightless RMSNorm (embed_norm) matching tf_mg_embed_lookup.
pub fn embedLookup(table: []const u16, ids: []const u32, out: []f32, hidden: usize, eps: f32, dtype: Dtype) void {
    const vocab = table.len / hidden;
    for (ids, 0..) |tok, r| {
        const dst = out[r * hidden ..][0..hidden];
        if (tok >= vocab) {
            @memset(dst, 0.0);
            continue;
        }
        const row = table[@as(usize, tok) * hidden ..][0..hidden];
        const ss = blockSum256_16(row, dtype);
        const inv: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(hidden)) + eps);
        for (0..hidden) |d| dst[d] = round16(load16(row[d], dtype) * inv, dtype);
    }
}

pub fn rmsNormF32(x: []const f32, w: []const u16, out: []u16, eps: f32, centered: bool, dtype: Dtype) void {
    const n = x.len;
    const ss = blockSum256(x);
    const inv: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(n)) + eps);
    for (0..n) |d| {
        const wv = load16(w[d], dtype);
        const scale = if (centered) 1.0 + wv else wv;
        out[d] = store16((x[d] * inv) * scale, dtype);
    }
}

pub fn centeredRmsNormF32(x: []const f32, w: []const u16, out: []u16, eps: f32, dtype: Dtype) void {
    rmsNormF32(x, w, out, eps, true, dtype);
}

pub fn plainRmsNormF32(x: []const f32, w: []const u16, out: []u16, eps: f32, dtype: Dtype) void {
    rmsNormF32(x, w, out, eps, false, dtype);
}

pub fn rmsNorm16(x: []const u16, w: []const u16, out: []u16, eps: f32, centered: bool, dtype: Dtype) void {
    const n = x.len;
    const ss = blockSum256_16(x, dtype);
    const inv: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(n)) + eps);
    for (0..n) |d| {
        const v = load16(x[d], dtype);
        const wv = load16(w[d], dtype);
        const scale = if (centered) 1.0 + wv else wv;
        out[d] = store16((v * inv) * scale, dtype);
    }
}

pub fn centeredRmsNorm16(x: []const u16, w: []const u16, out: []u16, eps: f32, dtype: Dtype) void {
    rmsNorm16(x, w, out, eps, true, dtype);
}

/// Exact 512-thread (16-warp) reduction matching post_norm_residual_body reduce512.
pub fn blockSum512(vals: anytype, dtype: Dtype) f32 {
    const Elem = std.meta.Elem(@TypeOf(vals));
    const val = struct {
        inline fn f(x: Elem, dt: Dtype) f32 {
            return if (Elem == f32) x else load16(x, dt);
        }
    }.f;
    var partials: [512]f32 = @splat(0.0);
    if (dtype == .bf16 and (vals.len & 3) == 0 and (vals.len >> 2) <= 2048) {
        for (0..vals.len >> 2) |i| {
            const s0 = val(vals[i * 4 + 0], dtype);
            const s1 = val(vals[i * 4 + 1], dtype);
            const s2 = val(vals[i * 4 + 2], dtype);
            const s3 = val(vals[i * 4 + 3], dtype);
            partials[i & 511] = @mulAdd(f32, s0, s0, @mulAdd(f32, s1, s1, @mulAdd(f32, s2, s2, @mulAdd(f32, s3, s3, partials[i & 511]))));
        }
    } else {
        for (vals, 0..) |raw, i| {
            const v = val(raw, dtype);
            partials[i & 511] = @mulAdd(f32, v, v, partials[i & 511]);
        }
    }
    var total: f32 = 0.0;
    for (0..16) |w| total += warpSum32(partials[w * 32 ..][0..32].*);
    return total;
}

pub fn rmsNormF32_512(x: []const f32, w: []const u16, out: []u16, eps: f32, centered: bool, dtype: Dtype) void {
    const n = x.len;
    const ss = blockSum512(x, dtype);
    const inv: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(n)) + eps);
    for (0..n) |d| {
        const wv = load16(w[d], dtype);
        const scale = if (centered) 1.0 + wv else wv;
        out[d] = store16((x[d] * inv) * scale, dtype);
    }
}

/// Shared post-norm residual (mg_cuda::post_norm_residual_body); tap_out never alters residual or next_out.
pub fn postNormResidualFull(
    residual: []f32,
    sublayer: []const u16,
    post_w: []const u16,
    tap_out: ?[]u16,
    next_w: ?[]const u16,
    next_out: ?[]u16,
    post_eps: f32,
    next_eps: f32,
    next_centered: bool,
    dtype: Dtype,
) void {
    const n = residual.len;
    const ss_sub = blockSum512(sublayer, dtype);
    const inv_sub: f32 = 1.0 / @sqrt(ss_sub / @as(f32, @floatFromInt(n)) + post_eps);
    for (0..n) |d| {
        const y = load16(sublayer[d], dtype);
        const pw = 1.0 + load16(post_w[d], dtype);
        const delta = round16((y * inv_sub) * pw, dtype);
        const updated = round16(residual[d] + delta, dtype);
        residual[d] = updated;
        if (tap_out) |to| to[d] = store16(updated, dtype);
    }
    if (next_w) |nw| if (next_out) |no| rmsNormF32_512(residual, nw, no, next_eps, next_centered, dtype);
}

pub fn postNormResidual(
    residual: []f32,
    sublayer: []const u16,
    post_w: []const u16,
    next_w: ?[]const u16,
    next_out: ?[]u16,
    post_eps: f32,
    next_eps: f32,
    next_centered: bool,
    dtype: Dtype,
) void {
    postNormResidualFull(residual, sublayer, post_w, null, next_w, next_out, post_eps, next_eps, next_centered, dtype);
}

fn headWarpSs(head: []const u16, half: usize, dtype: Dtype) f32 {
    var lanes: [32]f32 = @splat(0.0);
    for (0..half) |p| {
        const l = p & 31;
        const a0 = load16(head[p], dtype);
        const a1 = load16(head[p + half], dtype);
        lanes[l] = @mulAdd(f32, a0, a0, lanes[l]);
        lanes[l] = @mulAdd(f32, a1, a1, lanes[l]);
    }
    return warpSum32(lanes);
}

/// Per-head weightless QK-norm (Q scaled by qk_scale), NeoX RoPE/NoPE, and verbatim KV write.
pub fn ropeNeoxKvWrite(
    q_io: []u16,
    k_in: []const u16,
    v_in: []const u16,
    k_cache: []u16,
    v_cache: []u16,
    pos: u64,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    ring_window: usize,
    rope_theta: f64,
    qk_scale: f32,
    eps: f32,
    dtype: Dtype,
) void {
    const kv_slots: u64 = @intCast(k_cache.len / (kv_heads * head_dim));
    ropeNeoxKvWriteRing(q_io, k_in, v_in, k_cache, v_cache, @intCast(pos), q_heads, kv_heads, head_dim, kv_slots, ring_window, rope_theta, qk_scale, eps, dtype);
}

/// Ring-safe variant of `ropeNeoxKvWrite` matching `tf_mg_rope_neox_kv_write` (signed `pos`, explicit `kv_slots`).
pub fn ropeNeoxKvWriteRing(
    q_io: []u16,
    k_in: []const u16,
    v_in: []const u16,
    k_cache: []u16,
    v_cache: []u16,
    pos: i64,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    kv_slots: u64,
    ring_window: usize,
    rope_theta: f64,
    qk_scale: f32,
    eps: f32,
    dtype: Dtype,
) void {
    if (pos < 0 or kv_slots == 0) return;
    const upos: u64 = @intCast(pos);
    const slot_u64: u64 = if (ring_window > 0) upos % kv_slots else upos;
    if (slot_u64 >= kv_slots) return;
    const half = head_dim / 2;
    const slot: usize = @intCast(slot_u64);
    const use_rope = rope_theta > 0.0;
    for (0..q_heads) |h| {
        const off = h * head_dim;
        const ss = headWarpSs(q_io[off..][0..head_dim], half, dtype);
        const q_mult: f32 = (1.0 / @sqrt(ss / @as(f32, @floatFromInt(head_dim)) + eps)) * qk_scale;
        for (0..half) |p| {
            const x0 = round16(load16(q_io[off + p], dtype) * q_mult, dtype);
            const x1 = round16(load16(q_io[off + p + half], dtype) * q_mult, dtype);
            if (use_rope) {
                const inv = std.math.pow(f64, rope_theta, -2.0 * @as(f64, @floatFromInt(p)) / @as(f64, @floatFromInt(head_dim)));
                const ang = @as(f64, @floatFromInt(upos)) * inv;
                const c: f32 = @floatCast(@cos(ang));
                const s: f32 = @floatCast(@sin(ang));
                q_io[off + p] = store16(x0 * c - x1 * s, dtype);
                q_io[off + p + half] = store16(x0 * s + x1 * c, dtype);
            } else {
                q_io[off + p] = store16(x0, dtype);
                q_io[off + p + half] = store16(x1, dtype);
            }
        }
    }
    const kv_dst = slot * kv_heads * head_dim;
    for (0..kv_heads) |h| {
        const src = h * head_dim;
        const dst = kv_dst + h * head_dim;
        const ss = headWarpSs(k_in[src..][0..head_dim], half, dtype);
        const k_mult: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(head_dim)) + eps);
        for (0..half) |p| {
            const k0 = round16(load16(k_in[src + p], dtype) * k_mult, dtype);
            const k1 = round16(load16(k_in[src + p + half], dtype) * k_mult, dtype);
            if (use_rope) {
                const inv = std.math.pow(f64, rope_theta, -2.0 * @as(f64, @floatFromInt(p)) / @as(f64, @floatFromInt(head_dim)));
                const ang = @as(f64, @floatFromInt(upos)) * inv;
                const c: f32 = @floatCast(@cos(ang));
                const s: f32 = @floatCast(@sin(ang));
                k_cache[dst + p] = store16(k0 * c - k1 * s, dtype);
                k_cache[dst + p + half] = store16(k0 * s + k1 * c, dtype);
            } else {
                k_cache[dst + p] = store16(k0, dtype);
                k_cache[dst + p + half] = store16(k1, dtype);
            }
            v_cache[dst + p] = v_in[src + p];
            v_cache[dst + p + half] = v_in[src + p + half];
        }
    }
}

pub fn gqaDecodeGated(
    q: []const u16,
    k_cache: []const u16,
    v_cache: []const u16,
    gate: ?[]const u16,
    out: []u16,
    pos: u64,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    ring_window: usize,
    sm_scale: f32,
    dtype: Dtype,
) void {
    const kv_slots: u64 = @intCast(k_cache.len / (kv_heads * head_dim));
    gqaDecodeGatedRing(q, k_cache, v_cache, gate, out, @intCast(pos), q_heads, kv_heads, head_dim, kv_slots, ring_window, sm_scale, dtype);
}

/// Ring-safe variant of `gqaDecodeGated` matching `tf_mg_gqa_decode_gated` (signed `pos`, explicit `kv_slots`).
pub fn gqaDecodeGatedRing(
    q: []const u16,
    k_cache: []const u16,
    v_cache: []const u16,
    gate: ?[]const u16,
    out: []u16,
    pos: i64,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    kv_slots: u64,
    ring_window: usize,
    sm_scale: f32,
    dtype: Dtype,
) void {
    if (pos < 0 or (ring_window > 0 and kv_slots == 0)) {
        @memset(out[0 .. q_heads * head_dim], 0);
        return;
    }
    const upos: u64 = @intCast(pos);
    const group = q_heads / kv_heads;
    const start: u64 = if (ring_window > 0 and upos >= @as(u64, ring_window)) upos - @as(u64, ring_window) + 1 else 0;
    const kv_stride = kv_heads * head_dim;
    var acc: [128]f32 = @splat(0.0);
    for (0..q_heads) |qh| {
        const kvh = qh / group;
        const q_base = qh * head_dim;
        @memset(acc[0..head_dim], 0.0);
        var run_max: f32 = -std.math.inf(f32);
        var run_sum: f32 = 0.0;
        var t: u64 = start;
        while (t <= upos) : (t += 1) {
            const slot_u64: u64 = if (ring_window > 0) t % kv_slots else t;
            if (slot_u64 >= kv_slots) continue;
            const slot: usize = @intCast(slot_u64);
            const kv_base = slot * kv_stride + kvh * head_dim;
            var lane_dots: [32]f32 = @splat(0.0);
            for (0..head_dim) |d| {
                lane_dots[d & 31] = @mulAdd(f32, load16(q[q_base + d], dtype), load16(k_cache[kv_base + d], dtype), lane_dots[d & 31]);
            }
            const score = warpSum32(lane_dots) * sm_scale;
            const new_max = @max(run_max, score);
            const alpha = if (run_sum > 0.0) tfExp(run_max - new_max) else 0.0;
            const w = tfExp(score - new_max);
            run_sum = @mulAdd(f32, run_sum, alpha, w);
            run_max = new_max;
            for (0..head_dim) |d| {
                acc[d] = @mulAdd(f32, acc[d], alpha, w * load16(v_cache[kv_base + d], dtype));
            }
        }
        const inv = if (run_sum > 0.0) 1.0 / run_sum else 0.0;
        for (0..head_dim) |d| {
            const att = acc[d] * inv;
            const g = if (gate) |gp| tfSigmoid(load16(gp[q_base + d], dtype)) else 1.0;
            out[q_base + d] = store16(att * g, dtype);
        }
    }
}

pub fn attnGateSigmoid(attn: []const u16, gate: []const u16, out: []u16, dtype: Dtype) void {
    for (attn, gate, out) |a, g, *o| {
        o.* = store16(load16(a, dtype) * tfSigmoid(load16(g, dtype)), dtype);
    }
}

pub fn swiglu(gate: []const u16, up: []const u16, out: []u16, dtype: Dtype) void {
    for (gate, up, out) |g, u, *o| {
        o.* = store16(tfSilu(load16(g, dtype)) * load16(u, dtype), dtype);
    }
}

pub fn logitSoftcap(logits: []f32, output_multiplier: f32, softcap: f32) void {
    for (logits) |*slot| {
        const scaled = slot.* * output_multiplier;
        if (softcap <= 0.0 or std.math.isNan(scaled)) {
            slot.* = scaled;
            continue;
        }
        var u = scaled / softcap;
        if (u > cfg_mod.default_softcap_clamp) u = cfg_mod.default_softcap_clamp;
        if (u < -cfg_mod.default_softcap_clamp) u = -cfg_mod.default_softcap_clamp;
        slot.* = softcap * std.math.tanh(u);
    }
}

pub const ArgmaxPick = struct { token: u32, nonfinite: u32 };

/// Exact FP32 greedy argmax matching tf_mg_argmax_f32 (first-max tie-break + NaN/Inf detection).
pub fn argmaxF32(logits: []const f32) ArgmaxPick {
    if (logits.len == 0) return .{ .token = 0, .nonfinite = 1 };
    var best_val: f32 = -std.math.inf(f32);
    var best_idx: u32 = 0;
    var nf: u32 = 0;
    for (logits, 0..) |v, i| {
        if (!std.math.isFinite(v)) {
            nf = 1;
        } else if (v > best_val or (v == best_val and @as(u32, @intCast(i)) < best_idx)) {
            best_val = v;
            best_idx = @intCast(i);
        }
    }
    return .{ .token = if (nf != 0) 0 else best_idx, .nonfinite = nf };
}

pub fn linear16(x: []const u16, w: []const u16, out: []u16, out_dim: usize, in_dim: usize, dtype: Dtype) void {
    for (0..out_dim) |o| {
        var acc: f32 = 0.0;
        const row = o * in_dim;
        for (0..in_dim) |i| acc = @mulAdd(f32, load16(x[i], dtype), load16(w[row + i], dtype), acc);
        out[o] = store16(acc, dtype);
    }
}

pub fn linearF32Out(x: []const u16, w: []const u16, out: []f32, out_dim: usize, in_dim: usize, dtype: Dtype) void {
    for (0..out_dim) |o| {
        var acc: f32 = 0.0;
        const row = o * in_dim;
        for (0..in_dim) |i| acc = @mulAdd(f32, load16(x[i], dtype), load16(w[row + i], dtype), acc);
        out[o] = acc;
    }
}

/// Independent FP64 oracle for weightless embed_norm.
pub fn oracle64EmbedNorm(row: []const u16, out: []f64, eps: f64, dtype: Dtype) void {
    var ss: f64 = 0.0;
    for (row) |r| {
        const v: f64 = load16(r, dtype);
        ss += v * v;
    }
    const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(row.len)) + eps);
    for (row, out) |r, *o| o.* = @as(f64, load16(r, dtype)) * inv;
}

/// Independent FP64 oracle for RMSNorm (centered `1 + w` or plain `w`).
pub fn oracle64RmsNorm(x: []const f32, w: []const u16, out: []f64, eps: f64, centered: bool, dtype: Dtype) void {
    var ss: f64 = 0.0;
    for (x) |v| {
        const d: f64 = v;
        ss += d * d;
    }
    const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(x.len)) + eps);
    for (x, w, out) |v, wr, *o| {
        const wv: f64 = load16(wr, dtype);
        o.* = @as(f64, v) * inv * (if (centered) 1.0 + wv else wv);
    }
}

/// Independent FP64 oracle for per-head weightless QK-norm + optional NeoX RoPE.
pub fn oracle64QkNormRope(
    head: []const u16,
    out: []f64,
    pos: u64,
    rope_theta: f64,
    scale_factor: f64,
    eps: f64,
    dtype: Dtype,
) void {
    const hd = head.len;
    const half = hd / 2;
    var ss: f64 = 0.0;
    for (head) |r| {
        const v: f64 = load16(r, dtype);
        ss += v * v;
    }
    const mult = scale_factor / @sqrt(ss / @as(f64, @floatFromInt(hd)) + eps);
    for (0..half) |p| {
        const x0 = @as(f64, load16(head[p], dtype)) * mult;
        const x1 = @as(f64, load16(head[p + half], dtype)) * mult;
        if (rope_theta > 0.0) {
            const inv = std.math.pow(f64, rope_theta, -2.0 * @as(f64, @floatFromInt(p)) / @as(f64, @floatFromInt(hd)));
            const ang = @as(f64, @floatFromInt(pos)) * inv;
            const c = @cos(ang);
            const s = @sin(ang);
            out[p] = x0 * c - x1 * s;
            out[p + half] = x0 * s + x1 * c;
        } else {
            out[p] = x0;
            out[p + half] = x1;
        }
    }
}

/// Independent FP64 oracle for gated GQA attention.
pub fn oracle64GqaDecodeGated(
    q: []const u16,
    k_cache: []const u16,
    v_cache: []const u16,
    gate: ?[]const u16,
    out: []f64,
    pos: u64,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    ring_window: usize,
    sm_scale: f64,
    dtype: Dtype,
) void {
    const group = q_heads / kv_heads;
    const start: u64 = if (ring_window > 0 and pos >= @as(u64, ring_window)) pos - @as(u64, ring_window) + 1 else 0;
    const kv_stride = kv_heads * head_dim;
    var acc: [128]f64 = @splat(0.0);
    for (0..q_heads) |qh| {
        const kvh = qh / group;
        const q_base = qh * head_dim;
        @memset(acc[0..head_dim], 0.0);
        var max_s: f64 = -std.math.inf(f64);
        var t: u64 = start;
        while (t <= pos) : (t += 1) {
            const slot: usize = @intCast(if (ring_window > 0) t % @as(u64, ring_window) else t);
            const kv_base = slot * kv_stride + kvh * head_dim;
            var dot: f64 = 0.0;
            for (0..head_dim) |d| dot += @as(f64, load16(q[q_base + d], dtype)) * @as(f64, load16(k_cache[kv_base + d], dtype));
            max_s = @max(max_s, dot * sm_scale);
        }
        var denom: f64 = 0.0;
        t = start;
        while (t <= pos) : (t += 1) {
            const slot: usize = @intCast(if (ring_window > 0) t % @as(u64, ring_window) else t);
            const kv_base = slot * kv_stride + kvh * head_dim;
            var dot: f64 = 0.0;
            for (0..head_dim) |d| dot += @as(f64, load16(q[q_base + d], dtype)) * @as(f64, load16(k_cache[kv_base + d], dtype));
            const w = @exp(dot * sm_scale - max_s);
            denom += w;
            for (0..head_dim) |d| acc[d] += w * @as(f64, load16(v_cache[kv_base + d], dtype));
        }
        for (0..head_dim) |d| {
            const g: f64 = if (gate) |gp| 1.0 / (1.0 + @exp(-@as(f64, load16(gp[q_base + d], dtype)))) else 1.0;
            out[q_base + d] = (acc[d] / denom) * g;
        }
    }
}
