//! Strict-FP32 serial host reference for Loop4-HC v3.0 Depth-AttnRes workspace entry, cross-pass mixer and LoopCD.
const std = @import("std");
const bf16 = @import("bf16_round");

pub const Error = error{
    BadLoopReferenceShape,
    BadLoopPassIndex,
    NonfiniteLoopValue,
};

pub const Dims = struct {
    hc_count: usize,
    hidden: usize,
    rank: usize,
    query_dim: usize,
    max_extra_passes: usize,

    pub fn streamDim(d: Dims) usize {
        return d.hc_count * d.hidden;
    }
};

pub const EntryWeights = struct {
    q_proj: []const f32,
    k_proj: []const f32,
    q_pass_emb: []const f32,
    q_rem_emb: []const f32,
    anchor_logit_bias: []const f32,
    slot_bias: []const f32,
    norm_s_weight: []const f32,
    norm_a_weight: []const f32,
    entry_a: []const f32,
    entry_b: []const f32,
    g_open_base: []const f32,
    g_open_pass: []const f32,
    g_open_rem: []const f32,
    g_mix_base: []const f32,
    g_mix_pass: []const f32,
    g_mix_rem: []const f32,
};

pub const MixerWeights = struct {
    q_proj: []const f32,
    k_proj: []const f32,
    q_pass_emb: []const f32,
    q_rem_emb: []const f32,
    self_logit_bias: []const f32,
    slot_bias: []const f32,
    norm_weight: []const f32,
    mix_a: []const f32,
    mix_b: []const f32,
    g_state_base: []const f32,
    g_state_pass: []const f32,
    g_state_rem: []const f32,
    gamma_base: []const f32,
    gamma_pass: []const f32,
    gamma_rem: []const f32,
};

fn clampSlot(idx: usize, slots: usize) usize {
    return if (slots == 0) 0 else @min(idx, slots - 1);
}

fn rms(x: []const f32, eps: f32) f32 {
    @setFloatMode(.strict);
    var sum: f32 = 0;
    for (x) |v| sum += v * v;
    return @sqrt(sum / @as(f32, @floatFromInt(x.len)) + eps);
}

fn checkFiniteBf16(x: []const u16) Error!void {
    for (x) |bits| if (!std.math.isFinite(bf16.value(bits))) return error.NonfiniteLoopValue;
}

fn rmsMatchStream(src: []const f32, ref: []const f32, eps: f32, dst: []f32) void {
    @setFloatMode(.strict);
    const scale = rms(ref, eps) / rms(src, eps);
    for (dst, src) |*o, v| o.* = v * scale;
}

fn linear(x: []const f32, weight: []const f32, out_dim: usize, in_dim: usize, out: []f32) void {
    @setFloatMode(.strict);
    for (0..out_dim) |o| {
        const row = weight[o * in_dim ..][0..in_dim];
        var sum: f32 = 0;
        for (x, row) |xv, wv| sum = @mulAdd(f32, xv, wv, sum);
        out[o] = sum;
    }
}

fn depthAttend(
    a: std.mem.Allocator,
    d: Dims,
    base_f: []const f32,
    prev: []const []const u16,
    q_proj: []const f32,
    k_proj: []const f32,
    q_pass_emb: []const f32,
    q_rem_emb: []const f32,
    slot0_bias: []const f32,
    slot_bias: []const f32,
    pi: usize,
    ri: usize,
    eps: f32,
    tilde_out: []f32,
) !void {
    @setFloatMode(.strict);
    const k_count = 1 + prev.len;
    const s = d.streamDim();
    const cands = try a.alloc(f32, k_count * s);
    defer a.free(cands);
    @memcpy(cands[0..s], base_f);
    const tmp = try a.alloc(f32, d.hidden);
    defer a.free(tmp);
    for (prev, 0..) |state, idx| {
        const dst_cand = cands[(idx + 1) * s ..][0..s];
        for (0..d.hc_count) |h| {
            const off = h * d.hidden;
            for (tmp, state[off..][0..d.hidden]) |*fv, b| fv.* = bf16.value(b);
            rmsMatchStream(tmp, base_f[off..][0..d.hidden], eps, dst_cand[off..][0..d.hidden]);
        }
    }
    const q_vec = try a.alloc(f32, d.query_dim);
    defer a.free(q_vec);
    const k_vec = try a.alloc(f32, d.query_dim);
    defer a.free(k_vec);
    const logits = try a.alloc(f32, k_count);
    defer a.free(logits);
    const scale = @as(f32, 1.0) / @sqrt(@as(f32, @floatFromInt(d.query_dim)));
    for (0..d.hc_count) |h| {
        const h_off = h * d.hidden;
        const proj_off = h * d.hidden * d.query_dim;
        const base_slice = base_f[h_off..][0..d.hidden];
        const base_inv = @as(f32, 1.0) / rms(base_slice, eps);
        for (0..d.query_dim) |qi| {
            var acc: f32 = 0;
            for (0..d.hidden) |di| acc = @mulAdd(f32, base_slice[di] * base_inv, q_proj[proj_off + di * d.query_dim + qi], acc);
            const pe = q_pass_emb[(pi * d.hc_count + h) * d.query_dim + qi];
            const re = q_rem_emb[(ri * d.hc_count + h) * d.query_dim + qi];
            q_vec[qi] = acc + pe + re;
        }
        var max_l: f32 = -std.math.inf(f32);
        for (0..k_count) |ci| {
            const c_slice = cands[ci * s + h_off ..][0..d.hidden];
            const c_inv = @as(f32, 1.0) / rms(c_slice, eps);
            for (0..d.query_dim) |qi| {
                var acc: f32 = 0;
                for (0..d.hidden) |di| acc = @mulAdd(f32, c_slice[di] * c_inv, k_proj[proj_off + di * d.query_dim + qi], acc);
                k_vec[qi] = acc;
            }
            var dot: f32 = 0;
            for (q_vec, k_vec) |qv, kv| dot = @mulAdd(f32, qv, kv, dot);
            const bias = if (ci == 0) slot0_bias[h] else slot_bias[clampSlot(ci - 1, d.max_extra_passes) * d.hc_count + h];
            logits[ci] = dot * scale + bias;
            if (logits[ci] > max_l) max_l = logits[ci];
        }
        var denom: f32 = 0;
        for (logits) |*l| {
            l.* = @exp(l.* - max_l);
            denom += l.*;
        }
        const out_slice = tilde_out[h_off..][0..d.hidden];
        @memset(out_slice, 0);
        for (0..k_count) |ci| {
            const alpha = logits[ci] / denom;
            const c_slice = cands[ci * s + h_off ..][0..d.hidden];
            for (out_slice, c_slice) |*o, cv| o.* = @mulAdd(f32, alpha, cv, o.*);
        }
    }
}

fn checkDims(d: Dims, s: usize, prev: []const []const u16, base: []const u16, out: []u16) Error!void {
    if (d.hc_count == 0 or d.hidden == 0 or d.rank == 0 or d.query_dim == 0 or d.max_extra_passes == 0) {
        return error.BadLoopReferenceShape;
    }
    if (prev.len == 0) return error.BadLoopPassIndex;
    if (base.len != s or out.len != s) return error.BadLoopReferenceShape;
    try checkFiniteBf16(base);
    for (prev) |st| {
        if (st.len != s) return error.BadLoopReferenceShape;
        try checkFiniteBf16(st);
    }
}

fn checkEntryWeights(d: Dims, w: EntryWeights) Error!void {
    const s = d.streamDim();
    const m = d.max_extra_passes;
    const hq = d.hc_count * d.query_dim;
    if (w.q_proj.len != s * d.query_dim or w.k_proj.len != s * d.query_dim or
        w.q_pass_emb.len != m * hq or w.q_rem_emb.len != m * hq or
        w.anchor_logit_bias.len != d.hc_count or w.slot_bias.len != m * d.hc_count or
        w.norm_s_weight.len != s or w.norm_a_weight.len != s or
        w.entry_a.len != d.rank * 2 * s or w.entry_b.len != s * d.rank or
        w.g_open_base.len != s or w.g_open_pass.len != m * s or w.g_open_rem.len != m * s or
        w.g_mix_base.len != s or w.g_mix_pass.len != m * s or w.g_mix_rem.len != m * s)
    {
        return error.BadLoopReferenceShape;
    }
}

fn checkMixerWeights(d: Dims, w: MixerWeights) Error!void {
    const s = d.streamDim();
    const m = d.max_extra_passes;
    const hq = d.hc_count * d.query_dim;
    if (w.q_proj.len != s * d.query_dim or w.k_proj.len != s * d.query_dim or
        w.q_pass_emb.len != m * hq or w.q_rem_emb.len != m * hq or
        w.self_logit_bias.len != d.hc_count or w.slot_bias.len != m * d.hc_count or
        w.norm_weight.len != s or w.mix_a.len != d.rank * s or w.mix_b.len != s * d.rank or
        w.g_state_base.len != s or w.g_state_pass.len != m * s or w.g_state_rem.len != m * s or
        w.gamma_base.len != s or w.gamma_pass.len != m * s or w.gamma_rem.len != m * s)
    {
        return error.BadLoopReferenceShape;
    }
}

fn groupedOnePlusRms(d: Dims, x: []const f32, weight: []const f32, eps: f32, dst: []f32) void {
    @setFloatMode(.strict);
    for (0..d.hc_count) |h| {
        const off = h * d.hidden;
        const inv = @as(f32, 1.0) / rms(x[off..][0..d.hidden], eps);
        for (dst[off..][0..d.hidden], x[off..][0..d.hidden], weight[off..][0..d.hidden]) |*o, xv, wv| {
            o.* = xv * inv * (1.0 + wv);
        }
    }
}

/// DepthAttnResWorkspaceEntry reference for one token at pass `p = p_idx + 1` with `rem_idx = (T - 1) - p`.
pub fn workspaceEntry(
    a: std.mem.Allocator,
    d: Dims,
    w: EntryWeights,
    anchor: []const u16,
    prev_states: []const []const u16,
    p_idx: usize,
    rem_idx: usize,
    eps: f32,
    out: []u16,
) !void {
    @setFloatMode(.strict);
    const s = d.streamDim();
    try checkDims(d, s, prev_states, anchor, out);
    try checkEntryWeights(d, w);
    const pi = clampSlot(p_idx, d.max_extra_passes);
    const ri = clampSlot(rem_idx, d.max_extra_passes);

    const af = try a.alloc(f32, s);
    defer a.free(af);
    for (af, anchor) |*fv, b| fv.* = bf16.value(b);

    const s_tilde = try a.alloc(f32, s);
    defer a.free(s_tilde);
    try depthAttend(a, d, af, prev_states, w.q_proj, w.k_proj, w.q_pass_emb, w.q_rem_emb, w.anchor_logit_bias, w.slot_bias, pi, ri, eps, s_tilde);

    const cat = try a.alloc(f32, 2 * s);
    defer a.free(cat);
    groupedOnePlusRms(d, s_tilde, w.norm_s_weight, eps, cat[0..s]);
    groupedOnePlusRms(d, af, w.norm_a_weight, eps, cat[s .. 2 * s]);

    const mid = try a.alloc(f32, d.rank);
    defer a.free(mid);
    const delta = try a.alloc(f32, s);
    defer a.free(delta);
    const matched = try a.alloc(f32, s);
    defer a.free(matched);
    linear(cat, w.entry_a, d.rank, 2 * s, mid);
    linear(mid, w.entry_b, s, d.rank, delta);
    for (0..d.hc_count) |h| {
        const off = h * d.hidden;
        rmsMatchStream(delta[off..][0..d.hidden], af[off..][0..d.hidden], eps, matched[off..][0..d.hidden]);
    }

    const p_off = pi * s;
    const r_off = ri * s;
    for (0..s) |i| {
        const g_open = std.math.tanh(w.g_open_base[i] + w.g_open_pass[p_off + i] + w.g_open_rem[r_off + i]);
        const g_mix = std.math.tanh(w.g_mix_base[i] + w.g_mix_pass[p_off + i] + w.g_mix_rem[r_off + i]);
        if (g_open == 0 and g_mix == 0) {
            out[i] = anchor[i];
        } else {
            out[i] = bf16.bits(af[i] + g_open * (s_tilde[i] - af[i]) + g_mix * matched[i]);
        }
    }
}

/// DepthAttnResCrossPassMixer reference at a QSA exit (`L15, 19, 23, 27`) for one token at pass `p = p_idx + 1`.
pub fn crossPassMixer(
    a: std.mem.Allocator,
    d: Dims,
    w: MixerWeights,
    x: []const u16,
    prev_taps: []const []const u16,
    p_idx: usize,
    rem_idx: usize,
    eps: f32,
    out: []u16,
) !void {
    @setFloatMode(.strict);
    const s = d.streamDim();
    try checkDims(d, s, prev_taps, x, out);
    try checkMixerWeights(d, w);
    const pi = clampSlot(p_idx, d.max_extra_passes);
    const ri = clampSlot(rem_idx, d.max_extra_passes);

    const xf = try a.alloc(f32, s);
    defer a.free(xf);
    for (xf, x) |*fv, b| fv.* = bf16.value(b);

    const m_tilde = try a.alloc(f32, s);
    defer a.free(m_tilde);
    try depthAttend(a, d, xf, prev_taps, w.q_proj, w.k_proj, w.q_pass_emb, w.q_rem_emb, w.self_logit_bias, w.slot_bias, pi, ri, eps, m_tilde);

    const u_flat = try a.alloc(f32, s);
    defer a.free(u_flat);
    groupedOnePlusRms(d, m_tilde, w.norm_weight, eps, u_flat);

    const mid = try a.alloc(f32, d.rank);
    defer a.free(mid);
    const delta = try a.alloc(f32, s);
    defer a.free(delta);
    const matched = try a.alloc(f32, s);
    defer a.free(matched);
    linear(u_flat, w.mix_a, d.rank, s, mid);
    linear(mid, w.mix_b, s, d.rank, delta);
    for (0..d.hc_count) |h| {
        const off = h * d.hidden;
        rmsMatchStream(delta[off..][0..d.hidden], xf[off..][0..d.hidden], eps, matched[off..][0..d.hidden]);
    }

    const p_off = pi * s;
    const r_off = ri * s;
    for (0..s) |i| {
        const g_state = std.math.tanh(w.g_state_base[i] + w.g_state_pass[p_off + i] + w.g_state_rem[r_off + i]);
        const gamma = std.math.tanh(w.gamma_base[i] + w.gamma_pass[p_off + i] + w.gamma_rem[r_off + i]);
        if (g_state == 0 and gamma == 0) {
            out[i] = x[i];
        } else {
            out[i] = bf16.bits(xf[i] + g_state * (m_tilde[i] - xf[i]) + gamma * matched[i]);
        }
    }
}

/// Optional zero-training LoopCD-Hidden per-stream RMS-matched extrapolation (`omega == 0` is bit-exact identity).
pub fn loopCdHidden(
    a: std.mem.Allocator,
    hc_count: usize,
    hidden: usize,
    final_stream: []const u16,
    ref_stream: []const u16,
    omega: f32,
    eps: f32,
    out: []u16,
) !void {
    @setFloatMode(.strict);
    const s = hc_count * hidden;
    if (hc_count == 0 or hidden == 0 or final_stream.len != s or ref_stream.len != s or out.len != s) {
        return error.BadLoopReferenceShape;
    }
    if (!std.math.isFinite(omega) or omega < 0) return error.NonfiniteLoopValue;
    if (omega == 0) {
        @memcpy(out, final_stream);
        return;
    }
    try checkFiniteBf16(final_stream);
    try checkFiniteBf16(ref_stream);
    const mf = try a.alloc(f32, hidden);
    defer a.free(mf);
    const extrap = try a.alloc(f32, hidden);
    defer a.free(extrap);
    const matched = try a.alloc(f32, hidden);
    defer a.free(matched);
    for (0..hc_count) |h| {
        const off = h * hidden;
        for (0..hidden) |i| {
            const fv = bf16.value(final_stream[off + i]);
            const rv = bf16.value(ref_stream[off + i]);
            mf[i] = fv;
            extrap[i] = fv + omega * (fv - rv);
        }
        rmsMatchStream(extrap, mf, eps, matched);
        for (0..hidden) |i| out[off + i] = bf16.bits(matched[i]);
    }
}
