// Loop adapter forward math, transcribed from the published jasontitus/loopedqwen reference (MIT).

// Each extra core pass runs workspaceEntry once at its start and crossPassMixer before every core layer.

// m_prev is the previous pass's core-exit output for every layer in the pass; anchor is pass 1's core entry.

const std = @import("std");

/// RMS epsilon inside the rmsNorm calls (norm_s, norm_a, mixer.norm).
pub const rms_eps: f32 = 1e-5;
/// Epsilon under the s_hat RMS ratio (src_rms, ref_rms) in workspaceEntry.
pub const ratio_eps: f32 = 1e-6;

/// Rem index for extra pass p_idx of n_extra extra passes: pass counts up, rem counts down.
pub fn remIndex(n_extra: usize, p_idx: usize) usize {
    std.debug.assert(p_idx < n_extra);
    return n_extra - 1 - p_idx;
}

/// out[i] = x[i] * w[i] / sqrt(mean(x^2) + rms_eps) over the full row.
pub fn rmsNorm(x: []const f32, w: []const f32, out: []f32) void {
    std.debug.assert(x.len == w.len and x.len == out.len);
    var ss: f32 = 0;
    for (x) |v| ss += v * v;
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + rms_eps);
    for (out, x, w) |*o, v, wv| o.* = v * inv * wv;
}

fn rmsScalar(x: []const f32) f32 {
    var ss: f32 = 0;
    for (x) |v| ss += v * v;
    return @sqrt(ss / @as(f32, @floatFromInt(x.len)) + ratio_eps);
}

/// out = a @ b where a is [k] and b is [k, n] row-major.
pub fn matVecRow(a: []const f32, b: []const f32, out: []f32) void {
    const k = a.len;
    const n = out.len;
    std.debug.assert(b.len == k * n);
    for (out, 0..) |*o, j| {
        var acc: f32 = 0;
        for (a, 0..) |av, i| acc += av * b[i * n + j];
        o.* = acc;
    }
}

/// Entry gates: gs=tanh(gs_base+gs_pass[p]+gs_rem[rem]) and gm=gm_base+gm_pass[p]+gm_rem[rem]; tables [n_extra,h].
pub fn entryGates(
    g_state_base: []const f32,
    g_state_pass: []const f32,
    g_state_rem: []const f32,
    g_mix_base: []const f32,
    g_mix_pass: []const f32,
    g_mix_rem: []const f32,
    n_extra: usize,
    p_idx: usize,
    gs_eff: []f32,
    gm_eff: []f32,
) void {
    const h = gs_eff.len;
    const r = remIndex(n_extra, p_idx);
    for (0..h) |i| {
        gs_eff[i] = std.math.tanh(g_state_base[i] + g_state_pass[p_idx * h + i] + g_state_rem[r * h + i]);
        gm_eff[i] = g_mix_base[i] + g_mix_pass[p_idx * h + i] + g_mix_rem[r * h + i];
    }
}

/// Mixer gates: one_plus_dk=1+dk+dkp[p]+dkr[rem] and g_eff=gamma+gamma_pass[p]+gamma_rem[rem]; rem counts down.
pub fn mixerGates(
    delta_kappa: []const f32,
    dkappa_pass: []const f32,
    dkappa_rem: []const f32,
    gamma: []const f32,
    gamma_pass: []const f32,
    gamma_rem: []const f32,
    n_extra: usize,
    p_idx: usize,
    one_plus_dk: []f32,
    g_eff: []f32,
) void {
    const h = one_plus_dk.len;
    const r = remIndex(n_extra, p_idx);
    for (0..h) |i| {
        one_plus_dk[i] = 1.0 + delta_kappa[i] + dkappa_pass[p_idx * h + i] + dkappa_rem[r * h + i];
        g_eff[i] = gamma[i] + gamma_pass[p_idx * h + i] + gamma_rem[r * h + i];
    }
}

/// Per-rank LoRA factor scale*(1+pass_delta[p]+rem_delta[rem]); ungated coda LoRAs use scale only.
pub fn loraGate(
    scale: f32,
    pass_delta: []const f32,
    rem_delta: []const f32,
    n_extra: usize,
    p_idx: usize,
    factor: []f32,
) void {
    const rank = factor.len;
    const r = remIndex(n_extra, p_idx);
    for (0..rank) |j| {
        factor[j] = scale * (1.0 + pass_delta[p_idx * rank + j] + rem_delta[r * rank + j]);
    }
}

/// out = anchor + gs*(ns*rms(anchor)/rms(ns) - anchor) + gm*delta; delta=([ns|na]@a_t)@b_t; scratch 2h+r+h.
pub fn workspaceEntry(
    anchor: []const f32,
    s_prev: []const f32,
    norm_s: []const f32,
    norm_a: []const f32,
    entry_a_t: []const f32,
    entry_b_t: []const f32,
    gs_eff: []const f32,
    gm_eff: []const f32,
    rank: usize,
    scratch: []f32,
    out: []f32,
) void {
    const h = anchor.len;
    std.debug.assert(s_prev.len == h and out.len == h);
    std.debug.assert(entry_a_t.len == 2 * h * rank and entry_b_t.len == rank * h);
    std.debug.assert(scratch.len >= 2 * h + rank + h);
    const ns = scratch[0..h];
    const na = scratch[h .. 2 * h];
    const tmp_r = scratch[2 * h .. 2 * h + rank];
    const delta = scratch[2 * h + rank .. 2 * h + rank + h];
    const cat = scratch[0 .. 2 * h];

    rmsNorm(s_prev, norm_s, ns);
    rmsNorm(anchor, norm_a, na);
    const scale = rmsScalar(anchor) / rmsScalar(ns);
    matVecRow(cat, entry_a_t, tmp_r);
    matVecRow(tmp_r, entry_b_t, delta);
    for (out, 0..) |*o, i| {
        o.* = anchor[i] + gs_eff[i] * (ns[i] * scale - anchor[i]) + gm_eff[i] * delta[i];
    }
}

/// out = x*one_plus_dk + g_eff*delta where delta=(rmsNorm(m_prev,norm)@a_t)@b_t; scratch h+r+h floats.
pub fn crossPassMixer(
    x: []const f32,
    m_prev: []const f32,
    norm: []const f32,
    mix_a_t: []const f32,
    mix_b_t: []const f32,
    one_plus_dk: []const f32,
    g_eff: []const f32,
    rank: usize,
    scratch: []f32,
    out: []f32,
) void {
    const h = x.len;
    std.debug.assert(m_prev.len == h and out.len == h);
    std.debug.assert(mix_a_t.len == h * rank and mix_b_t.len == rank * h);
    std.debug.assert(scratch.len >= h + rank + h);
    const u = scratch[0..h];
    const tmp_r = scratch[h .. h + rank];
    const delta = scratch[h + rank .. h + rank + h];

    rmsNorm(m_prev, norm, u);
    matVecRow(u, mix_a_t, tmp_r);
    matVecRow(tmp_r, mix_b_t, delta);
    for (out, 0..) |*o, i| {
        o.* = x[i] * one_plus_dk[i] + g_eff[i] * delta[i];
    }
}
