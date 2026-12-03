//! FP32 Looped Flash Next WorkspaceEntry, core-exit mixer and gated LoRA math, independent of device execution.
const std = @import("std");

pub const Error = error{InvalidShape};

pub const Entry = struct {
    norm_s: []const f32,
    norm_a: []const f32,
    entry_a: []const f32,
    entry_b: []const f32,
    g_state_base: []const f32,
    g_state_pass: []const f32,
    g_state_rem: []const f32,
    g_mix_base: []const f32,
    g_mix_pass: []const f32,
    g_mix_rem: []const f32,
};

pub const Mixer = struct {
    norm: []const f32,
    mix_a: []const f32,
    mix_b: []const f32,
    gamma: []const f32,
    gamma_pass: []const f32,
    gamma_rem: []const f32,
    delta_kappa: []const f32,
    dkappa_pass: []const f32,
    dkappa_rem: []const f32,
};

pub const Gate = struct {
    pass_delta: []const f32 = &.{},
    rem_delta: []const f32 = &.{},
    pass: usize = 0,
    rem: usize = 0,
};

fn normAlloc(gpa: std.mem.Allocator, x: []const f32, weight: []const f32, hc: usize) ![]f32 {
    if (hc == 0 or x.len != weight.len or x.len % hc != 0) return error.InvalidShape;
    const d = x.len / hc;
    const out = try gpa.alloc(f32, x.len);
    for (0..hc) |h| {
        var ss: f32 = 0;
        for (x[h * d ..][0..d]) |v| ss += v * v;
        const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(d)) + 1e-6);
        for (0..d) |i| out[h * d + i] = x[h * d + i] * inv * weight[h * d + i];
    }
    return out;
}

fn rms(x: []const f32) f32 {
    const d = x.len;
    var ss: f32 = 0;
    for (x) |v| ss += v * v;
    return @sqrt(ss / @as(f32, @floatFromInt(d)) + 1e-6);
}

fn table(base: []const f32, pass: []const f32, rem: []const f32, p: usize, r: usize, i: usize) f32 {
    const h = base.len;
    return base[i] + (if (pass.len == 0) 0 else pass[p * h + i]) + (if (rem.len == 0) 0 else rem[r * h + i]);
}

fn lowRank(gpa: std.mem.Allocator, x: []const f32, rows: usize, cols: usize, a: []const f32, b: []const f32, rank: usize, scale: f32, gate: ?Gate) ![]f32 {
    if (rank == 0 or x.len != rows * cols or a.len != rank * cols or b.len % rank != 0) return error.InvalidShape;
    const out_dim = b.len / rank;
    if (gate) |g| {
        if (g.pass_delta.len != 0 and (g.pass >= g.pass_delta.len / rank or g.rem >= g.rem_delta.len / rank)) return error.InvalidShape;
    }
    const hidden = try gpa.alloc(f32, rows * rank);
    defer gpa.free(hidden);
    for (0..rows) |row| for (0..rank) |j| {
        var sum: f32 = 0;
        for (0..cols) |k| sum += x[row * cols + k] * a[j * cols + k];
        hidden[row * rank + j] = sum;
    };
    const out = try gpa.alloc(f32, rows * out_dim);
    for (0..rows) |row| for (0..out_dim) |n| {
        var sum: f32 = 0;
        for (0..rank) |j| {
            const factor = if (gate) |g| scale * (1 + g.pass_delta[g.pass * rank + j] + g.rem_delta[g.rem * rank + j]) else scale;
            sum += hidden[row * rank + j] * b[n * rank + j] * factor;
        }
        out[row * out_dim + n] = sum;
    };
    return out;
}

/// v3's mul_ref_rms entry: direct-gain norms, tanh only on the state gate, and a core-exit low-rank delta.
pub fn workspaceEntry(gpa: std.mem.Allocator, p: Entry, anchor: []const f32, s_prev: []const f32, hc: usize, pass: usize, rem: usize) ![]f32 {
    if (anchor.len != s_prev.len or anchor.len != p.norm_s.len or anchor.len != p.norm_a.len) return error.InvalidShape;
    const h = anchor.len;
    if (p.entry_b.len % h != 0 or p.g_state_base.len != h or p.g_mix_base.len != h or p.entry_a.len % (2 * h) != 0) return error.InvalidShape;
    const ns = try normAlloc(gpa, s_prev, p.norm_s, hc);
    defer gpa.free(ns);
    const na = try normAlloc(gpa, anchor, p.norm_a, hc);
    defer gpa.free(na);
    const joined = try gpa.alloc(f32, 2 * h);
    defer gpa.free(joined);
    @memcpy(joined[0..h], ns);
    @memcpy(joined[h..], na);
    const delta = try lowRank(gpa, joined, 1, 2 * h, p.entry_a, p.entry_b, p.entry_a.len / (2 * h), 1, null);
    defer gpa.free(delta);
    const out = try gpa.alloc(f32, h);
    for (0..h) |stream| {
        const d = h / hc;
        const ref_rms = rms(anchor[(stream / d) * d ..][0..d]);
        const gs = table(p.g_state_base, p.g_state_pass, p.g_state_rem, pass, rem, stream);
        const gm = table(p.g_mix_base, p.g_mix_pass, p.g_mix_rem, pass, rem, stream);
        const s_hat = ns[stream] * ref_rms;
        out[stream] = anchor[stream] + std.math.tanh(gs) * (s_hat - anchor[stream]) + gm * delta[stream];
    }
    return out;
}

/// Every core-extra layer reads the same previous core exit, never a pre-layer tap in this v3 checkpoint.
pub fn crossPassMixer(gpa: std.mem.Allocator, p: Mixer, x: []const f32, m_prev: []const f32, hc: usize, pass: usize, rem: usize) ![]f32 {
    if (x.len != m_prev.len or x.len != p.norm.len or p.mix_b.len % x.len != 0 or p.gamma.len != x.len or p.delta_kappa.len != x.len) return error.InvalidShape;
    const h = x.len;
    if (p.mix_a.len % h != 0) return error.InvalidShape;
    const u = try normAlloc(gpa, m_prev, p.norm, hc);
    defer gpa.free(u);
    const delta = try lowRank(gpa, u, 1, h, p.mix_a, p.mix_b, p.mix_a.len / h, 1, null);
    defer gpa.free(delta);
    const out = try gpa.alloc(f32, h);
    for (0..h) |i| {
        const g = table(p.gamma, p.gamma_pass, p.gamma_rem, pass, rem, i);
        const dk = table(p.delta_kappa, p.dkappa_pass, p.dkappa_rem, pass, rem, i);
        out[i] = x[i] + dk * x[i] + g * delta[i];
    }
    return out;
}

/// The LoRA scale and per-rank gate fold into the second factor; coda passes no gate and uses scale only.
pub fn loraDelta(gpa: std.mem.Allocator, x: []const f32, rows: usize, cols: usize, a: []const f32, b: []const f32, rank: usize, alpha: f32, gate: ?Gate) ![]f32 {
    if (alpha <= 0) return error.InvalidShape;
    return lowRank(gpa, x, rows, cols, a, b, rank, alpha / @as(f32, @floatFromInt(rank)), gate);
}
