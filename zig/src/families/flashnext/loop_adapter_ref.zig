//! The adapter's own math on the CPU: the reference the CUDA kernels and tools/looped/loop_adapter_reference.py check.
const std = @import("std");
const la = @import("loop_adapter.zig");

/// out = x / rms(x) * w per stream of `hidden` values; rms_out [rows * streams] keeps sqrt(mean(x^2) + eps).
pub fn groupedRmsNorm(x: []const f32, w: []const f32, out: []f32, rms_out: ?[]f32, rows: usize, hidden: usize, streams: usize) void {
    for (0..rows) |r| for (0..streams) |c| {
        const base = (r * streams + c) * hidden;
        var sum: f32 = 0;
        for (0..hidden) |i| sum += x[base + i] * x[base + i];
        const ms = sum / @as(f32, @floatFromInt(hidden)) + la.rms_eps;
        const inv = 1.0 / @sqrt(ms);
        if (rms_out) |ro| ro[r * streams + c] = @sqrt(ms);
        for (0..hidden) |i| out[base + i] = x[base + i] * inv * w[c * hidden + i];
    };
}

/// R = anchor + gs (ns * rms(anchor) - anchor) + gm ((ns | na) A^T B^T): one extra pass's entry, rows of `wide`.
pub fn workspaceEntry(gpa: std.mem.Allocator, e: la.Entry, p: usize, anchor: []const f32, m_prev: []const f32, out: []f32, rows: usize, hidden: usize, streams: usize) !void {
    const wide = hidden * streams;
    const ns = try gpa.alloc(f32, rows * wide);
    defer gpa.free(ns);
    const na = try gpa.alloc(f32, rows * wide);
    defer gpa.free(na);
    const rms = try gpa.alloc(f32, rows * streams);
    defer gpa.free(rms);
    const tmp = try gpa.alloc(f32, e.rank);
    defer gpa.free(tmp);
    groupedRmsNorm(m_prev, e.norm_s, ns, null, rows, hidden, streams);
    groupedRmsNorm(anchor, e.norm_a, na, rms, rows, hidden, streams);
    for (0..rows) |t| {
        for (0..e.rank) |r| {
            var s: f32 = 0;
            const ar = e.a[r * 2 * wide ..];
            for (0..wide) |k| s += ns[t * wide + k] * ar[k] + na[t * wide + k] * ar[wide + k];
            tmp[r] = s;
        }
        for (0..wide) |j| {
            var d: f32 = 0;
            for (0..e.rank) |r| d += tmp[r] * e.b[j * e.rank + r];
            const av = anchor[t * wide + j];
            const s_hat = ns[t * wide + j] * rms[t * streams + j / hidden];
            out[t * wide + j] = av + e.gs[p - 1][j] * (s_hat - av) + e.gm[p - 1][j] * d;
        }
    }
}

/// R = x + dk x + g (norm(m_prev) A^T B^T): one extra pass step's mixer.
pub fn crossPassMixer(gpa: std.mem.Allocator, m: la.Mixer, p: usize, x: []const f32, m_prev: []const f32, out: []f32, rows: usize, hidden: usize, streams: usize) !void {
    const wide = hidden * streams;
    const nm = try gpa.alloc(f32, rows * wide);
    defer gpa.free(nm);
    const tmp = try gpa.alloc(f32, m.rank);
    defer gpa.free(tmp);
    groupedRmsNorm(m_prev, m.norm, nm, null, rows, hidden, streams);
    for (0..rows) |t| {
        for (0..m.rank) |r| {
            var s: f32 = 0;
            for (0..wide) |k| s += nm[t * wide + k] * m.a[r * wide + k];
            tmp[r] = s;
        }
        for (0..wide) |j| {
            var d: f32 = 0;
            for (0..m.rank) |r| d += tmp[r] * m.b[j * m.rank + r];
            const xv = x[t * wide + j];
            out[t * wide + j] = xv + m.dk[p - 1][j] * xv + m.g[p - 1][j] * d;
        }
    }
}

/// y[t, o] += sum_r (sum_k x[t, k] A[r, k]) B_eff[o, r] for `rows` rows (strides x_ld, y_ld).
pub fn loraAdd(l: la.Lora, x: []const f32, x_ld: usize, y: []f32, y_ld: usize, rows: usize) void {
    var tmp: [la.max_rank]f32 = undefined;
    for (0..rows) |t| {
        for (0..l.rank) |r| {
            var s: f32 = 0;
            for (0..l.in_dim) |k| s += x[t * x_ld + k] * l.a[r * l.in_dim + k];
            tmp[r] = s;
        }
        for (0..l.out_dim) |o| {
            var acc: f32 = 0;
            for (0..l.rank) |r| acc += tmp[r] * l.b_eff[o * l.rank + r];
            y[t * y_ld + o] += acc;
        }
    }
}

// ---- tests ---------------------------------------------------------------------------------------------------------

/// LoopCD-Hidden (vLLM's outlier_guarded_loopcd_hidden, outlier threshold 0, thinking on): h = m + omega (m - ref), then
/// h * rms(m) / rms(h) over each row's `wide` values when `rms_match` (rms = sqrt(mean(x^2) + eps)); the kernel's order.
pub fn loopCdHidden(m: []const f32, ref_: []const f32, out: []f32, rows: usize, wide: usize, omega: f32, rms_match: bool) void {
    for (0..rows) |t| {
        const mr = m[t * wide ..][0..wide];
        const rr = ref_[t * wide ..][0..wide];
        const o = out[t * wide ..][0..wide];
        var sm: f32 = 0;
        var sh: f32 = 0;
        for (mr, rr, o) |mv, rv, *ov| {
            ov.* = mv + omega * (mv - rv);
            sm += mv * mv;
            sh += ov.* * ov.*;
        }
        if (!rms_match) continue;
        const n: f32 = @floatFromInt(wide);
        const scale = @sqrt(sm / n + la.rms_eps) / @sqrt(sh / n + la.rms_eps);
        for (o) |*ov| ov.* *= scale;
    }
}
