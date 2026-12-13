//! Persistent GPU workspace for global/per-128-col-group Hessian-weighted g-scale search and distortion probing.
const std = @import("std");
const mtl = @import("metal");
const params = @import("params.zig");
const metal_pipelines = @import("metal_pipelines.zig");
const md = @import("metal_dispatch.zig");

/// Persistent reusable Metal buffers eliminating per-layer allocations during g-scale search and probing.
pub const Workspace = struct {
    in_buf: ?mtl.Buffer = null,
    out_buf: ?mtl.Buffer = null,
    trel_buf: ?mtl.Buffer = null,

    pub fn deinit(self: *Workspace) void {
        if (self.in_buf) |b| b.deinit();
        if (self.out_buf) |b| b.deinit();
        if (self.trel_buf) |b| b.deinit();
        self.* = .{};
    }

    fn ensureBuf(device: mtl.Device, slot: *?mtl.Buffer, bytes: usize, opts: usize) !mtl.Buffer {
        if (slot.*) |b| if (b.length() >= bytes) return b;
        if (slot.*) |b| b.deinit();
        slot.* = null;
        const b = try device.buffer(bytes, opts);
        slot.* = b;
        return b;
    }

    pub fn ensure(self: *Workspace, device: mtl.Device, f32_elems: usize, trel_words: usize) !void {
        _ = try ensureBuf(device, &self.in_buf, f32_elems * @sizeOf(f32), mtl.ResourceOptions.shared);
        _ = try ensureBuf(device, &self.out_buf, f32_elems * @sizeOf(f32), mtl.ResourceOptions.shared);
        _ = try ensureBuf(device, &self.trel_buf, trel_words * @sizeOf(i16), mtl.ResourceOptions.private);
    }
};

fn ldlqDrift(w: params.Width) f32 {
    return switch (w.halves) {
        2 => 1.08,
        3 => 1.035,
        4 => 1.018,
        5 => 1.009,
        6 => 1.004,
        else => 1.0,
    };
}

fn tileWeight(row_diag: ?[]const f32, tk: usize) f64 {
    const rd = row_diag orelse return 1.0;
    var sum: f64 = 0.0;
    const r0 = tk * params.tile_dim;
    for (0..params.tile_dim) |dr| sum += rd[r0 + dr];
    return @max(sum / @as(f64, params.tile_dim), 1.0e-6);
}

/// Fast GPU global trellis scale search with reusable buffers and optional Hessian-diagonal tile weighting.
pub fn searchOptimalGScale(
    ws: *Workspace,
    device: mtl.Device,
    queue: mtl.Queue,
    pipes: *const metal_pipelines.Pipelines,
    lut_buf: mtl.Buffer,
    cost_a_buf: ?mtl.Buffer,
    cost_b_buf: ?mtl.Buffer,
    pred_buf: mtl.Buffer,
    w_rot: []const f32,
    row_diag: ?[]const f32,
    k_pad: usize,
    n_pad: usize,
    batch_max: usize,
    q_stride: usize,
    opts: params.Options,
    ldlq_active: bool,
) !f32 {
    const tiles_k = k_pad / params.tile_dim;
    const tiles_n = n_pad / params.tile_dim;
    const m = @min(@min(tiles_k * tiles_n, 96), @max(batch_max, 1));
    if (m == 0) return 1.0;
    const n_samp = m * params.tile_dim;
    const strip_elems = params.tile_dim * n_samp;
    const max_cands: usize = 7;

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    try ws.ensure(device, max_cands * strip_elems, max_cands * m * opts.width.tileWords());
    const in_buf = ws.in_buf.?;
    const out_buf = ws.out_buf.?;
    const trel_buf = ws.trel_buf.?;

    const drift: f32 = if (ldlq_active) ldlqDrift(opts.width) else 1.0;
    var orig_copy: [16 * 96 * 16]f32 = undefined;
    var tile_w: [96]f64 = undefined;
    const k_step = @max(@as(usize, 1), tiles_k / m);
    const n_step = @max(@as(usize, 1), tiles_n / m);
    for (0..m) |ti| {
        const tk = (ti * k_step + ti) % tiles_k;
        const tn = (ti * n_step + ti * 3) % tiles_n;
        tile_w[ti] = tileWeight(row_diag, tk);
        const r0 = tk * params.tile_dim;
        const c0 = tn * params.tile_dim;
        for (0..params.tile_dim) |dr| {
            const src = w_rot[(r0 + dr) * n_pad + c0 ..][0..params.tile_dim];
            const dst = orig_copy[dr * n_samp + ti * params.tile_dim ..][0..params.tile_dim];
            for (dst, src) |*d, s| d.* = s * drift;
        }
    }

    const evalGrid = struct {
        fn run(
            q_ref: mtl.Queue,
            p_ref: *const metal_pipelines.Pipelines,
            lut: mtl.Buffer,
            ca: ?mtl.Buffer,
            cb: ?mtl.Buffer,
            pr: mtl.Buffer,
            in_b: mtl.Buffer,
            out_b: mtl.Buffer,
            tr_b: mtl.Buffer,
            orig: []const f32,
            tw: []const f64,
            n_s: usize,
            m_t: usize,
            qs: usize,
            o: params.Options,
            scales: []const f32,
        ) f32 {
            const se = params.tile_dim * n_s;
            const in_s = in_b.slice(f32, scales.len * se);
            for (scales, 0..) |g, idx| {
                const dst = in_s[idx * se ..][0..se];
                for (dst, orig) |*d, v| d.* = v * g;
            }
            const cmd = q_ref.commandBuffer();
            const enc = cmd.compute(.serial);
            for (0..scales.len) |idx| {
                const row_off: u32 = @intCast(idx * params.tile_dim);
                md.encodeViterbiStrip(p_ref, lut, ca, cb, pr, null, enc, in_b, out_b, tr_b, n_s, row_off, row_off, idx * m_t, m_t, o.width, o.codebook, qs, true, o.fast_sram);
            }
            enc.end();
            cmd.commit();
            cmd.wait();
            if (cmd.failure() != null) return 1.0;

            const out_s = out_b.slice(f32, scales.len * se);
            var best_g: f32 = scales[0];
            var best_mse: f64 = std.math.inf(f64);
            for (scales, 0..) |g, idx| {
                const inv_g: f64 = 1.0 / @as(f64, g);
                const q_s = out_s[idx * se ..][0..se];
                var mse: f64 = 0.0;
                for (0..m_t) |ti| {
                    var t_err: f64 = 0.0;
                    const c0 = ti * params.tile_dim;
                    for (0..params.tile_dim) |dr| {
                        const off = dr * n_s + c0;
                        for (orig[off..][0..params.tile_dim], q_s[off..][0..params.tile_dim]) |ov, qv| {
                            const diff = @as(f64, ov) - @as(f64, qv) * inv_g;
                            t_err += diff * diff;
                        }
                    }
                    mse += tw[ti] * t_err;
                }
                if (mse < best_mse) {
                    best_mse = mse;
                    best_g = g;
                }
            }
            return best_g;
        }
    }.run;

    const coarse = [_]f32{ 0.72, 0.84, 0.96, 1.08, 1.20, 1.32, 1.44 };
    const g1 = evalGrid(queue, pipes, lut_buf, cost_a_buf, cost_b_buf, pred_buf, in_buf, out_buf, trel_buf, orig_copy[0..strip_elems], tile_w[0..m], n_samp, m, q_stride, opts, &coarse);
    const fine = [_]f32{ @max(0.55, g1 - 0.06), @max(0.55, g1 - 0.03), g1, g1 + 0.03, g1 + 0.06 };
    return evalGrid(queue, pipes, lut_buf, cost_a_buf, cost_b_buf, pred_buf, in_buf, out_buf, trel_buf, orig_copy[0..strip_elems], tile_w[0..m], n_samp, m, q_stride, opts, &fine);
}

/// Per-128-column-group GPU trellis scale search minimizing Hessian-weighted MSE independently per group.
pub fn searchOptimalGScalePerGroup(
    gpa: std.mem.Allocator,
    ws: *Workspace,
    device: mtl.Device,
    queue: mtl.Queue,
    pipes: *const metal_pipelines.Pipelines,
    lut_buf: mtl.Buffer,
    cost_a_buf: ?mtl.Buffer,
    cost_b_buf: ?mtl.Buffer,
    pred_buf: mtl.Buffer,
    w_rot: []const f32,
    row_diag: ?[]const f32,
    k_pad: usize,
    n_pad: usize,
    batch_max: usize,
    q_stride: usize,
    opts: params.Options,
    ldlq_active: bool,
    out_scales: []f32,
) !void {
    const n_groups = n_pad / params.hadamard_dim;
    std.debug.assert(out_scales.len == n_groups);
    if (n_groups <= 1) {
        out_scales[0] = try searchOptimalGScale(ws, device, queue, pipes, lut_buf, cost_a_buf, cost_b_buf, pred_buf, w_rot, row_diag, k_pad, n_pad, batch_max, q_stride, opts, ldlq_active);
        return;
    }

    const tiles_k = k_pad / params.tile_dim;
    const cap_tiles = @min(@max(batch_max, 64), 512);
    const m_cap = @max(@as(usize, 1), @min(@min(tiles_k * 8, 16), @max(batch_max, 1)));
    const m_per_g = std.math.clamp(cap_tiles / n_groups, @min(@as(usize, 2), m_cap), m_cap);
    const max_groups_per_chunk = @max(@as(usize, 1), @min(n_groups, @max(batch_max, 1) / m_per_g));
    const chunk_m = max_groups_per_chunk * m_per_g;
    const max_cands: usize = 7;

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    try ws.ensure(device, max_cands * params.tile_dim * chunk_m * params.tile_dim, max_cands * chunk_m * opts.width.tileWords());
    const in_buf = ws.in_buf.?;
    const out_buf = ws.out_buf.?;
    const trel_buf = ws.trel_buf.?;

    const orig_buf = try gpa.alloc(f32, params.tile_dim * chunk_m * params.tile_dim);
    defer gpa.free(orig_buf);
    const tile_w = try gpa.alloc(f64, chunk_m);
    defer gpa.free(tile_w);

    const drift: f32 = if (ldlq_active) ldlqDrift(opts.width) else 1.0;
    const coarse = [_]f32{ 0.72, 0.84, 0.96, 1.08, 1.20, 1.32, 1.44 };
    const fine_off = [_]f32{ -0.06, -0.03, 0.0, 0.03, 0.06 };
    const k_step = @max(@as(usize, 1), tiles_k / m_per_g);

    var g0: usize = 0;
    while (g0 < n_groups) : (g0 += max_groups_per_chunk) {
        const g_cnt = @min(max_groups_per_chunk, n_groups - g0);
        const m_tot = g_cnt * m_per_g;
        const n_samp = m_tot * params.tile_dim;
        const strip_elems = params.tile_dim * n_samp;

        for (0..g_cnt) |gi| {
            const grp = g0 + gi;
            const tn_base = grp * 8;
            for (0..m_per_g) |j| {
                const ti = gi * m_per_g + j;
                const tk = (j * k_step + grp + j) % tiles_k;
                const tn = tn_base + ((j * 3 + grp) & 7);
                tile_w[ti] = tileWeight(row_diag, tk);
                const r0 = tk * params.tile_dim;
                const c0 = tn * params.tile_dim;
                for (0..params.tile_dim) |dr| {
                    const src = w_rot[(r0 + dr) * n_pad + c0 ..][0..params.tile_dim];
                    const dst = orig_buf[dr * n_samp + ti * params.tile_dim ..][0..params.tile_dim];
                    for (dst, src) |*d, s| d.* = s * drift;
                }
            }
        }

        // Pass 1: 7 coarse candidates across all g_cnt groups in one command buffer.
        const in_c = in_buf.slice(f32, coarse.len * strip_elems);
        for (coarse, 0..) |g, idx| {
            const dst = in_c[idx * strip_elems ..][0..strip_elems];
            for (dst, orig_buf[0..strip_elems]) |*d, v| d.* = v * g;
        }
        {
            const cmd = queue.commandBuffer();
            const enc = cmd.compute(.serial);
            for (0..coarse.len) |idx| {
                const row_off: u32 = @intCast(idx * params.tile_dim);
                md.encodeViterbiStrip(pipes, lut_buf, cost_a_buf, cost_b_buf, pred_buf, null, enc, in_buf, out_buf, trel_buf, n_samp, row_off, row_off, idx * m_tot, m_tot, opts.width, opts.codebook, q_stride, true, opts.fast_sram);
            }
            enc.end();
            cmd.commit();
            cmd.wait();
            if (cmd.failure() != null) {
                @memset(out_scales[g0 .. g0 + g_cnt], 1.0);
                continue;
            }
        }
        const out_c = out_buf.slice(f32, coarse.len * strip_elems);
        for (0..g_cnt) |gi| {
            var best_g: f32 = coarse[0];
            var best_mse: f64 = std.math.inf(f64);
            for (coarse, 0..) |g, idx| {
                const inv_g: f64 = 1.0 / @as(f64, g);
                const q_s = out_c[idx * strip_elems ..][0..strip_elems];
                var mse: f64 = 0.0;
                for (0..m_per_g) |j| {
                    const ti = gi * m_per_g + j;
                    var t_err: f64 = 0.0;
                    const c0 = ti * params.tile_dim;
                    for (0..params.tile_dim) |dr| {
                        const off = dr * n_samp + c0;
                        for (orig_buf[off..][0..params.tile_dim], q_s[off..][0..params.tile_dim]) |ov, qv| {
                            const diff = @as(f64, ov) - @as(f64, qv) * inv_g;
                            t_err += diff * diff;
                        }
                    }
                    mse += tile_w[ti] * t_err;
                }
                if (mse < best_mse) {
                    best_mse = mse;
                    best_g = g;
                }
            }
            out_scales[g0 + gi] = best_g;
        }

        // Pass 2: 5 fine candidates centered independently around each group's coarse winner.
        const in_f = in_buf.slice(f32, fine_off.len * strip_elems);
        for (fine_off, 0..) |delta, idx| {
            const dst = in_f[idx * strip_elems ..][0..strip_elems];
            for (0..g_cnt) |gi| {
                const g = @max(@as(f32, 0.55), out_scales[g0 + gi] + delta);
                const col_begin = gi * m_per_g * params.tile_dim;
                const col_len = m_per_g * params.tile_dim;
                for (0..params.tile_dim) |dr| {
                    const off = dr * n_samp + col_begin;
                    for (dst[off..][0..col_len], orig_buf[off..][0..col_len]) |*d, v| d.* = v * g;
                }
            }
        }
        {
            const cmd = queue.commandBuffer();
            const enc = cmd.compute(.serial);
            for (0..fine_off.len) |idx| {
                const row_off: u32 = @intCast(idx * params.tile_dim);
                md.encodeViterbiStrip(pipes, lut_buf, cost_a_buf, cost_b_buf, pred_buf, null, enc, in_buf, out_buf, trel_buf, n_samp, row_off, row_off, idx * m_tot, m_tot, opts.width, opts.codebook, q_stride, true, opts.fast_sram);
            }
            enc.end();
            cmd.commit();
            cmd.wait();
            if (cmd.failure() != null) continue;
        }
        const out_f = out_buf.slice(f32, fine_off.len * strip_elems);
        for (0..g_cnt) |gi| {
            const g_center = out_scales[g0 + gi];
            var best_g: f32 = g_center;
            var best_mse: f64 = std.math.inf(f64);
            for (fine_off, 0..) |delta, idx| {
                const g = @max(@as(f32, 0.55), g_center + delta);
                const inv_g: f64 = 1.0 / @as(f64, g);
                const q_s = out_f[idx * strip_elems ..][0..strip_elems];
                var mse: f64 = 0.0;
                for (0..m_per_g) |j| {
                    const ti = gi * m_per_g + j;
                    var t_err: f64 = 0.0;
                    const c0 = ti * params.tile_dim;
                    for (0..params.tile_dim) |dr| {
                        const off = dr * n_samp + c0;
                        for (orig_buf[off..][0..params.tile_dim], q_s[off..][0..params.tile_dim]) |ov, qv| {
                            const diff = @as(f64, ov) - @as(f64, qv) * inv_g;
                            t_err += diff * diff;
                        }
                    }
                    mse += tile_w[ti] * t_err;
                }
                if (mse < best_mse) {
                    best_mse = mse;
                    best_g = g;
                }
            }
            out_scales[g0 + gi] = best_g;
        }
    }
}

/// Fast sampled-tile distortion probe measuring empirical Hessian-weighted proxy error across candidate widths.
pub fn probeWidthsSampled(
    ws: *Workspace,
    device: mtl.Device,
    queue: mtl.Queue,
    pipes: *const metal_pipelines.Pipelines,
    lut_buf: mtl.Buffer,
    cost_a_buf: ?mtl.Buffer,
    cost_b_buf: ?mtl.Buffer,
    pred_buf: mtl.Buffer,
    w_rot: []const f32,
    row_diag: ?[]const f32,
    k_pad: usize,
    n_pad: usize,
    batch_max: usize,
    widths: []const u16,
    codebook: params.Codebook,
    fast_sram: bool,
    out_proxy: []f64,
    out_snr: []f64,
) !void {
    std.debug.assert(widths.len == out_proxy.len and widths.len == out_snr.len);
    const tiles_k = k_pad / params.tile_dim;
    const tiles_n = n_pad / params.tile_dim;
    const m = @min(@min(tiles_k * tiles_n, 64), @max(batch_max, 1));
    if (m == 0) {
        @memset(out_proxy, 0.0);
        @memset(out_snr, 99.0);
        return;
    }
    const n_samp = m * params.tile_dim;
    const strip_elems = params.tile_dim * n_samp;
    var max_tw: usize = 0;
    for (widths) |h| max_tw = @max(max_tw, (params.Width{ .halves = h }).tileWords());

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    try ws.ensure(device, strip_elems, m * max_tw);
    const in_buf = ws.in_buf.?;
    const out_buf = ws.out_buf.?;
    const trel_buf = ws.trel_buf.?;

    const in_s = in_buf.slice(f32, strip_elems);
    var tile_w: [64]f64 = undefined;
    const k_step = @max(@as(usize, 1), tiles_k / m);
    const n_step = @max(@as(usize, 1), tiles_n / m);
    var sig_w: f64 = 0.0;
    var sig_plain: f64 = 0.0;
    for (0..m) |ti| {
        const tk = (ti * k_step + ti) % tiles_k;
        const tn = (ti * n_step + ti * 3) % tiles_n;
        const tw = tileWeight(row_diag, tk);
        tile_w[ti] = tw;
        const r0 = tk * params.tile_dim;
        const c0 = tn * params.tile_dim;
        var t_sig: f64 = 0.0;
        for (0..params.tile_dim) |dr| {
            const src = w_rot[(r0 + dr) * n_pad + c0 ..][0..params.tile_dim];
            const dst = in_s[dr * n_samp + ti * params.tile_dim ..][0..params.tile_dim];
            for (dst, src) |*d, s| {
                d.* = s;
                t_sig += @as(f64, s) * @as(f64, s);
            }
        }
        sig_plain += t_sig;
        sig_w += tw * t_sig;
    }

    for (widths, 0..) |halves, wi| {
        const w: params.Width = .{ .halves = halves };
        const q_stride: usize = if (fast_sram) 4096 else @as(usize, 1) << @intCast(16 - @as(u6, params.minStepBits(w)));
        const cmd = queue.commandBuffer();
        const enc = cmd.compute(.serial);
        md.encodeViterbiStrip(pipes, lut_buf, cost_a_buf, cost_b_buf, pred_buf, null, enc, in_buf, out_buf, trel_buf, n_samp, 0, 0, 0, m, w, codebook, q_stride, true, fast_sram);
        enc.end();
        cmd.commit();
        cmd.wait();
        if (cmd.failure() != null) return error.MetalExecutionFailed;

        const q_s = out_buf.slice(f32, strip_elems);
        var err_w: f64 = 0.0;
        var err_plain: f64 = 0.0;
        for (0..m) |ti| {
            var t_err: f64 = 0.0;
            const c0 = ti * params.tile_dim;
            for (0..params.tile_dim) |dr| {
                const off = dr * n_samp + c0;
                for (in_s[off..][0..params.tile_dim], q_s[off..][0..params.tile_dim]) |ov, qv| {
                    const diff = @as(f64, ov) - @as(f64, qv);
                    t_err += diff * diff;
                }
            }
            err_plain += t_err;
            err_w += tile_w[ti] * t_err;
        }
        out_proxy[wi] = if (sig_w > 1.0e-30) @sqrt(err_w / sig_w) else 0.0;
        out_snr[wi] = if (err_plain > 1.0e-30 and sig_plain > 1.0e-30) 10.0 * @log10(sig_plain / err_plain) else 99.0;
    }
}
