//! Persistent GPU workspace for fused global/per-group/batched Hessian-weighted g-scale search and width probing.
const std = @import("std");
const mtl = @import("metal");
const params = @import("params.zig");
const metal_pipelines = @import("metal_pipelines.zig");
const md = @import("metal_dispatch.zig");
const gws = @import("metal_gsearch_ws.zig");

pub const Workspace = gws.Workspace;
const resolveDrift = gws.resolveDrift;
const tileWeight = gws.tileWeight;
const refineQuadratic = gws.refineQuadratic;
const fillRowWeightProfile = gws.fillRowWeightProfile;
const runFusedCandidatesAndMse = gws.runFusedCandidatesAndMse;

/// Fast GPU global trellis scale search with fused Viterbi + GPU MSE reduction and quadratic interpolation.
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
    row_weights: ?[]const f32,
    k_pad: usize,
    n_pad: usize,
    batch_max: usize,
    q_stride: usize,
    opts: params.Options,
    ldlq_active: bool,
    ldlq_drift_opt: f32,
    wide_gpu: bool,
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
    try ws.ensure(device, max_cands * strip_elems, strip_elems, max_cands * m * opts.width.tileWords(), m, max_cands, max_cands);

    const drift = resolveDrift(ldlq_active, ldlq_drift_opt, opts.width);
    const orig_s = ws.orig_buf.?.slice(f32, strip_elems);
    const tw_s = ws.tile_w_buf.?.slice(f32, m);
    var rw_prof: [16]f64 = @splat(0.0);
    var rw_wtot: f64 = 0.0;
    const k_step = @max(@as(usize, 1), tiles_k / m);
    const n_step = @max(@as(usize, 1), tiles_n / m);
    for (0..m) |ti| {
        const tk = (ti * k_step + ti) % tiles_k;
        const tn = (ti * n_step + ti * 3) % tiles_n;
        const tw = tileWeight(row_diag, tk);
        tw_s[ti] = tw;
        const r0 = tk * params.tile_dim;
        const c0 = tn * params.tile_dim;
        if (row_weights) |rw| {
            const w64: f64 = tw;
            for (0..16) |dr| rw_prof[dr] += w64 * @as(f64, rw[r0 + dr]);
            rw_wtot += w64;
        }
        for (0..params.tile_dim) |dr| {
            const src = w_rot[(r0 + dr) * n_pad + c0 ..][0..params.tile_dim];
            const dst = orig_s[dr * n_samp + ti * params.tile_dim ..][0..params.tile_dim];
            for (dst, src) |*d, s| d.* = s * drift;
        }
    }
    const rw_buf_opt: ?mtl.Buffer = if (row_weights != null) blk: {
        fillRowWeightProfile(ws.rw_samp_buf.?, rw_prof, rw_wtot, max_cands);
        break :blk ws.rw_samp_buf.?;
    } else null;

    // Pass 1: 7 coarse candidates in one fused CB.
    const coarse = [_]f32{ 0.72, 0.84, 0.96, 1.08, 1.20, 1.32, 1.44 };
    const in_c = ws.in_buf.?.slice(f32, coarse.len * strip_elems);
    const inv_c = ws.inv_g_buf.?.slice(f32, coarse.len);
    for (coarse, 0..) |g, idx| {
        inv_c[idx] = 1.0 / g;
        const dst = in_c[idx * strip_elems ..][0..strip_elems];
        for (dst, orig_s) |*d, v| d.* = v * g;
    }
    if (!try runFusedCandidatesAndMse(ws, device, queue, pipes, lut_buf, cost_a_buf, cost_b_buf, pred_buf, rw_buf_opt, coarse.len, 1, m, n_samp, q_stride, opts, wide_gpu)) return 1.0;

    const mse_c = ws.mse_buf.?.slice(f32, coarse.len);
    var g1: f32 = coarse[0];
    var best_m: f64 = std.math.inf(f64);
    for (coarse, mse_c) |g, ms| {
        const mf: f64 = ms;
        if (std.math.isFinite(mf) and mf < best_m) {
            best_m = mf;
            g1 = g;
        }
    }

    // Pass 2: 5 fine candidates + quadratic interpolation.
    const fine = [_]f32{ @max(0.55, g1 - 0.06), @max(0.55, g1 - 0.03), g1, g1 + 0.03, g1 + 0.06 };
    const in_f = ws.in_buf.?.slice(f32, fine.len * strip_elems);
    const inv_f = ws.inv_g_buf.?.slice(f32, fine.len);
    for (fine, 0..) |g, idx| {
        inv_f[idx] = 1.0 / g;
        const dst = in_f[idx * strip_elems ..][0..strip_elems];
        for (dst, orig_s) |*d, v| d.* = v * g;
    }
    if (!try runFusedCandidatesAndMse(ws, device, queue, pipes, lut_buf, cost_a_buf, cost_b_buf, pred_buf, rw_buf_opt, fine.len, 1, m, n_samp, q_stride, opts, wide_gpu)) return g1;

    return refineQuadratic(&fine, ws.mse_buf.?.slice(f32, fine.len));
}

/// Per-128-column-group GPU trellis scale search minimizing Hessian-weighted MSE independently per group.
pub fn searchOptimalGScalePerGroup(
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
    row_weights: ?[]const f32,
    k_pad: usize,
    n_pad: usize,
    batch_max: usize,
    q_stride: usize,
    opts: params.Options,
    ldlq_active: bool,
    ldlq_drift_opt: f32,
    wide_gpu: bool,
    out_scales: []f32,
) !void {
    const n_groups = n_pad / params.hadamard_dim;
    std.debug.assert(out_scales.len == n_groups);
    if (n_groups <= 1) {
        out_scales[0] = try searchOptimalGScale(ws, device, queue, pipes, lut_buf, cost_a_buf, cost_b_buf, pred_buf, w_rot, row_diag, row_weights, k_pad, n_pad, batch_max, q_stride, opts, ldlq_active, ldlq_drift_opt, wide_gpu);
        return;
    }

    const tiles_k = k_pad / params.tile_dim;
    const cap_tiles = @min(@max(batch_max, 64), 512);
    const m_cap = @max(@as(usize, 1), @min(@min(tiles_k * 8, 16), @max(batch_max, 1)));
    const m_per_g = std.math.clamp(cap_tiles / n_groups, @min(@as(usize, 2), m_cap), m_cap);
    const max_groups_per_chunk = @max(@as(usize, 1), @min(n_groups, 1024 / m_per_g));
    const chunk_m = max_groups_per_chunk * m_per_g;
    const max_cands: usize = 7;

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    try ws.ensure(
        device,
        max_cands * params.tile_dim * chunk_m * params.tile_dim,
        params.tile_dim * chunk_m * params.tile_dim,
        max_cands * chunk_m * opts.width.tileWords(),
        chunk_m,
        max_cands * max_groups_per_chunk,
        max_cands,
    );

    const drift = resolveDrift(ldlq_active, ldlq_drift_opt, opts.width);
    const coarse = [_]f32{ 0.72, 0.84, 0.96, 1.08, 1.20, 1.32, 1.44 };
    const fine_off = [_]f32{ -0.06, -0.03, 0.0, 0.03, 0.06 };
    const k_step = @max(@as(usize, 1), tiles_k / m_per_g);

    var g0: usize = 0;
    while (g0 < n_groups) : (g0 += max_groups_per_chunk) {
        const g_cnt = @min(max_groups_per_chunk, n_groups - g0);
        const m_tot = g_cnt * m_per_g;
        const n_samp = m_tot * params.tile_dim;
        const strip_elems = params.tile_dim * n_samp;

        const orig_s = ws.orig_buf.?.slice(f32, strip_elems);
        const tw_s = ws.tile_w_buf.?.slice(f32, m_tot);
        var rw_prof: [16]f64 = @splat(0.0);
        var rw_wtot: f64 = 0.0;

        for (0..g_cnt) |gi| {
            const grp = g0 + gi;
            const tn_base = grp * 8;
            for (0..m_per_g) |j| {
                const ti = gi * m_per_g + j;
                const tk = (j * k_step + grp + j) % tiles_k;
                const tn = tn_base + ((j * 3 + grp) & 7);
                const tw = tileWeight(row_diag, tk);
                tw_s[ti] = tw;
                const r0 = tk * params.tile_dim;
                const c0 = tn * params.tile_dim;
                if (row_weights) |rw| {
                    const w64: f64 = tw;
                    for (0..16) |dr| rw_prof[dr] += w64 * @as(f64, rw[r0 + dr]);
                    rw_wtot += w64;
                }
                for (0..params.tile_dim) |dr| {
                    const src = w_rot[(r0 + dr) * n_pad + c0 ..][0..params.tile_dim];
                    const dst = orig_s[dr * n_samp + ti * params.tile_dim ..][0..params.tile_dim];
                    for (dst, src) |*d, s| d.* = s * drift;
                }
            }
        }
        const rw_buf_opt: ?mtl.Buffer = if (row_weights != null) blk: {
            fillRowWeightProfile(ws.rw_samp_buf.?, rw_prof, rw_wtot, max_cands);
            break :blk ws.rw_samp_buf.?;
        } else null;

        // Pass 1: 7 coarse candidates across all g_cnt groups in ONE command buffer.
        const in_c = ws.in_buf.?.slice(f32, coarse.len * strip_elems);
        const inv_c = ws.inv_g_buf.?.slice(f32, coarse.len * g_cnt);
        for (coarse, 0..) |g, idx| {
            @memset(inv_c[idx * g_cnt ..][0..g_cnt], 1.0 / g);
            const dst = in_c[idx * strip_elems ..][0..strip_elems];
            for (dst, orig_s) |*d, v| d.* = v * g;
        }
        if (!try runFusedCandidatesAndMse(ws, device, queue, pipes, lut_buf, cost_a_buf, cost_b_buf, pred_buf, rw_buf_opt, coarse.len, g_cnt, m_per_g, n_samp, q_stride, opts, wide_gpu)) {
            @memset(out_scales[g0 .. g0 + g_cnt], 1.0);
            continue;
        }
        const mse_c = ws.mse_buf.?.slice(f32, coarse.len * g_cnt);
        for (0..g_cnt) |gi| {
            var best_g: f32 = coarse[0];
            var best_mse: f64 = std.math.inf(f64);
            for (coarse, 0..) |g, idx| {
                const mf: f64 = mse_c[idx * g_cnt + gi];
                if (std.math.isFinite(mf) and mf < best_mse) {
                    best_mse = mf;
                    best_g = g;
                }
            }
            out_scales[g0 + gi] = best_g;
        }

        // Pass 2: 5 fine candidates centered independently around each group's coarse winner + quadratic fit.
        const in_f = ws.in_buf.?.slice(f32, fine_off.len * strip_elems);
        const inv_f = ws.inv_g_buf.?.slice(f32, fine_off.len * g_cnt);
        for (fine_off, 0..) |delta, idx| {
            const dst = in_f[idx * strip_elems ..][0..strip_elems];
            for (0..g_cnt) |gi| {
                const g = @max(@as(f32, 0.55), out_scales[g0 + gi] + delta);
                inv_f[idx * g_cnt + gi] = 1.0 / g;
                const col_begin = gi * m_per_g * params.tile_dim;
                const col_len = m_per_g * params.tile_dim;
                for (0..params.tile_dim) |dr| {
                    const off = dr * n_samp + col_begin;
                    for (dst[off..][0..col_len], orig_s[off..][0..col_len]) |*d, v| d.* = v * g;
                }
            }
        }
        if (!try runFusedCandidatesAndMse(ws, device, queue, pipes, lut_buf, cost_a_buf, cost_b_buf, pred_buf, rw_buf_opt, fine_off.len, g_cnt, m_per_g, n_samp, q_stride, opts, wide_gpu)) {
            continue;
        }
        const mse_f = ws.mse_buf.?.slice(f32, fine_off.len * g_cnt);
        for (0..g_cnt) |gi| {
            const g_center = out_scales[g0 + gi];
            var gs_g: [5]f32 = undefined;
            var ms_g: [5]f32 = undefined;
            for (fine_off, 0..) |delta, idx| {
                gs_g[idx] = @max(@as(f32, 0.55), g_center + delta);
                ms_g[idx] = mse_f[idx * g_cnt + gi];
            }
            out_scales[g0 + gi] = refineQuadratic(&gs_g, &ms_g);
        }
    }
}

/// Batched g-scale search packing `cb` experts' coarse/fine passes into 1 CB each into `out_scales` [cb*ng].
pub fn searchOptimalGScaleBatch(
    ws: *Workspace,
    device: mtl.Device,
    queue: mtl.Queue,
    pipes: *const metal_pipelines.Pipelines,
    lut_buf: mtl.Buffer,
    pred_buf: mtl.Buffer,
    w_rot_all: []const f32,
    row_diags: []const ?[]const f32,
    row_weights_all: ?[]const f32,
    distinct_rw: bool,
    ldlq_ok: []const bool,
    ldlq_drifts: []const f32,
    cb: usize,
    k_pad: usize,
    n_pad: usize,
    q_stride: usize,
    opts: params.Options,
    wide_gpu: bool,
    out_scales: []f32,
) !void {
    const n_groups_eff: usize = if (opts.per_group_g) (n_pad / params.hadamard_dim) else 1;
    const total_vgs = cb * n_groups_eff;
    std.debug.assert(out_scales.len == total_vgs);
    const total = k_pad * n_pad;
    const tiles_k = k_pad / params.tile_dim;
    const tiles_n = n_pad / params.tile_dim;
    if (tiles_k == 0 or tiles_n == 0 or total_vgs == 0) {
        @memset(out_scales, 1.0);
        return;
    }

    const m_per_g: usize = if (opts.per_group_g)
        std.math.clamp(@max(@as(usize, 64), tiles_n) / n_groups_eff, @min(@as(usize, 2), tiles_k * 8), @min(tiles_k * 8, 8))
    else
        @min(tiles_k * tiles_n, 48);

    // Cap virtual groups per chunk so 7 * chunk_m * 256 * 4 B <= ~28 MiB (chunk_m <= 4096 tiles).
    const max_vgs_per_chunk = @max(@as(usize, 1), @min(total_vgs, 4096 / m_per_g));
    const chunk_m = max_vgs_per_chunk * m_per_g;
    const max_cands: usize = 7;

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    try ws.ensure(
        device,
        max_cands * params.tile_dim * chunk_m * params.tile_dim,
        params.tile_dim * chunk_m * params.tile_dim,
        max_cands * chunk_m * opts.width.tileWords(),
        chunk_m,
        max_cands * max_vgs_per_chunk,
        max_cands,
    );

    const coarse = [_]f32{ 0.72, 0.84, 0.96, 1.08, 1.20, 1.32, 1.44 };
    const fine_off = [_]f32{ -0.06, -0.03, 0.0, 0.03, 0.06 };
    const k_step = @max(@as(usize, 1), tiles_k / m_per_g);
    const n_step = @max(@as(usize, 1), tiles_n / m_per_g);

    var vg0: usize = 0;
    while (vg0 < total_vgs) : (vg0 += max_vgs_per_chunk) {
        const vg_cnt = @min(max_vgs_per_chunk, total_vgs - vg0);
        const m_tot = vg_cnt * m_per_g;
        const n_samp = m_tot * params.tile_dim;
        const strip_elems = params.tile_dim * n_samp;

        const orig_s = ws.orig_buf.?.slice(f32, strip_elems);
        const tw_s = ws.tile_w_buf.?.slice(f32, m_tot);
        var rw_prof: [16]f64 = @splat(0.0);
        var rw_wtot: f64 = 0.0;

        for (0..vg_cnt) |vi| {
            const vg = vg0 + vi;
            const e = vg / n_groups_eff;
            const grp = vg - e * n_groups_eff;
            const w_e = w_rot_all[e * total ..][0..total];
            const rd_e = row_diags[e];
            const drift = resolveDrift(ldlq_ok[e], ldlq_drifts[e], opts.width);
            const rw_e: ?[]const f32 = if (row_weights_all) |rwa| blk: {
                if (!ldlq_ok[e]) break :blk null;
                const off = if (distinct_rw) e * k_pad else 0;
                break :blk rwa[off..][0..k_pad];
            } else null;

            for (0..m_per_g) |j| {
                const ti = vi * m_per_g + j;
                const tk = if (opts.per_group_g) (j * k_step + grp + j) % tiles_k else (j * k_step + j) % tiles_k;
                const tn = if (opts.per_group_g) (grp * 8 + ((j * 3 + grp) & 7)) else (j * n_step + j * 3) % tiles_n;
                const tw = tileWeight(rd_e, tk);
                tw_s[ti] = tw;
                const r0 = tk * params.tile_dim;
                const c0 = tn * params.tile_dim;
                if (rw_e) |rw| {
                    const w64: f64 = tw;
                    for (0..16) |dr| rw_prof[dr] += w64 * @as(f64, rw[r0 + dr]);
                    rw_wtot += w64;
                }
                for (0..params.tile_dim) |dr| {
                    const src = w_e[(r0 + dr) * n_pad + c0 ..][0..params.tile_dim];
                    const dst = orig_s[dr * n_samp + ti * params.tile_dim ..][0..params.tile_dim];
                    for (dst, src) |*d, s| d.* = s * drift;
                }
            }
        }
        const rw_buf_opt: ?mtl.Buffer = if (row_weights_all != null and rw_wtot > 1.0e-12) blk: {
            fillRowWeightProfile(ws.rw_samp_buf.?, rw_prof, rw_wtot, max_cands);
            break :blk ws.rw_samp_buf.?;
        } else null;

        // Pass 1: 7 coarse candidates across all vg_cnt (expert, group) pairs in 1 CB.
        const in_c = ws.in_buf.?.slice(f32, coarse.len * strip_elems);
        const inv_c = ws.inv_g_buf.?.slice(f32, coarse.len * vg_cnt);
        for (coarse, 0..) |g, idx| {
            @memset(inv_c[idx * vg_cnt ..][0..vg_cnt], 1.0 / g);
            const dst = in_c[idx * strip_elems ..][0..strip_elems];
            for (dst, orig_s) |*d, v| d.* = v * g;
        }
        if (!try runFusedCandidatesAndMse(ws, device, queue, pipes, lut_buf, null, null, pred_buf, rw_buf_opt, coarse.len, vg_cnt, m_per_g, n_samp, q_stride, opts, wide_gpu)) {
            @memset(out_scales[vg0 .. vg0 + vg_cnt], 1.0);
            continue;
        }
        const mse_c = ws.mse_buf.?.slice(f32, coarse.len * vg_cnt);
        for (0..vg_cnt) |vi| {
            var best_g: f32 = coarse[0];
            var best_mse: f64 = std.math.inf(f64);
            for (coarse, 0..) |g, idx| {
                const mf: f64 = mse_c[idx * vg_cnt + vi];
                if (std.math.isFinite(mf) and mf < best_mse) {
                    best_mse = mf;
                    best_g = g;
                }
            }
            out_scales[vg0 + vi] = best_g;
        }

        // Pass 2: 5 fine candidates centered per (expert, group) + quadratic interpolation in 1 CB.
        const in_f = ws.in_buf.?.slice(f32, fine_off.len * strip_elems);
        const inv_f = ws.inv_g_buf.?.slice(f32, fine_off.len * vg_cnt);
        for (fine_off, 0..) |delta, idx| {
            const dst = in_f[idx * strip_elems ..][0..strip_elems];
            for (0..vg_cnt) |vi| {
                const g = @max(@as(f32, 0.55), out_scales[vg0 + vi] + delta);
                inv_f[idx * vg_cnt + vi] = 1.0 / g;
                const col_begin = vi * m_per_g * params.tile_dim;
                const col_len = m_per_g * params.tile_dim;
                for (0..params.tile_dim) |dr| {
                    const off = dr * n_samp + col_begin;
                    for (dst[off..][0..col_len], orig_s[off..][0..col_len]) |*d, v| d.* = v * g;
                }
            }
        }
        if (!try runFusedCandidatesAndMse(ws, device, queue, pipes, lut_buf, null, null, pred_buf, rw_buf_opt, fine_off.len, vg_cnt, m_per_g, n_samp, q_stride, opts, wide_gpu)) {
            continue;
        }
        const mse_f = ws.mse_buf.?.slice(f32, fine_off.len * vg_cnt);
        for (0..vg_cnt) |vi| {
            const g_center = out_scales[vg0 + vi];
            var gs_g: [5]f32 = undefined;
            var ms_g: [5]f32 = undefined;
            for (fine_off, 0..) |delta, idx| {
                gs_g[idx] = @max(@as(f32, 0.55), g_center + delta);
                ms_g[idx] = mse_f[idx * vg_cnt + vi];
            }
            out_scales[vg0 + vi] = refineQuadratic(&gs_g, &ms_g);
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
    row_weights: ?[]const f32,
    k_pad: usize,
    n_pad: usize,
    batch_max: usize,
    widths: []const u16,
    codebook: params.Codebook,
    fast_sram: bool,
    wide_gpu: bool,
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
    var any_sg_scratch = false;
    for (widths) |h| {
        max_tw = @max(max_tw, (params.Width{ .halves = h }).tileWords());
        if (md.needsSgScratch(h, fast_sram)) any_sg_scratch = true;
    }

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    try ws.ensure(device, strip_elems, strip_elems, m * max_tw, m, 1, 1);
    const sg_buf_opt: ?mtl.Buffer = if (any_sg_scratch) try ws.ensureSgScratch(device, m) else null;
    const in_buf = ws.in_buf.?;
    const out_buf = ws.out_buf.?;
    const trel_buf = ws.trel_buf.?;

    const in_s = in_buf.slice(f32, strip_elems);
    var tile_w: [64]f64 = undefined;
    var rw_prof: [16]f64 = @splat(0.0);
    var rw_wtot: f64 = 0.0;
    const k_step = @max(@as(usize, 1), tiles_k / m);
    const n_step = @max(@as(usize, 1), tiles_n / m);
    var sig_w: f64 = 0.0;
    var sig_plain: f64 = 0.0;
    for (0..m) |ti| {
        const tk = (ti * k_step + ti) % tiles_k;
        const tn = (ti * n_step + ti * 3) % tiles_n;
        const tw: f64 = tileWeight(row_diag, tk);
        tile_w[ti] = tw;
        const r0 = tk * params.tile_dim;
        const c0 = tn * params.tile_dim;
        if (row_weights) |rw| {
            for (0..16) |dr| rw_prof[dr] += tw * @as(f64, rw[r0 + dr]);
            rw_wtot += tw;
        }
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
    const rw_buf_opt: ?mtl.Buffer = if (row_weights != null) blk: {
        fillRowWeightProfile(ws.rw_samp_buf.?, rw_prof, rw_wtot, 1);
        break :blk ws.rw_samp_buf.?;
    } else null;

    for (widths, 0..) |halves, wi| {
        const w: params.Width = .{ .halves = halves };
        const q_stride: usize = if (fast_sram) 4096 else @as(usize, 1) << @intCast(16 - @as(u6, params.minStepBits(w)));
        const cmd = queue.commandBuffer();
        const enc = cmd.compute(.serial);
        md.encodeViterbiStrip(pipes, lut_buf, cost_a_buf, cost_b_buf, pred_buf, sg_buf_opt, rw_buf_opt, enc, in_buf, out_buf, trel_buf, n_samp, 0, 0, 0, m, w, codebook, q_stride, true, fast_sram, wide_gpu);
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
