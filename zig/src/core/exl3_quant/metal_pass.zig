//! Shared single-pass quantization execution (GPU strip actorder, fused g-search, LDLQ/NAX, GPU refit + suh refit).
const std = @import("std");
const mtl = @import("metal");
const params = @import("params.zig");
const scales = @import("scales.zig");
const scale_opt = @import("scale_opt.zig");
const blas_metrics = @import("blas_metrics.zig");
const block_order = @import("block_order.zig");
const md = @import("metal_dispatch.zig");
const mg = @import("metal_gsearch.zig");
const metal_engine = @import("metal_engine.zig");

const min_f16_scale: f64 = 1.0e-4;
const max_f16_scale: f64 = 65000.0;

/// Immutable parameters and Metal buffers for one quantization pass (shared by single-layer and PreparedHessian).
pub const PassCtx = struct {
    w_src: []const f32,
    w_rot_buf: mtl.Buffer,
    w_hat_buf: mtl.Buffer,
    trellis_buf: mtl.Buffer,
    suh_buf: mtl.Buffer,
    svh_buf: mtl.Buffer,
    u_buf_opt: ?mtl.Buffer,
    rw_buf_opt: ?mtl.Buffer,
    h_ref_f32_opt: ?mtl.Buffer,
    perm: ?[]const usize,
    row_diag: ?[]const f32,
    suh: []f16,
    svh: []f16,
    k_pad: usize,
    n_pad: usize,
    k_orig: usize,
    n_orig: usize,
    q_stride: usize,
    batch: usize,
    ldlq_active: bool,
    ldlq_drift: f32 = 0.0,
    use_gpu_refit: bool,
    allow_suh_refit: bool = false,
    need_w_hat: bool = false,
    h_pad_slice: ?[]const f64,
    opts: params.Options,
};

pub const SvhRefitResult = struct {
    metrics: scales.ErrorMetrics,
    any_changed: bool,
};

/// Computes monotonic FP16 svh refit ratios and post-refit metrics from GPU `refit_col_stats` [6 * n_pad].
pub fn applyRefitStatsCpu(
    stats: []const f32,
    svh: []f16,
    ratios_out: []f32,
    n_pad: usize,
    n_orig: usize,
    has_hessian: bool,
    do_refit: bool,
) SvhRefitResult {
    const num_s = stats[0 * n_pad ..][0..n_pad];
    const den_s = stats[1 * n_pad ..][0..n_pad];
    const whw_s = stats[2 * n_pad ..][0..n_pad];
    const sig_s = stats[3 * n_pad ..][0..n_pad];
    const wwh_s = stats[4 * n_pad ..][0..n_pad];
    const wh2_s = stats[5 * n_pad ..][0..n_pad];

    var any_changed = false;
    for (0..n_pad) |c| {
        ratios_out[c] = 1.0;
        if (!do_refit) continue;
        const num: f64 = num_s[c];
        const den: f64 = den_s[c];
        if (!std.math.isFinite(num) or !std.math.isFinite(den) or den <= 1.0e-18 or num <= 0.0) continue;
        const old_f64: f64 = @floatCast(svh[c]);
        if (old_f64 == 0.0) continue;
        const raw_new = old_f64 * std.math.clamp(num / den, 0.25, 4.0);
        const mag = std.math.clamp(@abs(raw_new), min_f16_scale, max_f16_scale);
        const new_f16: f16 = @floatCast(if (raw_new < 0.0) -mag else mag);
        if (new_f16 == svh[c]) continue;
        const r: f64 = @as(f64, @floatCast(new_f16)) / old_f64;
        // Monotonic FP16 guard: only accept if r^2 * den - 2 * r * num < den - 2 * num.
        if ((r - 1.0) * ((r + 1.0) * den - 2.0 * num) >= 0.0) continue;
        svh[c] = new_f16;
        ratios_out[c] = @floatCast(r);
        any_changed = true;
    }

    var sig_sq: f64 = 0.0;
    var err_sq: f64 = 0.0;
    var h_num: f64 = 0.0;
    var h_den: f64 = 0.0;
    for (0..n_orig) |c| {
        const r: f64 = ratios_out[c];
        const s_c: f64 = sig_s[c];
        const wwh_c: f64 = wwh_s[c];
        const wh2_c: f64 = wh2_s[c];
        sig_sq += @max(s_c, 0.0);
        err_sq += @max(s_c - 2.0 * r * wwh_c + r * r * wh2_c, 0.0);
        if (has_hessian) {
            const whw_c: f64 = whw_s[c];
            const num_c: f64 = num_s[c];
            const den_c: f64 = den_s[c];
            h_den += @max(whw_c, 0.0);
            h_num += @max(whw_c - 2.0 * r * num_c + r * r * den_c, 0.0);
        }
    }
    const rel_err = if (sig_sq > 0.0) @sqrt(err_sq / sig_sq) else 0.0;
    const snr_db: f64 = if (err_sq > 1.0e-30 and sig_sq > 0.0)
        10.0 * @log10(sig_sq / err_sq)
    else if (sig_sq > 0.0)
        120.0
    else
        0.0;
    const proxy_err = if (has_hessian and h_den > 0.0) @sqrt(@max(h_num, 0.0) / h_den) else rel_err;
    return .{
        .metrics = .{ .rel_err = rel_err, .proxy_err = proxy_err, .snr_db = snr_db },
        .any_changed = any_changed,
    };
}

/// Applies per-group g_scales to svh + svh_f32 on CPU and writes effective scales to `g_gpu_out` (1.0 when unchanged).
pub fn applyGroupScalesToSvh(
    svh: []f16,
    svh_f32: []f32,
    g_scales: []const f32,
    g_gpu_out: []f32,
) void {
    for (g_scales, g_gpu_out, 0..) |gb, *g_out, g| {
        if (!std.math.isFinite(gb) or @abs(gb - 1.0) <= 0.005) {
            g_out.* = 1.0;
            continue;
        }
        g_out.* = gb;
        const c0 = g * params.hadamard_dim;
        const inv_g: f64 = 1.0 / @as(f64, gb);
        for (0..params.hadamard_dim) |dc| {
            const c = c0 + dc;
            const cur: f64 = @floatCast(svh[c]);
            const mag = std.math.clamp(@abs(cur) * inv_g, min_f16_scale, max_f16_scale);
            svh[c] = @floatCast(if (cur < 0.0) -mag else mag);
            svh_f32[c] = @floatCast(svh[c]);
        }
    }
}

/// Runs one EXL3 quantization pass (GPU strip actorder, fused g-search, LDLQ/NAX, inverse FWHT, GPU refit).
pub fn runQuantPass(
    q: *metal_engine.Quantizer,
    gpa: std.mem.Allocator,
    p: PassCtx,
    trellis_out: []i16,
) !scales.ErrorMetrics {
    const total = p.k_pad * p.n_pad;
    const tiles_k = p.k_pad / params.tile_dim;
    const tiles_n = p.n_pad / params.tile_dim;
    const total_tiles = tiles_k * tiles_n;
    const n_groups = p.n_pad / params.hadamard_dim;
    var t_buf_opt: ?mtl.Buffer = null;
    var perm_u32_opt: ?mtl.Buffer = null;

    if (p.perm) |perm| {
        std.debug.assert(perm.len == tiles_k);
        const tb = try q.ensureBuf(&q.t_buf, total * @sizeOf(f32), mtl.ResourceOptions.shared);
        const pb = try q.ensureBuf(&q.perm_u32_buf, tiles_k * @sizeOf(u32), mtl.ResourceOptions.shared);
        for (pb.slice(u32, tiles_k), perm) |*d, v| d.* = @intCast(v);
        t_buf_opt = tb;
        perm_u32_opt = pb;

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cmd = q.queue.commandBuffer();
        const enc = cmd.compute(.serial);
        md.encodePermRowsAt(&q.pipes, enc, .{ .buf = p.w_rot_buf }, .{ .buf = tb }, .{ .buf = pb }, p.k_pad, p.n_pad, false);
        enc.end();
        const blit = cmd.blit();
        blit.copy(tb, 0, p.w_rot_buf, 0, total * @sizeOf(f32));
        blit.end();
        try metal_engine.finishCommandBuffer(cmd);
    }

    const rw_slice_opt: ?[]const f32 = if (p.rw_buf_opt) |rwb| rwb.slice(f32, p.k_pad) else null;
    const g_scales_buf = try q.ensureBuf(&q.g_scales_buf, n_groups * @sizeOf(f32), mtl.ResourceOptions.shared);
    const g_gpu = g_scales_buf.slice(f32, n_groups);
    if (p.opts.per_group_g) {
        const g_scales = try gpa.alloc(f32, n_groups);
        defer gpa.free(g_scales);
        try mg.searchOptimalGScalePerGroup(
            &q.gsearch,
            q.device,
            q.queue,
            &q.pipes,
            q.lut_buf,
            q.cost_a_buf,
            q.cost_b_buf,
            q.pred_buf.?,
            p.w_rot_buf.slice(f32, total),
            p.row_diag,
            rw_slice_opt,
            p.k_pad,
            p.n_pad,
            p.batch,
            p.q_stride,
            p.opts,
            p.ldlq_active,
            p.ldlq_drift,
            q.wide_gpu,
            g_scales,
        );
        applyGroupScalesToSvh(p.svh, p.svh_buf.slice(f32, p.n_pad), g_scales, g_gpu);
    } else {
        const g_best = try mg.searchOptimalGScale(
            &q.gsearch,
            q.device,
            q.queue,
            &q.pipes,
            q.lut_buf,
            q.cost_a_buf,
            q.cost_b_buf,
            q.pred_buf.?,
            p.w_rot_buf.slice(f32, total),
            p.row_diag,
            rw_slice_opt,
            p.k_pad,
            p.n_pad,
            p.batch,
            p.q_stride,
            p.opts,
            p.ldlq_active,
            p.ldlq_drift,
            q.wide_gpu,
        );
        const eff_g: f32 = if (std.math.isFinite(g_best) and @abs(g_best - 1.0) > 0.005) g_best else 1.0;
        @memset(g_gpu, eff_g);
        if (eff_g != 1.0) {
            const inv_g: f64 = 1.0 / @as(f64, eff_g);
            for (p.svh, p.svh_buf.slice(f32, p.n_pad)) |*s, *sf| {
                const cur: f64 = @floatCast(s.*);
                const mag = std.math.clamp(@abs(cur) * inv_g, min_f16_scale, max_f16_scale);
                s.* = @floatCast(if (cur < 0.0) -mag else mag);
                sf.* = @floatCast(s.*);
            }
        }
    }

    // Apply g_scales to w_rot_buf and copy into t_buf in ONE GPU pass.
    if (p.ldlq_active) {
        t_buf_opt = t_buf_opt orelse try q.ensureBuf(&q.t_buf, total * @sizeOf(f32), mtl.ResourceOptions.shared);
    }
    var any_g_scale = false;
    for (g_gpu) |g| if (g != 1.0) {
        any_g_scale = true;
        break;
    };
    if (any_g_scale or p.ldlq_active) {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cmd = q.queue.commandBuffer();
        const enc = cmd.compute(.serial);
        md.encodeScaleGroupsCopyAt(&q.pipes, enc, .{ .buf = p.w_rot_buf }, .{ .buf = t_buf_opt orelse p.w_rot_buf }, .{ .buf = g_scales_buf }, p.k_pad, p.n_pad, p.ldlq_active);
        enc.end();
        try metal_engine.finishCommandBuffer(cmd);
    }

    if (scale_opt.guardRotatedClipGroups(p.w_rot_buf.slice(f32, total), p.svh, p.k_pad, p.n_pad, p.opts.codebook)) {
        for (p.svh_buf.slice(f32, p.n_pad), p.svh) |*d, s| d.* = @floatCast(s);
        if (p.ldlq_active) blas_metrics.memcpyF32Parallel(t_buf_opt.?.slice(f32, total), p.w_rot_buf.slice(f32, total));
    }

    if (!p.ldlq_active) {
        var t0: usize = 0;
        while (t0 < total_tiles) {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cmd = q.queue.commandBuffer();
            const enc = cmd.compute(.serial);
            md.encodeDataFreeWaves(&q.pipes, q.lut_buf, q.cost_a_buf, q.cost_b_buf, q.pred_buf.?, q.sg_scratch_buf, enc, p.w_rot_buf, p.w_hat_buf, p.trellis_buf, p.n_pad, total_tiles, p.batch, p.q_stride, p.opts, q.wide_gpu, &t0);
            enc.end();
            try metal_engine.finishCommandBuffer(cmd);
        }
    } else {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var prev_cmd: ?mtl.CommandBuffer = null;
        var sb: usize = tiles_k / 8;
        while (sb > 0) {
            const cmd = q.queue.commandBuffer();
            const enc = cmd.compute(.serial);
            var chunk: usize = 0;
            while (sb > 0 and chunk < 16) : (chunk += 1) {
                sb -= 1;
                md.encodeLdlqSuperblock(&q.pipes, q.lut_buf, q.cost_a_buf, q.cost_b_buf, q.pred_buf.?, q.sg_scratch_buf, p.rw_buf_opt, enc, t_buf_opt.?, p.u_buf_opt.?, p.w_rot_buf, p.w_hat_buf, p.trellis_buf, p.k_pad, p.n_pad, sb, p.batch, p.opts.width, p.opts.codebook, p.q_stride, p.opts.fast_sram, q.wide_gpu);
            }
            enc.end();
            cmd.commit();
            if (prev_cmd) |prev| metal_engine.waitCommandBuffer(prev) catch |err| {
                cmd.wait();
                return err;
            };
            prev_cmd = cmd;
        }
        if (prev_cmd) |last| try metal_engine.waitCommandBuffer(last);
    }

    if (p.perm) |perm| {
        block_order.unpermuteTrellisStrips(p.trellis_buf.slice(i16, trellis_out.len), trellis_out, perm, tiles_n, p.opts.width.tileWords());
    } else {
        @memcpy(trellis_out, p.trellis_buf.slice(i16, trellis_out.len));
    }

    const use_gpu_stats = p.use_gpu_refit or (p.h_pad_slice == null and total >= 65536);
    var hw_hat_buf_opt: ?mtl.Buffer = null;
    var hw_buf_opt: ?mtl.Buffer = null;
    var stats_buf_opt: ?mtl.Buffer = null;
    if (use_gpu_stats) {
        blas_metrics.memcpyF32Parallel(p.w_rot_buf.slice(f32, total), p.w_src);
        stats_buf_opt = try q.ensureBuf(&q.refit_stats_buf, 6 * p.n_pad * @sizeOf(f32), mtl.ResourceOptions.shared);
    }
    if (p.use_gpu_refit) {
        hw_hat_buf_opt = t_buf_opt orelse try q.ensureBuf(&q.t_buf, total * @sizeOf(f32), mtl.ResourceOptions.shared);
        hw_buf_opt = try q.ensureBuf(&q.hw_buf, total * @sizeOf(f32), mtl.ResourceOptions.shared);
    }
    if (perm_u32_opt != null) {
        t_buf_opt = t_buf_opt orelse try q.ensureBuf(&q.t_buf, total * @sizeOf(f32), mtl.ResourceOptions.shared);
    }

    // Fuse strip scatter + inverse FWHT + dual NAX GEMM + single-pass refit_col_stats in ONE CB.
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cmd = q.queue.commandBuffer();
        const enc = cmd.compute(.serial);
        if (perm_u32_opt) |pb| {
            const tb = t_buf_opt.?;
            md.encodePermRowsAt(&q.pipes, enc, .{ .buf = p.w_hat_buf }, .{ .buf = tb }, .{ .buf = pb }, p.k_pad, p.n_pad, true);
            md.encodeFwhtCols(&q.pipes, enc, tb, p.w_hat_buf, p.suh_buf, p.k_pad, p.n_pad, 3);
        } else {
            md.encodeFwhtCols(&q.pipes, enc, p.w_hat_buf, p.w_hat_buf, p.suh_buf, p.k_pad, p.n_pad, 3);
        }
        md.encodeFwhtRows(&q.pipes, enc, p.w_hat_buf, p.w_hat_buf, p.svh_buf, p.k_pad, p.n_pad, 3);
        if (p.use_gpu_refit) {
            md.encodeSgemmPair(&q.pipes, enc, p.h_ref_f32_opt.?, p.w_hat_buf, p.w_rot_buf, hw_hat_buf_opt.?, hw_buf_opt.?, p.k_pad, p.n_pad);
            md.encodeRefitColStatsAt(&q.pipes, enc, .{ .buf = p.w_rot_buf }, .{ .buf = p.w_hat_buf }, .{ .buf = hw_hat_buf_opt.? }, .{ .buf = hw_buf_opt.? }, .{ .buf = stats_buf_opt.? }, p.k_pad, p.n_pad, p.k_orig, p.n_orig, true);
        } else if (use_gpu_stats) {
            md.encodeRefitColStatsAt(&q.pipes, enc, .{ .buf = p.w_rot_buf }, .{ .buf = p.w_hat_buf }, .{ .buf = p.w_hat_buf }, .{ .buf = p.w_rot_buf }, .{ .buf = stats_buf_opt.? }, p.k_pad, p.n_pad, p.k_orig, p.n_orig, false);
        }
        enc.end();
        try metal_engine.finishCommandBuffer(cmd);
    }

    if (use_gpu_stats) {
        const ratios_buf = try q.ensureBuf(&q.ratios_buf, @max(p.k_pad, p.n_pad) * @sizeOf(f32), mtl.ResourceOptions.shared);
        const ratios_s = ratios_buf.slice(f32, p.n_pad);
        const ref_res = applyRefitStatsCpu(stats_buf_opt.?.slice(f32, 6 * p.n_pad), p.svh, ratios_s, p.n_pad, p.n_orig, p.use_gpu_refit, p.opts.refit_svh);
        var metrics = ref_res.metrics;

        // Optional closed-form Hessian-weighted suh refit (standalone exact layers; off for fast_sram/shared H).
        const want_suh_refit = p.allow_suh_refit and !p.opts.fast_sram and p.opts.refit_svh and p.use_gpu_refit and p.k_pad >= 512 and (p.n_orig == p.n_pad or p.opts.out_scales);
        if (want_suh_refit) {
            const gram_buf = try q.ensureBuf(&q.gram_buf, p.k_pad * p.k_pad * @sizeOf(f32), mtl.ResourceOptions.shared);
            const rhs_buf = try q.ensureBuf(&q.suh_rhs_buf, p.k_pad * @sizeOf(f32), mtl.ResourceOptions.shared);
            {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cmd = q.queue.commandBuffer();
                const enc = cmd.compute(.serial);
                if (ref_res.any_changed) {
                    md.encodeScaleColsAt(&q.pipes, enc, .{ .buf = p.w_hat_buf }, .{ .buf = hw_hat_buf_opt.? }, .{ .buf = ratios_buf }, p.k_pad, p.n_pad, false);
                }
                md.encodeGramWwtAt(&q.pipes, enc, .{ .buf = p.w_hat_buf }, .{ .buf = gram_buf }, p.k_pad, p.n_pad);
                md.encodeSuhRhsRowsAt(&q.pipes, enc, .{ .buf = hw_buf_opt.? }, .{ .buf = p.w_hat_buf }, .{ .buf = rhs_buf }, p.k_pad, p.n_pad);
                enc.end();
                try metal_engine.finishCommandBuffer(cmd);
            }

            const old_suh = try gpa.dupe(f16, p.suh);
            defer gpa.free(old_suh);
            const old_svh = try gpa.dupe(f16, p.svh);
            defer gpa.free(old_svh);
            const eff_mu = ratios_buf.slice(f32, p.k_pad);
            const suh_accepted = try scale_opt.refitSuhHessian(
                gpa,
                p.h_ref_f32_opt.?.slice(f32, p.k_pad * p.k_pad),
                gram_buf.slice(f32, p.k_pad * p.k_pad),
                rhs_buf.slice(f32, p.k_pad),
                p.suh,
                eff_mu,
                p.k_pad,
                p.k_orig,
            );
            if (suh_accepted) {
                const eff_mu_saved = if (p.need_w_hat) try gpa.dupe(f32, eff_mu) else null;
                defer if (eff_mu_saved) |s| gpa.free(s);
                {
                    const pool = mtl.objc.Pool.push();
                    defer pool.pop();
                    const cmd = q.queue.commandBuffer();
                    const enc = cmd.compute(.serial);
                    md.encodeScaleRowsAt(&q.pipes, enc, .{ .buf = p.w_hat_buf }, .{ .buf = ratios_buf }, p.k_pad, p.n_pad);
                    md.encodeSgemmPair(&q.pipes, enc, p.h_ref_f32_opt.?, p.w_hat_buf, p.w_rot_buf, hw_hat_buf_opt.?, hw_buf_opt.?, p.k_pad, p.n_pad);
                    md.encodeRefitColStatsAt(&q.pipes, enc, .{ .buf = p.w_rot_buf }, .{ .buf = p.w_hat_buf }, .{ .buf = hw_hat_buf_opt.? }, .{ .buf = hw_buf_opt.? }, .{ .buf = stats_buf_opt.? }, p.k_pad, p.n_pad, p.k_orig, p.n_orig, true);
                    enc.end();
                    try metal_engine.finishCommandBuffer(cmd);
                }
                const post = applyRefitStatsCpu(stats_buf_opt.?.slice(f32, 6 * p.n_pad), p.svh, ratios_buf.slice(f32, p.n_pad), p.n_pad, p.n_orig, true, true);
                if (std.math.isFinite(post.metrics.proxy_err) and post.metrics.proxy_err < metrics.proxy_err) {
                    metrics = post.metrics;
                    if (p.need_w_hat and post.any_changed) {
                        const pool = mtl.objc.Pool.push();
                        defer pool.pop();
                        const cmd = q.queue.commandBuffer();
                        const enc = cmd.compute(.serial);
                        md.encodeScaleColsAt(&q.pipes, enc, .{ .buf = p.w_hat_buf }, .{ .buf = hw_hat_buf_opt.? }, .{ .buf = ratios_buf }, p.k_pad, p.n_pad, false);
                        enc.end();
                        try metal_engine.finishCommandBuffer(cmd);
                    }
                } else {
                    @memcpy(p.suh, old_suh);
                    @memcpy(p.svh, old_svh);
                    if (eff_mu_saved) |saved| {
                        const inv_s = ratios_buf.slice(f32, p.k_pad);
                        for (inv_s, saved) |*d, m| d.* = if (m != 0.0) 1.0 / m else 1.0;
                        const pool = mtl.objc.Pool.push();
                        defer pool.pop();
                        const cmd = q.queue.commandBuffer();
                        const enc = cmd.compute(.serial);
                        md.encodeScaleRowsAt(&q.pipes, enc, .{ .buf = p.w_hat_buf }, .{ .buf = ratios_buf }, p.k_pad, p.n_pad);
                        enc.end();
                        try metal_engine.finishCommandBuffer(cmd);
                    }
                }
            }
        } else if (p.need_w_hat and ref_res.any_changed) {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cmd = q.queue.commandBuffer();
            const enc = cmd.compute(.serial);
            md.encodeScaleColsAt(&q.pipes, enc, .{ .buf = p.w_hat_buf }, .{ .buf = p.w_hat_buf }, .{ .buf = ratios_buf }, p.k_pad, p.n_pad, false);
            enc.end();
            try metal_engine.finishCommandBuffer(cmd);
        }
        return metrics;
    }

    const w_hat_slice = p.w_hat_buf.slice(f32, total);
    if (p.opts.refit_svh) scales.refitSvh(p.w_src, w_hat_slice, p.svh, p.k_pad, p.n_pad, p.h_pad_slice);
    return scales.computeErrorMetrics(p.w_src, w_hat_slice, p.k_pad, p.n_pad, p.k_orig, p.n_orig, p.h_pad_slice);
}

/// Optional monotonic 2nd pass: re-rotates W with original suh (matching U) and refitted svh, keeping lower proxy_err.
pub fn runRefinePass(
    q: *metal_engine.Quantizer,
    gpa: std.mem.Allocator,
    p: PassCtx,
    suh_orig: []const f16,
    trellis: []i16,
    metrics: *scales.ErrorMetrics,
) !void {
    const total = p.k_pad * p.n_pad;
    const suh_best = try gpa.dupe(f16, p.suh);
    defer gpa.free(suh_best);
    const svh_best = try gpa.dupe(f16, p.svh);
    defer gpa.free(svh_best);
    const trel_cand = try gpa.alloc(i16, trellis.len);
    defer gpa.free(trel_cand);
    var hat_best: ?[]f32 = null;
    defer if (hat_best) |hb| gpa.free(hb);
    if (p.need_w_hat) hat_best = try gpa.dupe(f32, p.w_hat_buf.slice(f32, total));

    @memcpy(p.suh, suh_orig);
    for (p.suh_buf.slice(f32, p.k_pad), p.suh) |*d, s| d.* = @floatCast(s);
    for (p.svh_buf.slice(f32, p.n_pad), p.svh) |*d, s| d.* = @floatCast(s);
    blas_metrics.memcpyF32Parallel(p.w_rot_buf.slice(f32, total), p.w_src);
    const rcmd = q.queue.commandBuffer();
    const renc = rcmd.compute(.serial);
    md.encodeFwhtRows(&q.pipes, renc, p.w_rot_buf, p.w_rot_buf, p.svh_buf, p.k_pad, p.n_pad, 2);
    md.encodeFwhtCols(&q.pipes, renc, p.w_rot_buf, p.w_rot_buf, p.suh_buf, p.k_pad, p.n_pad, 2);
    renc.end();
    try metal_engine.finishCommandBuffer(rcmd);

    const m2 = try runQuantPass(q, gpa, p, trel_cand);
    if (std.math.isFinite(m2.proxy_err) and m2.proxy_err < metrics.proxy_err) {
        metrics.* = m2;
        @memcpy(trellis, trel_cand);
    } else {
        @memcpy(p.suh, suh_best);
        @memcpy(p.svh, svh_best);
        if (hat_best) |hb| blas_metrics.memcpyF32Parallel(p.w_hat_buf.slice(f32, total), hb);
    }
}
