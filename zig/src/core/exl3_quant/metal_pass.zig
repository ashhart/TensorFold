//! Shared single-pass quantization execution (actorder permute, g-search, LDLQ/data-free, unpermute, refit).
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
    use_gpu_refit: bool,
    h_pad_slice: ?[]const f64,
    opts: params.Options,
};

/// Executes one complete EXL3 quantization pass (optional block_actorder, g-search, Viterbi/LDLQ, inverse FWHT, refit).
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
    var t_buf_opt: ?mtl.Buffer = null;

    if (p.perm) |perm| {
        const tb = try q.ensureBuf(&q.t_buf, total * @sizeOf(f32), mtl.ResourceOptions.shared);
        block_order.permuteRowBlocks(f32, p.w_rot_buf.slice(f32, total), tb.slice(f32, total), perm, p.k_pad, p.n_pad);
        blas_metrics.memcpyF32Parallel(p.w_rot_buf.slice(f32, total), tb.slice(f32, total));
        t_buf_opt = tb;
    }

    if (p.opts.per_group_g) {
        const g_scales = try gpa.alloc(f32, p.n_pad / params.hadamard_dim);
        defer gpa.free(g_scales);
        try mg.searchOptimalGScalePerGroup(
            gpa,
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
            p.k_pad,
            p.n_pad,
            p.batch,
            p.q_stride,
            p.opts,
            p.ldlq_active,
            g_scales,
        );
        scale_opt.applyGroupScales(p.w_rot_buf.slice(f32, total), p.svh, p.svh_buf.slice(f32, p.n_pad), p.k_pad, p.n_pad, g_scales);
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
            p.k_pad,
            p.n_pad,
            p.batch,
            p.q_stride,
            p.opts,
            p.ldlq_active,
        );
        scale_opt.applyGlobalScale(p.w_rot_buf.slice(f32, total), p.svh, p.svh_buf.slice(f32, p.n_pad), g_best);
    }

    if (scale_opt.guardRotatedClipGroups(p.w_rot_buf.slice(f32, total), p.svh, p.k_pad, p.n_pad, p.opts.codebook)) {
        for (p.svh_buf.slice(f32, p.n_pad), p.svh) |*d, s| d.* = @floatCast(s);
    }

    if (p.ldlq_active) {
        const tb = t_buf_opt orelse try q.ensureBuf(&q.t_buf, total * @sizeOf(f32), mtl.ResourceOptions.shared);
        blas_metrics.memcpyF32Parallel(tb.slice(f32, total), p.w_rot_buf.slice(f32, total));
        t_buf_opt = tb;
    }

    if (!p.ldlq_active) {
        var t0: usize = 0;
        while (t0 < total_tiles) {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cmd = q.queue.commandBuffer();
            const enc = cmd.compute(.serial);
            md.encodeDataFreeWaves(&q.pipes, q.lut_buf, q.cost_a_buf, q.cost_b_buf, q.pred_buf.?, enc, p.w_rot_buf, p.w_hat_buf, p.trellis_buf, p.n_pad, total_tiles, p.batch, p.q_stride, p.opts, &t0);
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
                md.encodeLdlqSuperblock(&q.pipes, q.lut_buf, q.cost_a_buf, q.cost_b_buf, q.pred_buf.?, p.rw_buf_opt, enc, t_buf_opt.?, p.u_buf_opt.?, p.w_rot_buf, p.w_hat_buf, p.trellis_buf, p.k_pad, p.n_pad, sb, p.batch, p.opts.width, p.opts.codebook, p.q_stride, p.opts.fast_sram);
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
        block_order.unpermuteTrellisBlocks(p.trellis_buf.slice(i16, trellis_out.len), trellis_out, perm, tiles_n, p.opts.width.tileWords());
        const tb = t_buf_opt orelse try q.ensureBuf(&q.t_buf, total * @sizeOf(f32), mtl.ResourceOptions.shared);
        block_order.unpermuteRowBlocks(f32, p.w_hat_buf.slice(f32, total), tb.slice(f32, total), perm, p.k_pad, p.n_pad);
        blas_metrics.memcpyF32Parallel(p.w_hat_buf.slice(f32, total), tb.slice(f32, total));
    } else {
        @memcpy(trellis_out, p.trellis_buf.slice(i16, trellis_out.len));
    }

    var hw_hat_buf_opt: ?mtl.Buffer = null;
    var hw_buf_opt: ?mtl.Buffer = null;
    if (p.use_gpu_refit) {
        blas_metrics.memcpyF32Parallel(p.w_rot_buf.slice(f32, total), p.w_src);
        hw_hat_buf_opt = try q.ensureBuf(&q.t_buf, total * @sizeOf(f32), mtl.ResourceOptions.shared);
        hw_buf_opt = try q.ensureBuf(&q.hw_buf, total * @sizeOf(f32), mtl.ResourceOptions.shared);
    }
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cmd = q.queue.commandBuffer();
        const enc = cmd.compute(.serial);
        md.encodeFwhtCols(&q.pipes, enc, p.w_hat_buf, p.w_hat_buf, p.suh_buf, p.k_pad, p.n_pad, 3);
        md.encodeFwhtRows(&q.pipes, enc, p.w_hat_buf, p.w_hat_buf, p.svh_buf, p.k_pad, p.n_pad, 3);
        if (p.use_gpu_refit) {
            md.encodeSgemmPair(&q.pipes, enc, p.h_ref_f32_opt.?, p.w_hat_buf, p.w_rot_buf, hw_hat_buf_opt.?, hw_buf_opt.?, p.k_pad, p.n_pad);
        }
        enc.end();
        try metal_engine.finishCommandBuffer(cmd);
    }

    const w_hat_slice = p.w_hat_buf.slice(f32, total);
    if (p.use_gpu_refit) {
        return blas_metrics.refitAndMetricsFromHw(gpa, p.w_src, w_hat_slice, hw_hat_buf_opt.?.slice(f32, total), hw_buf_opt.?.slice(f32, total), p.svh, p.k_pad, p.n_pad, p.k_orig, p.n_orig, p.opts.refit_svh);
    }
    if (p.h_pad_slice == null and total >= 65536) {
        return blas_metrics.refitAndMetricsDataFreeParallel(gpa, p.w_src, w_hat_slice, p.svh, p.k_pad, p.n_pad, p.k_orig, p.n_orig, p.opts.refit_svh);
    }
    if (p.opts.refit_svh) scales.refitSvh(p.w_src, w_hat_slice, p.svh, p.k_pad, p.n_pad, p.h_pad_slice);
    return scales.computeErrorMetrics(p.w_src, w_hat_slice, p.k_pad, p.n_pad, p.k_orig, p.n_orig, p.h_pad_slice);
}
