//! Batched CPU/GPU svh and closed-form Hessian suh refit stages for concurrent Metal MoE quantization.
const std = @import("std");
const mtl = @import("metal");
const params = @import("params.zig");
const scales = @import("scales.zig");
const scale_opt = @import("scale_opt.zig");
const md = @import("metal_dispatch.zig");
const mp = @import("metal_pass.zig");
const metal_engine = @import("metal_engine.zig");

pub const max_chunk: usize = 16;

pub const BatchBufs = struct {
    suh_buf: mtl.Buffer,
    svh_buf: mtl.Buffer,
    w_rot_buf: mtl.Buffer,
    w_hat_buf: mtl.Buffer,
    t_buf: mtl.Buffer,
    trel_buf: mtl.Buffer,
    pred_buf: mtl.Buffer,
    sg_scratch_buf: mtl.Buffer,
    h_f32_buf: ?mtl.Buffer,
    u_buf: ?mtl.Buffer,
    hw_buf: ?mtl.Buffer,
    rw_buf: ?mtl.Buffer,
    perm_u32_buf: mtl.Buffer,
    g_scales_buf: mtl.Buffer,
    refit_stats_buf: mtl.Buffer,
    ratios_buf: mtl.Buffer,
    pred_per_exp: usize,
    sg_per_exp: usize,
    perm_stride_u32: usize,
    g_stride_f32: usize,
    ratio_stride_f32: usize,
};

/// Runs Stage 7a algebraic svh refit/metrics and optional Stage 7b batched closed-form Hessian suh refit.
pub fn applyBatchRefit(
    q: *metal_engine.Quantizer,
    gpa: std.mem.Allocator,
    bufs: BatchBufs,
    suh_list: [][]f16,
    svh_list: [][]f16,
    ldl_ok: []const bool,
    met_out: []scales.ErrorMetrics,
    cb: usize,
    k_orig: usize,
    n_orig: usize,
    k_pad: usize,
    n_pad: usize,
    budget_bytes: usize,
    has_distinct_h: bool,
    use_h_stats: bool,
    allow_suh_refit: bool,
    need_w_hat: []const bool,
    opts: params.Options,
) !void {
    const total = k_pad * n_pad;
    const kk = k_pad * k_pad;
    // Stage 7a: O(cb * N) algebraic svh refit + exact post-refit metrics on CPU.
    const stats_all = bufs.refit_stats_buf.slice(f32, cb * 6 * n_pad);
    const ratios_all = bufs.ratios_buf.slice(f32, cb * bufs.ratio_stride_f32);
    var svh_changed: [max_chunk]bool = @splat(false);
    var any_svh_changed = false;
    var any_need_wh_scale = false;
    for (0..cb) |e| {
        const has_h_e = use_h_stats and ldl_ok[e];
        const res = mp.applyRefitStatsCpu(
            stats_all[e * 6 * n_pad ..][0 .. 6 * n_pad],
            svh_list[e],
            ratios_all[e * bufs.ratio_stride_f32 ..][0..n_pad],
            n_pad,
            n_orig,
            has_h_e,
            opts.refit_svh,
        );
        met_out[e] = res.metrics;
        svh_changed[e] = res.any_changed;
        if (res.any_changed) {
            any_svh_changed = true;
            if (need_w_hat[e]) any_need_wh_scale = true;
        }
    }

    // Stage 7b: Optional batched Hessian suh refit (exact distinct-H only; off for fast_sram/PreparedHessian).
    const do_suh_refit = allow_suh_refit and !opts.fast_sram and has_distinct_h and opts.refit_svh and use_h_stats and k_pad >= 512 and (n_orig == n_pad or opts.out_scales);
    if (do_suh_refit) {
        if (any_svh_changed) {
            const cmd = q.queue.commandBuffer();
            const enc = cmd.compute(.concurrent);
            for (0..cb) |e| {
                if (!svh_changed[e]) continue;
                const w_off = e * total * @sizeOf(f32);
                const r_off = e * bufs.ratio_stride_f32 * @sizeOf(f32);
                md.encodeScaleColsAt(&q.pipes, enc, .{ .buf = bufs.w_hat_buf, .off = w_off }, .{ .buf = bufs.t_buf, .off = w_off }, .{ .buf = bufs.ratios_buf, .off = r_off }, k_pad, n_pad, false);
            }
            enc.end();
            try metal_engine.finishCommandBuffer(cmd);
        }

        const gram_chunk = @max(@as(usize, 1), @min(cb, (budget_bytes / 2) / @max(kk * @sizeOf(f32), 1)));
        const gram_buf = try q.ensureBuf(&q.gram_buf, gram_chunk * kk * @sizeOf(f32), mtl.ResourceOptions.shared);
        const rhs_buf = try q.ensureBuf(&q.suh_rhs_buf, cb * k_pad * @sizeOf(f32), mtl.ResourceOptions.shared);
        const h_all_f32 = bufs.h_f32_buf.?.slice(f32, cb * kk);
        const rhs_all = rhs_buf.slice(f32, cb * k_pad);

        var suh_accepted: [max_chunk]bool = @splat(false);
        var old_suhs: [max_chunk]?[]f16 = @splat(null);
        var old_svhs: [max_chunk]?[]f16 = @splat(null);
        var saved_eff_mu: [max_chunk]?[]f32 = @splat(null);
        defer for (0..cb) |e| {
            if (old_suhs[e]) |s| gpa.free(s);
            if (old_svhs[e]) |s| gpa.free(s);
            if (saved_eff_mu[e]) |s| gpa.free(s);
        };

        var g0: usize = 0;
        while (g0 < cb) : (g0 += gram_chunk) {
            const gc = @min(gram_chunk, cb - g0);
            {
                const cmd = q.queue.commandBuffer();
                const enc = cmd.compute(.concurrent);
                for (0..gc) |gi| {
                    const e = g0 + gi;
                    if (!ldl_ok[e]) continue;
                    const w_off = e * total * @sizeOf(f32);
                    const gr_off = gi * kk * @sizeOf(f32);
                    const rhs_off = e * k_pad * @sizeOf(f32);
                    md.encodeGramWwtAt(&q.pipes, enc, .{ .buf = bufs.w_hat_buf, .off = w_off }, .{ .buf = gram_buf, .off = gr_off }, k_pad, n_pad);
                    md.encodeSuhRhsRowsAt(&q.pipes, enc, .{ .buf = bufs.hw_buf.?, .off = w_off }, .{ .buf = bufs.w_hat_buf, .off = w_off }, .{ .buf = rhs_buf, .off = rhs_off }, k_pad, n_pad);
                }
                enc.end();
                try metal_engine.finishCommandBuffer(cmd);
            }
            const gram_s = gram_buf.slice(f32, gc * kk);
            for (0..gc) |gi| {
                const e = g0 + gi;
                if (!ldl_ok[e]) continue;
                old_suhs[e] = try gpa.dupe(f16, suh_list[e]);
                old_svhs[e] = try gpa.dupe(f16, svh_list[e]);
                const eff_mu = ratios_all[e * bufs.ratio_stride_f32 ..][0..k_pad];
                const ok = try scale_opt.refitSuhHessian(
                    gpa,
                    h_all_f32[e * kk ..][0..kk],
                    gram_s[gi * kk ..][0..kk],
                    rhs_all[e * k_pad ..][0..k_pad],
                    suh_list[e],
                    eff_mu,
                    k_pad,
                    k_orig,
                );
                suh_accepted[e] = ok;
                if (ok and need_w_hat[e]) saved_eff_mu[e] = try gpa.dupe(f32, eff_mu);
            }
        }

        var any_suh_acc = false;
        for (0..cb) |e| if (suh_accepted[e]) {
            any_suh_acc = true;
            break;
        };
        if (any_suh_acc) {
            {
                const cmd = q.queue.commandBuffer();
                const enc = cmd.compute(.concurrent);
                for (0..cb) |e| {
                    if (!suh_accepted[e]) continue;
                    const w_off = e * total * @sizeOf(f32);
                    const r_off = e * bufs.ratio_stride_f32 * @sizeOf(f32);
                    md.encodeScaleRowsAt(&q.pipes, enc, .{ .buf = bufs.w_hat_buf, .off = w_off }, .{ .buf = bufs.ratios_buf, .off = r_off }, k_pad, n_pad);
                }
                enc.barrier();
                for (0..cb) |e| {
                    if (!suh_accepted[e]) continue;
                    const w_off = e * total * @sizeOf(f32);
                    const h_off = e * kk * @sizeOf(f32);
                    md.encodeSgemmPairAt(&q.pipes, enc, .{ .buf = bufs.h_f32_buf.?, .off = h_off }, .{ .buf = bufs.w_hat_buf, .off = w_off }, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.t_buf, .off = w_off }, .{ .buf = bufs.hw_buf.?, .off = w_off }, k_pad, n_pad);
                }
                enc.barrier();
                for (0..cb) |e| {
                    if (!suh_accepted[e]) continue;
                    const w_off = e * total * @sizeOf(f32);
                    const st_off = e * 6 * n_pad * @sizeOf(f32);
                    md.encodeRefitColStatsAt(&q.pipes, enc, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.w_hat_buf, .off = w_off }, .{ .buf = bufs.t_buf, .off = w_off }, .{ .buf = bufs.hw_buf.?, .off = w_off }, .{ .buf = bufs.refit_stats_buf, .off = st_off }, k_pad, n_pad, k_orig, n_orig, true);
                }
                enc.end();
                try metal_engine.finishCommandBuffer(cmd);
            }

            var post_col_scale: [max_chunk]bool = @splat(false);
            var post_row_undo: [max_chunk]bool = @splat(false);
            var any_post_fix = false;
            for (0..cb) |e| {
                if (!suh_accepted[e]) continue;
                const post = mp.applyRefitStatsCpu(
                    stats_all[e * 6 * n_pad ..][0 .. 6 * n_pad],
                    svh_list[e],
                    ratios_all[e * bufs.ratio_stride_f32 ..][0..n_pad],
                    n_pad,
                    n_orig,
                    true,
                    true,
                );
                if (std.math.isFinite(post.metrics.proxy_err) and post.metrics.proxy_err < met_out[e].proxy_err) {
                    met_out[e] = post.metrics;
                    if (need_w_hat[e] and post.any_changed) {
                        post_col_scale[e] = true;
                        any_post_fix = true;
                    }
                } else {
                    @memcpy(suh_list[e], old_suhs[e].?);
                    @memcpy(svh_list[e], old_svhs[e].?);
                    if (saved_eff_mu[e]) |saved| {
                        const inv_s = ratios_all[e * bufs.ratio_stride_f32 ..][0..k_pad];
                        for (inv_s, saved) |*d, m| d.* = if (m != 0.0) 1.0 / m else 1.0;
                        post_row_undo[e] = true;
                        any_post_fix = true;
                    }
                }
            }
            if (any_post_fix) {
                const cmd = q.queue.commandBuffer();
                const enc = cmd.compute(.concurrent);
                for (0..cb) |e| {
                    const w_off = e * total * @sizeOf(f32);
                    const r_off = e * bufs.ratio_stride_f32 * @sizeOf(f32);
                    if (post_col_scale[e]) {
                        md.encodeScaleColsAt(&q.pipes, enc, .{ .buf = bufs.w_hat_buf, .off = w_off }, .{ .buf = bufs.t_buf, .off = w_off }, .{ .buf = bufs.ratios_buf, .off = r_off }, k_pad, n_pad, false);
                    } else if (post_row_undo[e]) {
                        md.encodeScaleRowsAt(&q.pipes, enc, .{ .buf = bufs.w_hat_buf, .off = w_off }, .{ .buf = bufs.ratios_buf, .off = r_off }, k_pad, n_pad);
                    }
                }
                enc.end();
                try metal_engine.finishCommandBuffer(cmd);
            }
        }
    } else if (any_need_wh_scale) {
        const cmd = q.queue.commandBuffer();
        const enc = cmd.compute(.concurrent);
        for (0..cb) |e| {
            if (!need_w_hat[e] or !svh_changed[e]) continue;
            const w_off = e * total * @sizeOf(f32);
            const r_off = e * bufs.ratio_stride_f32 * @sizeOf(f32);
            md.encodeScaleColsAt(&q.pipes, enc, .{ .buf = bufs.w_hat_buf, .off = w_off }, .{ .buf = bufs.w_hat_buf, .off = w_off }, .{ .buf = bufs.ratios_buf, .off = r_off }, k_pad, n_pad, false);
        }
        enc.end();
        try metal_engine.finishCommandBuffer(cmd);
    }
}
