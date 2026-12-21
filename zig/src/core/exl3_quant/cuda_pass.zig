//! Shared single-pass CUDA quantization execution (actorder permute, g-search, LDLQ/data-free, unpermute, refit).
const std = @import("std");
const cuda = @import("cuda");
const params = @import("params.zig");
const scales = @import("scales.zig");
const scale_opt = @import("scale_opt.zig");
const blas_metrics = @import("blas_metrics.zig");
const block_order = @import("block_order.zig");
const cd = @import("cuda_dispatch.zig");
const cg = @import("cuda_gsearch.zig");
const cuda_engine = @import("cuda_engine.zig");

const DevPtr = cuda.abi.DevicePtr;

/// Immutable parameters and CUDA buffers for one quantization pass (shared by single-layer and PreparedHessian).
pub const PassCtx = struct {
    w_src: []const f32,
    w_rot_host: []f32,
    w_hat_host: []f32,
    w_rot_dev: DevPtr,
    w_hat_dev: DevPtr,
    trellis_dev: DevPtr,
    suh_dev: DevPtr,
    svh_dev: DevPtr,
    u_dev_opt: ?DevPtr,
    rw_dev_opt: ?DevPtr,
    h_ref_dev_opt: ?DevPtr,
    perm: ?[]const usize,
    row_diag: ?[]const f32,
    suh: []f16,
    svh: []f16,
    svh_f32: []f32,
    k_pad: usize,
    n_pad: usize,
    k_orig: usize,
    n_orig: usize,
    batch: usize,
    ldlq_active: bool,
    use_gpu_refit: bool,
    allow_suh_refit: bool = false,
    h_pad_slice: ?[]const f64,
    opts: params.Options,
};

fn computeHostGramAndRhs(
    w_hat: []const f32,
    hw_orig: []const f32,
    gram_out: []f32,
    rhs_out: []f32,
    k_pad: usize,
    n_pad: usize,
) void {
    const Vec = @Vector(8, f32);
    for (0..k_pad) |i| {
        const ri = w_hat[i * n_pad ..][0..n_pad];
        const hwi = hw_orig[i * n_pad ..][0..n_pad];
        var rhs_v: Vec = @splat(0.0);
        var c: usize = 0;
        while (c + 8 <= n_pad) : (c += 8) {
            rhs_v += @as(Vec, hwi[c..][0..8].*) * @as(Vec, ri[c..][0..8].*);
        }
        var rhs_acc: f32 = @reduce(.Add, rhs_v);
        while (c < n_pad) : (c += 1) rhs_acc += hwi[c] * ri[c];
        rhs_out[i] = rhs_acc;
        for (i..k_pad) |j| {
            const rj = w_hat[j * n_pad ..][0..n_pad];
            var gv: Vec = @splat(0.0);
            var col: usize = 0;
            while (col + 8 <= n_pad) : (col += 8) {
                gv += @as(Vec, ri[col..][0..8].*) * @as(Vec, rj[col..][0..8].*);
            }
            var gacc: f32 = @reduce(.Add, gv);
            while (col < n_pad) : (col += 1) gacc += ri[col] * rj[col];
            gram_out[i * k_pad + j] = gacc;
            gram_out[j * k_pad + i] = gacc;
        }
    }
}

/// Executes one complete EXL3 quantization pass on CUDA (optional block_actorder, g-search, Viterbi/LDLQ, refit).
pub fn runQuantPass(
    q: *cuda_engine.Quantizer,
    gpa: std.mem.Allocator,
    p: PassCtx,
    trellis_out: []i16,
) !scales.ErrorMetrics {
    const total = p.k_pad * p.n_pad;
    const tiles_k = p.k_pad / params.tile_dim;
    const tiles_n = p.n_pad / params.tile_dim;
    const total_tiles = tiles_k * tiles_n;

    // 1. Optional 16-row tile-strip actorder row permutation on host W_rot.
    if (p.perm) |perm| {
        const tmp = try q.ensureHostF32(&q.tmp_host, total);
        block_order.permuteRowStrips(f32, p.w_rot_host[0..total], tmp[0..total], perm, p.k_pad, p.n_pad);
        blas_metrics.memcpyF32Parallel(p.w_rot_host[0..total], tmp[0..total]);
    }

    // 2. Global or per-128-col-group Hessian-weighted g-scale search.
    const pred_ptr = q.pred_buf.?.ptr;
    if (p.opts.per_group_g) {
        const g_scales = try gpa.alloc(f32, p.n_pad / params.hadamard_dim);
        defer gpa.free(g_scales);
        try cg.searchOptimalGScalePerGroup(
            gpa,
            &q.gsearch,
            q.driver,
            q.stream,
            &q.pipes,
            q.lut_buf.ptr,
            pred_ptr,
            p.w_rot_host[0..total],
            p.row_diag,
            p.k_pad,
            p.n_pad,
            p.batch,
            p.opts,
            p.ldlq_active,
            g_scales,
        );
        scale_opt.applyGroupScales(p.w_rot_host[0..total], p.svh, p.svh_f32, p.k_pad, p.n_pad, g_scales);
    } else {
        const g_best = try cg.searchOptimalGScale(
            gpa,
            &q.gsearch,
            q.driver,
            q.stream,
            &q.pipes,
            q.lut_buf.ptr,
            pred_ptr,
            p.w_rot_host[0..total],
            p.row_diag,
            p.k_pad,
            p.n_pad,
            p.batch,
            p.opts,
            p.ldlq_active,
        );
        scale_opt.applyGlobalScale(p.w_rot_host[0..total], p.svh, p.svh_f32, g_best);
    }

    if (scale_opt.guardRotatedClipGroups(p.w_rot_host[0..total], p.svh, p.k_pad, p.n_pad, p.opts.codebook)) {
        for (p.svh_f32, p.svh) |*dp, s| dp.* = @floatCast(s);
    }

    // 3. Upload tuned svh_f32 and W_rot to GPU, and seed T = W_rot for LDLQ.
    try q.uploadSliceAsync(p.svh_dev, p.svh_f32);
    try q.uploadSliceAsync(p.w_rot_dev, p.w_rot_host[0..total]);
    var t_dev_opt: ?DevPtr = null;
    if (p.ldlq_active) {
        const tb = try q.ensureDev(&q.t_buf, total * @sizeOf(f32));
        try q.copyDtoDAsync(tb.ptr, p.w_rot_dev, total * @sizeOf(f32));
        t_dev_opt = tb.ptr;
    }

    // 4. Execute full-SRAM exact or Beam Viterbi (data-free or 128-row superblock LDLQ).
    if (!p.ldlq_active) {
        try cd.launchDataFreeAll(&q.pipes, q.stream, q.lut_buf.ptr, pred_ptr, p.w_rot_dev, p.w_hat_dev, p.trellis_dev, p.n_pad, total_tiles, p.batch, p.opts);
    } else {
        var sb: usize = tiles_k / 8;
        while (sb > 0) {
            sb -= 1;
            try cd.launchLdlqSuperblock(
                &q.pipes,
                q.stream,
                q.lut_buf.ptr,
                pred_ptr,
                p.rw_dev_opt,
                t_dev_opt.?,
                p.u_dev_opt.?,
                p.w_rot_dev,
                p.w_hat_dev,
                p.trellis_dev,
                p.k_pad,
                p.n_pad,
                sb,
                p.batch,
                p.opts.width,
                p.opts.codebook,
                p.opts.fast_sram,
            );
        }
    }

    // 5. Unpermute trellis and W_hat if strip actorder was active; otherwise run inverse FWHT straight on GPU.
    if (p.perm) |perm| {
        const trel_tmp = try gpa.alloc(i16, trellis_out.len);
        defer gpa.free(trel_tmp);
        try q.downloadSliceAsync(trel_tmp, p.trellis_dev);
        try q.downloadSliceAsync(p.w_hat_host[0..total], p.w_hat_dev);
        try q.stream.synchronize();
        block_order.unpermuteTrellisStrips(trel_tmp, trellis_out, perm, tiles_n, p.opts.width.tileWords());
        const tmp = try q.ensureHostF32(&q.tmp_host, total);
        block_order.unpermuteRowStrips(f32, p.w_hat_host[0..total], tmp[0..total], perm, p.k_pad, p.n_pad);
        try q.uploadSliceAsync(p.w_hat_dev, tmp[0..total]);
    } else {
        try q.downloadSliceAsync(trellis_out, p.trellis_dev);
    }

    // 6. Inverse 2D FWHT (col + row) + optional GPU dual refit SGEMM (H @ W_hat and H @ W_orig).
    try cd.launchFwhtCols(&q.pipes, q.stream, p.w_hat_dev, p.w_hat_dev, p.suh_dev, p.k_pad, p.n_pad, 3);
    try cd.launchFwhtRows(&q.pipes, q.stream, p.w_hat_dev, p.w_hat_dev, p.svh_dev, p.k_pad, p.n_pad, 3);

    var hw_hat_host: []f32 = &.{};
    var hw_host: []f32 = &.{};
    if (p.use_gpu_refit) {
        const hw_hat_dev = try q.ensureDev(&q.t_buf, total * @sizeOf(f32));
        const hw_dev = try q.ensureDev(&q.hw_buf, total * @sizeOf(f32));
        try q.uploadSliceAsync(p.w_rot_dev, p.w_src[0..total]);
        try cd.launchSgemmPair(&q.pipes, q.stream, p.h_ref_dev_opt.?, p.w_hat_dev, p.w_rot_dev, hw_hat_dev.ptr, hw_dev.ptr, p.k_pad, p.n_pad);
        hw_hat_host = (try q.ensureHostF32(&q.tmp_host, total))[0..total];
        hw_host = (try q.ensureHostF32(&q.hw_host, total))[0..total];
        try q.downloadSliceAsync(hw_hat_host, hw_hat_dev.ptr);
        try q.downloadSliceAsync(hw_host, hw_dev.ptr);
    }
    try q.downloadSliceAsync(p.w_hat_host[0..total], p.w_hat_dev);
    try q.stream.synchronize();

    // 7. Post-quantization svh least-squares refit, optional closed-form Hessian suh refit, and telemetry.
    if (p.use_gpu_refit) {
        var met = try blas_metrics.refitAndMetricsFromHw(gpa, p.w_src, p.w_hat_host[0..total], hw_hat_host, hw_host, p.svh, p.k_pad, p.n_pad, p.k_orig, p.n_orig, p.opts.refit_svh);
        const want_suh = p.allow_suh_refit and !p.opts.fast_sram and p.opts.refit_svh and p.k_pad >= 512 and (p.n_orig == p.n_pad or p.opts.out_scales);
        if (want_suh) {
            const kk = p.k_pad * p.k_pad;
            const h_host = try gpa.alloc(f32, kk);
            defer gpa.free(h_host);
            try q.downloadSliceAsync(h_host, p.h_ref_dev_opt.?);
            try q.stream.synchronize();
            const gram = try gpa.alloc(f32, kk);
            defer gpa.free(gram);
            const rhs = try gpa.alloc(f32, p.k_pad);
            defer gpa.free(rhs);
            const eff_mu = try gpa.alloc(f32, p.k_pad);
            defer gpa.free(eff_mu);
            const old_suh = try gpa.dupe(f16, p.suh);
            defer gpa.free(old_suh);
            const old_svh = try gpa.dupe(f16, p.svh);
            defer gpa.free(old_svh);
            computeHostGramAndRhs(p.w_hat_host[0..total], hw_host, gram, rhs, p.k_pad, p.n_pad);
            if (try scale_opt.refitSuhHessian(gpa, h_host, gram, rhs, p.suh, eff_mu, p.k_pad, p.k_orig)) {
                const w_cand = try gpa.dupe(f32, p.w_hat_host[0..total]);
                defer gpa.free(w_cand);
                for (0..p.k_pad) |r| {
                    const m = eff_mu[r];
                    if (m == 1.0) continue;
                    for (w_cand[r * p.n_pad ..][0..p.n_pad]) |*v| v.* *= m;
                }
                const hw_hat_dev = try q.ensureDev(&q.t_buf, total * @sizeOf(f32));
                const hw_dev = try q.ensureDev(&q.hw_buf, total * @sizeOf(f32));
                try q.uploadSliceAsync(p.w_hat_dev, w_cand);
                try cd.launchSgemmPair(&q.pipes, q.stream, p.h_ref_dev_opt.?, p.w_hat_dev, p.w_rot_dev, hw_hat_dev.ptr, hw_dev.ptr, p.k_pad, p.n_pad);
                try q.downloadSliceAsync(hw_hat_host, hw_hat_dev.ptr);
                try q.stream.synchronize();
                const post = try blas_metrics.refitAndMetricsFromHw(gpa, p.w_src, w_cand, hw_hat_host, hw_host, p.svh, p.k_pad, p.n_pad, p.k_orig, p.n_orig, true);
                if (std.math.isFinite(post.proxy_err) and post.proxy_err < met.proxy_err) {
                    met = post;
                    blas_metrics.memcpyF32Parallel(p.w_hat_host[0..total], w_cand);
                } else {
                    @memcpy(p.suh, old_suh);
                    @memcpy(p.svh, old_svh);
                }
            }
        }
        return met;
    }
    if (p.h_pad_slice == null and total >= 65536) {
        return blas_metrics.refitAndMetricsDataFreeParallel(gpa, p.w_src, p.w_hat_host[0..total], p.svh, p.k_pad, p.n_pad, p.k_orig, p.n_orig, p.opts.refit_svh);
    }
    if (p.opts.refit_svh) scales.refitSvh(p.w_src, p.w_hat_host[0..total], p.svh, p.k_pad, p.n_pad, p.h_pad_slice);
    return scales.computeErrorMetrics(p.w_src, p.w_hat_host[0..total], p.k_pad, p.n_pad, p.k_orig, p.n_orig, p.h_pad_slice);
}
