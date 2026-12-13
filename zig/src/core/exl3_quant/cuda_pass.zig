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
    h_pad_slice: ?[]const f64,
    opts: params.Options,
};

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

    // 1. Optional Hadamard-block actorder row permutation on host W_rot.
    if (p.perm) |perm| {
        const tmp = try q.ensureHostF32(&q.tmp_host, total);
        block_order.permuteRowBlocks(f32, p.w_rot_host[0..total], tmp[0..total], perm, p.k_pad, p.n_pad);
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

    // 5. Unpermute trellis and W_hat if block_actorder was active; otherwise run inverse FWHT straight on GPU.
    if (p.perm) |perm| {
        const trel_tmp = try gpa.alloc(i16, trellis_out.len);
        defer gpa.free(trel_tmp);
        try q.downloadSliceAsync(trel_tmp, p.trellis_dev);
        try q.downloadSliceAsync(p.w_hat_host[0..total], p.w_hat_dev);
        try q.stream.synchronize();
        block_order.unpermuteTrellisBlocks(trel_tmp, trellis_out, perm, tiles_n, p.opts.width.tileWords());
        const tmp = try q.ensureHostF32(&q.tmp_host, total);
        block_order.unpermuteRowBlocks(f32, p.w_hat_host[0..total], tmp[0..total], perm, p.k_pad, p.n_pad);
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

    // 7. Post-quantization svh least-squares refit and quality telemetry.
    if (p.use_gpu_refit) {
        return blas_metrics.refitAndMetricsFromHw(gpa, p.w_src, p.w_hat_host[0..total], hw_hat_host, hw_host, p.svh, p.k_pad, p.n_pad, p.k_orig, p.n_orig, p.opts.refit_svh);
    }
    if (p.h_pad_slice == null and total >= 65536) {
        return blas_metrics.refitAndMetricsDataFreeParallel(gpa, p.w_src, p.w_hat_host[0..total], p.svh, p.k_pad, p.n_pad, p.k_orig, p.n_orig, p.opts.refit_svh);
    }
    if (p.opts.refit_svh) scales.refitSvh(p.w_src, p.w_hat_host[0..total], p.svh, p.k_pad, p.n_pad, p.h_pad_slice);
    return scales.computeErrorMetrics(p.w_src, p.w_hat_host[0..total], p.k_pad, p.n_pad, p.k_orig, p.n_orig, p.h_pad_slice);
}
