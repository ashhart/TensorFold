//! Reusable CUDA PreparedHessian (factor H_rot -> U once across q/k/v or MoE gate/up) and empirical width prober.
const std = @import("std");
const cuda = @import("cuda");
const params = @import("params.zig");
const scales = @import("scales.zig");
const scale_opt = @import("scale_opt.zig");
const hessian = @import("hessian.zig");
const hessian_fast = @import("hessian_fast.zig");
const blas_metrics = @import("blas_metrics.zig");
const block_order = @import("block_order.zig");
const cd = @import("cuda_dispatch.zig");
const cg = @import("cuda_gsearch.zig");
const cp = @import("cuda_pass.zig");
const cuda_engine = @import("cuda_engine.zig");

/// Pre-rotated, pre-factored CUDA Hessian handle reusable across projections sharing the same input space.
pub const PreparedHessian = struct {
    k_orig: usize,
    k_pad: usize,
    suh: []f16,
    h_pad_f64: ?[]f64 = null,
    h_f32_buf: ?cuda.DeviceBuffer = null,
    u_buf: ?cuda.DeviceBuffer = null,
    rw_buf: ?cuda.DeviceBuffer = null,
    perm: ?[]usize = null,
    row_diag: ?[]f32 = null,
    damp_used: f64,
    data_free: bool,

    pub fn deinit(self: *PreparedHessian, gpa: std.mem.Allocator) void {
        gpa.free(self.suh);
        if (self.h_pad_f64) |h| gpa.free(h);
        if (self.h_f32_buf) |*b| b.free();
        if (self.u_buf) |*b| b.free();
        if (self.rw_buf) |*b| b.free();
        if (self.perm) |p| gpa.free(p);
        if (self.row_diag) |rd| gpa.free(rd);
        self.* = undefined;
    }
};

/// Prepares a reusable CUDA Hessian handle: computes shared suh, rotates H once, and factors U + row weights once.
pub fn prepareHessian(
    q: *cuda_engine.Quantizer,
    gpa: std.mem.Allocator,
    h_f64_opt: ?[]const f64,
    h_f32_opt: ?[]const f32,
    k_orig: usize,
    ref_w_kn_opt: ?[]const f32,
    ref_n_orig: usize,
    opts: params.Options,
) !PreparedHessian {
    try params.validateOptions(opts);
    try q.ctx.makeCurrent();
    if (h_f64_opt != null and h_f32_opt != null) return error.InvalidShape;
    const k_pad = try params.pad128(k_orig);

    const suh = try gpa.alloc(f16, k_pad);
    errdefer gpa.free(suh);
    const h_diag_s: ?[]f64 = if (opts.suh_alpha > 0.0 and (h_f64_opt != null or h_f32_opt != null))
        try scale_opt.extractDiagF64(gpa, h_f64_opt, h_f32_opt, k_orig)
    else
        null;
    defer if (h_diag_s) |hd| gpa.free(hd);
    if (ref_w_kn_opt) |rw_kn| {
        const n_pad = try params.pad128(ref_n_orig);
        var pad_owned: ?[]f32 = null;
        defer if (pad_owned) |p| gpa.free(p);
        const w_src: []const f32 = if (k_orig == k_pad and ref_n_orig == n_pad) rw_kn else blk: {
            const p = try params.padMatrix(gpa, rw_kn, k_orig, ref_n_orig);
            pad_owned = p.data;
            break :blk p.data;
        };
        const sc = try scale_opt.computeDoublyBalancedScalesWeighted(gpa, w_src, k_pad, n_pad, k_orig, ref_n_orig, opts.codebook, opts.out_scales, h_diag_s, opts.suh_alpha, null, 0.0, opts.seed);
        defer gpa.free(sc.svh);
        @memcpy(suh, sc.suh);
        gpa.free(sc.suh);
    } else {
        const signs = try gpa.alloc(f32, k_pad);
        defer gpa.free(signs);
        scales.rademacherSigns(opts.seed, 1, signs);
        for (suh, signs) |*d, s| d.* = @floatCast(s);
        if (h_diag_s) |hd| try scale_opt.applySuhSalience(gpa, suh, k_orig, hd, opts.suh_alpha);
    }

    if (h_f64_opt == null and h_f32_opt == null) {
        return .{ .k_orig = k_orig, .k_pad = k_pad, .suh = suh, .damp_used = opts.damp, .data_free = true };
    }

    const kk = k_pad * k_pad;
    var h_f32_buf = try cuda.DeviceBuffer.alloc(q.driver, kk * @sizeOf(f32));
    errdefer h_f32_buf.free();
    var u_buf = try cuda.DeviceBuffer.alloc(q.driver, kk * @sizeOf(f32));
    errdefer u_buf.free();
    var rw_buf = try cuda.DeviceBuffer.alloc(q.driver, k_pad * @sizeOf(f32));
    errdefer rw_buf.free();

    var h_pad_f64: ?[]f64 = null;
    errdefer if (h_pad_f64) |hp| gpa.free(hp);
    var perm_owned: ?[]usize = null;
    errdefer if (perm_owned) |p| gpa.free(p);
    const row_diag = try gpa.alloc(f32, k_pad);
    errdefer gpa.free(row_diag);
    const rw_host = try gpa.alloc(f32, k_pad);
    defer gpa.free(rw_host);
    const u_host = (try q.ensureHostF32(&q.u_host, kk))[0..kk];
    var ldl = hessian.LdlResult{ .u = null, .k = k_pad, .damp_used = opts.damp, .data_free = true };
    defer ldl.deinit(gpa);

    if (h_f32_opt != null and k_pad >= 512) {
        const h_raw = h_f32_opt.?;
        if (h_raw.len != try std.math.mul(usize, k_orig, k_orig)) return error.InvalidShape;
        if (k_orig == k_pad) {
            try q.uploadSliceAsync(h_f32_buf.ptr, h_raw);
        } else {
            const h_tmp = (try q.ensureHostF32(&q.h_rot_host, kk))[0..kk];
            @memset(h_tmp, 0.0);
            for (0..k_orig) |r| @memcpy(h_tmp[r * k_pad ..][0..k_orig], h_raw[r * k_orig ..][0..k_orig]);
            var ds: f64 = 0.0;
            for (0..k_orig) |i| ds += h_raw[i * k_orig + i];
            const df: f32 = @floatCast(if (ds > 0.0) ds / @as(f64, @floatFromInt(k_orig)) else 1.0);
            for (k_orig..k_pad) |i| h_tmp[i * k_pad + i] = df;
            try q.uploadSliceAsync(h_f32_buf.ptr, h_tmp);
        }
        const suh_f32 = try gpa.alloc(f32, k_pad);
        defer gpa.free(suh_f32);
        for (suh_f32, suh) |*d, s| d.* = @floatCast(s);
        const suh_dev = (try q.ensureDev(&q.suh_buf, k_pad * @sizeOf(f32))).ptr;
        const h_rot_dev = (try q.ensureDev(&q.h_rot_f32_buf, kk * @sizeOf(f32))).ptr;
        try q.uploadSliceAsync(suh_dev, suh_f32);
        try cd.launchFwhtRows(&q.pipes, q.stream, h_f32_buf.ptr, h_rot_dev, suh_dev, k_pad, k_pad, 1);
        try cd.launchFwhtCols(&q.pipes, q.stream, h_rot_dev, h_rot_dev, suh_dev, k_pad, k_pad, 1);
        const h_rot_host = (try q.ensureHostF32(&q.h_rot_host, kk))[0..kk];
        try q.downloadSliceAsync(h_rot_host, h_rot_dev);
        try q.stream.synchronize();

        var h_for_ldl: []const f32 = h_rot_host;
        if (opts.block_actorder and k_pad > params.tile_dim) {
            const p = try block_order.computeStripPerm(gpa, null, h_rot_host, k_pad);
            if (block_order.isNonTrivialPerm(p)) {
                perm_owned = p;
                const hp = (try q.ensureHostF32(&q.h_perm_host, kk))[0..kk];
                block_order.permuteSymmetricStrips(f32, h_rot_host, hp, p, k_pad);
                h_for_ldl = hp;
            } else gpa.free(p);
        }
        block_order.extractRowDiagWeights(null, h_for_ldl, row_diag, k_pad);
        const wf32 = (try q.ensureHostF32(&q.ldl_work_f32, kk))[0..kk];
        if (hessian_fast.trySolveBlockLdlF32DirectWithWeights(h_for_ldl, wf32, u_host, rw_host, k_pad, opts.damp)) {
            ldl = .{ .u = null, .k = k_pad, .damp_used = opts.damp, .data_free = false };
        } else {
            const h64_s = (try q.ensureHostF64(&q.h_rot_f64, kk))[0..kk];
            for (h64_s, h_for_ldl) |*d, v| d.* = v;
            const w64_s = (try q.ensureHostF64(&q.ldl_work_f64, kk))[0..kk];
            ldl = try hessian.solveBlockLdlWithWorkAndWeights(gpa, h64_s, w64_s, k_pad, opts.damp, u_host, rw_host);
        }
    } else {
        const h_pad = try gpa.alloc(f64, kk);
        h_pad_f64 = h_pad;
        if (h_f64_opt) |h64| {
            if (h64.len != try std.math.mul(usize, k_orig, k_orig)) return error.InvalidShape;
            if (k_orig == k_pad) @memcpy(h_pad, h64) else {
                const tmp = try hessian.padHessian(gpa, h64, k_orig);
                defer gpa.free(tmp.data);
                @memcpy(h_pad, tmp.data);
            }
        } else {
            const h32 = h_f32_opt.?;
            if (h32.len != try std.math.mul(usize, k_orig, k_orig)) return error.InvalidShape;
            const tmp = try gpa.alloc(f64, h32.len);
            defer gpa.free(tmp);
            for (tmp, h32) |*d, v| d.* = v;
            if (k_orig == k_pad) @memcpy(h_pad, tmp) else {
                const p = try hessian.padHessian(gpa, tmp, k_orig);
                defer gpa.free(p.data);
                @memcpy(h_pad, p.data);
            }
        }
        const hf32_tmp = (try q.ensureHostF32(&q.h_rot_host, kk))[0..kk];
        blas_metrics.convertF64ToF32Parallel(h_pad, hf32_tmp);
        try q.uploadSliceAsync(h_f32_buf.ptr, hf32_tmp);

        const h_rot_s = (try q.ensureHostF64(&q.h_rot_f64, kk))[0..kk];
        blas_metrics.rotateHessianParallel(h_pad, suh, k_pad, h_rot_s);
        var h_for_ldl64: []const f64 = h_rot_s;
        if (opts.block_actorder and k_pad > params.tile_dim) {
            const p = try block_order.computeStripPerm(gpa, h_rot_s, null, k_pad);
            if (block_order.isNonTrivialPerm(p)) {
                perm_owned = p;
                const hp64 = (try q.ensureHostF64(&q.h_perm_f64, kk))[0..kk];
                block_order.permuteSymmetricStrips(f64, h_rot_s, hp64, p, k_pad);
                h_for_ldl64 = hp64;
            } else gpa.free(p);
        }
        block_order.extractRowDiagWeights(h_for_ldl64, null, row_diag, k_pad);
        const wf32 = (try q.ensureHostF32(&q.ldl_work_f32, kk))[0..kk];
        if (hessian_fast.trySolveBlockLdlF32FastWithWeights(h_for_ldl64, wf32, u_host, rw_host, k_pad, opts.damp)) {
            ldl = .{ .u = null, .k = k_pad, .damp_used = opts.damp, .data_free = false };
        } else {
            const w64_s = (try q.ensureHostF64(&q.ldl_work_f64, kk))[0..kk];
            ldl = try hessian.solveBlockLdlWithWorkAndWeights(gpa, h_for_ldl64, w64_s, k_pad, opts.damp, u_host, rw_host);
        }
    }

    if (!ldl.data_free) {
        try q.uploadSliceAsync(u_buf.ptr, u_host);
        try q.uploadSliceAsync(rw_buf.ptr, rw_host);
    }
    try q.stream.synchronize();

    return .{
        .k_orig = k_orig,
        .k_pad = k_pad,
        .suh = suh,
        .h_pad_f64 = h_pad_f64,
        .h_f32_buf = h_f32_buf,
        .u_buf = u_buf,
        .rw_buf = rw_buf,
        .perm = perm_owned,
        .row_diag = row_diag,
        .damp_used = ldl.damp_used,
        .data_free = ldl.data_free,
    };
}

/// Quantizes one projection `[k_orig, n_orig]` on CUDA reusing a PreparedHessian (zero Hessian rotation/Cholesky).
pub fn quantizeWithPrepared(
    q: *cuda_engine.Quantizer,
    gpa: std.mem.Allocator,
    prep: *const PreparedHessian,
    w_kn: []const f32,
    n_orig: usize,
    opts: params.Options,
    w_hat_out: ?[]f32,
) !params.QuantizedLayer {
    try params.validateOptions(opts);
    try q.ctx.makeCurrent();
    const k_orig = prep.k_orig;
    const k_pad = prep.k_pad;
    if (w_hat_out) |dst| if (dst.len != try std.math.mul(usize, k_orig, n_orig)) return error.InvalidShape;
    const n_pad = try params.pad128(n_orig);
    var padded_owned: ?[]f32 = null;
    defer if (padded_owned) |p| gpa.free(p);
    const w_src: []const f32 = if (k_orig == k_pad and n_orig == n_pad) blk: {
        if (w_kn.len != try std.math.mul(usize, k_orig, n_orig)) return error.InvalidShape;
        break :blk w_kn;
    } else blk: {
        const p = try params.padMatrix(gpa, w_kn, k_orig, n_orig);
        padded_owned = p.data;
        break :blk p.data;
    };
    const total = k_pad * n_pad;

    const suh = try gpa.dupe(f16, prep.suh);
    errdefer gpa.free(suh);
    const svh = try scale_opt.computeSvhForFixedSuh(gpa, w_src, suh, k_pad, n_pad, n_orig, opts.codebook, opts.out_scales, opts.out_sens, opts.svh_gamma, opts.seed);
    errdefer gpa.free(svh);

    const suh_f32 = try gpa.alloc(f32, k_pad);
    defer gpa.free(suh_f32);
    const svh_f32 = try gpa.alloc(f32, n_pad);
    defer gpa.free(svh_f32);
    for (suh_f32, suh) |*d, s| d.* = @floatCast(s);
    for (svh_f32, svh) |*d, s| d.* = @floatCast(s);

    try q.ensureLut(opts.codebook);
    const suh_dev = (try q.ensureDev(&q.suh_buf, k_pad * @sizeOf(f32))).ptr;
    const svh_dev = (try q.ensureDev(&q.svh_buf, n_pad * @sizeOf(f32))).ptr;
    const w_rot_dev = (try q.ensureDev(&q.w_rot_buf, total * @sizeOf(f32))).ptr;
    const w_hat_dev = (try q.ensureDev(&q.w_hat_buf, total * @sizeOf(f32))).ptr;
    const w_rot_host = (try q.ensureHostF32(&q.w_rot_host, total))[0..total];
    const w_hat_host = (try q.ensureHostF32(&q.w_hat_host, total))[0..total];

    try q.uploadSliceAsync(suh_dev, suh_f32);
    try q.uploadSliceAsync(svh_dev, svh_f32);
    try q.uploadSliceAsync(w_rot_dev, w_src);
    try cd.launchFwhtRows(&q.pipes, q.stream, w_rot_dev, w_rot_dev, svh_dev, k_pad, n_pad, 2);
    try cd.launchFwhtCols(&q.pipes, q.stream, w_rot_dev, w_rot_dev, suh_dev, k_pad, n_pad, 2);
    try q.downloadSliceAsync(w_rot_host, w_rot_dev);
    try q.stream.synchronize();

    const pred_step_bytes = cd.predBytesPerStep(opts.width, opts.fast_sram);
    const tiles_k = k_pad / params.tile_dim;
    const tiles_n = n_pad / params.tile_dim;
    const total_tiles = tiles_k * tiles_n;
    const ldlq_active = !prep.data_free;
    const batch_tiles = q.chooseTileBatch(if (ldlq_active) tiles_n else total_tiles, pred_step_bytes, opts);
    try q.ensurePredWorkspace(batch_tiles, pred_step_bytes);

    const trellis_len = total_tiles * opts.width.tileWords();
    const trellis_dev = (try q.ensureDev(&q.trellis_buf, trellis_len * @sizeOf(i16))).ptr;
    const use_gpu_refit = (prep.h_f32_buf != null) and k_pad > 256;

    const pctx: cp.PassCtx = .{
        .w_src = w_src,
        .w_rot_host = w_rot_host,
        .w_hat_host = w_hat_host,
        .w_rot_dev = w_rot_dev,
        .w_hat_dev = w_hat_dev,
        .trellis_dev = trellis_dev,
        .suh_dev = suh_dev,
        .svh_dev = svh_dev,
        .u_dev_opt = if (prep.u_buf) |b| b.ptr else null,
        .rw_dev_opt = if (ldlq_active and opts.intra_tile_weights and prep.rw_buf != null) prep.rw_buf.?.ptr else null,
        .h_ref_dev_opt = if (use_gpu_refit) prep.h_f32_buf.?.ptr else null,
        .perm = if (ldlq_active) prep.perm else null,
        .row_diag = prep.row_diag,
        .suh = suh,
        .svh = svh,
        .svh_f32 = svh_f32,
        .k_pad = k_pad,
        .n_pad = n_pad,
        .k_orig = k_orig,
        .n_orig = n_orig,
        .batch = batch_tiles,
        .ldlq_active = ldlq_active,
        .use_gpu_refit = use_gpu_refit,
        .allow_suh_refit = false, // Preserve byte-identical shared suh for inference sharedInput.
        .h_pad_slice = prep.h_pad_f64,
        .opts = opts,
    };
    const trellis = try gpa.alloc(i16, trellis_len);
    errdefer gpa.free(trellis);
    var metrics = try cp.runQuantPass(q, gpa, pctx, trellis);

    if (opts.refine_pass and opts.refit_svh and metrics.proxy_err > 1.0e-12) {
        const svh_best = try gpa.dupe(f16, svh);
        defer gpa.free(svh_best);
        const trel_cand = try gpa.alloc(i16, trellis_len);
        defer gpa.free(trel_cand);
        var hat_best: ?[]f32 = null;
        defer if (hat_best) |hb| gpa.free(hb);
        if (w_hat_out != null) hat_best = try gpa.dupe(f32, w_hat_host);
        for (svh_f32, svh) |*d, s| d.* = @floatCast(s);
        try q.uploadSliceAsync(svh_dev, svh_f32);
        try q.uploadSliceAsync(w_rot_dev, w_src);
        try cd.launchFwhtRows(&q.pipes, q.stream, w_rot_dev, w_rot_dev, svh_dev, k_pad, n_pad, 2);
        try cd.launchFwhtCols(&q.pipes, q.stream, w_rot_dev, w_rot_dev, suh_dev, k_pad, n_pad, 2);
        try q.downloadSliceAsync(w_rot_host, w_rot_dev);
        try q.stream.synchronize();
        const m2 = try cp.runQuantPass(q, gpa, pctx, trel_cand);
        if (std.math.isFinite(m2.proxy_err) and m2.proxy_err < metrics.proxy_err) {
            metrics = m2;
            @memcpy(trellis, trel_cand);
        } else {
            @memcpy(svh, svh_best);
            if (hat_best) |hb| blas_metrics.memcpyF32Parallel(w_hat_host, hb);
        }
    }

    if (w_hat_out) |dst| {
        if (n_orig == n_pad) {
            blas_metrics.memcpyF32Parallel(dst, w_hat_host[0 .. k_orig * n_orig]);
        } else {
            for (0..k_orig) |r| @memcpy(dst[r * n_orig ..][0..n_orig], w_hat_host[r * n_pad ..][0..n_orig]);
        }
    }
    return .{
        .trellis = trellis,
        .suh = suh,
        .svh = svh,
        .k = k_pad,
        .n = n_pad,
        .width = opts.width,
        .codebook = opts.codebook,
        .stats = .{
            .k_orig = k_orig,
            .n_orig = n_orig,
            .k_pad = k_pad,
            .n_pad = n_pad,
            .rel_err = metrics.rel_err,
            .proxy_err = metrics.proxy_err,
            .snr_db = metrics.snr_db,
            .damp_used = prep.damp_used,
            .data_free = prep.data_free,
        },
    };
}

/// Fast CUDA empirical distortion prober measuring sampled-tile proxy_err and snr_db across candidate widths.
pub fn probeDistortion(
    q: *cuda_engine.Quantizer,
    gpa: std.mem.Allocator,
    w_kn: []const f32,
    k_orig: usize,
    n_orig: usize,
    h_f64_opt: ?[]const f64,
    h_f32_opt: ?[]const f32,
    widths: []const u16,
    opts: params.Options,
    out_proxy: []f64,
    out_snr: []f64,
) !void {
    if (widths.len == 0 or widths.len != out_proxy.len or widths.len != out_snr.len) return error.InvalidShape;
    for (widths) |h| try params.validateWidth(.{ .halves = h }, opts.codebook);
    try q.ctx.makeCurrent();
    const k_pad = try params.pad128(k_orig);
    const n_pad = try params.pad128(n_orig);
    var pad_owned: ?[]f32 = null;
    defer if (pad_owned) |p| gpa.free(p);
    const w_src: []const f32 = if (k_orig == k_pad and n_orig == n_pad) w_kn else blk: {
        const p = try params.padMatrix(gpa, w_kn, k_orig, n_orig);
        pad_owned = p.data;
        break :blk p.data;
    };
    const total = k_pad * n_pad;
    const h_diag_opt: ?[]f64 = if (h_f64_opt != null or h_f32_opt != null)
        try scale_opt.extractDiagF64(gpa, h_f64_opt, h_f32_opt, k_orig)
    else
        null;
    defer if (h_diag_opt) |hd| gpa.free(hd);
    const sc = try scale_opt.computeDoublyBalancedScalesWeighted(gpa, w_src, k_pad, n_pad, k_orig, n_orig, opts.codebook, opts.out_scales, h_diag_opt, opts.suh_alpha, opts.out_sens, opts.svh_gamma, opts.seed);
    defer {
        gpa.free(sc.suh);
        gpa.free(sc.svh);
    }
    var row_diag: ?[]f32 = null;
    defer if (row_diag) |rd| gpa.free(rd);
    if (h_diag_opt) |h_diag| {
        const rd = try gpa.alloc(f32, k_pad);
        const n_blocks = k_pad / params.hadamard_dim;
        var sum: f64 = 0.0;
        for (0..n_blocks) |b| {
            var b_sum: f64 = 0.0;
            for (0..params.hadamard_dim) |j| {
                const r = b * params.hadamard_dim + j;
                const hd = if (r < k_orig) h_diag[r] else 0.0;
                const sr: f64 = @floatCast(sc.suh[r]);
                b_sum += @max(hd * sr * sr, 0.0);
            }
            const b_mean = b_sum / @as(f64, params.hadamard_dim);
            @memset(rd[b * params.hadamard_dim ..][0..params.hadamard_dim], @floatCast(b_mean));
            sum += b_sum;
        }
        const mean = sum / @as(f64, @floatFromInt(k_pad));
        if (mean > 1.0e-30) {
            const inv: f32 = @floatCast(1.0 / mean);
            for (rd) |*v| v.* = std.math.clamp(v.* * inv, 0.05, 20.0);
        } else @memset(rd, 1.0);
        row_diag = rd;
    }

    const suh_f32 = try gpa.alloc(f32, k_pad);
    defer gpa.free(suh_f32);
    const svh_f32 = try gpa.alloc(f32, n_pad);
    defer gpa.free(svh_f32);
    for (suh_f32, sc.suh) |*d, s| d.* = @floatCast(s);
    for (svh_f32, sc.svh) |*d, s| d.* = @floatCast(s);

    try q.ensureLut(opts.codebook);
    const suh_dev = (try q.ensureDev(&q.suh_buf, k_pad * @sizeOf(f32))).ptr;
    const svh_dev = (try q.ensureDev(&q.svh_buf, n_pad * @sizeOf(f32))).ptr;
    const w_rot_dev = (try q.ensureDev(&q.w_rot_buf, total * @sizeOf(f32))).ptr;
    const w_rot_host = (try q.ensureHostF32(&q.w_rot_host, total))[0..total];
    try q.uploadSliceAsync(suh_dev, suh_f32);
    try q.uploadSliceAsync(svh_dev, svh_f32);
    try q.uploadSliceAsync(w_rot_dev, w_src);
    try cd.launchFwhtRows(&q.pipes, q.stream, w_rot_dev, w_rot_dev, svh_dev, k_pad, n_pad, 2);
    try cd.launchFwhtCols(&q.pipes, q.stream, w_rot_dev, w_rot_dev, suh_dev, k_pad, n_pad, 2);
    try q.downloadSliceAsync(w_rot_host, w_rot_dev);
    try q.stream.synchronize();

    var max_pred_step: usize = 2048;
    for (widths) |h| max_pred_step = @max(max_pred_step, cd.predBytesPerStep(.{ .halves = h }, opts.fast_sram));
    try q.ensurePredWorkspace(64, max_pred_step);
    try cg.probeWidthsSampled(
        gpa,
        &q.gsearch,
        q.driver,
        q.stream,
        &q.pipes,
        q.lut_buf.ptr,
        q.pred_buf.?.ptr,
        w_rot_host,
        row_diag,
        k_pad,
        n_pad,
        64,
        widths,
        opts.codebook,
        opts.fast_sram,
        out_proxy,
        out_snr,
    );
}
