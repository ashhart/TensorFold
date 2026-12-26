//! Reusable PreparedHessian (factor H_rot -> U once across q/k/v or MoE gate/up) and empirical width prober.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const params = @import("params.zig");
const scales = @import("scales.zig");
const scale_opt = @import("scale_opt.zig");
const hessian = @import("hessian.zig");
const hessian_fast = @import("hessian_fast.zig");
const blas_metrics = @import("blas_metrics.zig");
const block_order = @import("block_order.zig");
const md = @import("metal_dispatch.zig");
const mgb = @import("metal_gsearch_batch.zig");
const mp = @import("metal_pass.zig");
const metal_engine = @import("metal_engine.zig");

/// Pre-rotated, pre-factored Hessian handle reusable across multiple projections sharing the same input space.
pub const PreparedHessian = struct {
    k_orig: usize,
    k_pad: usize,
    suh: []f16,
    h_pad_f64: ?[]f64 = null,
    h_f32_buf: ?mtl.Buffer = null,
    u_buf: ?mtl.Buffer = null,
    rw_buf: ?mtl.Buffer = null,
    perm: ?[]usize = null,
    row_diag: ?[]f32 = null,
    damp_used: f64,
    data_free: bool,

    pub fn deinit(self: *PreparedHessian, gpa: std.mem.Allocator) void {
        gpa.free(self.suh);
        if (self.h_pad_f64) |h| gpa.free(h);
        if (self.h_f32_buf) |b| b.deinit();
        if (self.u_buf) |b| b.deinit();
        if (self.rw_buf) |b| b.deinit();
        if (self.perm) |p| gpa.free(p);
        if (self.row_diag) |rd| gpa.free(rd);
        self.* = undefined;
    }
};

/// Prepares a reusable Hessian handle: computes shared suh, rotates H once, and factors U + row weights once.
pub fn prepareHessian(
    q: *metal_engine.Quantizer,
    gpa: std.mem.Allocator,
    h_f64_opt: ?[]const f64,
    h_f32_opt: ?[]const f32,
    k_orig: usize,
    ref_w_kn_opt: ?[]const f32,
    ref_n_orig: usize,
    opts: params.Options,
) !PreparedHessian {
    try params.validateOptions(opts);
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

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const kk = k_pad * k_pad;
    const h_f32_buf = try q.device.buffer(kk * @sizeOf(f32), mtl.ResourceOptions.shared);
    errdefer h_f32_buf.deinit();
    const u_buf = try q.device.buffer(kk * @sizeOf(f32), mtl.ResourceOptions.shared);
    errdefer u_buf.deinit();
    const rw_buf = try q.device.buffer(k_pad * @sizeOf(f32), mtl.ResourceOptions.shared);
    errdefer rw_buf.deinit();
    const rw_slice: ?[]f32 = rw_buf.slice(f32, k_pad);

    var h_pad_f64: ?[]f64 = null;
    errdefer if (h_pad_f64) |hp| gpa.free(hp);
    var perm_owned: ?[]usize = null;
    errdefer if (perm_owned) |p| gpa.free(p);
    const row_diag = try gpa.alloc(f32, k_pad);
    errdefer gpa.free(row_diag);
    var ldl = hessian.LdlResult{ .u = null, .k = k_pad, .damp_used = opts.damp, .data_free = true };
    defer ldl.deinit(gpa);

    if (h_f32_opt != null and k_pad >= 512 and builtin.os.tag == .macos) {
        const h_raw = h_f32_opt.?;
        if (h_raw.len != try std.math.mul(usize, k_orig, k_orig)) return error.InvalidShape;
        const h_dst = h_f32_buf.slice(f32, kk);
        if (k_orig == k_pad) {
            blas_metrics.memcpyF32Parallel(h_dst, h_raw);
        } else {
            @memset(h_dst, 0.0);
            for (0..k_orig) |r| @memcpy(h_dst[r * k_pad ..][0..k_orig], h_raw[r * k_orig ..][0..k_orig]);
            var diag_sum: f64 = 0.0;
            for (0..k_orig) |i| diag_sum += h_raw[i * k_orig + i];
            const d_fill: f32 = @floatCast(if (diag_sum > 0.0) diag_sum / @as(f64, @floatFromInt(k_orig)) else 1.0);
            for (k_orig..k_pad) |i| h_dst[i * k_pad + i] = d_fill;
        }
        const suh_buf = try q.ensureBuf(&q.suh_buf, k_pad * @sizeOf(f32), mtl.ResourceOptions.shared);
        for (suh_buf.slice(f32, k_pad), suh) |*d, s| d.* = @floatCast(s);
        const h_rot_f32 = try q.ensureBuf(&q.h_rot_f32_buf, kk * @sizeOf(f32), mtl.ResourceOptions.shared);
        const cmd = q.queue.commandBuffer();
        const enc = cmd.compute(.serial);
        md.encodeFwhtRows(&q.pipes, enc, h_f32_buf, h_rot_f32, suh_buf, k_pad, k_pad, 1);
        md.encodeFwhtCols(&q.pipes, enc, h_rot_f32, h_rot_f32, suh_buf, k_pad, k_pad, 1);
        enc.end();
        try metal_engine.finishCommandBuffer(cmd);
        var h_for_ldl = h_rot_f32.slice(f32, kk);
        if (opts.block_actorder and k_pad > params.tile_dim) {
            const p = try block_order.computeStripPerm(gpa, null, h_for_ldl, k_pad);
            if (block_order.isNonTrivialPerm(p)) {
                perm_owned = p;
                const hp = try q.ensureBuf(&q.h_perm_buf, kk * @sizeOf(f32), mtl.ResourceOptions.shared);
                block_order.permuteSymmetricStrips(f32, h_for_ldl, hp.slice(f32, kk), p, k_pad);
                h_for_ldl = hp.slice(f32, kk);
            } else gpa.free(p);
        }
        block_order.extractRowDiagWeights(null, h_for_ldl, row_diag, k_pad);
        const work_f32 = try q.ensureBuf(&q.ldl_work_buf, kk * @sizeOf(f32), mtl.ResourceOptions.shared);
        if (hessian_fast.trySolveBlockLdlF32DirectWithWeights(h_for_ldl, work_f32.slice(f32, kk), u_buf.slice(f32, kk), rw_slice, k_pad, opts.damp)) {
            ldl = .{ .u = null, .k = k_pad, .damp_used = opts.damp, .data_free = false };
        } else {
            const h_rot_f64 = try q.ensureBuf(&q.h_rot_buf, kk * @sizeOf(f64), mtl.ResourceOptions.shared);
            const h_rot_s = h_rot_f64.slice(f64, kk);
            for (h_rot_s, h_for_ldl) |*d, v| d.* = v;
            const ldl_work_f64 = try q.ensureBuf(&q.ldl_work_buf, kk * @sizeOf(f64), mtl.ResourceOptions.shared);
            ldl = try hessian.solveBlockLdlWithWorkAndWeights(gpa, h_rot_s, ldl_work_f64.slice(f64, kk), k_pad, opts.damp, u_buf.slice(f32, kk), rw_slice);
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
        blas_metrics.convertF64ToF32Parallel(h_pad, h_f32_buf.slice(f32, kk));
        const h_rot_buf = try q.ensureBuf(&q.h_rot_buf, kk * @sizeOf(f64), mtl.ResourceOptions.shared);
        var h_rot_slice = h_rot_buf.slice(f64, kk);
        blas_metrics.rotateHessianParallel(h_pad, suh, k_pad, h_rot_slice);
        if (opts.block_actorder and k_pad > params.tile_dim) {
            const p = try block_order.computeStripPerm(gpa, h_rot_slice, null, k_pad);
            if (block_order.isNonTrivialPerm(p)) {
                perm_owned = p;
                const hp = try q.ensureBuf(&q.h_perm_buf, kk * @sizeOf(f64), mtl.ResourceOptions.shared);
                block_order.permuteSymmetricStrips(f64, h_rot_slice, hp.slice(f64, kk), p, k_pad);
                h_rot_slice = hp.slice(f64, kk);
            } else gpa.free(p);
        }
        block_order.extractRowDiagWeights(h_rot_slice, null, row_diag, k_pad);
        const work_f32 = try q.ensureBuf(&q.ldl_work_buf, kk * @sizeOf(f32), mtl.ResourceOptions.shared);
        if (hessian_fast.trySolveBlockLdlF32FastWithWeights(h_rot_slice, work_f32.slice(f32, kk), u_buf.slice(f32, kk), rw_slice, k_pad, opts.damp)) {
            ldl = .{ .u = null, .k = k_pad, .damp_used = opts.damp, .data_free = false };
        } else {
            const ldl_work_f64 = try q.ensureBuf(&q.ldl_work_buf, kk * @sizeOf(f64), mtl.ResourceOptions.shared);
            ldl = try hessian.solveBlockLdlWithWorkAndWeights(gpa, h_rot_slice, ldl_work_f64.slice(f64, kk), k_pad, opts.damp, u_buf.slice(f32, kk), rw_slice);
        }
    }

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

/// Quantizes one projection [k_orig, n_orig] reusing a PreparedHessian (zero Hessian rotation or Cholesky).
pub fn quantizeWithPrepared(
    q: *metal_engine.Quantizer,
    gpa: std.mem.Allocator,
    prep: *const PreparedHessian,
    w_kn: []const f32,
    n_orig: usize,
    opts: params.Options,
    w_hat_out: ?[]f32,
) !params.QuantizedLayer {
    try params.validateOptions(opts);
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

    const outer_pool = mtl.objc.Pool.push();
    defer outer_pool.pop();
    const suh_buf = try q.ensureBuf(&q.suh_buf, k_pad * @sizeOf(f32), mtl.ResourceOptions.shared);
    for (suh_buf.slice(f32, k_pad), suh) |*d, s| d.* = @floatCast(s);
    const svh_buf = try q.ensureBuf(&q.svh_buf, n_pad * @sizeOf(f32), mtl.ResourceOptions.shared);
    for (svh_buf.slice(f32, n_pad), svh) |*d, s| d.* = @floatCast(s);
    const w_rot_buf = try q.ensureBuf(&q.w_rot_buf, total * @sizeOf(f32), mtl.ResourceOptions.shared);
    blas_metrics.memcpyF32Parallel(w_rot_buf.slice(f32, total), w_src);

    const ldlq_active = !prep.data_free;
    const cmd = q.queue.commandBuffer();
    const enc = cmd.compute(.serial);
    md.encodeFwhtRows(&q.pipes, enc, w_rot_buf, w_rot_buf, svh_buf, k_pad, n_pad, 2);
    md.encodeFwhtCols(&q.pipes, enc, w_rot_buf, w_rot_buf, suh_buf, k_pad, n_pad, 2);
    enc.end();
    cmd.commit();
    const ldlq_drift: f32 = if (ldlq_active and prep.u_buf != null)
        hessian_fast.computeLdlqDriftFactor(prep.u_buf.?.slice(f32, k_pad * k_pad), k_pad, opts.width)
    else
        1.0;
    try metal_engine.waitCommandBuffer(cmd);

    const q_stride: usize = if (opts.fast_sram) 4096 else @as(usize, 1) << @intCast(16 - @as(u6, params.minStepBits(opts.width)));
    const raw_q_bytes = q_stride >> @intCast(md.predPackShift(opts.width));
    const q_stride_bytes: usize = if (opts.fast_sram and opts.width.halves >= 4 and opts.width.halves <= 10) @max(raw_q_bytes, 2048) else raw_q_bytes;
    const cost_elem = md.costElemBytes(opts.width);
    const tiles_k = k_pad / params.tile_dim;
    const tiles_n = n_pad / params.tile_dim;
    const total_tiles = tiles_k * tiles_n;
    const batch = q.chooseTileBatch(if (ldlq_active) tiles_n else total_tiles, cost_elem, q_stride_bytes, opts);
    const no_dram_cost = opts.fast_sram or md.hasSramExact(opts.width.halves);
    const ws_tiles = q.chooseWorkspaceTiles(batch, q_stride_bytes, opts, no_dram_cost);
    try q.ensureWorkspace(ws_tiles, cost_elem, q_stride_bytes, no_dram_cost);

    const w_hat_buf = try q.ensureBuf(&q.w_hat_buf, total * @sizeOf(f32), mtl.ResourceOptions.shared);
    const trellis_len = total_tiles * opts.width.tileWords();
    const trellis_buf = try q.ensureBuf(&q.trellis_buf, trellis_len * @sizeOf(i16), mtl.ResourceOptions.shared);
    const use_gpu_refit = (prep.h_f32_buf != null) and k_pad > 256 and builtin.os.tag == .macos;

    const pctx: mp.PassCtx = .{
        .w_src = w_src,
        .w_rot_buf = w_rot_buf,
        .w_hat_buf = w_hat_buf,
        .trellis_buf = trellis_buf,
        .suh_buf = suh_buf,
        .svh_buf = svh_buf,
        .u_buf_opt = prep.u_buf,
        .rw_buf_opt = if (ldlq_active and opts.intra_tile_weights) prep.rw_buf else null,
        .h_ref_f32_opt = if (use_gpu_refit) prep.h_f32_buf else null,
        .perm = if (ldlq_active) prep.perm else null,
        .row_diag = prep.row_diag,
        .suh = suh,
        .svh = svh,
        .k_pad = k_pad,
        .n_pad = n_pad,
        .k_orig = k_orig,
        .n_orig = n_orig,
        .q_stride = q_stride,
        .batch = batch,
        .ldlq_active = ldlq_active,
        .ldlq_drift = ldlq_drift,
        .use_gpu_refit = use_gpu_refit,
        .allow_suh_refit = false, // Preserve byte-identical shared suh for inference encodeRotateShared.
        .need_w_hat = w_hat_out != null,
        .h_pad_slice = prep.h_pad_f64,
        .opts = opts,
    };
    const trellis = try gpa.alloc(i16, trellis_len);
    errdefer gpa.free(trellis);
    var metrics = try mp.runQuantPass(q, gpa, pctx, trellis);

    if (opts.refine_pass and opts.refit_svh and metrics.proxy_err > 1.0e-12) {
        const svh_best = try gpa.dupe(f16, svh);
        defer gpa.free(svh_best);
        const trel_cand = try gpa.alloc(i16, trellis_len);
        defer gpa.free(trel_cand);
        var hat_best: ?[]f32 = null;
        defer if (hat_best) |hb| gpa.free(hb);
        if (w_hat_out != null) hat_best = try gpa.dupe(f32, w_hat_buf.slice(f32, total));
        for (svh_buf.slice(f32, n_pad), svh) |*d, s| d.* = @floatCast(s);
        blas_metrics.memcpyF32Parallel(w_rot_buf.slice(f32, total), w_src);
        const rcmd = q.queue.commandBuffer();
        const renc = rcmd.compute(.serial);
        md.encodeFwhtRows(&q.pipes, renc, w_rot_buf, w_rot_buf, svh_buf, k_pad, n_pad, 2);
        md.encodeFwhtCols(&q.pipes, renc, w_rot_buf, w_rot_buf, suh_buf, k_pad, n_pad, 2);
        renc.end();
        try metal_engine.finishCommandBuffer(rcmd);
        const m2 = try mp.runQuantPass(q, gpa, pctx, trel_cand);
        if (std.math.isFinite(m2.proxy_err) and m2.proxy_err < metrics.proxy_err) {
            metrics = m2;
            @memcpy(trellis, trel_cand);
        } else {
            @memcpy(svh, svh_best);
            if (hat_best) |hb| blas_metrics.memcpyF32Parallel(w_hat_buf.slice(f32, total), hb);
        }
    }

    const w_hat_slice = w_hat_buf.slice(f32, total);
    if (w_hat_out) |dst| {
        if (n_orig == n_pad) {
            blas_metrics.memcpyF32Parallel(dst, w_hat_slice[0 .. k_orig * n_orig]);
        } else {
            for (0..k_orig) |r| @memcpy(dst[r * n_orig ..][0..n_orig], w_hat_slice[r * n_pad ..][0..n_orig]);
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

/// Fast empirical distortion prober: measures sampled-tile proxy_err and snr_db across candidate widths in ms.
pub fn probeDistortion(
    q: *metal_engine.Quantizer,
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

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const suh_buf = try q.ensureBuf(&q.suh_buf, k_pad * @sizeOf(f32), mtl.ResourceOptions.shared);
    for (suh_buf.slice(f32, k_pad), sc.suh) |*d, s| d.* = @floatCast(s);
    const svh_buf = try q.ensureBuf(&q.svh_buf, n_pad * @sizeOf(f32), mtl.ResourceOptions.shared);
    for (svh_buf.slice(f32, n_pad), sc.svh) |*d, s| d.* = @floatCast(s);
    const w_rot_buf = try q.ensureBuf(&q.w_rot_buf, total * @sizeOf(f32), mtl.ResourceOptions.shared);
    blas_metrics.memcpyF32Parallel(w_rot_buf.slice(f32, total), w_src);
    {
        const cmd = q.queue.commandBuffer();
        const enc = cmd.compute(.serial);
        md.encodeFwhtRows(&q.pipes, enc, w_rot_buf, w_rot_buf, svh_buf, k_pad, n_pad, 2);
        md.encodeFwhtCols(&q.pipes, enc, w_rot_buf, w_rot_buf, suh_buf, k_pad, n_pad, 2);
        enc.end();
        try metal_engine.finishCommandBuffer(cmd);
    }

    var max_q_bytes: usize = 2048;
    var need_dram_cost = false;
    var max_cost_elem: usize = 2;
    for (widths) |h| {
        const w: params.Width = .{ .halves = h };
        const qs: usize = if (opts.fast_sram) 4096 else @as(usize, 1) << @intCast(16 - @as(u6, params.minStepBits(w)));
        const qb = qs >> @intCast(md.predPackShift(w));
        max_q_bytes = @max(max_q_bytes, qb);
        if (!opts.fast_sram and !md.hasSramExact(h)) need_dram_cost = true;
        max_cost_elem = @max(max_cost_elem, md.costElemBytes(w));
    }
    try q.ensureWorkspace(64, max_cost_elem, max_q_bytes, !need_dram_cost);
    try mgb.probeWidthsSampled(
        &q.gsearch,
        q.device,
        q.queue,
        &q.pipes,
        q.lut_buf,
        q.cost_a_buf,
        q.cost_b_buf,
        q.pred_buf.?,
        w_rot_buf.slice(f32, total),
        row_diag,
        null,
        k_pad,
        n_pad,
        64,
        widths,
        opts.codebook,
        opts.fast_sram,
        q.wide_gpu,
        out_proxy,
        out_snr,
    );
}
