//! Concurrent multi-expert Metal batch quantizer saturating wide GPUs across independent MoE experts.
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
const mp = @import("metal_pass.zig");
const metal_engine = @import("metal_engine.zig");
const metal_prepared = @import("metal_prepared.zig");
const bp = @import("metal_batch_pass.zig");
const max_chunk = bp.max_chunk;
const runParallel = bp.runParallel;
const BatchBufs = bp.BatchBufs;
const runBatchPass = bp.runBatchPass;

pub fn quantizeBatchWithPrepared(
    q: *metal_engine.Quantizer,
    gpa: std.mem.Allocator,
    prep: *const metal_prepared.PreparedHessian,
    weights_kn: []const []const f32,
    n_orig: usize,
    opts: params.Options,
    w_hats_out: ?[]const ?[]f32,
) ![]params.QuantizedLayer {
    return quantizeBatchImpl(q, gpa, weights_kn, null, prep, prep.k_orig, n_orig, opts, w_hats_out);
}

/// Quantizes `weights_kn.len` homogeneous [k_orig, n_orig] matrices with per-expert FP32 Hessians concurrently.
pub fn quantizeBatchWithHessians(
    q: *metal_engine.Quantizer,
    gpa: std.mem.Allocator,
    weights_kn: []const []const f32,
    hessians_f32: ?[]const []const f32,
    k_orig: usize,
    n_orig: usize,
    opts: params.Options,
    w_hats_out: ?[]const ?[]f32,
) ![]params.QuantizedLayer {
    return quantizeBatchImpl(q, gpa, weights_kn, hessians_f32, null, k_orig, n_orig, opts, w_hats_out);
}

fn quantizeBatchImpl(
    q: *metal_engine.Quantizer,
    gpa: std.mem.Allocator,
    weights_kn: []const []const f32,
    hessians_f32: ?[]const []const f32,
    shared_prep: ?*const metal_prepared.PreparedHessian,
    k_orig: usize,
    n_orig: usize,
    opts: params.Options,
    w_hats_out: ?[]const ?[]f32,
) ![]params.QuantizedLayer {
    try params.validateOptions(opts);
    const count = weights_kn.len;
    if (count == 0) return try gpa.alloc(params.QuantizedLayer, 0);
    if (hessians_f32) |hs| if (hs.len != count) return error.InvalidShape;
    if (w_hats_out) |whs| if (whs.len != count) return error.InvalidShape;

    const results = try gpa.alloc(params.QuantizedLayer, count);
    var built: usize = 0;
    errdefer {
        for (results[0..built]) |*r| r.deinit(gpa);
        gpa.free(results);
    }

    // Fall back cleanly to single-layer path only for tiny batches, non-macOS, or 1.0/1.5 bpw DRAM-cost widths.
    const k_pad = try params.pad128(k_orig);
    const n_pad = try params.pad128(n_orig);
    const no_dram_cost = opts.fast_sram or md.hasSramExact(opts.width.halves);
    if (count == 1 or builtin.os.tag != .macos or !no_dram_cost or (shared_prep == null and k_pad < 512)) {
        for (0..count) |i| {
            var o_i = opts;
            o_i.seed = opts.seed ^ @as(u64, i);
            const wh_opt = if (w_hats_out) |whs| whs[i] else null;
            if (shared_prep) |prep| {
                results[i] = try metal_prepared.quantizeWithPrepared(q, gpa, prep, weights_kn[i], n_orig, o_i, wh_opt);
            } else {
                const h_opt = if (hessians_f32) |hs| hs[i] else null;
                results[i] = try q.quantizeLayerWithDeqF32(gpa, weights_kn[i], k_orig, n_orig, h_opt, o_i, wh_opt);
            }
            built += 1;
        }
        return results;
    }

    const tiles_k = k_pad / params.tile_dim;
    const tiles_n = n_pad / params.tile_dim;
    const total_tiles = tiles_k * tiles_n;
    const q_stride: usize = if (opts.fast_sram) 4096 else @as(usize, 1) << @intCast(16 - @as(u6, params.minStepBits(opts.width)));
    const raw_q_bytes = q_stride >> @intCast(md.predPackShift(opts.width));
    const q_stride_bytes: usize = if (opts.fast_sram and opts.width.halves >= 4 and opts.width.halves <= 10) @max(raw_q_bytes, 2048) else raw_q_bytes;
    const pred_per_exp = tiles_n * 256 * q_stride_bytes;
    const mib: usize = if (opts.workspace_mib > 0) opts.workspace_mib else q.default_workspace_mib;
    const budget_bytes = @max(mib, 64) * 1024 * 1024;
    const chunk_b = std.math.clamp(budget_bytes / @max(pred_per_exp, 1), 1, @min(count, max_chunk));

    var base: usize = 0;
    while (base < count) : (base += chunk_b) {
        const cb = @min(chunk_b, count - base);
        try quantizeChunk(
            q,
            gpa,
            weights_kn[base..][0..cb],
            if (hessians_f32) |hs| hs[base..][0..cb] else null,
            shared_prep,
            if (w_hats_out) |whs| whs[base..][0..cb] else null,
            k_orig,
            n_orig,
            k_pad,
            n_pad,
            total_tiles,
            q_stride,
            q_stride_bytes,
            budget_bytes,
            opts,
            base,
            results[base..][0..cb],
            &built,
        );
    }
    return results;
}

fn quantizeChunk(
    q: *metal_engine.Quantizer,
    gpa: std.mem.Allocator,
    w_chunk: []const []const f32,
    h_chunk: ?[]const []const f32,
    shared_prep: ?*const metal_prepared.PreparedHessian,
    wh_chunk: ?[]const ?[]f32,
    k_orig: usize,
    n_orig: usize,
    k_pad: usize,
    n_pad: usize,
    total_tiles: usize,
    q_stride: usize,
    q_stride_bytes: usize,
    budget_bytes: usize,
    opts: params.Options,
    base_idx: usize,
    out_layers: []params.QuantizedLayer,
    built: *usize,
) !void {
    const cb = w_chunk.len;
    const total = k_pad * n_pad;
    const kk = k_pad * k_pad;
    const tiles_k = k_pad / params.tile_dim;
    const tiles_n = n_pad / params.tile_dim;
    const trel_len = total_tiles * opts.width.tileWords();
    const n_groups = n_pad / params.hadamard_dim;
    const has_distinct_h = h_chunk != null;
    const has_shared_h = if (shared_prep) |p| !p.data_free and p.u_buf != null else false;
    const has_any_h = has_distinct_h or has_shared_h;

    var suh_list: [max_chunk][]f16 = undefined;
    var svh_list: [max_chunk][]f16 = undefined;
    var suh_orig_list: [max_chunk]?[]f16 = @splat(null);
    var padded_list: [max_chunk]?[]f32 = @splat(null);
    var w_srcs: [max_chunk][]const f32 = undefined;
    var perm_list: [max_chunk]?[]usize = @splat(null);
    var perm_views: [max_chunk]?[]const usize = @splat(null);
    var rdiag_list: [max_chunk]?[]f32 = @splat(null);
    var rdiag_views: [max_chunk]?[]const f32 = @splat(null);
    var ldl_ok: [max_chunk]bool = @splat(false);
    var ldlq_drifts: [max_chunk]f32 = @splat(1.0);
    var damp_used: [max_chunk]f64 = @splat(opts.damp);
    var need_w_hat: [max_chunk]bool = @splat(false);
    var scales_built: usize = 0;
    var moved: usize = 0;
    defer {
        for (0..cb) |e| {
            if (suh_orig_list[e]) |s| gpa.free(s);
            if (padded_list[e]) |p| gpa.free(p);
            if (perm_list[e]) |p| gpa.free(p);
            if (rdiag_list[e]) |rd| gpa.free(rd);
        }
    }
    errdefer {
        for (moved..scales_built) |e| {
            gpa.free(suh_list[e]);
            gpa.free(svh_list[e]);
        }
    }

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const pred_per_exp = tiles_n * 256 * q_stride_bytes;
    const sg_per_exp = tiles_n * 64 * @sizeOf(f32);
    const perm_stride_u32 = std.mem.alignForward(usize, tiles_k, 64);
    const g_stride_f32 = std.mem.alignForward(usize, n_groups, 64);
    const ratio_stride_f32 = std.mem.alignForward(usize, @max(k_pad, n_pad), 64);

    const bufs: BatchBufs = .{
        .suh_buf = try q.ensureBuf(&q.suh_buf, cb * k_pad * @sizeOf(f32), mtl.ResourceOptions.shared),
        .svh_buf = try q.ensureBuf(&q.svh_buf, cb * n_pad * @sizeOf(f32), mtl.ResourceOptions.shared),
        .w_rot_buf = try q.ensureBuf(&q.w_rot_buf, cb * total * @sizeOf(f32), mtl.ResourceOptions.shared),
        .w_hat_buf = try q.ensureBuf(&q.w_hat_buf, cb * total * @sizeOf(f32), mtl.ResourceOptions.shared),
        .t_buf = try q.ensureBuf(&q.t_buf, cb * total * @sizeOf(f32), mtl.ResourceOptions.shared),
        .trel_buf = try q.ensureBuf(&q.trellis_buf, cb * trel_len * @sizeOf(i16), mtl.ResourceOptions.shared),
        .pred_buf = try q.ensureBuf(&q.pred_buf, cb * pred_per_exp, mtl.ResourceOptions.private),
        .sg_scratch_buf = try q.ensureBuf(&q.sg_scratch_buf, cb * sg_per_exp, mtl.ResourceOptions.private),
        .h_f32_buf = if (has_distinct_h) try q.ensureBuf(&q.h_f32_buf, cb * kk * @sizeOf(f32), mtl.ResourceOptions.shared) else if (shared_prep) |p| p.h_f32_buf else null,
        .u_buf = if (has_distinct_h) try q.ensureBuf(&q.u_buf, cb * kk * @sizeOf(f32), mtl.ResourceOptions.shared) else if (shared_prep) |p| p.u_buf else null,
        .hw_buf = if (has_any_h) try q.ensureBuf(&q.hw_buf, cb * total * @sizeOf(f32), mtl.ResourceOptions.shared) else null,
        .rw_buf = if (has_distinct_h and opts.intra_tile_weights) try q.ensureBuf(&q.row_weights_buf, cb * k_pad * @sizeOf(f32), mtl.ResourceOptions.shared) else if (has_shared_h and opts.intra_tile_weights) shared_prep.?.rw_buf else null,
        .perm_u32_buf = try q.ensureBuf(&q.perm_u32_buf, cb * perm_stride_u32 * @sizeOf(u32), mtl.ResourceOptions.shared),
        .g_scales_buf = try q.ensureBuf(&q.g_scales_buf, cb * g_stride_f32 * @sizeOf(f32), mtl.ResourceOptions.shared),
        .refit_stats_buf = try q.ensureBuf(&q.refit_stats_buf, cb * 6 * n_pad * @sizeOf(f32), mtl.ResourceOptions.shared),
        .ratios_buf = try q.ensureBuf(&q.ratios_buf, cb * ratio_stride_f32 * @sizeOf(f32), mtl.ResourceOptions.shared),
        .pred_per_exp = pred_per_exp,
        .sg_per_exp = sg_per_exp,
        .perm_stride_u32 = perm_stride_u32,
        .g_stride_f32 = g_stride_f32,
        .ratio_stride_f32 = ratio_stride_f32,
    };
    const h_rot_buf = if (has_distinct_h) try q.ensureBuf(&q.h_rot_f32_buf, cb * kk * @sizeOf(f32), mtl.ResourceOptions.shared) else null;
    const work_buf = if (has_distinct_h) try q.ensureBuf(&q.ldl_work_buf, cb * kk * @sizeOf(f32), mtl.ResourceOptions.shared) else null;
    const h_perm_buf = if (has_distinct_h and opts.block_actorder) try q.ensureBuf(&q.h_perm_buf, cb * kk * @sizeOf(f32), mtl.ResourceOptions.shared) else null;

    // Stage 1: prepare doubly-balanced scales and upload W / H slices (parallel upload).
    for (0..cb) |e| {
        if (wh_chunk) |whc| if (whc[e] != null) {
            need_w_hat[e] = true;
        };
        const w_in = w_chunk[e];
        if (k_orig == k_pad and n_orig == n_pad) {
            if (w_in.len != total) return error.InvalidShape;
            w_srcs[e] = w_in;
        } else {
            const p = try params.padMatrix(gpa, w_in, k_orig, n_orig);
            padded_list[e] = p.data;
            w_srcs[e] = p.data;
        }
        if (shared_prep) |prep| {
            const suh_e = try gpa.dupe(f16, prep.suh);
            errdefer gpa.free(suh_e);
            const svh_e = try scale_opt.computeSvhForFixedSuh(gpa, w_srcs[e], suh_e, k_pad, n_pad, n_orig, opts.codebook, opts.out_scales, opts.out_sens, opts.svh_gamma, opts.seed ^ @as(u64, base_idx + e));
            suh_list[e] = suh_e;
            svh_list[e] = svh_e;
            scales_built += 1;
            ldl_ok[e] = !prep.data_free;
            damp_used[e] = prep.damp_used;
            perm_views[e] = prep.perm;
            rdiag_views[e] = prep.row_diag;
        } else {
            const hd_opt: ?[]f64 = if (opts.suh_alpha > 0.0 and h_chunk != null)
                try scale_opt.extractDiagF64(gpa, null, h_chunk.?[e], k_orig)
            else
                null;
            defer if (hd_opt) |hd| gpa.free(hd);
            const sc = try scale_opt.computeDoublyBalancedScalesWeighted(gpa, w_srcs[e], k_pad, n_pad, k_orig, n_orig, opts.codebook, opts.out_scales, hd_opt, opts.suh_alpha, opts.out_sens, opts.svh_gamma, opts.seed ^ @as(u64, base_idx + e));
            suh_list[e] = sc.suh;
            svh_list[e] = sc.svh;
            scales_built += 1;
        }
        if (opts.refine_pass and opts.refit_svh) {
            suh_orig_list[e] = try gpa.dupe(f16, suh_list[e]);
        }
        if (h_chunk) |hc| {
            if (hc[e].len != k_orig * k_orig) return error.InvalidShape;
        }
    }

    const UploadCtx = struct {
        suh_list: []const []f16,
        svh_list: []const []f16,
        suh_dst: []f32,
        svh_dst: []f32,
        w_srcs: []const []const f32,
        w_dst: []f32,
        h_chunk: ?[]const []const f32,
        h_dst: ?[]f32,
        k_orig: usize,
        k_pad: usize,
        n_pad: usize,
        total: usize,
        kk: usize,
    };
    runParallel(cb, UploadCtx{
        .suh_list = suh_list[0..cb],
        .svh_list = svh_list[0..cb],
        .suh_dst = bufs.suh_buf.slice(f32, cb * k_pad),
        .svh_dst = bufs.svh_buf.slice(f32, cb * n_pad),
        .w_srcs = w_srcs[0..cb],
        .w_dst = bufs.w_rot_buf.slice(f32, cb * total),
        .h_chunk = h_chunk,
        .h_dst = if (has_distinct_h) bufs.h_f32_buf.?.slice(f32, cb * kk) else null,
        .k_orig = k_orig,
        .k_pad = k_pad,
        .n_pad = n_pad,
        .total = total,
        .kk = kk,
    }, struct {
        fn run(c: UploadCtx, e: usize) void {
            for (c.suh_dst[e * c.k_pad ..][0..c.k_pad], c.suh_list[e]) |*d, s| d.* = @floatCast(s);
            for (c.svh_dst[e * c.n_pad ..][0..c.n_pad], c.svh_list[e]) |*d, s| d.* = @floatCast(s);
            @memcpy(c.w_dst[e * c.total ..][0..c.total], c.w_srcs[e]);
            if (c.h_chunk) |hc| {
                const h_raw = hc[e];
                const h_dst = c.h_dst.?[e * c.kk ..][0..c.kk];
                if (c.k_orig == c.k_pad) {
                    @memcpy(h_dst, h_raw);
                } else {
                    @memset(h_dst, 0.0);
                    for (0..c.k_orig) |r| @memcpy(h_dst[r * c.k_pad ..][0..c.k_orig], h_raw[r * c.k_orig ..][0..c.k_orig]);
                    var ds: f64 = 0.0;
                    for (0..c.k_orig) |i| ds += h_raw[i * c.k_orig + i];
                    const df: f32 = @floatCast(if (ds > 0.0) ds / @as(f64, @floatFromInt(c.k_orig)) else 1.0);
                    for (c.k_orig..c.k_pad) |i| h_dst[i * c.k_pad + i] = df;
                }
            }
        }
    }.run);

    // Stage 2 & 3: GPU FWHT(H), then overlap GPU FWHT(W) with parallel CPU 16-row strip actorder + Cholesky.
    if (has_distinct_h) {
        {
            const cmd_h = q.queue.commandBuffer();
            const enc_h = cmd_h.compute(.concurrent);
            for (0..cb) |e| {
                const h_off = e * kk * @sizeOf(f32);
                const su_off = e * k_pad * @sizeOf(f32);
                md.encodeFwhtRowsAt(&q.pipes, enc_h, .{ .buf = bufs.h_f32_buf.?, .off = h_off }, .{ .buf = h_rot_buf.?, .off = h_off }, .{ .buf = bufs.suh_buf, .off = su_off }, k_pad, k_pad, 1);
            }
            enc_h.barrier();
            for (0..cb) |e| {
                const h_off = e * kk * @sizeOf(f32);
                const su_off = e * k_pad * @sizeOf(f32);
                md.encodeFwhtColsAt(&q.pipes, enc_h, .{ .buf = h_rot_buf.?, .off = h_off }, .{ .buf = h_rot_buf.?, .off = h_off }, .{ .buf = bufs.suh_buf, .off = su_off }, k_pad, k_pad, 1);
            }
            enc_h.end();
            try metal_engine.finishCommandBuffer(cmd_h);
        }

        // Launch GPU FWHT(W) asynchronously while CPU runs strip actorder + Cholesky + LDLQ drift.
        const cmd_w = q.queue.commandBuffer();
        const enc_w = cmd_w.compute(.concurrent);
        for (0..cb) |e| {
            const w_off = e * total * @sizeOf(f32);
            const sv_off = e * n_pad * @sizeOf(f32);
            md.encodeFwhtRowsAt(&q.pipes, enc_w, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.svh_buf, .off = sv_off }, k_pad, n_pad, 2);
        }
        enc_w.barrier();
        for (0..cb) |e| {
            const w_off = e * total * @sizeOf(f32);
            const su_off = e * k_pad * @sizeOf(f32);
            md.encodeFwhtColsAt(&q.pipes, enc_w, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.suh_buf, .off = su_off }, k_pad, n_pad, 2);
        }
        enc_w.end();
        cmd_w.commit();
        var cmd_w_done = false;
        errdefer if (!cmd_w_done) cmd_w.wait();

        for (0..cb) |e| {
            rdiag_list[e] = try gpa.alloc(f32, k_pad);
            rdiag_views[e] = rdiag_list[e];
            if (opts.block_actorder and k_pad > params.tile_dim) {
                const hr = h_rot_buf.?.slice(f32, cb * kk)[e * kk ..][0..kk];
                const p = try block_order.computeStripPerm(gpa, null, hr, k_pad);
                if (block_order.isNonTrivialPerm(p)) {
                    perm_list[e] = p;
                    perm_views[e] = p;
                } else gpa.free(p);
            }
        }
        const LdlCtx = struct {
            h_rot: []const f32,
            h_perm: ?[]f32,
            work: []f32,
            u_all: []f32,
            rw_all: ?[]f32,
            perms: []const ?[]usize,
            rdiags: []const ?[]f32,
            ok: []bool,
            drifts: []f32,
            k_pad: usize,
            kk: usize,
            damp: f64,
            width: params.Width,
        };
        runParallel(cb, LdlCtx{
            .h_rot = h_rot_buf.?.slice(f32, cb * kk),
            .h_perm = if (h_perm_buf) |b| b.slice(f32, cb * kk) else null,
            .work = work_buf.?.slice(f32, cb * kk),
            .u_all = bufs.u_buf.?.slice(f32, cb * kk),
            .rw_all = if (bufs.rw_buf) |b| b.slice(f32, cb * k_pad) else null,
            .perms = perm_list[0..cb],
            .rdiags = rdiag_list[0..cb],
            .ok = ldl_ok[0..cb],
            .drifts = ldlq_drifts[0..cb],
            .k_pad = k_pad,
            .kk = kk,
            .damp = opts.damp,
            .width = opts.width,
        }, struct {
            fn run(c: LdlCtx, e: usize) void {
                var h_in = c.h_rot[e * c.kk ..][0..c.kk];
                if (c.perms[e]) |p| {
                    const dst = c.h_perm.?[e * c.kk ..][0..c.kk];
                    block_order.permuteSymmetricStrips(f32, h_in, dst, p, c.k_pad);
                    h_in = dst;
                }
                block_order.extractRowDiagWeights(null, h_in, c.rdiags[e].?, c.k_pad);
                const rws = if (c.rw_all) |ra| ra[e * c.k_pad ..][0..c.k_pad] else null;
                const u_e = c.u_all[e * c.kk ..][0..c.kk];
                c.ok[e] = hessian_fast.trySolveBlockLdlF32DirectWithWeights(h_in, c.work[e * c.kk ..][0..c.kk], u_e, rws, c.k_pad, c.damp);
                if (c.ok[e]) c.drifts[e] = hessian_fast.computeLdlqDriftFactor(u_e, c.k_pad, c.width);
            }
        }.run);
        for (0..cb) |e| {
            if (ldl_ok[e]) continue;
            var h_in = h_rot_buf.?.slice(f32, cb * kk)[e * kk ..][0..kk];
            if (perm_list[e] != null) h_in = h_perm_buf.?.slice(f32, cb * kk)[e * kk ..][0..kk];
            const hf64 = try gpa.alloc(f64, kk);
            defer gpa.free(hf64);
            const wf64 = try gpa.alloc(f64, kk);
            defer gpa.free(wf64);
            for (hf64, h_in) |*d, v| d.* = v;
            const rws = if (bufs.rw_buf) |b| b.slice(f32, cb * k_pad)[e * k_pad ..][0..k_pad] else null;
            const u_e = bufs.u_buf.?.slice(f32, cb * kk)[e * kk ..][0..kk];
            var res = try hessian.solveBlockLdlWithWorkAndWeights(gpa, hf64, wf64, k_pad, opts.damp, u_e, rws);
            defer res.deinit(gpa);
            ldl_ok[e] = !res.data_free;
            damp_used[e] = res.damp_used;
            if (ldl_ok[e]) ldlq_drifts[e] = hessian_fast.computeLdlqDriftFactor(u_e, k_pad, opts.width);
        }
        cmd_w_done = true;
        try metal_engine.waitCommandBuffer(cmd_w);
    } else {
        const cmd_w = q.queue.commandBuffer();
        const enc_w = cmd_w.compute(.concurrent);
        for (0..cb) |e| {
            const w_off = e * total * @sizeOf(f32);
            const sv_off = e * n_pad * @sizeOf(f32);
            md.encodeFwhtRowsAt(&q.pipes, enc_w, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.svh_buf, .off = sv_off }, k_pad, n_pad, 2);
        }
        enc_w.barrier();
        for (0..cb) |e| {
            const w_off = e * total * @sizeOf(f32);
            const su_off = e * k_pad * @sizeOf(f32);
            md.encodeFwhtColsAt(&q.pipes, enc_w, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.suh_buf, .off = su_off }, k_pad, n_pad, 2);
        }
        enc_w.end();
        cmd_w.commit();
        if (has_shared_h) {
            const d = hessian_fast.computeLdlqDriftFactor(shared_prep.?.u_buf.?.slice(f32, kk), k_pad, opts.width);
            @memset(ldlq_drifts[0..cb], d);
        }
        try metal_engine.waitCommandBuffer(cmd_w);
    }

    var trel_out_list: [max_chunk][]i16 = undefined;
    var trels_built: usize = 0;
    errdefer for (moved..trels_built) |e| gpa.free(trel_out_list[e]);
    for (0..cb) |e| {
        trel_out_list[e] = try gpa.alloc(i16, trel_len);
        trels_built += 1;
    }

    var met_list: [max_chunk]scales.ErrorMetrics = undefined;
    const pass_cfg: bp.BatchPassCfg = .{
        .bufs = bufs,
        .w_srcs = w_srcs[0..cb],
        .suh_list = suh_list[0..cb],
        .svh_list = svh_list[0..cb],
        .perms = perm_views[0..cb],
        .rdiags = rdiag_views[0..cb],
        .ldl_ok = ldl_ok[0..cb],
        .ldlq_drifts = ldlq_drifts[0..cb],
        .cb = cb,
        .k_orig = k_orig,
        .n_orig = n_orig,
        .k_pad = k_pad,
        .n_pad = n_pad,
        .q_stride = q_stride,
        .budget_bytes = budget_bytes,
        .has_distinct_h = has_distinct_h,
        .has_any_h = has_any_h,
        .allow_suh_refit = shared_prep == null,
        .need_w_hat = need_w_hat[0..cb],
        .opts = opts,
    };
    try runBatchPass(q, gpa, pass_cfg, trel_out_list[0..cb], met_list[0..cb]);

    // Optional batched monotonic 2nd pass across all cb experts simultaneously.
    if (opts.refine_pass and opts.refit_svh) {
        var suh_best: [max_chunk][]f16 = undefined;
        var svh_best: [max_chunk][]f16 = undefined;
        var trel_cand: [max_chunk][]i16 = undefined;
        var hat_best: [max_chunk]?[]f32 = @splat(null);
        var snap_built: usize = 0;
        defer {
            for (0..snap_built) |e| {
                gpa.free(suh_best[e]);
                gpa.free(svh_best[e]);
                gpa.free(trel_cand[e]);
                if (hat_best[e]) |hb| gpa.free(hb);
            }
        }
        const wh_all = bufs.w_hat_buf.slice(f32, cb * total);
        for (0..cb) |e| {
            suh_best[e] = try gpa.dupe(f16, suh_list[e]);
            errdefer gpa.free(suh_best[e]);
            svh_best[e] = try gpa.dupe(f16, svh_list[e]);
            errdefer gpa.free(svh_best[e]);
            trel_cand[e] = try gpa.alloc(i16, trel_len);
            errdefer gpa.free(trel_cand[e]);
            if (need_w_hat[e]) hat_best[e] = try gpa.dupe(f32, wh_all[e * total ..][0..total]);
            snap_built += 1;

            @memcpy(suh_list[e], suh_orig_list[e].?);
            for (bufs.suh_buf.slice(f32, cb * k_pad)[e * k_pad ..][0..k_pad], suh_list[e]) |*d, s| d.* = @floatCast(s);
            for (bufs.svh_buf.slice(f32, cb * n_pad)[e * n_pad ..][0..n_pad], svh_list[e]) |*d, s| d.* = @floatCast(s);
            @memcpy(bufs.w_rot_buf.slice(f32, cb * total)[e * total ..][0..total], w_srcs[e]);
        }

        const rcmd = q.queue.commandBuffer();
        const renc = rcmd.compute(.concurrent);
        for (0..cb) |e| {
            const w_off = e * total * @sizeOf(f32);
            const sv_off = e * n_pad * @sizeOf(f32);
            md.encodeFwhtRowsAt(&q.pipes, renc, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.svh_buf, .off = sv_off }, k_pad, n_pad, 2);
        }
        renc.barrier();
        for (0..cb) |e| {
            const w_off = e * total * @sizeOf(f32);
            const su_off = e * k_pad * @sizeOf(f32);
            md.encodeFwhtColsAt(&q.pipes, renc, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.suh_buf, .off = su_off }, k_pad, n_pad, 2);
        }
        renc.end();
        try metal_engine.finishCommandBuffer(rcmd);

        var met2: [max_chunk]scales.ErrorMetrics = undefined;
        try runBatchPass(q, gpa, pass_cfg, trel_cand[0..cb], met2[0..cb]);
        for (0..cb) |e| {
            if (std.math.isFinite(met2[e].proxy_err) and met2[e].proxy_err < met_list[e].proxy_err) {
                met_list[e] = met2[e];
                @memcpy(trel_out_list[e], trel_cand[e]);
            } else {
                @memcpy(suh_list[e], suh_best[e]);
                @memcpy(svh_list[e], svh_best[e]);
                if (hat_best[e]) |hb| @memcpy(wh_all[e * total ..][0..total], hb);
            }
        }
    }

    // Export w_hat_out (if requested) and package QuantizedLayer results.
    const wh_all = bufs.w_hat_buf.slice(f32, cb * total);
    for (0..cb) |e| {
        if (wh_chunk) |whc| if (whc[e]) |dst| {
            const wh_s = wh_all[e * total ..][0..total];
            if (n_orig == n_pad) @memcpy(dst, wh_s[0 .. k_orig * n_orig]) else {
                for (0..k_orig) |r| @memcpy(dst[r * n_orig ..][0..n_orig], wh_s[r * n_pad ..][0..n_orig]);
            }
        };
        out_layers[e] = .{
            .trellis = trel_out_list[e],
            .suh = suh_list[e],
            .svh = svh_list[e],
            .k = k_pad,
            .n = n_pad,
            .width = opts.width,
            .codebook = opts.codebook,
            .stats = .{
                .k_orig = k_orig,
                .n_orig = n_orig,
                .k_pad = k_pad,
                .n_pad = n_pad,
                .rel_err = met_list[e].rel_err,
                .proxy_err = met_list[e].proxy_err,
                .snr_db = met_list[e].snr_db,
                .damp_used = damp_used[e],
                .data_free = !ldl_ok[e],
            },
        };
        moved += 1;
        built.* += 1;
    }
}
