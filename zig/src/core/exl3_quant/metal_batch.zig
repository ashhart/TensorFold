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
const mg = @import("metal_gsearch.zig");
const mp = @import("metal_pass.zig");
const metal_engine = @import("metal_engine.zig");
const metal_prepared = @import("metal_prepared.zig");

const max_chunk: usize = 16;
const min_f16_scale: f64 = 1.0e-4;
const max_f16_scale: f64 = 65000.0;

fn runParallel(n_threads: usize, ctx: anytype, comptime func: fn (@TypeOf(ctx), usize) void) void {
    if (builtin.single_threaded or n_threads <= 1) {
        for (0..n_threads) |i| func(ctx, i);
        return;
    }
    var threads: [max_chunk]std.Thread = undefined;
    var spawned: usize = 0;
    for (1..n_threads) |tid| {
        threads[spawned] = std.Thread.spawn(.{}, func, .{ ctx, tid }) catch {
            for (tid..n_threads) |rem| func(ctx, rem);
            break;
        };
        spawned += 1;
    }
    func(ctx, 0);
    for (threads[0..spawned]) |t| t.join();
}

/// Quantizes `weights_kn.len` homogeneous [k_orig, n_orig] matrices sharing one PreparedHessian concurrently.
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

const BatchBufs = struct {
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

fn runBatchPass(
    q: *metal_engine.Quantizer,
    gpa: std.mem.Allocator,
    bufs: BatchBufs,
    w_srcs: []const []const f32,
    suh_list: [][]f16,
    svh_list: [][]f16,
    perms: []const ?[]const usize,
    rdiags: []const ?[]const f32,
    ldl_ok: []const bool,
    ldlq_drifts: []const f32,
    trel_out_list: [][]i16,
    met_out: []scales.ErrorMetrics,
    cb: usize,
    k_orig: usize,
    n_orig: usize,
    k_pad: usize,
    n_pad: usize,
    q_stride: usize,
    budget_bytes: usize,
    has_distinct_h: bool,
    has_any_h: bool,
    allow_suh_refit: bool,
    need_w_hat: []const bool,
    opts: params.Options,
) !void {
    const total = k_pad * n_pad;
    const kk = k_pad * k_pad;
    const tiles_k = k_pad / params.tile_dim;
    const tiles_n = n_pad / params.tile_dim;
    const trel_len = (tiles_k * tiles_n) * opts.width.tileWords();
    const n_groups = n_pad / params.hadamard_dim;

    // Stage 4a: GPU 16-row strip gather for experts with active strip actorder.
    var any_perm = false;
    const perm_u32_all = bufs.perm_u32_buf.slice(u32, cb * bufs.perm_stride_u32);
    for (0..cb) |e| {
        if (ldl_ok[e]) if (perms[e]) |p| {
            any_perm = true;
            const dst = perm_u32_all[e * bufs.perm_stride_u32 ..][0..tiles_k];
            for (dst, p) |*d, v| d.* = @intCast(v);
        };
    }
    if (any_perm) {
        const cmd = q.queue.commandBuffer();
        const enc = cmd.compute(.concurrent);
        for (0..cb) |e| {
            if (!ldl_ok[e] or perms[e] == null) continue;
            const w_off = e * total * @sizeOf(f32);
            const p_off = e * bufs.perm_stride_u32 * @sizeOf(u32);
            md.encodePermRowsAt(&q.pipes, enc, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.t_buf, .off = w_off }, .{ .buf = bufs.perm_u32_buf, .off = p_off }, k_pad, n_pad, false);
        }
        enc.end();
        const blit = cmd.blit();
        for (0..cb) |e| {
            if (!ldl_ok[e] or perms[e] == null) continue;
            const w_off = e * total * @sizeOf(f32);
            blit.copy(bufs.t_buf, w_off, bufs.w_rot_buf, w_off, total * @sizeOf(f32));
        }
        blit.end();
        try metal_engine.finishCommandBuffer(cmd);
    }

    // Stage 4b: Batched g-scale search across ALL cb experts in 2 GPU command buffers total.
    const n_groups_eff: usize = if (opts.per_group_g) n_groups else 1;
    const batch_gs = try gpa.alloc(f32, cb * n_groups_eff);
    defer gpa.free(batch_gs);
    const rw_all_slice: ?[]const f32 = if (bufs.rw_buf) |rwb|
        rwb.slice(f32, if (has_distinct_h) cb * k_pad else k_pad)
    else
        null;
    try mg.searchOptimalGScaleBatch(
        &q.gsearch,
        q.device,
        q.queue,
        &q.pipes,
        q.lut_buf,
        bufs.pred_buf,
        bufs.w_rot_buf.slice(f32, cb * total),
        rdiags,
        rw_all_slice,
        has_distinct_h,
        ldl_ok,
        ldlq_drifts,
        cb,
        k_pad,
        n_pad,
        q_stride,
        opts,
        q.wide_gpu,
        batch_gs,
    );

    const g_gpu_all = bufs.g_scales_buf.slice(f32, cb * bufs.g_stride_f32);
    const sv_all = bufs.svh_buf.slice(f32, cb * n_pad);
    for (0..cb) |e| {
        const g_gpu = g_gpu_all[e * bufs.g_stride_f32 ..][0..n_groups];
        const sv_s = sv_all[e * n_pad ..][0..n_pad];
        if (opts.per_group_g) {
            mp.applyGroupScalesToSvh(svh_list[e], sv_s, batch_gs[e * n_groups ..][0..n_groups], g_gpu);
        } else {
            const g_best = batch_gs[e];
            const eff_g: f32 = if (std.math.isFinite(g_best) and @abs(g_best - 1.0) > 0.005) g_best else 1.0;
            @memset(g_gpu, eff_g);
            if (eff_g != 1.0) {
                const inv_g: f64 = 1.0 / @as(f64, eff_g);
                for (svh_list[e], sv_s) |*s, *sf| {
                    const cur: f64 = @floatCast(s.*);
                    const mag = std.math.clamp(@abs(cur) * inv_g, min_f16_scale, max_f16_scale);
                    s.* = @floatCast(if (cur < 0.0) -mag else mag);
                    sf.* = @floatCast(s.*);
                }
            }
        }
    }

    // Stage 4c: Apply g_scales, copy w_rot -> t_buf, and compute exact GPU clip stats across all cb experts.
    const clip_u32_all = bufs.ratios_buf.slice(u32, cb * bufs.ratio_stride_f32);
    for (0..cb) |e| @memset(clip_u32_all[e * bufs.ratio_stride_f32 ..][0 .. 2 * n_groups], 0);
    {
        const cmd = q.queue.commandBuffer();
        const enc = cmd.compute(.concurrent);
        for (0..cb) |e| {
            const w_off = e * total * @sizeOf(f32);
            const g_off = e * bufs.g_stride_f32 * @sizeOf(f32);
            const c_off = e * bufs.ratio_stride_f32 * @sizeOf(f32);
            md.encodeScaleGroupsCopyAt(&q.pipes, enc, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.t_buf, .off = w_off }, .{ .buf = bufs.g_scales_buf, .off = g_off }, .{ .buf = bufs.ratios_buf, .off = c_off }, k_pad, n_pad, true, true);
        }
        enc.end();
        try metal_engine.finishCommandBuffer(cmd);
    }

    // Stage 4d: Parallel clip guard ONLY on experts whose GPU clip stats exceeded threshold.
    var any_clip_needed = false;
    var need_clip: [max_chunk]bool = @splat(false);
    for (0..cb) |e| {
        if (scale_opt.clipStatsNeedGuard(clip_u32_all[e * bufs.ratio_stride_f32 ..][0 .. 2 * n_groups], n_groups, opts.codebook)) {
            need_clip[e] = true;
            any_clip_needed = true;
        }
    }
    if (any_clip_needed) {
        const GuardCtx = struct {
            w_rot: []f32,
            t_all: []f32,
            svh: [][]f16,
            sv_f32: []f32,
            need: []const bool,
            k_pad: usize,
            n_pad: usize,
            total: usize,
            codebook: params.Codebook,
        };
        runParallel(cb, GuardCtx{
            .w_rot = bufs.w_rot_buf.slice(f32, cb * total),
            .t_all = bufs.t_buf.slice(f32, cb * total),
            .svh = svh_list,
            .sv_f32 = sv_all,
            .need = need_clip[0..cb],
            .k_pad = k_pad,
            .n_pad = n_pad,
            .total = total,
            .codebook = opts.codebook,
        }, struct {
            fn run(c: GuardCtx, e: usize) void {
                if (!c.need[e]) return;
                const w_s = c.w_rot[e * c.total ..][0..c.total];
                if (scale_opt.guardRotatedClipGroups(w_s, c.svh[e], c.k_pad, c.n_pad, c.codebook)) {
                    for (c.sv_f32[e * c.n_pad ..][0..c.n_pad], c.svh[e]) |*d, s| d.* = @floatCast(s);
                    @memcpy(c.t_all[e * c.total ..][0..c.total], w_s);
                }
            }
        }.run);
    }

    // Stage 5: Double-buffered concurrent GPU LDLQ across all cb experts simultaneously (M5 NAX rank-128 updates).
    const cb_id = md.codebookId(opts.codebook);
    const pshift = md.predPackShift(opts.width);
    const sb_count = tiles_k / 8;
    var sb = sb_count;
    var prev_cmd: ?mtl.CommandBuffer = null;
    while (sb > 0) {
        const cmd = q.queue.commandBuffer();
        const enc = cmd.compute(.concurrent);
        var wave: usize = 0;
        while (sb > 0 and wave < 8) : (wave += 1) {
            sb -= 1;
            const sb_start: u32 = @intCast(sb * 128);
            var s: usize = 8;
            while (s > 0) {
                s -= 1;
                const strip_idx = sb * 8 + s;
                const strip_row: u32 = @intCast(strip_idx * params.tile_dim);
                for (0..cb) |e| {
                    const w_off = e * total * @sizeOf(f32);
                    const tr_off = e * trel_len * @sizeOf(i16);
                    const pr_off = e * bufs.pred_per_exp;
                    const sg_off = e * bufs.sg_per_exp;
                    const rw_off = if (has_distinct_h) e * k_pad * @sizeOf(f32) else 0;
                    const rws: ?md.BufSlice = if (ldl_ok[e] and bufs.rw_buf != null) .{ .buf = bufs.rw_buf.?, .off = rw_off } else null;
                    md.dispatchViterbiAt(&q.pipes, q.lut_buf, null, null, .{ .buf = bufs.pred_buf, .off = pr_off }, .{ .buf = bufs.sg_scratch_buf, .off = sg_off }, rws, enc, .{ .buf = bufs.t_buf, .off = w_off }, .{ .buf = bufs.w_hat_buf, .off = w_off }, .{ .buf = bufs.trel_buf, .off = tr_off }, .{
                        .n = @intCast(n_pad),
                        .strip_row = strip_row,
                        .hat_row = strip_row,
                        .tile_n_start = 0,
                        .batch_tiles = @intCast(tiles_n),
                        .halves = opts.width.halves,
                        .q_stride = @intCast(q_stride),
                        .trellis_base = @intCast(strip_idx * tiles_n),
                        .write_deq = 1,
                        .codebook = cb_id,
                        .pred_pack_shift = pshift,
                    }, opts.fast_sram, q.wide_gpu, @intCast(cb * tiles_n));
                }
                enc.barrier();
                if (s > 0) {
                    var any_u = false;
                    for (0..cb) |e| {
                        if (!ldl_ok[e]) continue;
                        any_u = true;
                        const w_off = e * total * @sizeOf(f32);
                        const u_off = if (has_distinct_h) e * kk * @sizeOf(f32) else 0;
                        md.encodeLdlqUpdateAt(&q.pipes, enc, .{ .buf = bufs.t_buf, .off = w_off }, .{ .buf = bufs.u_buf.?, .off = u_off }, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.w_hat_buf, .off = w_off }, k_pad, n_pad, strip_row, sb_start);
                    }
                    if (any_u) enc.barrier();
                }
            }
            if (sb > 0) {
                var any_u = false;
                for (0..cb) |e| {
                    if (!ldl_ok[e]) continue;
                    any_u = true;
                    const w_off = e * total * @sizeOf(f32);
                    const u_off = if (has_distinct_h) e * kk * @sizeOf(f32) else 0;
                    md.encodeLdlqUpdate128At(&q.pipes, enc, .{ .buf = bufs.t_buf, .off = w_off }, .{ .buf = bufs.u_buf.?, .off = u_off }, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.w_hat_buf, .off = w_off }, k_pad, n_pad, sb_start);
                }
                if (any_u) enc.barrier();
            }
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

    // Stage 6a: Parallel CPU strip-trellis unpermute + restore W_orig into w_rot_buf for GPU refit stats.
    const UnpermCtx = struct {
        trel_src: []const i16,
        trel_dst: [][]i16,
        w_srcs: []const []const f32,
        w_rot: []f32,
        perms: []const ?[]const usize,
        ldl_ok: []const bool,
        trel_len: usize,
        total: usize,
        tiles_n: usize,
        tile_words: usize,
    };
    runParallel(cb, UnpermCtx{
        .trel_src = bufs.trel_buf.slice(i16, cb * trel_len),
        .trel_dst = trel_out_list,
        .w_srcs = w_srcs,
        .w_rot = bufs.w_rot_buf.slice(f32, cb * total),
        .perms = perms,
        .ldl_ok = ldl_ok,
        .trel_len = trel_len,
        .total = total,
        .tiles_n = tiles_n,
        .tile_words = opts.width.tileWords(),
    }, struct {
        fn run(c: UnpermCtx, e: usize) void {
            const t_src = c.trel_src[e * c.trel_len ..][0..c.trel_len];
            if (c.ldl_ok[e] and c.perms[e] != null) {
                block_order.unpermuteTrellisStrips(t_src, c.trel_dst[e], c.perms[e].?, c.tiles_n, c.tile_words);
            } else {
                @memcpy(c.trel_dst[e], t_src);
            }
            @memcpy(c.w_rot[e * c.total ..][0..c.total], c.w_srcs[e]);
        }
    }.run);

    // Stage 6b: Fused concurrent strip scatter + inverse FWHT + dual NAX GEMM + single-pass refit_col_stats in ONE CB.
    const use_h_stats = has_any_h and bufs.h_f32_buf != null;
    {
        const cmd = q.queue.commandBuffer();
        const enc = cmd.compute(.concurrent);
        if (any_perm) {
            for (0..cb) |e| {
                if (!ldl_ok[e] or perms[e] == null) continue;
                const w_off = e * total * @sizeOf(f32);
                const p_off = e * bufs.perm_stride_u32 * @sizeOf(u32);
                md.encodePermRowsAt(&q.pipes, enc, .{ .buf = bufs.w_hat_buf, .off = w_off }, .{ .buf = bufs.t_buf, .off = w_off }, .{ .buf = bufs.perm_u32_buf, .off = p_off }, k_pad, n_pad, true);
            }
            enc.barrier();
        }
        for (0..cb) |e| {
            const w_off = e * total * @sizeOf(f32);
            const su_off = e * k_pad * @sizeOf(f32);
            const src_b: mtl.Buffer = if (ldl_ok[e] and perms[e] != null) bufs.t_buf else bufs.w_hat_buf;
            md.encodeFwhtColsAt(&q.pipes, enc, .{ .buf = src_b, .off = w_off }, .{ .buf = bufs.w_hat_buf, .off = w_off }, .{ .buf = bufs.suh_buf, .off = su_off }, k_pad, n_pad, 3);
        }
        enc.barrier();
        for (0..cb) |e| {
            const w_off = e * total * @sizeOf(f32);
            const sv_off = e * n_pad * @sizeOf(f32);
            md.encodeFwhtRowsAt(&q.pipes, enc, .{ .buf = bufs.w_hat_buf, .off = w_off }, .{ .buf = bufs.w_hat_buf, .off = w_off }, .{ .buf = bufs.svh_buf, .off = sv_off }, k_pad, n_pad, 3);
        }
        if (use_h_stats) {
            enc.barrier();
            for (0..cb) |e| {
                if (!ldl_ok[e]) continue;
                const w_off = e * total * @sizeOf(f32);
                const h_off = if (has_distinct_h) e * kk * @sizeOf(f32) else 0;
                md.encodeSgemmPairAt(&q.pipes, enc, .{ .buf = bufs.h_f32_buf.?, .off = h_off }, .{ .buf = bufs.w_hat_buf, .off = w_off }, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.t_buf, .off = w_off }, .{ .buf = bufs.hw_buf.?, .off = w_off }, k_pad, n_pad);
            }
        }
        enc.barrier();
        for (0..cb) |e| {
            const w_off = e * total * @sizeOf(f32);
            const st_off = e * 6 * n_pad * @sizeOf(f32);
            const has_h_e = use_h_stats and ldl_ok[e];
            if (has_h_e) {
                md.encodeRefitColStatsAt(&q.pipes, enc, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.w_hat_buf, .off = w_off }, .{ .buf = bufs.t_buf, .off = w_off }, .{ .buf = bufs.hw_buf.?, .off = w_off }, .{ .buf = bufs.refit_stats_buf, .off = st_off }, k_pad, n_pad, k_orig, n_orig, true);
            } else {
                md.encodeRefitColStatsAt(&q.pipes, enc, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.w_hat_buf, .off = w_off }, .{ .buf = bufs.w_hat_buf, .off = w_off }, .{ .buf = bufs.w_rot_buf, .off = w_off }, .{ .buf = bufs.refit_stats_buf, .off = st_off }, k_pad, n_pad, k_orig, n_orig, false);
            }
        }
        enc.end();
        try metal_engine.finishCommandBuffer(cmd);
    }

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

    // Stage 7b: Optional batched closed-form Hessian suh refit (exact distinct or shared PreparedHessian batches).
    const do_suh_refit = allow_suh_refit and !opts.fast_sram and has_any_h and opts.refit_svh and use_h_stats and k_pad >= 512 and (n_orig == n_pad or opts.out_scales);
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
        const h_all_f32 = bufs.h_f32_buf.?.slice(f32, if (has_distinct_h) cb * kk else kk);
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
                const h_e = if (has_distinct_h) h_all_f32[e * kk ..][0..kk] else h_all_f32[0..kk];
                const ok = try scale_opt.refitSuhHessian(
                    gpa,
                    h_e,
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
                    const h_off = if (has_distinct_h) e * kk * @sizeOf(f32) else 0;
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
    const allow_suh = shared_prep == null;
    try runBatchPass(
        q,
        gpa,
        bufs,
        w_srcs[0..cb],
        suh_list[0..cb],
        svh_list[0..cb],
        perm_views[0..cb],
        rdiag_views[0..cb],
        ldl_ok[0..cb],
        ldlq_drifts[0..cb],
        trel_out_list[0..cb],
        met_list[0..cb],
        cb,
        k_orig,
        n_orig,
        k_pad,
        n_pad,
        q_stride,
        budget_bytes,
        has_distinct_h,
        has_any_h,
        allow_suh,
        need_w_hat[0..cb],
        opts,
    );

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
        try runBatchPass(
            q,
            gpa,
            bufs,
            w_srcs[0..cb],
            suh_list[0..cb],
            svh_list[0..cb],
            perm_views[0..cb],
            rdiag_views[0..cb],
            ldl_ok[0..cb],
            ldlq_drifts[0..cb],
            trel_cand[0..cb],
            met2[0..cb],
            cb,
            k_orig,
            n_orig,
            k_pad,
            n_pad,
            q_stride,
            budget_bytes,
            has_distinct_h,
            has_any_h,
            allow_suh,
            need_w_hat[0..cb],
            opts,
        );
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
