//! Batched Metal EXL3 quantization pass (actorder, g-search, LDLQ/NAX, inverse FWHT, GPU refit).
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const params = @import("params.zig");
const scales = @import("scales.zig");
const scale_opt = @import("scale_opt.zig");
const block_order = @import("block_order.zig");
const md = @import("metal_dispatch.zig");
const mgb = @import("metal_gsearch_batch.zig");
const mp = @import("metal_pass.zig");
const metal_engine = @import("metal_engine.zig");

pub const max_chunk: usize = 16;
const min_f16_scale: f64 = 1.0e-4;
const max_f16_scale: f64 = 65000.0;

pub fn runParallel(n_threads: usize, ctx: anytype, comptime func: fn (@TypeOf(ctx), usize) void) void {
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

pub const BatchPassCfg = struct {
    bufs: BatchBufs,
    w_srcs: []const []const f32,
    suh_list: [][]f16,
    svh_list: [][]f16,
    perms: []const ?[]const usize,
    rdiags: []const ?[]const f32,
    ldl_ok: []const bool,
    ldlq_drifts: []const f32,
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
};

pub fn runBatchPass(
    q: *metal_engine.Quantizer,
    gpa: std.mem.Allocator,
    cfg: BatchPassCfg,
    trel_out_list: [][]i16,
    met_out: []scales.ErrorMetrics,
) !void {
    const bufs = cfg.bufs;
    const w_srcs = cfg.w_srcs;
    const svh_list = cfg.svh_list;
    const perms = cfg.perms;
    const rdiags = cfg.rdiags;
    const ldl_ok = cfg.ldl_ok;
    const ldlq_drifts = cfg.ldlq_drifts;
    const cb = cfg.cb;
    const k_orig = cfg.k_orig;
    const n_orig = cfg.n_orig;
    const k_pad = cfg.k_pad;
    const n_pad = cfg.n_pad;
    const q_stride = cfg.q_stride;
    const has_distinct_h = cfg.has_distinct_h;
    const has_any_h = cfg.has_any_h;
    const opts = cfg.opts;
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
    try mgb.searchOptimalGScaleBatch(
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

    try @import("metal_batch_refit.zig").runBatchRefit(q, gpa, cfg, use_h_stats, met_out);
}
