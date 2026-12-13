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
const metal_engine = @import("metal_engine.zig");
const metal_prepared = @import("metal_prepared.zig");

const max_chunk: usize = 16;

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

    // Fall back cleanly to single-layer path for tiny batches, non-macOS, refine_pass, or DRAM-cost widths.
    const k_pad = try params.pad128(k_orig);
    const n_pad = try params.pad128(n_orig);
    const no_dram_cost = opts.fast_sram or md.sramExactIndex(opts.width.halves) != null;
    if (count == 1 or builtin.os.tag != .macos or opts.refine_pass or !no_dram_cost or (shared_prep == null and k_pad < 512)) {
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
    const has_distinct_h = h_chunk != null;
    const has_shared_h = if (shared_prep) |p| !p.data_free and p.u_buf != null else false;
    const has_any_h = has_distinct_h or has_shared_h;

    var suh_list: [max_chunk][]f16 = undefined;
    var svh_list: [max_chunk][]f16 = undefined;
    var padded_list: [max_chunk]?[]f32 = @splat(null);
    var w_srcs: [max_chunk][]const f32 = undefined;
    var perm_list: [max_chunk]?[]usize = @splat(null);
    var rdiag_list: [max_chunk]?[]f32 = @splat(null);
    var ldl_ok: [max_chunk]bool = @splat(false);
    var damp_used: [max_chunk]f64 = @splat(opts.damp);
    var scales_built: usize = 0;
    var moved: usize = 0;
    defer {
        for (0..cb) |e| {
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
    const suh_buf = try q.ensureBuf(&q.suh_buf, cb * k_pad * @sizeOf(f32), mtl.ResourceOptions.shared);
    const svh_buf = try q.ensureBuf(&q.svh_buf, cb * n_pad * @sizeOf(f32), mtl.ResourceOptions.shared);
    const w_rot_buf = try q.ensureBuf(&q.w_rot_buf, cb * total * @sizeOf(f32), mtl.ResourceOptions.shared);
    const w_hat_buf = try q.ensureBuf(&q.w_hat_buf, cb * total * @sizeOf(f32), mtl.ResourceOptions.shared);
    const t_buf = try q.ensureBuf(&q.t_buf, cb * total * @sizeOf(f32), mtl.ResourceOptions.shared);
    const trel_buf = try q.ensureBuf(&q.trellis_buf, cb * trel_len * @sizeOf(i16), mtl.ResourceOptions.shared);
    const pred_per_exp = tiles_n * 256 * q_stride_bytes;
    const pred_buf = try q.ensureBuf(&q.pred_buf, cb * pred_per_exp, mtl.ResourceOptions.private);

    const h_f32_buf = if (has_distinct_h) try q.ensureBuf(&q.h_f32_buf, cb * kk * @sizeOf(f32), mtl.ResourceOptions.shared) else if (shared_prep) |p| p.h_f32_buf else null;
    const h_rot_buf = if (has_distinct_h) try q.ensureBuf(&q.h_rot_f32_buf, cb * kk * @sizeOf(f32), mtl.ResourceOptions.shared) else null;
    const u_buf = if (has_distinct_h) try q.ensureBuf(&q.u_buf, cb * kk * @sizeOf(f32), mtl.ResourceOptions.shared) else if (shared_prep) |p| p.u_buf else null;
    const work_buf = if (has_distinct_h) try q.ensureBuf(&q.ldl_work_buf, cb * kk * @sizeOf(f32), mtl.ResourceOptions.shared) else null;
    const hw_buf = if (has_any_h) try q.ensureBuf(&q.hw_buf, cb * total * @sizeOf(f32), mtl.ResourceOptions.shared) else null;
    const rw_buf = if (has_distinct_h and opts.intra_tile_weights) try q.ensureBuf(&q.row_weights_buf, cb * k_pad * @sizeOf(f32), mtl.ResourceOptions.shared) else if (has_shared_h and opts.intra_tile_weights) shared_prep.?.rw_buf else null;
    const h_perm_buf = if (has_distinct_h and opts.block_actorder) try q.ensureBuf(&q.h_perm_buf, cb * kk * @sizeOf(f32), mtl.ResourceOptions.shared) else null;

    // Stage 1: prepare doubly-balanced scales and upload W / H slices.
    for (0..cb) |e| {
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
        } else {
            const sc = try scale_opt.computeDoublyBalancedScales(gpa, w_srcs[e], k_pad, n_pad, n_orig, opts.codebook, opts.out_scales, opts.out_sens, opts.svh_gamma, opts.seed ^ @as(u64, base_idx + e));
            suh_list[e] = sc.suh;
            svh_list[e] = sc.svh;
            scales_built += 1;
            if (opts.suh_alpha > 0.0) if (h_chunk) |hc| {
                const hd = try scale_opt.extractDiagF64(gpa, null, hc[e], k_orig);
                defer gpa.free(hd);
                try scale_opt.applySuhSalience(gpa, suh_list[e], k_orig, hd, opts.suh_alpha);
            };
        }
        for (suh_buf.slice(f32, cb * k_pad)[e * k_pad ..][0..k_pad], suh_list[e]) |*d, s| d.* = @floatCast(s);
        for (svh_buf.slice(f32, cb * n_pad)[e * n_pad ..][0..n_pad], svh_list[e]) |*d, s| d.* = @floatCast(s);
        @memcpy(w_rot_buf.slice(f32, cb * total)[e * total ..][0..total], w_srcs[e]);
        if (h_chunk) |hc| {
            const h_raw = hc[e];
            if (h_raw.len != k_orig * k_orig) return error.InvalidShape;
            const h_dst = h_f32_buf.?.slice(f32, cb * kk)[e * kk ..][0..kk];
            if (k_orig == k_pad) {
                @memcpy(h_dst, h_raw);
            } else {
                @memset(h_dst, 0.0);
                for (0..k_orig) |r| @memcpy(h_dst[r * k_pad ..][0..k_orig], h_raw[r * k_orig ..][0..k_orig]);
                var ds: f64 = 0.0;
                for (0..k_orig) |i| ds += h_raw[i * k_orig + i];
                const df: f32 = @floatCast(if (ds > 0.0) ds / @as(f64, @floatFromInt(k_orig)) else 1.0);
                for (k_orig..k_pad) |i| h_dst[i * k_pad + i] = df;
            }
        }
    }

    // Stage 2: concurrent GPU 2D FWHT on all B weights (and per-expert Hessians when not shared).
    {
        const cmd = q.queue.commandBuffer();
        const enc = cmd.compute(.concurrent);
        for (0..cb) |e| {
            const w_off = e * total * @sizeOf(f32);
            const sv_off = e * n_pad * @sizeOf(f32);
            md.encodeFwhtRowsAt(&q.pipes, enc, .{ .buf = w_rot_buf, .off = w_off }, .{ .buf = w_rot_buf, .off = w_off }, .{ .buf = svh_buf, .off = sv_off }, k_pad, n_pad, 2);
            if (has_distinct_h) {
                const h_off = e * kk * @sizeOf(f32);
                const su_off = e * k_pad * @sizeOf(f32);
                md.encodeFwhtRowsAt(&q.pipes, enc, .{ .buf = h_f32_buf.?, .off = h_off }, .{ .buf = h_rot_buf.?, .off = h_off }, .{ .buf = suh_buf, .off = su_off }, k_pad, k_pad, 1);
            }
        }
        enc.barrier();
        for (0..cb) |e| {
            const w_off = e * total * @sizeOf(f32);
            const su_off = e * k_pad * @sizeOf(f32);
            md.encodeFwhtColsAt(&q.pipes, enc, .{ .buf = w_rot_buf, .off = w_off }, .{ .buf = w_rot_buf, .off = w_off }, .{ .buf = suh_buf, .off = su_off }, k_pad, n_pad, 2);
            if (has_distinct_h) {
                const h_off = e * kk * @sizeOf(f32);
                md.encodeFwhtColsAt(&q.pipes, enc, .{ .buf = h_rot_buf.?, .off = h_off }, .{ .buf = h_rot_buf.?, .off = h_off }, .{ .buf = suh_buf, .off = su_off }, k_pad, k_pad, 1);
            }
        }
        enc.end();
        try metal_engine.finishCommandBuffer(cmd);
    }

    // Stage 3: parallel per-expert Cholesky + block-LDL^T across CPU cores (skipped when sharing PreparedHessian).
    if (has_distinct_h) {
        for (0..cb) |e| {
            rdiag_list[e] = try gpa.alloc(f32, k_pad);
            if (opts.block_actorder and k_pad > params.hadamard_dim) {
                const hr = h_rot_buf.?.slice(f32, cb * kk)[e * kk ..][0..kk];
                const p = try block_order.computeBlockPerm(gpa, null, hr, k_pad);
                if (block_order.isNonTrivialPerm(p)) perm_list[e] = p else gpa.free(p);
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
            k_pad: usize,
            kk: usize,
            damp: f64,
        };
        const lctx = LdlCtx{
            .h_rot = h_rot_buf.?.slice(f32, cb * kk),
            .h_perm = if (h_perm_buf) |b| b.slice(f32, cb * kk) else null,
            .work = work_buf.?.slice(f32, cb * kk),
            .u_all = u_buf.?.slice(f32, cb * kk),
            .rw_all = if (rw_buf) |b| b.slice(f32, cb * k_pad) else null,
            .perms = perm_list[0..cb],
            .rdiags = rdiag_list[0..cb],
            .ok = ldl_ok[0..cb],
            .k_pad = k_pad,
            .kk = kk,
            .damp = opts.damp,
        };
        runParallel(cb, lctx, struct {
            fn run(c: LdlCtx, e: usize) void {
                var h_in = c.h_rot[e * c.kk ..][0..c.kk];
                if (c.perms[e]) |p| {
                    const dst = c.h_perm.?[e * c.kk ..][0..c.kk];
                    block_order.permuteSymmetricBlocks(f32, h_in, dst, p, c.k_pad);
                    h_in = dst;
                }
                block_order.extractRowDiagWeights(null, h_in, c.rdiags[e].?, c.k_pad);
                const rws = if (c.rw_all) |ra| ra[e * c.k_pad ..][0..c.k_pad] else null;
                c.ok[e] = hessian_fast.trySolveBlockLdlF32DirectWithWeights(h_in, c.work[e * c.kk ..][0..c.kk], c.u_all[e * c.kk ..][0..c.kk], rws, c.k_pad, c.damp);
            }
        }.run);
        // FP64 fallback only for ill-conditioned experts where FP32 Cholesky failed.
        for (0..cb) |e| {
            if (ldl_ok[e]) continue;
            var h_in = h_rot_buf.?.slice(f32, cb * kk)[e * kk ..][0..kk];
            if (perm_list[e] != null) h_in = h_perm_buf.?.slice(f32, cb * kk)[e * kk ..][0..kk];
            const hf64 = try gpa.alloc(f64, kk);
            defer gpa.free(hf64);
            const wf64 = try gpa.alloc(f64, kk);
            defer gpa.free(wf64);
            for (hf64, h_in) |*d, v| d.* = v;
            const rws = if (rw_buf) |b| b.slice(f32, cb * k_pad)[e * k_pad ..][0..k_pad] else null;
            var res = try hessian.solveBlockLdlWithWorkAndWeights(gpa, hf64, wf64, k_pad, opts.damp, u_buf.?.slice(f32, cb * kk)[e * kk ..][0..kk], rws);
            defer res.deinit(gpa);
            ldl_ok[e] = !res.data_free;
            damp_used[e] = res.damp_used;
        }
    }

    // Stage 4: permute W_rot (if actorder), tune g-scales, guard clip, and seed T = W_rot.
    for (0..cb) |e| {
        const w_s = w_rot_buf.slice(f32, cb * total)[e * total ..][0..total];
        const t_s = t_buf.slice(f32, cb * total)[e * total ..][0..total];
        const perm_e: ?[]const usize = if (shared_prep) |p| p.perm else perm_list[e];
        const rd_e: ?[]const f32 = if (shared_prep) |p| p.row_diag else rdiag_list[e];
        if (ldl_ok[e]) if (perm_e) |p| {
            block_order.permuteRowBlocks(f32, w_s, t_s, p, k_pad, n_pad);
            @memcpy(w_s, t_s);
        };
        const sv_s = svh_buf.slice(f32, cb * n_pad)[e * n_pad ..][0..n_pad];
        if (opts.per_group_g) {
            const gs = try gpa.alloc(f32, n_pad / params.hadamard_dim);
            defer gpa.free(gs);
            try mg.searchOptimalGScalePerGroup(gpa, &q.gsearch, q.device, q.queue, &q.pipes, q.lut_buf, null, null, pred_buf, w_s, rd_e, k_pad, n_pad, tiles_n, q_stride, opts, ldl_ok[e], gs);
            scale_opt.applyGroupScales(w_s, svh_list[e], sv_s, k_pad, n_pad, gs);
        } else {
            const g_best = try mg.searchOptimalGScale(&q.gsearch, q.device, q.queue, &q.pipes, q.lut_buf, null, null, pred_buf, w_s, rd_e, k_pad, n_pad, tiles_n, q_stride, opts, ldl_ok[e]);
            scale_opt.applyGlobalScale(w_s, svh_list[e], sv_s, g_best);
        }
        if (scale_opt.guardRotatedClipGroups(w_s, svh_list[e], k_pad, n_pad, opts.codebook)) {
            for (sv_s, svh_list[e]) |*d, s| d.* = @floatCast(s);
        }
        @memcpy(t_s, w_s);
    }

    // Stage 5: concurrent GPU LDLQ across all B experts simultaneously (saturates wide GPUs).
    const cb_id = md.codebookId(opts.codebook);
    const pshift = md.predPackShift(opts.width);
    const sb_count = tiles_k / 8;
    var sb = sb_count;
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
                    const pr_off = e * pred_per_exp;
                    const rw_off = if (has_distinct_h) e * k_pad * @sizeOf(f32) else 0;
                    const rws: ?md.BufSlice = if (ldl_ok[e] and rw_buf != null) .{ .buf = rw_buf.?, .off = rw_off } else null;
                    md.dispatchViterbiAt(&q.pipes, q.lut_buf, null, null, .{ .buf = pred_buf, .off = pr_off }, rws, enc, .{ .buf = t_buf, .off = w_off }, .{ .buf = w_hat_buf, .off = w_off }, .{ .buf = trel_buf, .off = tr_off }, .{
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
                    }, opts.fast_sram);
                }
                enc.barrier();
                if (s > 0) {
                    var any_u = false;
                    for (0..cb) |e| {
                        if (!ldl_ok[e]) continue;
                        any_u = true;
                        const w_off = e * total * @sizeOf(f32);
                        const u_off = if (has_distinct_h) e * kk * @sizeOf(f32) else 0;
                        md.encodeLdlqUpdateAt(&q.pipes, enc, .{ .buf = t_buf, .off = w_off }, .{ .buf = u_buf.?, .off = u_off }, .{ .buf = w_rot_buf, .off = w_off }, .{ .buf = w_hat_buf, .off = w_off }, k_pad, n_pad, strip_row, sb_start);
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
                    md.encodeLdlqUpdate128At(&q.pipes, enc, .{ .buf = t_buf, .off = w_off }, .{ .buf = u_buf.?, .off = u_off }, .{ .buf = w_rot_buf, .off = w_off }, .{ .buf = w_hat_buf, .off = w_off }, k_pad, n_pad, sb_start);
                }
                if (any_u) enc.barrier();
            }
        }
        enc.end();
        try metal_engine.finishCommandBuffer(cmd);
    }

    // Stage 6: unpermute W_hat / trellis, restore W_orig, and run concurrent inverse FWHT + refit GEMMs.
    var trel_out_list: [max_chunk][]i16 = undefined;
    var trels_built: usize = 0;
    errdefer for (moved..trels_built) |e| gpa.free(trel_out_list[e]);
    for (0..cb) |e| {
        trel_out_list[e] = try gpa.alloc(i16, trel_len);
        trels_built += 1;
        const t_src = trel_buf.slice(i16, cb * trel_len)[e * trel_len ..][0..trel_len];
        const perm_e: ?[]const usize = if (shared_prep) |p| p.perm else perm_list[e];
        if (ldl_ok[e] and perm_e != null) {
            block_order.unpermuteTrellisBlocks(t_src, trel_out_list[e], perm_e.?, tiles_n, opts.width.tileWords());
            const wh_s = w_hat_buf.slice(f32, cb * total)[e * total ..][0..total];
            const tmp_s = t_buf.slice(f32, cb * total)[e * total ..][0..total];
            block_order.unpermuteRowBlocks(f32, wh_s, tmp_s, perm_e.?, k_pad, n_pad);
            @memcpy(wh_s, tmp_s);
        } else {
            @memcpy(trel_out_list[e], t_src);
        }
        if (has_any_h) @memcpy(w_rot_buf.slice(f32, cb * total)[e * total ..][0..total], w_srcs[e]);
    }
    {
        const cmd = q.queue.commandBuffer();
        const enc = cmd.compute(.concurrent);
        for (0..cb) |e| {
            const w_off = e * total * @sizeOf(f32);
            const su_off = e * k_pad * @sizeOf(f32);
            md.encodeFwhtColsAt(&q.pipes, enc, .{ .buf = w_hat_buf, .off = w_off }, .{ .buf = w_hat_buf, .off = w_off }, .{ .buf = suh_buf, .off = su_off }, k_pad, n_pad, 3);
        }
        enc.barrier();
        for (0..cb) |e| {
            const w_off = e * total * @sizeOf(f32);
            const sv_off = e * n_pad * @sizeOf(f32);
            md.encodeFwhtRowsAt(&q.pipes, enc, .{ .buf = w_hat_buf, .off = w_off }, .{ .buf = w_hat_buf, .off = w_off }, .{ .buf = svh_buf, .off = sv_off }, k_pad, n_pad, 3);
        }
        if (has_any_h and h_f32_buf != null) {
            enc.barrier();
            for (0..cb) |e| {
                const w_off = e * total * @sizeOf(f32);
                const h_off = if (has_distinct_h) e * kk * @sizeOf(f32) else 0;
                md.encodeSgemmPairAt(&q.pipes, enc, .{ .buf = h_f32_buf.?, .off = h_off }, .{ .buf = w_hat_buf, .off = w_off }, .{ .buf = w_rot_buf, .off = w_off }, .{ .buf = t_buf, .off = w_off }, .{ .buf = hw_buf.?, .off = w_off }, k_pad, n_pad);
            }
        }
        enc.end();
        try metal_engine.finishCommandBuffer(cmd);
    }

    // Stage 7: post-quantization refit, metrics, and w_hat_out export.
    for (0..cb) |e| {
        const wh_s = w_hat_buf.slice(f32, cb * total)[e * total ..][0..total];
        const met = if (has_any_h and h_f32_buf != null and ldl_ok[e])
            try blas_metrics.refitAndMetricsFromHw(gpa, w_srcs[e], wh_s, t_buf.slice(f32, cb * total)[e * total ..][0..total], hw_buf.?.slice(f32, cb * total)[e * total ..][0..total], svh_list[e], k_pad, n_pad, k_orig, n_orig, opts.refit_svh)
        else
            try blas_metrics.refitAndMetricsDataFreeParallel(gpa, w_srcs[e], wh_s, svh_list[e], k_pad, n_pad, k_orig, n_orig, opts.refit_svh);
        if (wh_chunk) |whc| if (whc[e]) |dst| {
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
                .rel_err = met.rel_err,
                .proxy_err = met.proxy_err,
                .snr_db = met.snr_db,
                .damp_used = damp_used[e],
                .data_free = !ldl_ok[e],
            },
        };
        moved += 1;
        built.* += 1;
    }
}
