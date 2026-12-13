//! Concurrent multi-stream CUDA batch quantizer saturating wide NVIDIA GPUs across independent MoE experts.
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const params = @import("params.zig");
const scale_opt = @import("scale_opt.zig");
const hessian = @import("hessian.zig");
const hessian_fast = @import("hessian_fast.zig");
const blas_metrics = @import("blas_metrics.zig");
const block_order = @import("block_order.zig");
const cd = @import("cuda_dispatch.zig");
const cg = @import("cuda_gsearch.zig");
const cuda_engine = @import("cuda_engine.zig");
const cuda_prepared = @import("cuda_prepared.zig");

const max_chunk: usize = 8;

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

/// Quantizes `weights_kn.len` homogeneous `[k_orig, n_orig]` matrices sharing one PreparedHessian concurrently.
pub fn quantizeBatchWithPrepared(
    q: *cuda_engine.Quantizer,
    gpa: std.mem.Allocator,
    prep: *const cuda_prepared.PreparedHessian,
    weights_kn: []const []const f32,
    n_orig: usize,
    opts: params.Options,
    w_hats_out: ?[]const ?[]f32,
) ![]params.QuantizedLayer {
    return quantizeBatchImpl(q, gpa, weights_kn, null, prep, prep.k_orig, n_orig, opts, w_hats_out);
}

/// Quantizes `weights_kn.len` homogeneous `[k_orig, n_orig]` matrices with per-expert FP32 Hessians concurrently.
pub fn quantizeBatchWithHessians(
    q: *cuda_engine.Quantizer,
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
    q: *cuda_engine.Quantizer,
    gpa: std.mem.Allocator,
    weights_kn: []const []const f32,
    hessians_f32: ?[]const []const f32,
    shared_prep: ?*const cuda_prepared.PreparedHessian,
    k_orig: usize,
    n_orig: usize,
    opts: params.Options,
    w_hats_out: ?[]const ?[]f32,
) ![]params.QuantizedLayer {
    try params.validateOptions(opts);
    try q.ctx.makeCurrent();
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

    const k_pad = try params.pad128(k_orig);
    const n_pad = try params.pad128(n_orig);
    if (count == 1 or opts.refine_pass or (shared_prep == null and k_pad < 512)) {
        for (0..count) |i| {
            var o_i = opts;
            o_i.seed = opts.seed ^ @as(u64, i);
            const wh_opt = if (w_hats_out) |whs| whs[i] else null;
            if (shared_prep) |prep| {
                results[i] = try cuda_prepared.quantizeWithPrepared(q, gpa, prep, weights_kn[i], n_orig, o_i, wh_opt);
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
    const pred_step = cd.predBytesPerStep(opts.width, opts.fast_sram);
    const pred_per_exp = tiles_n * 256 * pred_step;
    const mib: usize = if (opts.workspace_mib > 0) opts.workspace_mib else q.default_workspace_mib;
    const budget = @max(mib, 64) * 1024 * 1024;
    const chunk_b = std.math.clamp(budget / @max(pred_per_exp, 1), 1, @min(count, max_chunk));

    // Create `chunk_b` non-blocking CUDA streams for true concurrent multi-SM overlap across experts.
    var streams: [max_chunk]cuda.Stream = undefined;
    var n_streams: usize = 0;
    defer for (0..n_streams) |i| streams[i].deinit();
    for (0..chunk_b) |i| {
        streams[i] = try cuda.Stream.init(q.driver, true);
        n_streams += 1;
    }

    try q.ensureLut(opts.codebook);
    try q.stream.synchronize();

    var base: usize = 0;
    while (base < count) : (base += chunk_b) {
        const cb = @min(chunk_b, count - base);
        try quantizeChunk(
            q,
            gpa,
            streams[0..cb],
            weights_kn[base..][0..cb],
            if (hessians_f32) |hs| hs[base..][0..cb] else null,
            shared_prep,
            if (w_hats_out) |whs| whs[base..][0..cb] else null,
            k_orig,
            n_orig,
            k_pad,
            n_pad,
            total_tiles,
            pred_per_exp,
            opts,
            base,
            results[base..][0..cb],
            &built,
        );
    }
    return results;
}

fn quantizeChunk(
    q: *cuda_engine.Quantizer,
    gpa: std.mem.Allocator,
    streams: []const cuda.Stream,
    w_chunk: []const []const f32,
    h_chunk: ?[]const []const f32,
    shared_prep: ?*const cuda_prepared.PreparedHessian,
    wh_chunk: ?[]const ?[]f32,
    k_orig: usize,
    n_orig: usize,
    k_pad: usize,
    n_pad: usize,
    total_tiles: usize,
    pred_per_exp: usize,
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
    var h_pad_list: [max_chunk]?[]f32 = @splat(null);
    var rw_all: ?[]f32 = null;
    var w_srcs: [max_chunk][]const f32 = undefined;
    var perm_list: [max_chunk]?[]usize = @splat(null);
    var rdiag_list: [max_chunk]?[]f32 = @splat(null);
    var ldl_ok: [max_chunk]bool = @splat(false);
    var damp_used: [max_chunk]f64 = @splat(opts.damp);
    var scales_built: usize = 0;
    var moved: usize = 0;
    defer {
        for (streams) |st| st.synchronize() catch {};
        if (rw_all) |r| gpa.free(r);
        for (0..cb) |e| {
            if (padded_list[e]) |p| gpa.free(p);
            if (h_pad_list[e]) |hp| gpa.free(hp);
            if (perm_list[e]) |p| gpa.free(p);
            if (rdiag_list[e]) |rd| gpa.free(rd);
        }
    }
    errdefer for (moved..scales_built) |e| {
        gpa.free(suh_list[e]);
        gpa.free(svh_list[e]);
    };

    const suh_dev = (try q.ensureDev(&q.suh_buf, cb * k_pad * @sizeOf(f32))).ptr;
    const svh_dev = (try q.ensureDev(&q.svh_buf, cb * n_pad * @sizeOf(f32))).ptr;
    const w_rot_dev = (try q.ensureDev(&q.w_rot_buf, cb * total * @sizeOf(f32))).ptr;
    const w_hat_dev = (try q.ensureDev(&q.w_hat_buf, cb * total * @sizeOf(f32))).ptr;
    const t_dev = (try q.ensureDev(&q.t_buf, cb * total * @sizeOf(f32))).ptr;
    const trel_dev = (try q.ensureDev(&q.trellis_buf, cb * trel_len * @sizeOf(i16))).ptr;
    const pred_dev = (try q.ensureDev(&q.pred_buf, cb * pred_per_exp)).ptr;

    const h_f32_dev = if (has_distinct_h) (try q.ensureDev(&q.h_f32_buf, cb * kk * @sizeOf(f32))).ptr else if (shared_prep) |p| (if (p.h_f32_buf) |b| b.ptr else 0) else 0;
    const h_rot_dev = if (has_distinct_h) (try q.ensureDev(&q.h_rot_f32_buf, cb * kk * @sizeOf(f32))).ptr else 0;
    const u_dev = if (has_distinct_h) (try q.ensureDev(&q.u_buf, cb * kk * @sizeOf(f32))).ptr else if (shared_prep) |p| (if (p.u_buf) |b| b.ptr else 0) else 0;
    const hw_dev = if (has_any_h) (try q.ensureDev(&q.hw_buf, cb * total * @sizeOf(f32))).ptr else 0;
    const rw_dev: cuda.abi.DevicePtr = if (has_distinct_h and opts.intra_tile_weights) (try q.ensureDev(&q.rw_buf, cb * k_pad * @sizeOf(f32))).ptr else if (has_shared_h and opts.intra_tile_weights and shared_prep.?.rw_buf != null) shared_prep.?.rw_buf.?.ptr else 0;

    const suh_f32_all = try gpa.alloc(f32, cb * k_pad);
    defer gpa.free(suh_f32_all);
    const svh_f32_all = try gpa.alloc(f32, cb * n_pad);
    defer gpa.free(svh_f32_all);
    const w_rot_host = (try q.ensureHostF32(&q.w_rot_host, cb * total))[0 .. cb * total];
    const w_hat_host = (try q.ensureHostF32(&q.w_hat_host, cb * total))[0 .. cb * total];
    const tmp_host = (try q.ensureHostF32(&q.tmp_host, cb * total))[0 .. cb * total];
    const hw_host: []f32 = if (has_any_h) (try q.ensureHostF32(&q.hw_host, cb * total))[0 .. cb * total] else &.{};

    // Stage 1: prepare scales and upload W / H per expert on independent CUDA streams.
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
        const su_s = suh_f32_all[e * k_pad ..][0..k_pad];
        const sv_s = svh_f32_all[e * n_pad ..][0..n_pad];
        for (su_s, suh_list[e]) |*d, s| d.* = @floatCast(s);
        for (sv_s, svh_list[e]) |*d, s| d.* = @floatCast(s);

        const st = streams[e];
        const w_off = e * total * @sizeOf(f32);
        const su_off = e * k_pad * @sizeOf(f32);
        const sv_off = e * n_pad * @sizeOf(f32);
        try q.uploadSliceOnStream(suh_dev + su_off, su_s, st);
        try q.uploadSliceOnStream(svh_dev + sv_off, sv_s, st);
        try q.uploadSliceOnStream(w_rot_dev + w_off, w_srcs[e], st);
        try cd.launchFwhtRows(&q.pipes, st, w_rot_dev + w_off, w_rot_dev + w_off, svh_dev + sv_off, k_pad, n_pad, 2);
        try cd.launchFwhtCols(&q.pipes, st, w_rot_dev + w_off, w_rot_dev + w_off, suh_dev + su_off, k_pad, n_pad, 2);
        try q.downloadSliceOnStream(w_rot_host[e * total ..][0..total], w_rot_dev + w_off, st);

        if (h_chunk) |hc| {
            const h_raw = hc[e];
            if (h_raw.len != k_orig * k_orig) return error.InvalidShape;
            const h_off = e * kk * @sizeOf(f32);
            if (k_orig == k_pad) {
                try q.uploadSliceOnStream(h_f32_dev + h_off, h_raw, st);
            } else {
                const ht = try gpa.alloc(f32, kk);
                h_pad_list[e] = ht;
                @memset(ht, 0.0);
                for (0..k_orig) |r| @memcpy(ht[r * k_pad ..][0..k_orig], h_raw[r * k_orig ..][0..k_orig]);
                var ds: f64 = 0.0;
                for (0..k_orig) |i| ds += h_raw[i * k_orig + i];
                const df: f32 = @floatCast(if (ds > 0.0) ds / @as(f64, @floatFromInt(k_orig)) else 1.0);
                for (k_orig..k_pad) |i| ht[i * k_pad + i] = df;
                try q.uploadSliceOnStream(h_f32_dev + h_off, ht, st);
            }
            try cd.launchFwhtRows(&q.pipes, st, h_f32_dev + h_off, h_rot_dev + h_off, suh_dev + su_off, k_pad, k_pad, 1);
            try cd.launchFwhtCols(&q.pipes, st, h_rot_dev + h_off, h_rot_dev + h_off, suh_dev + su_off, k_pad, k_pad, 1);
        }
    }

    // Stage 2: download rotated per-expert Hessians and factor parallel Cholesky + block-LDL^T on CPU.
    if (has_distinct_h) {
        const h_rot_all = (try q.ensureHostF32(&q.h_rot_host, cb * kk))[0 .. cb * kk];
        const h_perm_all: []f32 = if (opts.block_actorder) (try q.ensureHostF32(&q.h_perm_host, cb * kk))[0 .. cb * kk] else &.{};
        const work_all = (try q.ensureHostF32(&q.ldl_work_f32, cb * kk))[0 .. cb * kk];
        const u_all = (try q.ensureHostF32(&q.u_host, cb * kk))[0 .. cb * kk];
        if (opts.intra_tile_weights) rw_all = try gpa.alloc(f32, cb * k_pad);

        for (0..cb) |e| {
            try q.downloadSliceOnStream(h_rot_all[e * kk ..][0..kk], h_rot_dev + e * kk * @sizeOf(f32), streams[e]);
        }
        for (0..cb) |e| try streams[e].synchronize();

        for (0..cb) |e| {
            rdiag_list[e] = try gpa.alloc(f32, k_pad);
            if (opts.block_actorder and k_pad > params.hadamard_dim) {
                const p = try block_order.computeBlockPerm(gpa, null, h_rot_all[e * kk ..][0..kk], k_pad);
                if (block_order.isNonTrivialPerm(p)) perm_list[e] = p else gpa.free(p);
            }
        }
        const LdlCtx = struct {
            h_rot: []const f32,
            h_perm: []f32,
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
            .h_rot = h_rot_all,
            .h_perm = h_perm_all,
            .work = work_all,
            .u_all = u_all,
            .rw_all = rw_all,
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
                    const dst = c.h_perm[e * c.kk ..][0..c.kk];
                    block_order.permuteSymmetricBlocks(f32, h_in, dst, p, c.k_pad);
                    h_in = dst;
                }
                block_order.extractRowDiagWeights(null, h_in, c.rdiags[e].?, c.k_pad);
                const rws = if (c.rw_all) |ra| ra[e * c.k_pad ..][0..c.k_pad] else null;
                c.ok[e] = hessian_fast.trySolveBlockLdlF32DirectWithWeights(h_in, c.work[e * c.kk ..][0..c.kk], c.u_all[e * c.kk ..][0..c.kk], rws, c.k_pad, c.damp);
            }
        }.run);
        for (0..cb) |e| {
            if (!ldl_ok[e]) {
                var h_in = h_rot_all[e * kk ..][0..kk];
                if (perm_list[e] != null) h_in = h_perm_all[e * kk ..][0..kk];
                const hf64 = try gpa.alloc(f64, kk);
                defer gpa.free(hf64);
                const wf64 = try gpa.alloc(f64, kk);
                defer gpa.free(wf64);
                for (hf64, h_in) |*d, v| d.* = v;
                const rws = if (rw_all) |ra| ra[e * k_pad ..][0..k_pad] else null;
                var res = try hessian.solveBlockLdlWithWorkAndWeights(gpa, hf64, wf64, k_pad, opts.damp, u_all[e * kk ..][0..kk], rws);
                defer res.deinit(gpa);
                ldl_ok[e] = !res.data_free;
                damp_used[e] = res.damp_used;
            }
            if (ldl_ok[e]) {
                try q.uploadSliceOnStream(u_dev + e * kk * @sizeOf(f32), u_all[e * kk ..][0..kk], streams[e]);
                if (rw_all) |ra| try q.uploadSliceOnStream(rw_dev + e * k_pad * @sizeOf(f32), ra[e * k_pad ..][0..k_pad], streams[e]);
            }
        }
    } else {
        for (0..cb) |e| try streams[e].synchronize();
    }

    // Stage 3: actorder permute W_rot, g-scale tuning, upload, and launch concurrent multi-stream LDLQ!
    for (0..cb) |e| {
        const w_s = w_rot_host[e * total ..][0..total];
        const tmp_s = tmp_host[e * total ..][0..total];
        const perm_e: ?[]const usize = if (shared_prep) |p| p.perm else perm_list[e];
        const rd_e: ?[]const f32 = if (shared_prep) |p| p.row_diag else rdiag_list[e];
        if (ldl_ok[e]) if (perm_e) |p| {
            block_order.permuteRowBlocks(f32, w_s, tmp_s, p, k_pad, n_pad);
            @memcpy(w_s, tmp_s);
        };
        const sv_s = svh_f32_all[e * n_pad ..][0..n_pad];
        if (opts.per_group_g) {
            const gs = try gpa.alloc(f32, n_pad / params.hadamard_dim);
            defer gpa.free(gs);
            try cg.searchOptimalGScalePerGroup(gpa, &q.gsearch, q.driver, q.stream, &q.pipes, q.lut_buf.ptr, pred_dev, w_s, rd_e, k_pad, n_pad, tiles_n, opts, ldl_ok[e], gs);
            scale_opt.applyGroupScales(w_s, svh_list[e], sv_s, k_pad, n_pad, gs);
        } else {
            const g_best = try cg.searchOptimalGScale(gpa, &q.gsearch, q.driver, q.stream, &q.pipes, q.lut_buf.ptr, pred_dev, w_s, rd_e, k_pad, n_pad, tiles_n, opts, ldl_ok[e]);
            scale_opt.applyGlobalScale(w_s, svh_list[e], sv_s, g_best);
        }
        if (scale_opt.guardRotatedClipGroups(w_s, svh_list[e], k_pad, n_pad, opts.codebook)) {
            for (sv_s, svh_list[e]) |*d, s| d.* = @floatCast(s);
        }
    }

    // Launch all `cb` experts concurrently across independent non-blocking CUDA streams.
    for (0..cb) |e| {
        const st = streams[e];
        const w_off = e * total * @sizeOf(f32);
        const sv_off = e * n_pad * @sizeOf(f32);
        const tr_off = e * trel_len * @sizeOf(i16);
        const pr_off = e * pred_per_exp;
        try q.uploadSliceOnStream(svh_dev + sv_off, svh_f32_all[e * n_pad ..][0..n_pad], st);
        try q.uploadSliceOnStream(w_rot_dev + w_off, w_rot_host[e * total ..][0..total], st);
        try q.driver.check(q.driver.api.cuMemcpyDtoDAsync_v2(t_dev + w_off, w_rot_dev + w_off, total * @sizeOf(f32), st.handle), "cuMemcpyDtoDAsync");

        const u_ptr = if (has_distinct_h) (u_dev + e * kk * @sizeOf(f32)) else u_dev;
        const rw_ptr_opt: ?cuda.abi.DevicePtr = if (ldl_ok[e] and rw_dev != 0) (if (has_distinct_h) rw_dev + e * k_pad * @sizeOf(f32) else rw_dev) else null;
        if (!ldl_ok[e]) {
            try cd.launchDataFreeAll(&q.pipes, st, q.lut_buf.ptr, pred_dev + pr_off, w_rot_dev + w_off, w_hat_dev + w_off, trel_dev + tr_off, n_pad, total_tiles, tiles_n, opts);
        } else {
            var sb: usize = tiles_k / 8;
            while (sb > 0) {
                sb -= 1;
                try cd.launchLdlqSuperblock(&q.pipes, st, q.lut_buf.ptr, pred_dev + pr_off, rw_ptr_opt, t_dev + w_off, u_ptr, w_rot_dev + w_off, w_hat_dev + w_off, trel_dev + tr_off, k_pad, n_pad, sb, tiles_n, opts.width, opts.codebook, opts.fast_sram);
            }
        }
    }

    // Stage 4: unpermute (if actorder), run concurrent inverse FWHT + refit GEMMs, and download results.
    var trel_out_list: [max_chunk][]i16 = undefined;
    var trels_built: usize = 0;
    errdefer for (moved..trels_built) |e| gpa.free(trel_out_list[e]);
    for (0..cb) |e| {
        trel_out_list[e] = try gpa.alloc(i16, trel_len);
        trels_built += 1;
        const st = streams[e];
        const w_off = e * total * @sizeOf(f32);
        const su_off = e * k_pad * @sizeOf(f32);
        const sv_off = e * n_pad * @sizeOf(f32);
        const tr_off = e * trel_len * @sizeOf(i16);
        const perm_e: ?[]const usize = if (shared_prep) |p| p.perm else perm_list[e];
        if (ldl_ok[e] and perm_e != null) {
            const tr_tmp = try gpa.alloc(i16, trel_len);
            defer gpa.free(tr_tmp);
            try q.downloadSliceOnStream(tr_tmp, trel_dev + tr_off, st);
            try q.downloadSliceOnStream(w_hat_host[e * total ..][0..total], w_hat_dev + w_off, st);
            try st.synchronize();
            block_order.unpermuteTrellisBlocks(tr_tmp, trel_out_list[e], perm_e.?, tiles_n, opts.width.tileWords());
            block_order.unpermuteRowBlocks(f32, w_hat_host[e * total ..][0..total], tmp_host[e * total ..][0..total], perm_e.?, k_pad, n_pad);
            try q.uploadSliceOnStream(w_hat_dev + w_off, tmp_host[e * total ..][0..total], st);
        } else {
            try q.downloadSliceOnStream(trel_out_list[e], trel_dev + tr_off, st);
        }
        try cd.launchFwhtCols(&q.pipes, st, w_hat_dev + w_off, w_hat_dev + w_off, suh_dev + su_off, k_pad, n_pad, 3);
        try cd.launchFwhtRows(&q.pipes, st, w_hat_dev + w_off, w_hat_dev + w_off, svh_dev + sv_off, k_pad, n_pad, 3);
        if (has_any_h and h_f32_dev != 0 and ldl_ok[e]) {
            const h_ptr = if (has_distinct_h) (h_f32_dev + e * kk * @sizeOf(f32)) else h_f32_dev;
            try q.uploadSliceOnStream(w_rot_dev + w_off, w_srcs[e], st);
            try cd.launchSgemmPair(&q.pipes, st, h_ptr, w_hat_dev + w_off, w_rot_dev + w_off, t_dev + w_off, hw_dev + w_off, k_pad, n_pad);
            try q.downloadSliceOnStream(tmp_host[e * total ..][0..total], t_dev + w_off, st);
            try q.downloadSliceOnStream(hw_host[e * total ..][0..total], hw_dev + w_off, st);
        }
        try q.downloadSliceOnStream(w_hat_host[e * total ..][0..total], w_hat_dev + w_off, st);
    }

    for (0..cb) |e| {
        try streams[e].synchronize();
        const wh_s = w_hat_host[e * total ..][0..total];
        const met = if (has_any_h and h_f32_dev != 0 and ldl_ok[e])
            try blas_metrics.refitAndMetricsFromHw(gpa, w_srcs[e], wh_s, tmp_host[e * total ..][0..total], hw_host[e * total ..][0..total], svh_list[e], k_pad, n_pad, k_orig, n_orig, opts.refit_svh)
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
