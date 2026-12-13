//! Versioned v3 C-ABI entry points: continuous options, PreparedHessian reuse, batched MoE, and distortion probe.
const std = @import("std");
const params = @import("params.zig");
const metal_engine = @import("metal_engine.zig");
const metal_prepared = @import("metal_prepared.zig");
const metal_batch = @import("metal_batch.zig");
const c_api = @import("c_api.zig");

const gpa = std.heap.c_allocator;
const TfExl3Ctx = c_api.TfExl3Ctx;
const TfExl3Result = c_api.TfExl3Result;

/// Versioned v3 C-ABI options struct (64 bytes, continuous f32 alpha/gamma and v3 algorithm flags).
pub const TfExl3OptionsV3 = extern struct {
    struct_size: u32 = @sizeOf(TfExl3OptionsV3),
    halves: u16 = 8,
    codebook: u8 = 2,
    transpose_nk: u8 = 1,
    out_scales: u8 = 1,
    refit_svh: u8 = 1,
    fast_sram: u8 = 0,
    refine_pass: u8 = 0,
    per_group_g: u8 = 0,
    intra_tile_weights: u8 = 0,
    block_actorder: u8 = 0,
    pad0: u8 = 0,
    tile_batch: u32 = 0,
    workspace_mib: u32 = 0,
    suh_alpha: f32 = 0.0,
    svh_gamma: f32 = 0.0,
    seed: u64 = 0,
    damp: f64 = 0.0,
    reserved: [2]u64 = .{ 0, 0 },
};

/// Opaque C-ABI handle owning a pre-rotated, pre-factored Hessian reusable across projections.
pub const TfExl3Prepared = struct {
    inner: metal_prepared.PreparedHessian,
};

comptime {
    if (@sizeOf(TfExl3OptionsV3) != 64) @compileError("TfExl3OptionsV3 ABI size mismatch");
}

fn parseV3Options(ctx: *TfExl3Ctx, o: *const TfExl3OptionsV3, out_sens: ?[]const f32) ?params.Options {
    if (o.struct_size != @sizeOf(TfExl3OptionsV3)) {
        ctx.setError("TfExl3OptionsV3 struct_size mismatch: got {d}, expected {d}", .{ o.struct_size, @sizeOf(TfExl3OptionsV3) });
        return null;
    }
    const cb = c_api.parseCodebook(o.codebook) orelse {
        ctx.setError("invalid codebook id {d}", .{o.codebook});
        return null;
    };
    const defaults: params.Options = .{};
    const opts: params.Options = .{
        .width = .{ .halves = o.halves },
        .codebook = cb,
        .seed = if (o.seed == 0) defaults.seed else o.seed,
        .out_scales = o.out_scales != 0,
        .refit_svh = o.refit_svh != 0,
        .damp = if (!std.math.isFinite(o.damp) or o.damp <= 0.0) defaults.damp else o.damp,
        .tile_batch = o.tile_batch,
        .workspace_mib = if (o.workspace_mib == 0) ctx.default_workspace_mib else o.workspace_mib,
        .fast_sram = o.fast_sram != 0,
        .refine_pass = o.refine_pass != 0,
        .suh_alpha = o.suh_alpha,
        .svh_gamma = o.svh_gamma,
        .out_sens = out_sens,
        .per_group_g = o.per_group_g != 0,
        .intra_tile_weights = o.intra_tile_weights != 0,
        .block_actorder = o.block_actorder != 0,
    };
    params.validateOptions(opts) catch |err| {
        ctx.setError("invalid v3 options: {s}", .{@errorName(err)});
        return null;
    };
    return opts;
}

fn fillResult(out: *TfExl3Result, layer: *params.QuantizedLayer) void {
    out.* = .{
        .trellis = layer.trellis.ptr,
        .suh = @ptrCast(layer.suh.ptr),
        .svh = @ptrCast(layer.svh.ptr),
        .trellis_len = @intCast(layer.trellis.len),
        .k_orig = @intCast(layer.stats.k_orig),
        .n_orig = @intCast(layer.stats.n_orig),
        .k_pad = @intCast(layer.stats.k_pad),
        .n_pad = @intCast(layer.stats.n_pad),
        .rel_err = layer.stats.rel_err,
        .proxy_err = layer.stats.proxy_err,
        .snr_db = layer.stats.snr_db,
        .damp_used = layer.stats.damp_used,
        .halves = layer.width.halves,
        .codebook = c_api.codebookCode(layer.codebook),
        .data_free = @intFromBool(layer.stats.data_free),
        .reserved = 0,
    };
    layer.* = undefined;
}

fn errCode(err: anyerror) i32 {
    return switch (err) {
        error.OutOfMemory => -4,
        error.UnsupportedExl3Width => -2,
        error.InvalidShape, error.InvalidDamping, error.NonFiniteWeight => -3,
        else => -5,
    };
}

/// Quantizes one projection with full v3 options (continuous alpha/gamma, per_group_g, actorder, row weights).
pub export fn tf_exl3_quantize_layer_v3(
    ctx_opt: ?*TfExl3Ctx,
    w_ptr_opt: ?[*]const f32,
    k_orig_u64: u64,
    n_orig_u64: u64,
    h_f64_opt: ?[*]const f64,
    h_f32_opt: ?[*]const f32,
    out_sens_opt: ?[*]const f32,
    opts_opt: ?*const TfExl3OptionsV3,
    out_opt: ?*TfExl3Result,
    w_hat_out_opt: ?[*]f32,
) callconv(.c) i32 {
    const ctx = ctx_opt orelse {
        c_api.setGlobalError("ctx is null", .{});
        return -1;
    };
    ctx.clearError();
    const out = out_opt orelse {
        ctx.setError("out_result is null", .{});
        return -1;
    };
    out.* = .{};
    const w_ptr = w_ptr_opt orelse {
        ctx.setError("w_ptr is null", .{});
        return -1;
    };
    const c_opts = opts_opt orelse {
        ctx.setError("opts_v3 is null", .{});
        return -1;
    };
    const k_orig = std.math.cast(usize, k_orig_u64) orelse return -3;
    const n_orig = std.math.cast(usize, n_orig_u64) orelse return -3;
    if (k_orig == 0 or n_orig == 0 or (h_f64_opt != null and h_f32_opt != null)) return -3;
    const opts = parseV3Options(ctx, c_opts, if (out_sens_opt) |sp| sp[0..n_orig] else null) orelse return -2;

    const w_elems = std.math.mul(usize, k_orig, n_orig) catch return -3;
    var owned_w: ?[]f32 = null;
    defer if (owned_w) |b| gpa.free(b);
    const w_kn: []const f32 = if (c_opts.transpose_nk != 0) blk: {
        const tmp = gpa.alloc(f32, w_elems) catch return -4;
        owned_w = tmp;
        c_api.transposeNkToKn(w_ptr[0..w_elems], tmp, k_orig, n_orig);
        break :blk tmp;
    } else w_ptr[0..w_elems];

    const h_elems = if (h_f64_opt != null or h_f32_opt != null) (std.math.mul(usize, k_orig, k_orig) catch return -3) else 0;
    var owned_hat: ?[]f32 = null;
    defer if (owned_hat) |b| gpa.free(b);
    const hat_kn: ?[]f32 = if (w_hat_out_opt) |hp| blk: {
        if (c_opts.transpose_nk == 0) break :blk hp[0..w_elems];
        const tmp = gpa.alloc(f32, w_elems) catch return -4;
        owned_hat = tmp;
        break :blk tmp;
    } else null;

    var layer = (if (h_f32_opt) |h32|
        ctx.quantizer.quantizeLayerWithDeqF32(gpa, w_kn, k_orig, n_orig, h32[0..h_elems], opts, hat_kn)
    else
        ctx.quantizer.quantizeLayerWithDeq(gpa, w_kn, k_orig, n_orig, if (h_f64_opt) |h64| h64[0..h_elems] else null, opts, hat_kn)) catch |err| {
        ctx.setError("quantizeLayer v3 failed: {s}", .{@errorName(err)});
        return errCode(err);
    };
    if (w_hat_out_opt) |hp| if (c_opts.transpose_nk != 0) c_api.transposeNkToKn(owned_hat.?, hp[0..w_elems], n_orig, k_orig);
    fillResult(out, &layer);
    return 0;
}

/// Pre-rotates and factors a Hessian once for reuse across multiple projections sharing the same input space.
pub export fn tf_exl3_prepare_hessian(
    ctx_opt: ?*TfExl3Ctx,
    h_f64_opt: ?[*]const f64,
    h_f32_opt: ?[*]const f32,
    k_orig_u64: u64,
    ref_w_opt: ?[*]const f32,
    ref_n_orig_u64: u64,
    opts_opt: ?*const TfExl3OptionsV3,
    out_prep_opt: ?*?*TfExl3Prepared,
) callconv(.c) i32 {
    const ctx = ctx_opt orelse {
        c_api.setGlobalError("ctx is null", .{});
        return -1;
    };
    ctx.clearError();
    const out_prep = out_prep_opt orelse return -1;
    out_prep.* = null;
    const c_opts = opts_opt orelse return -1;
    const k_orig = std.math.cast(usize, k_orig_u64) orelse return -3;
    const ref_n = std.math.cast(usize, ref_n_orig_u64) orelse return -3;
    if (k_orig == 0 or (h_f64_opt != null and h_f32_opt != null)) return -3;
    const opts = parseV3Options(ctx, c_opts, null) orelse return -2;

    var owned_ref: ?[]f32 = null;
    defer if (owned_ref) |b| gpa.free(b);
    const ref_kn: ?[]const f32 = if (ref_w_opt) |rp| blk: {
        if (ref_n == 0) return -3;
        const elems = std.math.mul(usize, k_orig, ref_n) catch return -3;
        if (c_opts.transpose_nk != 0) {
            const tmp = gpa.alloc(f32, elems) catch return -4;
            owned_ref = tmp;
            c_api.transposeNkToKn(rp[0..elems], tmp, k_orig, ref_n);
            break :blk tmp;
        }
        break :blk rp[0..elems];
    } else null;

    const kk = std.math.mul(usize, k_orig, k_orig) catch return -3;
    const prep = metal_prepared.prepareHessian(
        &ctx.quantizer,
        gpa,
        if (h_f64_opt) |p| p[0..kk] else null,
        if (h_f32_opt) |p| p[0..kk] else null,
        k_orig,
        ref_kn,
        ref_n,
        opts,
    ) catch |err| {
        ctx.setError("prepareHessian failed: {s}", .{@errorName(err)});
        return errCode(err);
    };
    const box = gpa.create(TfExl3Prepared) catch {
        var tmp = prep;
        tmp.deinit(gpa);
        return -4;
    };
    box.* = .{ .inner = prep };
    out_prep.* = box;
    return 0;
}

/// Frees a PreparedHessian handle created by `tf_exl3_prepare_hessian`.
pub export fn tf_exl3_free_hessian(prep_opt: ?*TfExl3Prepared) callconv(.c) void {
    const prep = prep_opt orelse return;
    prep.inner.deinit(gpa);
    gpa.destroy(prep);
}

/// Quantizes one projection reusing a PreparedHessian (zero Hessian rotation or Cholesky).
pub export fn tf_exl3_quantize_prepared_v3(
    ctx_opt: ?*TfExl3Ctx,
    prep_opt: ?*const TfExl3Prepared,
    w_ptr_opt: ?[*]const f32,
    n_orig_u64: u64,
    out_sens_opt: ?[*]const f32,
    opts_opt: ?*const TfExl3OptionsV3,
    out_opt: ?*TfExl3Result,
    w_hat_out_opt: ?[*]f32,
) callconv(.c) i32 {
    const ctx = ctx_opt orelse return -1;
    ctx.clearError();
    const prep = prep_opt orelse return -1;
    const out = out_opt orelse return -1;
    out.* = .{};
    const w_ptr = w_ptr_opt orelse return -1;
    const c_opts = opts_opt orelse return -1;
    const n_orig = std.math.cast(usize, n_orig_u64) orelse return -3;
    if (n_orig == 0) return -3;
    const opts = parseV3Options(ctx, c_opts, if (out_sens_opt) |sp| sp[0..n_orig] else null) orelse return -2;

    const k_orig = prep.inner.k_orig;
    const w_elems = std.math.mul(usize, k_orig, n_orig) catch return -3;
    var owned_w: ?[]f32 = null;
    defer if (owned_w) |b| gpa.free(b);
    const w_kn: []const f32 = if (c_opts.transpose_nk != 0) blk: {
        const tmp = gpa.alloc(f32, w_elems) catch return -4;
        owned_w = tmp;
        c_api.transposeNkToKn(w_ptr[0..w_elems], tmp, k_orig, n_orig);
        break :blk tmp;
    } else w_ptr[0..w_elems];

    var owned_hat: ?[]f32 = null;
    defer if (owned_hat) |b| gpa.free(b);
    const hat_kn: ?[]f32 = if (w_hat_out_opt) |hp| blk: {
        if (c_opts.transpose_nk == 0) break :blk hp[0..w_elems];
        const tmp = gpa.alloc(f32, w_elems) catch return -4;
        owned_hat = tmp;
        break :blk tmp;
    } else null;

    var layer = metal_prepared.quantizeWithPrepared(&ctx.quantizer, gpa, &prep.inner, w_kn, n_orig, opts, hat_kn) catch |err| {
        ctx.setError("quantizeWithPrepared failed: {s}", .{@errorName(err)});
        return errCode(err);
    };
    if (w_hat_out_opt) |hp| if (c_opts.transpose_nk != 0) c_api.transposeNkToKn(owned_hat.?, hp[0..w_elems], n_orig, k_orig);
    fillResult(out, &layer);
    return 0;
}

/// Quantizes `batch_count` homogeneous matrices with per-expert FP32 Hessians concurrently on GPU.
pub export fn tf_exl3_quantize_batch_v3(
    ctx_opt: ?*TfExl3Ctx,
    batch_count_u64: u64,
    w_ptrs_opt: ?[*]const [*]const f32,
    h_f32_ptrs_opt: ?[*]const [*]const f32,
    k_orig_u64: u64,
    n_orig_u64: u64,
    opts_opt: ?*const TfExl3OptionsV3,
    out_results_opt: ?[*]TfExl3Result,
    w_hat_ptrs_opt: ?[*]const ?[*]f32,
) callconv(.c) i32 {
    const ctx = ctx_opt orelse return -1;
    ctx.clearError();
    const count = std.math.cast(usize, batch_count_u64) orelse return -3;
    if (count == 0) return 0;
    const w_ptrs = w_ptrs_opt orelse return -1;
    const out_results = out_results_opt orelse return -1;
    const c_opts = opts_opt orelse return -1;
    const k_orig = std.math.cast(usize, k_orig_u64) orelse return -3;
    const n_orig = std.math.cast(usize, n_orig_u64) orelse return -3;
    if (k_orig == 0 or n_orig == 0) return -3;
    const opts = parseV3Options(ctx, c_opts, null) orelse return -2;

    const w_elems = std.math.mul(usize, k_orig, n_orig) catch return -3;
    const kk = std.math.mul(usize, k_orig, k_orig) catch return -3;
    const w_slices = gpa.alloc([]const f32, count) catch return -4;
    defer gpa.free(w_slices);
    const owned_ws = gpa.alloc(?[]f32, count) catch return -4;
    @memset(owned_ws, null);
    defer {
        for (owned_ws) |b| if (b) |s| gpa.free(s);
        gpa.free(owned_ws);
    }
    for (0..count) |i| {
        if (c_opts.transpose_nk != 0) {
            const tmp = gpa.alloc(f32, w_elems) catch return -4;
            owned_ws[i] = tmp;
            c_api.transposeNkToKn(w_ptrs[i][0..w_elems], tmp, k_orig, n_orig);
            w_slices[i] = tmp;
        } else w_slices[i] = w_ptrs[i][0..w_elems];
    }

    var h_slices_owned: ?[][]const f32 = null;
    defer if (h_slices_owned) |hs| gpa.free(hs);
    if (h_f32_ptrs_opt) |hp| {
        const hs = gpa.alloc([]const f32, count) catch return -4;
        for (0..count) |i| hs[i] = hp[i][0..kk];
        h_slices_owned = hs;
    }

    var wh_slices_owned: ?[]?[]f32 = null;
    var owned_hats: ?[]?[]f32 = null;
    defer {
        if (owned_hats) |oh| {
            for (oh) |b| if (b) |s| gpa.free(s);
            gpa.free(oh);
        }
        if (wh_slices_owned) |ws| gpa.free(ws);
    }
    if (w_hat_ptrs_opt) |whp| {
        const ws = gpa.alloc(?[]f32, count) catch return -4;
        const oh = gpa.alloc(?[]f32, count) catch {
            gpa.free(ws);
            return -4;
        };
        @memset(oh, null);
        wh_slices_owned = ws;
        owned_hats = oh;
        for (0..count) |i| {
            if (whp[i]) |dst| {
                if (c_opts.transpose_nk != 0) {
                    const tmp = gpa.alloc(f32, w_elems) catch return -4;
                    oh[i] = tmp;
                    ws[i] = tmp;
                } else ws[i] = dst[0..w_elems];
            } else ws[i] = null;
        }
    }

    const layers = metal_batch.quantizeBatchWithHessians(&ctx.quantizer, gpa, w_slices, h_slices_owned, k_orig, n_orig, opts, wh_slices_owned) catch |err| {
        ctx.setError("quantizeBatchWithHessians failed: {s}", .{@errorName(err)});
        return errCode(err);
    };
    defer gpa.free(layers);

    for (0..count) |i| {
        if (w_hat_ptrs_opt) |whp| if (whp[i]) |dst| if (c_opts.transpose_nk != 0) {
            c_api.transposeNkToKn(owned_hats.?[i].?, dst[0..w_elems], n_orig, k_orig);
        };
        fillResult(&out_results[i], &layers[i]);
    }
    return 0;
}

/// Quantizes `batch_count` homogeneous matrices sharing one PreparedHessian concurrently on GPU.
pub export fn tf_exl3_quantize_batch_prepared_v3(
    ctx_opt: ?*TfExl3Ctx,
    prep_opt: ?*const TfExl3Prepared,
    batch_count_u64: u64,
    w_ptrs_opt: ?[*]const [*]const f32,
    n_orig_u64: u64,
    opts_opt: ?*const TfExl3OptionsV3,
    out_results_opt: ?[*]TfExl3Result,
    w_hat_ptrs_opt: ?[*]const ?[*]f32,
) callconv(.c) i32 {
    const ctx = ctx_opt orelse return -1;
    ctx.clearError();
    const prep = prep_opt orelse return -1;
    const count = std.math.cast(usize, batch_count_u64) orelse return -3;
    if (count == 0) return 0;
    const w_ptrs = w_ptrs_opt orelse return -1;
    const out_results = out_results_opt orelse return -1;
    const c_opts = opts_opt orelse return -1;
    const k_orig = prep.inner.k_orig;
    const n_orig = std.math.cast(usize, n_orig_u64) orelse return -3;
    if (n_orig == 0) return -3;
    const opts = parseV3Options(ctx, c_opts, null) orelse return -2;

    const w_elems = std.math.mul(usize, k_orig, n_orig) catch return -3;
    const w_slices = gpa.alloc([]const f32, count) catch return -4;
    defer gpa.free(w_slices);
    const owned_ws = gpa.alloc(?[]f32, count) catch return -4;
    @memset(owned_ws, null);
    defer {
        for (owned_ws) |b| if (b) |s| gpa.free(s);
        gpa.free(owned_ws);
    }
    for (0..count) |i| {
        if (c_opts.transpose_nk != 0) {
            const tmp = gpa.alloc(f32, w_elems) catch return -4;
            owned_ws[i] = tmp;
            c_api.transposeNkToKn(w_ptrs[i][0..w_elems], tmp, k_orig, n_orig);
            w_slices[i] = tmp;
        } else w_slices[i] = w_ptrs[i][0..w_elems];
    }

    var wh_slices_owned: ?[]?[]f32 = null;
    var owned_hats: ?[]?[]f32 = null;
    defer {
        if (owned_hats) |oh| {
            for (oh) |b| if (b) |s| gpa.free(s);
            gpa.free(oh);
        }
        if (wh_slices_owned) |ws| gpa.free(ws);
    }
    if (w_hat_ptrs_opt) |whp| {
        const ws = gpa.alloc(?[]f32, count) catch return -4;
        const oh = gpa.alloc(?[]f32, count) catch {
            gpa.free(ws);
            return -4;
        };
        @memset(oh, null);
        wh_slices_owned = ws;
        owned_hats = oh;
        for (0..count) |i| {
            if (whp[i]) |dst| {
                if (c_opts.transpose_nk != 0) {
                    const tmp = gpa.alloc(f32, w_elems) catch return -4;
                    oh[i] = tmp;
                    ws[i] = tmp;
                } else ws[i] = dst[0..w_elems];
            } else ws[i] = null;
        }
    }

    const layers = metal_batch.quantizeBatchWithPrepared(&ctx.quantizer, gpa, &prep.inner, w_slices, n_orig, opts, wh_slices_owned) catch |err| {
        ctx.setError("quantizeBatchWithPrepared failed: {s}", .{@errorName(err)});
        return errCode(err);
    };
    defer gpa.free(layers);

    for (0..count) |i| {
        if (w_hat_ptrs_opt) |whp| if (whp[i]) |dst| if (c_opts.transpose_nk != 0) {
            c_api.transposeNkToKn(owned_hats.?[i].?, dst[0..w_elems], n_orig, k_orig);
        };
        fillResult(&out_results[i], &layers[i]);
    }
    return 0;
}

/// Fast empirical distortion prober measuring sampled-tile proxy_err and snr_db across candidate widths.
pub export fn tf_exl3_probe_distortion(
    ctx_opt: ?*TfExl3Ctx,
    w_ptr_opt: ?[*]const f32,
    k_orig_u64: u64,
    n_orig_u64: u64,
    h_f64_opt: ?[*]const f64,
    h_f32_opt: ?[*]const f32,
    halves_opt: ?[*]const u16,
    n_widths_u64: u64,
    opts_opt: ?*const TfExl3OptionsV3,
    out_proxy_opt: ?[*]f64,
    out_snr_opt: ?[*]f64,
) callconv(.c) i32 {
    const ctx = ctx_opt orelse return -1;
    ctx.clearError();
    const w_ptr = w_ptr_opt orelse return -1;
    const halves_ptr = halves_opt orelse return -1;
    const out_proxy = out_proxy_opt orelse return -1;
    const out_snr = out_snr_opt orelse return -1;
    const c_opts = opts_opt orelse return -1;
    const k_orig = std.math.cast(usize, k_orig_u64) orelse return -3;
    const n_orig = std.math.cast(usize, n_orig_u64) orelse return -3;
    const n_widths = std.math.cast(usize, n_widths_u64) orelse return -3;
    if (k_orig == 0 or n_orig == 0 or n_widths == 0 or (h_f64_opt != null and h_f32_opt != null)) return -3;
    const opts = parseV3Options(ctx, c_opts, null) orelse return -2;

    const w_elems = std.math.mul(usize, k_orig, n_orig) catch return -3;
    var owned_w: ?[]f32 = null;
    defer if (owned_w) |b| gpa.free(b);
    const w_kn: []const f32 = if (c_opts.transpose_nk != 0) blk: {
        const tmp = gpa.alloc(f32, w_elems) catch return -4;
        owned_w = tmp;
        c_api.transposeNkToKn(w_ptr[0..w_elems], tmp, k_orig, n_orig);
        break :blk tmp;
    } else w_ptr[0..w_elems];

    const kk = if (h_f64_opt != null or h_f32_opt != null) (std.math.mul(usize, k_orig, k_orig) catch return -3) else 0;
    metal_prepared.probeDistortion(
        &ctx.quantizer,
        gpa,
        w_kn,
        k_orig,
        n_orig,
        if (h_f64_opt) |p| p[0..kk] else null,
        if (h_f32_opt) |p| p[0..kk] else null,
        halves_ptr[0..n_widths],
        opts,
        out_proxy[0..n_widths],
        out_snr[0..n_widths],
    ) catch |err| {
        ctx.setError("probeDistortion failed: {s}", .{@errorName(err)});
        return errCode(err);
    };
    return 0;
}
