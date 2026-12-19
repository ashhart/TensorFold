//! C-ABI shared library entry points for the Metal/CUDA EXL3 quantizer (`libtf_exl3_quant.{dylib,so}`).
const std = @import("std");
const builtin = @import("builtin");
const params = @import("params.zig");
const pack = @import("pack.zig");
const gpu_engine = if (builtin.os.tag == .macos) @import("metal_engine.zig") else @import("cuda_engine.zig");

const gpa = std.heap.c_allocator;

/// C-ABI per-layer quantization options (32 bytes, natural 8-byte alignment).
pub const TfExl3Options = extern struct {
    halves: u16,
    codebook: u8,
    transpose_nk: u8,
    out_scales: u8,
    refit_svh: u8,
    /// Flags: b0=fast_sram, b1=refine_pass, b2..4=suh_alpha (step*0.05), b5..7=svh_gamma (step*0.05).
    reserved: u16 = 0,
    tile_batch: u32 = 0,
    workspace_mib: u32 = 0,
    seed: u64 = 0,
    damp: f64 = 0.0,
};

/// C-ABI quantized layer output buffers and quality telemetry (104 bytes, natural 8-byte alignment).
pub const TfExl3Result = extern struct {
    trellis: ?[*]i16 = null,
    suh: ?[*]u16 = null,
    svh: ?[*]u16 = null,
    trellis_len: u64 = 0,
    k_orig: u64 = 0,
    n_orig: u64 = 0,
    k_pad: u64 = 0,
    n_pad: u64 = 0,
    rel_err: f64 = 0.0,
    proxy_err: f64 = 0.0,
    snr_db: f64 = 0.0,
    damp_used: f64 = 0.0,
    halves: u16 = 0,
    codebook: u8 = 0,
    data_free: u8 = 0,
    reserved: u32 = 0,
};

comptime {
    if (@sizeOf(TfExl3Options) != 32) @compileError("TfExl3Options ABI size mismatch");
    if (@sizeOf(TfExl3Result) != 104) @compileError("TfExl3Result ABI size mismatch");
}

/// Opaque C-ABI context holding the GPU quantizer pipelines, device, and last error text.
pub const TfExl3Ctx = struct {
    quantizer: gpu_engine.Quantizer,
    default_workspace_mib: u32,
    err_buf: [512]u8 = @splat(0),

    fn setError(self: *TfExl3Ctx, comptime fmt: []const u8, args: anytype) void {
        const msg = std.fmt.bufPrint(&self.err_buf, fmt, args) catch self.err_buf[0 .. self.err_buf.len - 1];
        const term = @min(msg.len, self.err_buf.len - 1);
        self.err_buf[term] = 0;
    }

    fn clearError(self: *TfExl3Ctx) void {
        self.err_buf[0] = 0;
    }
};

threadlocal var global_err_buf: [512]u8 = @splat(0);

fn setGlobalError(comptime fmt: []const u8, args: anytype) void {
    const msg = std.fmt.bufPrint(&global_err_buf, fmt, args) catch global_err_buf[0 .. global_err_buf.len - 1];
    const term = @min(msg.len, global_err_buf.len - 1);
    global_err_buf[term] = 0;
}

fn parseCodebook(code: u8) ?params.Codebook {
    return switch (code) {
        0 => .inst3,
        1 => .mcg,
        2 => .mul1,
        else => null,
    };
}

fn codebookCode(cb: params.Codebook) u8 {
    return switch (cb) {
        .inst3 => 0,
        .mcg => 1,
        .mul1 => 2,
    };
}

fn transposeNkToKn(src_nk: []const f32, dst_kn: []f32, k: usize, n: usize) void {
    const tile: usize = 32;
    const n_tiles = (n + tile - 1) / tile;
    const cpus = if (k * n < 262_144) 1 else (std.Thread.getCpuCount() catch 1);
    const nt = @min(@min(cpus, 16), n_tiles);
    const Ctx = struct { src: []const f32, dst: []f32, k: usize, n: usize, n_tiles: usize };
    const ctx = Ctx{ .src = src_nk, .dst = dst_kn, .k = k, .n = n, .n_tiles = n_tiles };
    const worker = struct {
        fn run(c: Ctx, tid: usize, n_t: usize) void {
            var rt: usize = tid;
            while (rt < c.n_tiles) : (rt += n_t) {
                const r0 = rt * tile;
                const r_end = @min(r0 + tile, c.n);
                var c0: usize = 0;
                while (c0 < c.k) : (c0 += tile) {
                    const c_end = @min(c0 + tile, c.k);
                    var r = r0;
                    while (r < r_end) : (r += 1) {
                        const src_row = c.src[r * c.k ..];
                        var col = c0;
                        while (col < c_end) : (col += 1) {
                            c.dst[col * c.n + r] = src_row[col];
                        }
                    }
                }
            }
        }
    }.run;
    if (nt <= 1) {
        worker(ctx, 0, 1);
        return;
    }
    var threads: [16]std.Thread = undefined;
    var spawned: usize = 0;
    for (1..nt) |tid| {
        threads[spawned] = std.Thread.spawn(.{}, worker, .{ ctx, tid, nt }) catch {
            for (tid..nt) |rem| worker(ctx, rem, nt);
            break;
        };
        spawned += 1;
    }
    worker(ctx, 0, nt);
    for (threads[0..spawned]) |t| t.join();
}

/// Creates a Metal/CUDA EXL3 quantizer context; pass 0 for default workspace budget.
pub export fn tf_exl3_ctx_create(workspace_mib: u32) callconv(.c) ?*TfExl3Ctx {
    global_err_buf[0] = 0;
    const default_mib: u32 = if (workspace_mib == 0) 512 else workspace_mib;
    const ctx = gpa.create(TfExl3Ctx) catch {
        setGlobalError("OutOfMemory allocating TfExl3Ctx", .{});
        return null;
    };
    ctx.* = .{
        .quantizer = gpu_engine.Quantizer.init(gpa, workspace_mib) catch |err| {
            gpa.destroy(ctx);
            setGlobalError("GPU quantizer init failed: {s}", .{@errorName(err)});
            return null;
        },
        .default_workspace_mib = default_mib,
    };
    return ctx;
}

/// Destroys a quantizer context and releases all Metal pipelines and buffers.
pub export fn tf_exl3_ctx_destroy(ctx_opt: ?*TfExl3Ctx) callconv(.c) void {
    const ctx = ctx_opt orelse return;
    ctx.quantizer.deinit();
    gpa.destroy(ctx);
}

/// Quantizes one dense weight matrix [K, N] (or [N, K] if transpose_nk != 0) into EXL3 trellis + scales.
pub export fn tf_exl3_quantize_layer(
    ctx_opt: ?*TfExl3Ctx,
    w_ptr_opt: ?[*]const f32,
    k_orig_u64: u64,
    n_orig_u64: u64,
    h_ptr_opt: ?[*]const f64,
    opts_opt: ?*const TfExl3Options,
    out_opt: ?*TfExl3Result,
) callconv(.c) i32 {
    return tf_exl3_quantize_layer_ex(ctx_opt, w_ptr_opt, k_orig_u64, n_orig_u64, h_ptr_opt, opts_opt, out_opt, null);
}

/// Quantizes one matrix from an FP32 Hessian (`h_ptr_opt`) using GPU FWHT rotation (zero FP64 upcast).
pub export fn tf_exl3_quantize_layer_f32(
    ctx_opt: ?*TfExl3Ctx,
    w_ptr_opt: ?[*]const f32,
    k_orig_u64: u64,
    n_orig_u64: u64,
    h_ptr_opt: ?[*]const f32,
    opts_opt: ?*const TfExl3Options,
    out_opt: ?*TfExl3Result,
    w_hat_out_opt: ?[*]f32,
) callconv(.c) i32 {
    return quantizeLayerDispatch(ctx_opt, w_ptr_opt, k_orig_u64, n_orig_u64, null, h_ptr_opt, null, opts_opt, out_opt, w_hat_out_opt);
}

/// Quantizes one matrix with optional per-output-channel sensitivity vector (`out_sens_opt`, length `n_orig`).
pub export fn tf_exl3_quantize_layer_sens(
    ctx_opt: ?*TfExl3Ctx,
    w_ptr_opt: ?[*]const f32,
    k_orig_u64: u64,
    n_orig_u64: u64,
    h_f64_opt: ?[*]const f64,
    h_f32_opt: ?[*]const f32,
    out_sens_opt: ?[*]const f32,
    opts_opt: ?*const TfExl3Options,
    out_opt: ?*TfExl3Result,
    w_hat_out_opt: ?[*]f32,
) callconv(.c) i32 {
    return quantizeLayerDispatch(ctx_opt, w_ptr_opt, k_orig_u64, n_orig_u64, h_f64_opt, h_f32_opt, out_sens_opt, opts_opt, out_opt, w_hat_out_opt);
}

/// Quantizes one matrix and optionally writes the refitted FP32 weight (`[K, N]` or `[N, K]`) to `w_hat_out`.
pub export fn tf_exl3_quantize_layer_ex(
    ctx_opt: ?*TfExl3Ctx,
    w_ptr_opt: ?[*]const f32,
    k_orig_u64: u64,
    n_orig_u64: u64,
    h_ptr_opt: ?[*]const f64,
    opts_opt: ?*const TfExl3Options,
    out_opt: ?*TfExl3Result,
    w_hat_out_opt: ?[*]f32,
) callconv(.c) i32 {
    return quantizeLayerDispatch(ctx_opt, w_ptr_opt, k_orig_u64, n_orig_u64, h_ptr_opt, null, null, opts_opt, out_opt, w_hat_out_opt);
}

fn quantizeLayerDispatch(
    ctx_opt: ?*TfExl3Ctx,
    w_ptr_opt: ?[*]const f32,
    k_orig_u64: u64,
    n_orig_u64: u64,
    h_f64_opt: ?[*]const f64,
    h_f32_opt: ?[*]const f32,
    out_sens_opt: ?[*]const f32,
    opts_opt: ?*const TfExl3Options,
    out_opt: ?*TfExl3Result,
    w_hat_out_opt: ?[*]f32,
) i32 {
    const ctx = ctx_opt orelse {
        setGlobalError("ctx is null", .{});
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
        ctx.setError("opts is null", .{});
        return -1;
    };
    const k_orig = std.math.cast(usize, k_orig_u64) orelse {
        ctx.setError("k_orig overflows usize", .{});
        return -3;
    };
    const n_orig = std.math.cast(usize, n_orig_u64) orelse {
        ctx.setError("n_orig overflows usize", .{});
        return -3;
    };
    if (k_orig == 0 or n_orig == 0) {
        ctx.setError("k_orig and n_orig must be non-zero", .{});
        return -3;
    }
    if (h_f64_opt != null and h_f32_opt != null) {
        ctx.setError("cannot pass both FP64 and FP32 Hessians", .{});
        return -3;
    }
    const cb = parseCodebook(c_opts.codebook) orelse {
        ctx.setError("invalid codebook id {d}", .{c_opts.codebook});
        return -2;
    };
    const defaults: params.Options = .{};
    const opts: params.Options = .{
        .width = .{ .halves = c_opts.halves },
        .codebook = cb,
        .seed = if (c_opts.seed == 0) defaults.seed else c_opts.seed,
        .out_scales = c_opts.out_scales != 0,
        .refit_svh = c_opts.refit_svh != 0,
        .damp = if (!std.math.isFinite(c_opts.damp) or c_opts.damp <= 0.0) defaults.damp else c_opts.damp,
        .tile_batch = c_opts.tile_batch,
        .workspace_mib = if (c_opts.workspace_mib == 0) ctx.default_workspace_mib else c_opts.workspace_mib,
        .fast_sram = (c_opts.reserved & 1) != 0,
        .refine_pass = (c_opts.reserved & 2) != 0,
        .suh_alpha = @as(f32, @floatFromInt((c_opts.reserved >> 2) & 0x7)) * 0.05,
        .svh_gamma = @as(f32, @floatFromInt((c_opts.reserved >> 5) & 0x7)) * 0.05,
        .out_sens = if (out_sens_opt) |sp| sp[0..n_orig] else null,
    };
    params.validateOptions(opts) catch |err| {
        ctx.setError("invalid options: {s}", .{@errorName(err)});
        return if (err == error.UnsupportedExl3Width) -2 else -3;
    };
    const w_elems = std.math.mul(usize, k_orig, n_orig) catch {
        ctx.setError("weight element count overflow", .{});
        return -3;
    };
    var owned_w: ?[]f32 = null;
    defer if (owned_w) |buf| gpa.free(buf);
    const w_kn: []const f32 = if (c_opts.transpose_nk != 0) blk: {
        const tmp = gpa.alloc(f32, w_elems) catch {
            ctx.setError("OutOfMemory transposing weight matrix", .{});
            return -4;
        };
        owned_w = tmp;
        transposeNkToKn(w_ptr[0..w_elems], tmp, k_orig, n_orig);
        break :blk tmp;
    } else w_ptr[0..w_elems];

    const h_elems = if (h_f64_opt != null or h_f32_opt != null) std.math.mul(usize, k_orig, k_orig) catch {
        ctx.setError("hessian element count overflow", .{});
        return -3;
    } else 0;
    const h_kk_f64: ?[]const f64 = if (h_f64_opt) |hp| hp[0..h_elems] else null;
    const h_kk_f32: ?[]const f32 = if (h_f32_opt) |hp| hp[0..h_elems] else null;

    var owned_hat: ?[]f32 = null;
    defer if (owned_hat) |buf| gpa.free(buf);
    const hat_kn: ?[]f32 = if (w_hat_out_opt) |hp| blk: {
        if (c_opts.transpose_nk == 0) break :blk hp[0..w_elems];
        const tmp = gpa.alloc(f32, w_elems) catch {
            ctx.setError("OutOfMemory allocating w_hat transpose buffer", .{});
            return -4;
        };
        owned_hat = tmp;
        break :blk tmp;
    } else null;

    var layer = (if (h_kk_f32 != null)
        ctx.quantizer.quantizeLayerWithDeqF32(gpa, w_kn, k_orig, n_orig, h_kk_f32, opts, hat_kn)
    else
        ctx.quantizer.quantizeLayerWithDeq(gpa, w_kn, k_orig, n_orig, h_kk_f64, opts, hat_kn)) catch |err| {
        ctx.setError("quantizeLayer failed: {s}", .{@errorName(err)});
        return switch (err) {
            error.OutOfMemory => -4,
            error.UnsupportedExl3Width => -2,
            error.InvalidShape, error.InvalidDamping, error.NonFiniteWeight => -3,
            else => -5,
        };
    };
    if (w_hat_out_opt) |hp| {
        if (c_opts.transpose_nk != 0) transposeNkToKn(owned_hat.?, hp[0..w_elems], n_orig, k_orig);
    }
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
        .codebook = codebookCode(layer.codebook),
        .data_free = @intFromBool(layer.stats.data_free),
        .reserved = 0,
    };
    layer = undefined;
    return 0;
}

/// Frees result buffers returned by `tf_exl3_quantize_layer` and clears pointers.
pub export fn tf_exl3_free_result(result_opt: ?*TfExl3Result) callconv(.c) void {
    const res = result_opt orelse return;
    if (res.trellis) |p| {
        gpa.free(p[0..@intCast(res.trellis_len)]);
        res.trellis = null;
    }
    if (res.suh) |p| {
        gpa.free(p[0..@intCast(res.k_pad)]);
        res.suh = null;
    }
    if (res.svh) |p| {
        gpa.free(p[0..@intCast(res.n_pad)]);
        res.svh = null;
    }
    res.trellis_len = 0;
}

/// Pure-CPU EXL3 dequantization into [k_pad, n_pad] (or [n_pad, k_pad] if transpose_nk != 0) FP32 weights.
pub export fn tf_exl3_dequantize_f32(
    trellis_opt: ?[*]const i16,
    trellis_len_u64: u64,
    suh_opt: ?[*]const u16,
    svh_opt: ?[*]const u16,
    k_pad_u64: u64,
    n_pad_u64: u64,
    halves: u16,
    codebook_id: u8,
    transpose_nk: u8,
    out_w_opt: ?[*]f32,
) callconv(.c) i32 {
    global_err_buf[0] = 0;
    const trellis_ptr = trellis_opt orelse {
        setGlobalError("trellis_ptr is null", .{});
        return -1;
    };
    const suh_ptr = suh_opt orelse {
        setGlobalError("suh_ptr is null", .{});
        return -1;
    };
    const svh_ptr = svh_opt orelse {
        setGlobalError("svh_ptr is null", .{});
        return -1;
    };
    const out_ptr = out_w_opt orelse {
        setGlobalError("out_w_ptr is null", .{});
        return -1;
    };
    const k_pad = std.math.cast(usize, k_pad_u64) orelse {
        setGlobalError("k_pad overflows usize", .{});
        return -3;
    };
    const n_pad = std.math.cast(usize, n_pad_u64) orelse {
        setGlobalError("n_pad overflows usize", .{});
        return -3;
    };
    const trellis_len = std.math.cast(usize, trellis_len_u64) orelse {
        setGlobalError("trellis_len overflows usize", .{});
        return -3;
    };
    const cb = parseCodebook(codebook_id) orelse {
        setGlobalError("invalid codebook id {d}", .{codebook_id});
        return -2;
    };
    const width: params.Width = .{ .halves = halves };
    params.validateOptions(.{ .width = width, .codebook = cb }) catch |err| {
        setGlobalError("invalid dequant options: {s}", .{@errorName(err)});
        return if (err == error.UnsupportedExl3Width) -2 else -3;
    };
    const elems = std.math.mul(usize, k_pad, n_pad) catch {
        setGlobalError("output size overflow", .{});
        return -3;
    };
    const suh: []const f16 = @as([*]const f16, @ptrCast(suh_ptr))[0..k_pad];
    const svh: []const f16 = @as([*]const f16, @ptrCast(svh_ptr))[0..n_pad];
    const trellis = trellis_ptr[0..trellis_len];

    if (transpose_nk == 0) {
        pack.dequantizeLayerF32(width, cb, trellis, suh, svh, k_pad, n_pad, out_ptr[0..elems]) catch |err| {
            setGlobalError("dequantizeLayerF32 failed: {s}", .{@errorName(err)});
            return -3;
        };
        return 0;
    }

    const tmp_kn = gpa.alloc(f32, elems) catch {
        setGlobalError("OutOfMemory allocating transpose buffer", .{});
        return -4;
    };
    defer gpa.free(tmp_kn);
    pack.dequantizeLayerF32(width, cb, trellis, suh, svh, k_pad, n_pad, tmp_kn) catch |err| {
        setGlobalError("dequantizeLayerF32 failed: {s}", .{@errorName(err)});
        return -3;
    };
    transposeNkToKn(tmp_kn, out_ptr[0..elems], n_pad, k_pad);
    return 0;
}

/// Computes H[k, k] = alpha * (X[m, k]^T @ X[m, k]) + beta * H[k, k] via CUDA cuBLAS Tensor Core TF32/FP32.
pub export fn tf_exl3_hessian_outer_f32(
    ctx_opt: ?*TfExl3Ctx,
    x_ptr_opt: ?[*]const f32,
    m_u64: u64,
    k_u64: u64,
    h_io_opt: ?[*]f32,
    alpha: f32,
    beta: f32,
    use_tf32: u8,
) callconv(.c) i32 {
    const ctx = ctx_opt orelse {
        setGlobalError("ctx is null", .{});
        return -1;
    };
    ctx.clearError();
    if (comptime !@hasDecl(gpu_engine.Quantizer, "hessianOuterF32")) {
        ctx.setError("hessianOuterF32 requires CUDA backend", .{});
        return -5;
    }
    const x_ptr = x_ptr_opt orelse {
        ctx.setError("x_ptr is null", .{});
        return -1;
    };
    const h_ptr = h_io_opt orelse {
        ctx.setError("h_io is null", .{});
        return -1;
    };
    const m = std.math.cast(usize, m_u64) orelse {
        ctx.setError("m overflows usize", .{});
        return -3;
    };
    const k = std.math.cast(usize, k_u64) orelse {
        ctx.setError("k overflows usize", .{});
        return -3;
    };
    const x_len = std.math.mul(usize, m, k) catch {
        ctx.setError("x size overflow", .{});
        return -3;
    };
    const h_len = std.math.mul(usize, k, k) catch {
        ctx.setError("h size overflow", .{});
        return -3;
    };
    ctx.quantizer.hessianOuterF32(x_ptr[0..x_len], m, k, h_ptr[0..h_len], alpha, beta, use_tf32 != 0) catch |err| {
        ctx.setError("hessianOuterF32 failed: {s}", .{@errorName(err)});
        return -5;
    };
    return 0;
}

/// Returns the null-terminated last error string for `ctx`, or the global error if `ctx` is null.
pub export fn tf_exl3_last_error(ctx_opt: ?*const TfExl3Ctx) callconv(.c) [*:0]const u8 {
    if (ctx_opt) |ctx| return @ptrCast(&ctx.err_buf);
    return @ptrCast(&global_err_buf);
}
