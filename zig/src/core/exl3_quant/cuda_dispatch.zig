//! CUDA kernel launch wrappers for EXL3 FWHT, full-SRAM/Beam Viterbi, LDLQ updates, and refit SGEMM.
const std = @import("std");
const cuda = @import("cuda");
const params = @import("params.zig");
const cuda_pipelines = @import("cuda_pipelines.zig");

const DevPtr = cuda.abi.DevicePtr;

pub const FwhtArgs = extern struct {
    k: u32,
    n: u32,
    scale_mode: u32,
    pad0: u32 = 0,
};

pub const LdlqArgs = extern struct {
    k: u32,
    n: u32,
    block_k: u32,
    hat_row: u32,
    row_start: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const ViterbiArgs = extern struct {
    n: u32,
    strip_row: u32,
    hat_row: u32,
    tile_n_start: u32,
    batch_tiles: u32,
    halves: u32,
    q_stride: u32,
    trellis_base: u32,
    write_deq: u32,
    codebook: u32,
    pred_pack_shift: u32,
    flags: u32 = 0,
};

pub fn codebookId(cb: params.Codebook) u32 {
    return switch (cb) {
        .inst3 => 0,
        .mcg => 1,
        .mul1 => 2,
    };
}

pub fn predPackShift(width: params.Width) u32 {
    const max_k = params.maxStepBits(width);
    if (max_k <= 2) return 2;
    if (max_k <= 4) return 1;
    return 0;
}

pub fn predBytesPerStep(width: params.Width, fast_sram: bool) usize {
    if (fast_sram and hasBeam(width.halves)) return 1024 * @sizeOf(u16);
    const q_stride: usize = @as(usize, 1) << @intCast(16 - @as(u6, params.minStepBits(width)));
    return q_stride >> @intCast(predPackShift(width));
}

pub fn hasBeam(halves: u16) bool {
    return switch (halves) {
        4, 5, 6, 7 => true,
        else => false,
    };
}

fn sramSharedBytes(halves: u16) u32 {
    if ((halves & 1) == 0) {
        const k: u6 = @intCast(halves >> 1);
        const q: u32 = @as(u32, 1) << @intCast(16 - k);
        if (k <= 3) {
            const swiz = q + (q >> 8);
            return std.mem.alignForward(u32, swiz * 2, 16);
        }
        if (k == 4) {
            const swiz = q + (q >> 8);
            return std.mem.alignForward(u32, swiz * 4, 16);
        }
        return q * 4;
    }
    const k0: u6 = @intCast((halves - 1) >> 1);
    const k1: u6 = k0 + 1;
    const q0: u32 = @as(u32, 1) << @intCast(16 - k0);
    const q1: u32 = @as(u32, 1) << @intCast(16 - k1);
    return (q0 + q1) * 2;
}

fn sramThreads(halves: u16) u32 {
    if ((halves & 1) == 1) return 512;
    const k = halves >> 1;
    return if (k <= 4) 512 else 256;
}

pub fn launchBuildLut(pipes: *const cuda_pipelines.Pipelines, stream: cuda.Stream, lut_ptr: DevPtr, cb: params.Codebook) !void {
    var args: cuda.Args = .{};
    args.add(lut_ptr);
    args.add(codebookId(cb));
    try cuda.launch.launch(pipes.build_lut, .{ .grid = .{ .x = 256 }, .block = .{ .x = 256 }, .pdl = pipes.pdl }, stream, &args);
}

pub fn launchFwhtRows(
    pipes: *const cuda_pipelines.Pipelines,
    stream: cuda.Stream,
    src: DevPtr,
    dst: DevPtr,
    scale: DevPtr,
    k: usize,
    n: usize,
    scale_mode: u32,
) !void {
    const fargs = FwhtArgs{ .k = @intCast(k), .n = @intCast(n), .scale_mode = scale_mode };
    var args: cuda.Args = .{};
    args.add(src);
    args.add(dst);
    args.add(scale);
    args.add(fargs);
    const cfg: cuda.Config = .{
        .grid = .{ .x = @intCast(n / params.hadamard_dim), .y = @intCast((k + 7) / 8) },
        .block = .{ .x = 256 },
        .pdl = pipes.pdl,
    };
    try cuda.launch.launch(pipes.fwht_rows, cfg, stream, &args);
}

pub fn launchFwhtCols(
    pipes: *const cuda_pipelines.Pipelines,
    stream: cuda.Stream,
    src: DevPtr,
    dst: DevPtr,
    scale: DevPtr,
    k: usize,
    n: usize,
    scale_mode: u32,
) !void {
    const fargs = FwhtArgs{ .k = @intCast(k), .n = @intCast(n), .scale_mode = scale_mode };
    var args: cuda.Args = .{};
    args.add(src);
    args.add(dst);
    args.add(scale);
    args.add(fargs);
    const cfg: cuda.Config = .{
        .grid = .{ .x = @intCast((n + 31) / 32), .y = @intCast(k / params.hadamard_dim) },
        .block = .{ .x = 256 },
        .pdl = pipes.pdl,
    };
    try cuda.launch.launch(pipes.fwht_cols, cfg, stream, &args);
}

pub fn launchViterbi(
    pipes: *const cuda_pipelines.Pipelines,
    stream: cuda.Stream,
    lut_ptr: DevPtr,
    pred_ptr: DevPtr,
    rw_ptr_opt: ?DevPtr,
    w_in: DevPtr,
    w_hat: DevPtr,
    trellis: DevPtr,
    vargs_in: ViterbiArgs,
    fast_sram: bool,
) !void {
    var vargs = vargs_in;
    vargs.flags = if (rw_ptr_opt != null) 1 else 0;
    const rw_ptr: DevPtr = rw_ptr_opt orelse 0;
    var args: cuda.Args = .{};
    args.add(w_in);
    args.add(w_hat);
    args.add(trellis);
    args.add(lut_ptr);
    args.add(pred_ptr);
    args.add(rw_ptr);
    args.add(vargs);

    const halves: u16 = @intCast(vargs.halves);
    if (fast_sram and hasBeam(halves)) {
        const func = switch (halves) {
            4 => pipes.beam_h4,
            5 => pipes.beam_h5,
            6 => pipes.beam_h6,
            7 => pipes.beam_h7,
            else => unreachable,
        };
        try cuda.launch.launch(func, .{ .grid = .{ .x = vargs.batch_tiles }, .block = .{ .x = 256 }, .pdl = pipes.pdl }, stream, &args);
        return;
    }

    const func = if ((halves & 1) == 0)
        pipes.sram_k[(halves >> 1) - 1]
    else switch (halves) {
        3 => pipes.sram_h3,
        5 => pipes.sram_h5,
        7 => pipes.sram_h7,
        else => return error.UnsupportedExl3Width,
    };
    const cfg: cuda.Config = .{
        .grid = .{ .x = vargs.batch_tiles },
        .block = .{ .x = sramThreads(halves) },
        .shared = sramSharedBytes(halves),
        .pdl = pipes.pdl,
    };
    try cuda.launch.launch(func, cfg, stream, &args);
}

pub fn launchViterbiStrip(
    pipes: *const cuda_pipelines.Pipelines,
    stream: cuda.Stream,
    lut_ptr: DevPtr,
    pred_ptr: DevPtr,
    rw_ptr_opt: ?DevPtr,
    w_in: DevPtr,
    w_hat: DevPtr,
    trellis: DevPtr,
    n_pad: usize,
    strip_row: u32,
    hat_row: u32,
    trellis_base: usize,
    tiles_n: usize,
    width: params.Width,
    codebook: params.Codebook,
    write_deq: bool,
    fast_sram: bool,
) !void {
    const q_stride: u32 = @intCast(@as(usize, 1) << @intCast(16 - @as(u6, params.minStepBits(width))));
    try launchViterbi(pipes, stream, lut_ptr, pred_ptr, rw_ptr_opt, w_in, w_hat, trellis, .{
        .n = @intCast(n_pad),
        .strip_row = strip_row,
        .hat_row = hat_row,
        .tile_n_start = 0,
        .batch_tiles = @intCast(tiles_n),
        .halves = width.halves,
        .q_stride = q_stride,
        .trellis_base = @intCast(trellis_base),
        .write_deq = if (write_deq) 1 else 0,
        .codebook = codebookId(codebook),
        .pred_pack_shift = predPackShift(width),
    }, fast_sram);
}

pub fn launchLdlqUpdate(
    pipes: *const cuda_pipelines.Pipelines,
    stream: cuda.Stream,
    t_mat: DevPtr,
    u_mat: DevPtr,
    w_orig: DevPtr,
    w_hat: DevPtr,
    k_pad: usize,
    n_pad: usize,
    block_k: u32,
    row_start: u32,
) !void {
    if (block_k <= row_start) return;
    const largs = LdlqArgs{
        .k = @intCast(k_pad),
        .n = @intCast(n_pad),
        .block_k = block_k,
        .hat_row = block_k,
        .row_start = row_start,
    };
    var args: cuda.Args = .{};
    args.add(t_mat);
    args.add(u_mat);
    args.add(w_orig);
    args.add(w_hat);
    args.add(largs);
    const rows = block_k - row_start;
    const cfg: cuda.Config = .{
        .grid = .{ .x = @intCast((n_pad + 31) / 32), .y = @intCast((rows + 31) / 32) },
        .block = .{ .x = 256 },
        .pdl = pipes.pdl,
    };
    try cuda.launch.launch(pipes.ldlq_update, cfg, stream, &args);
}

pub fn launchLdlqUpdate128(
    pipes: *const cuda_pipelines.Pipelines,
    stream: cuda.Stream,
    t_mat: DevPtr,
    u_mat: DevPtr,
    w_orig: DevPtr,
    w_hat: DevPtr,
    k_pad: usize,
    n_pad: usize,
    block_k: u32,
) !void {
    if (block_k == 0) return;
    const largs = LdlqArgs{
        .k = @intCast(k_pad),
        .n = @intCast(n_pad),
        .block_k = block_k,
        .hat_row = block_k,
        .row_start = 0,
    };
    var args: cuda.Args = .{};
    args.add(t_mat);
    args.add(u_mat);
    args.add(w_orig);
    args.add(w_hat);
    args.add(largs);
    const cfg: cuda.Config = .{
        .grid = .{ .x = @intCast((n_pad + 63) / 64), .y = @intCast((block_k + 63) / 64) },
        .block = .{ .x = 256 },
        .pdl = pipes.pdl,
    };
    try cuda.launch.launch(pipes.ldlq_update_128, cfg, stream, &args);
}

pub fn launchSgemmPair(
    pipes: *const cuda_pipelines.Pipelines,
    stream: cuda.Stream,
    a_mat: DevPtr,
    b0_mat: DevPtr,
    b1_mat: DevPtr,
    c0_mat: DevPtr,
    c1_mat: DevPtr,
    k_pad: usize,
    n_pad: usize,
) !void {
    const largs = LdlqArgs{
        .k = @intCast(k_pad),
        .n = @intCast(n_pad),
        .block_k = 0,
        .hat_row = 0,
        .row_start = 0,
    };
    var args: cuda.Args = .{};
    args.add(a_mat);
    args.add(b0_mat);
    args.add(b1_mat);
    args.add(c0_mat);
    args.add(c1_mat);
    args.add(largs);
    const cfg: cuda.Config = .{
        .grid = .{ .x = @intCast((n_pad + 63) / 64), .y = @intCast((k_pad + 63) / 64) },
        .block = .{ .x = 256 },
        .pdl = pipes.pdl,
    };
    try cuda.launch.launch(pipes.sgemm_nn_pair, cfg, stream, &args);
}

pub fn launchLdlqSuperblock(
    pipes: *const cuda_pipelines.Pipelines,
    stream: cuda.Stream,
    lut_ptr: DevPtr,
    pred_ptr: DevPtr,
    rw_ptr_opt: ?DevPtr,
    t_mat: DevPtr,
    u_mat: DevPtr,
    w_rot: DevPtr,
    w_hat: DevPtr,
    trellis: DevPtr,
    k_pad: usize,
    n_pad: usize,
    sb: usize,
    batch: usize,
    width: params.Width,
    codebook: params.Codebook,
    fast_sram: bool,
) !void {
    const tiles_n = n_pad / params.tile_dim;
    const sb_start: u32 = @intCast(sb * 128);
    const q_stride: u32 = @intCast(@as(usize, 1) << @intCast(16 - @as(u6, params.minStepBits(width))));
    var s: usize = 8;
    while (s > 0) {
        s -= 1;
        const strip_idx = sb * 8 + s;
        const strip_row: u32 = @intCast(strip_idx * params.tile_dim);
        var tn0: usize = 0;
        while (tn0 < tiles_n) {
            const cnt = @min(batch, tiles_n - tn0);
            try launchViterbi(pipes, stream, lut_ptr, pred_ptr, rw_ptr_opt, t_mat, w_hat, trellis, .{
                .n = @intCast(n_pad),
                .strip_row = strip_row,
                .hat_row = strip_row,
                .tile_n_start = @intCast(tn0),
                .batch_tiles = @intCast(cnt),
                .halves = width.halves,
                .q_stride = q_stride,
                .trellis_base = @intCast(strip_idx * tiles_n + tn0),
                .write_deq = 1,
                .codebook = codebookId(codebook),
                .pred_pack_shift = predPackShift(width),
            }, fast_sram);
            tn0 += cnt;
        }
        if (s > 0) {
            try launchLdlqUpdate(pipes, stream, t_mat, u_mat, w_rot, w_hat, k_pad, n_pad, strip_row, sb_start);
        }
    }
    if (sb > 0) {
        try launchLdlqUpdate128(pipes, stream, t_mat, u_mat, w_rot, w_hat, k_pad, n_pad, sb_start);
    }
}

pub fn launchDataFreeAll(
    pipes: *const cuda_pipelines.Pipelines,
    stream: cuda.Stream,
    lut_ptr: DevPtr,
    pred_ptr: DevPtr,
    w_rot: DevPtr,
    w_hat: DevPtr,
    trellis: DevPtr,
    n_pad: usize,
    total_tiles: usize,
    batch: usize,
    opts: params.Options,
) !void {
    const q_stride: u32 = @intCast(@as(usize, 1) << @intCast(16 - @as(u6, params.minStepBits(opts.width))));
    var t0: usize = 0;
    while (t0 < total_tiles) {
        const cnt = @min(batch, total_tiles - t0);
        try launchViterbi(pipes, stream, lut_ptr, pred_ptr, null, w_rot, w_hat, trellis, .{
            .n = @intCast(n_pad),
            .strip_row = 0xFFFF_FFFF,
            .hat_row = 0,
            .tile_n_start = 0,
            .batch_tiles = @intCast(cnt),
            .halves = opts.width.halves,
            .q_stride = q_stride,
            .trellis_base = @intCast(t0),
            .write_deq = 1,
            .codebook = codebookId(opts.codebook),
            .pred_pack_shift = predPackShift(opts.width),
        }, opts.fast_sram);
        t0 += cnt;
    }
}

test "exl3_quant cuda_dispatch: Hopper+ PDL gate and launch attribute dispatch across all ops" {
    const abi = cuda.abi;
    const Mock = struct {
        var ctx_res: abi.Result = abi.success;
        var major: c_int = 8;
        var plain: usize = 0;
        var pdl_ex: usize = 0;
        fn ctxDev(dev: *abi.Device) callconv(.c) abi.Result {
            dev.* = 0;
            return ctx_res;
        }
        fn devAttr(out: *c_int, attr: abi.DeviceAttribute, _: abi.Device) callconv(.c) abi.Result {
            out.* = if (attr == .compute_capability_major) major else 0;
            return abi.success;
        }
        fn plainFn(_: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            plain += 1;
            return abi.success;
        }
        fn exFn(cfg_l: *const abi.LaunchConfig, _: abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            if (cfg_l.attrs) |attrs| for (attrs[0..cfg_l.num_attrs]) |at| {
                if (at.id == .programmatic_stream_serialization and at.value.int == 1) pdl_ex += 1;
            };
            return abi.success;
        }
    };
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuCtxGetDevice = Mock.ctxDev;
    d.api.cuDeviceGetAttribute = Mock.devAttr;
    d.api.cuLaunchKernel = Mock.plainFn;
    d.api.cuLaunchKernelEx = Mock.exFn;
    Mock.ctx_res = abi.success;
    Mock.major = 8;
    try std.testing.expect(!cuda_pipelines.dependentLaunches(&d));
    Mock.major = 9;
    try std.testing.expect(cuda_pipelines.dependentLaunches(&d));
    Mock.major = 12;
    try std.testing.expect(cuda_pipelines.dependentLaunches(&d));
    Mock.ctx_res = abi.error_not_ready;
    try std.testing.expect(!cuda_pipelines.dependentLaunches(&d));

    const f: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(1) };
    const m: cuda.Module = .{ .d = &d, .handle = null };
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    var pipes: cuda_pipelines.Pipelines = .{
        .ops_mod = m,
        .vit_mod = m,
        .beam_mod = m,
        .build_lut = f,
        .fwht_rows = f,
        .fwht_cols = f,
        .ldlq_update = f,
        .ldlq_update_128 = f,
        .sgemm_nn_pair = f,
        .sram_k = @splat(f),
        .sram_h3 = f,
        .sram_h5 = f,
        .sram_h7 = f,
        .beam_h4 = f,
        .beam_h5 = f,
        .beam_h6 = f,
        .beam_h7 = f,
        .beam_h8 = f,
        .beam_h10 = f,
    };
    try std.testing.expect(!pipes.pdl);
    const va: ViterbiArgs = .{ .n = 128, .strip_row = 0, .hat_row = 0, .tile_n_start = 0, .batch_tiles = 8, .halves = 4, .q_stride = 16384, .trellis_base = 0, .write_deq = 1, .codebook = 2, .pred_pack_shift = 2 };
    Mock.plain = 0;
    Mock.pdl_ex = 0;
    for ([_]bool{ false, true }) |en| {
        pipes.pdl = en;
        try launchBuildLut(&pipes, s, 1, .mul1);
        try launchFwhtRows(&pipes, s, 1, 2, 3, 128, 128, 0);
        try launchFwhtCols(&pipes, s, 1, 2, 3, 128, 128, 0);
        try launchViterbi(&pipes, s, 1, 2, null, 3, 4, 5, va, true);
        try launchViterbi(&pipes, s, 1, 2, null, 3, 4, 5, va, false);
        try launchLdlqUpdate(&pipes, s, 1, 2, 3, 4, 256, 128, 32, 0);
        try launchLdlqUpdate128(&pipes, s, 1, 2, 3, 4, 256, 128, 128);
        try launchSgemmPair(&pipes, s, 1, 2, 3, 4, 5, 128, 128);
    }
    try std.testing.expectEqual(@as(usize, 8), Mock.plain);
    try std.testing.expectEqual(@as(usize, 8), Mock.pdl_ex);
}
