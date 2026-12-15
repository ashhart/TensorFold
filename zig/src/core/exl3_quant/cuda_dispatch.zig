//! CUDA kernel launch helpers and shader ABI argument structs for EXL3 quantization.
const std = @import("std");
const cuda = @import("cuda");
const params = @import("params.zig");
const cuda_pipelines = @import("cuda_pipelines.zig");

pub const FwhtArgs = extern struct { k: u32, n: u32, scale_mode: u32, pad: u32 = 0 };
pub const LdlqArgs = extern struct { k: u32, n: u32, block_k: u32, hat_row: u32, row_start: u32 = 0, pad: [3]u32 = .{ 0, 0, 0 } };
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
    pad2: u32 = 0,
};

comptime {
    if (@sizeOf(FwhtArgs) != 16) @compileError("FwhtArgs ABI size mismatch");
    if (@sizeOf(ViterbiArgs) != 48) @compileError("ViterbiArgs ABI size mismatch");
    if (@sizeOf(LdlqArgs) != 32) @compileError("LdlqArgs ABI size mismatch");
}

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

pub fn costElemBytes(width: params.Width) usize {
    return if (width.halves > 8) @sizeOf(f32) else @sizeOf(u16);
}

pub fn sramExactIndex(halves: u16) ?usize {
    return if (halves >= 8 and halves <= 16 and (halves & 1) == 0) (halves - 8) / 2 else null;
}

pub fn launchFwhtRows(
    pipes: *const cuda_pipelines.Pipelines,
    stream: cuda.Stream,
    src: u64,
    dst: u64,
    scale: u64,
    k: usize,
    n: usize,
    mode: u32,
) !void {
    var a: cuda.Args = .{};
    a.add(src);
    a.add(dst);
    a.add(scale);
    a.add(FwhtArgs{ .k = @intCast(k), .n = @intCast(n), .scale_mode = mode });
    try cuda.launch.launch(pipes.fwht_rows, .{ .grid = .{ .x = @intCast(n / 128), .y = @intCast(k) }, .block = .{ .x = 32 } }, stream, &a);
}

pub fn launchFwhtCols(
    pipes: *const cuda_pipelines.Pipelines,
    stream: cuda.Stream,
    src: u64,
    dst: u64,
    scale: u64,
    k: usize,
    n: usize,
    mode: u32,
) !void {
    var a: cuda.Args = .{};
    a.add(src);
    a.add(dst);
    a.add(scale);
    a.add(FwhtArgs{ .k = @intCast(k), .n = @intCast(n), .scale_mode = mode });
    try cuda.launch.launch(pipes.fwht_cols, .{ .grid = .{ .x = @intCast((n + 31) / 32), .y = @intCast(k / 128) }, .block = .{ .x = 256 } }, stream, &a);
}

pub fn launchViterbi(
    pipes: *const cuda_pipelines.Pipelines,
    lut_ptr: u64,
    cost_a_ptr: u64,
    cost_b_ptr: u64,
    pred_ptr: u64,
    stream: cuda.Stream,
    w_in: u64,
    w_hat: u64,
    trellis: u64,
    args: ViterbiArgs,
    fast_sram: bool,
) !void {
    var a: cuda.Args = .{};
    if (fast_sram) {
        var tg_w: u32 = 256;
        const func = if (args.halves >= 4 and args.halves <= 7)
            pipes.viterbi_beam[args.halves - 4]
        else if (args.halves == 8) blk: {
            if (args.batch_tiles <= 64) {
                tg_w = 1024;
                break :blk pipes.viterbi_fast_k4_1024;
            } else if (args.batch_tiles <= 160) {
                tg_w = 512;
                break :blk pipes.viterbi_fast_k4_512;
            }
            break :blk pipes.viterbi_fast_k4_256;
        } else if (args.halves == 10) blk: {
            if (args.batch_tiles <= 160) {
                tg_w = 512;
                break :blk pipes.viterbi_fast_k5_512;
            }
            break :blk pipes.viterbi_fast_k5_256;
        } else if (args.halves >= 8)
            pipes.viterbi_fast_ge4
        else
            pipes.viterbi_fast;
        a.add(w_in);
        a.add(w_hat);
        a.add(trellis);
        a.add(pred_ptr);
        a.add(args);
        if (args.halves >= 4) a.add(lut_ptr);
        try cuda.launch.launch(func, .{ .grid = .{ .x = args.batch_tiles }, .block = .{ .x = tg_w } }, stream, &a);
        return;
    }
    if (sramExactIndex(@intCast(args.halves))) |idx| {
        a.add(w_in);
        a.add(w_hat);
        a.add(trellis);
        a.add(pred_ptr);
        a.add(args);
        try cuda.launch.launch(pipes.viterbi_sram[idx], .{ .grid = .{ .x = args.batch_tiles }, .block = .{ .x = 256 } }, stream, &a);
        return;
    }
    const func = if (args.halves > 8) pipes.viterbi_tiles_f32 else pipes.viterbi_tiles;
    a.add(w_in);
    a.add(w_hat);
    a.add(trellis);
    a.add(lut_ptr);
    a.add(cost_a_ptr);
    a.add(cost_b_ptr);
    a.add(pred_ptr);
    a.add(args);
    try cuda.launch.launch(func, .{ .grid = .{ .x = args.batch_tiles }, .block = .{ .x = 256 } }, stream, &a);
}

pub fn launchViterbiStrip(
    pipes: *const cuda_pipelines.Pipelines,
    lut_ptr: u64,
    cost_a_ptr: u64,
    cost_b_ptr: u64,
    pred_ptr: u64,
    stream: cuda.Stream,
    w_in: u64,
    w_hat: u64,
    trellis: u64,
    n: usize,
    strip_row: u32,
    hat_row: u32,
    tile_row_base: usize,
    batch: usize,
    width: params.Width,
    codebook: params.Codebook,
    q_stride: usize,
    write_deq: bool,
    fast_sram: bool,
) !void {
    const tiles_n = n / params.tile_dim;
    var t0: usize = 0;
    while (t0 < tiles_n) : (t0 += batch) {
        const cnt = @min(batch, tiles_n - t0);
        try launchViterbi(pipes, lut_ptr, cost_a_ptr, cost_b_ptr, pred_ptr, stream, w_in, w_hat, trellis, .{
            .n = @intCast(n),
            .strip_row = strip_row,
            .hat_row = hat_row,
            .tile_n_start = @intCast(t0),
            .batch_tiles = @intCast(cnt),
            .halves = width.halves,
            .q_stride = @intCast(q_stride),
            .trellis_base = @intCast(tile_row_base + t0),
            .write_deq = @intFromBool(write_deq),
            .codebook = codebookId(codebook),
            .pred_pack_shift = predPackShift(width),
        }, fast_sram);
    }
}

/// Launches one 128-row LDLQ superblock (8 strips of 16 rows + intra- and cross-superblock error feedback).
pub fn launchLdlqSuperblock(
    pipes: *const cuda_pipelines.Pipelines,
    lut_ptr: u64,
    cost_a_ptr: u64,
    cost_b_ptr: u64,
    pred_ptr: u64,
    stream: cuda.Stream,
    t_ptr: u64,
    u_ptr: u64,
    w_rot_ptr: u64,
    w_hat_ptr: u64,
    trellis_ptr: u64,
    k_pad: usize,
    n_pad: usize,
    sb: usize,
    batch: usize,
    width: params.Width,
    codebook: params.Codebook,
    q_stride: usize,
    fast_sram: bool,
) !void {
    const tiles_n = n_pad / params.tile_dim;
    const sb_start = sb * 128;
    var s: usize = 8;
    while (s > 0) {
        s -= 1;
        const strip_idx = sb * 8 + s;
        const strip_row: u32 = @intCast(strip_idx * params.tile_dim);
        try launchViterbiStrip(pipes, lut_ptr, cost_a_ptr, cost_b_ptr, pred_ptr, stream, t_ptr, w_hat_ptr, trellis_ptr, n_pad, strip_row, strip_row, strip_idx * tiles_n, batch, width, codebook, q_stride, true, fast_sram);
        if (s > 0) {
            const span = strip_row - @as(u32, @intCast(sb_start));
            var la: cuda.Args = .{};
            la.add(t_ptr);
            la.add(u_ptr);
            la.add(w_rot_ptr);
            la.add(w_hat_ptr);
            la.add(LdlqArgs{ .k = @intCast(k_pad), .n = @intCast(n_pad), .block_k = strip_row, .hat_row = strip_row, .row_start = @intCast(sb_start) });
            try cuda.launch.launch(pipes.ldlq_update, .{ .grid = .{ .x = @intCast((n_pad + 31) / 32), .y = @intCast((span + 31) / 32) }, .block = .{ .x = 256 } }, stream, &la);
        }
    }
    if (sb > 0) {
        var la: cuda.Args = .{};
        la.add(t_ptr);
        la.add(u_ptr);
        la.add(w_rot_ptr);
        la.add(w_hat_ptr);
        la.add(LdlqArgs{ .k = @intCast(k_pad), .n = @intCast(n_pad), .block_k = @intCast(sb_start), .hat_row = @intCast(sb_start) });
        try cuda.launch.launch(pipes.ldlq_update_128, .{ .grid = .{ .x = @intCast(n_pad / 64), .y = @intCast(sb_start / 64) }, .block = .{ .x = 256 } }, stream, &la);
    }
}

pub fn launchSgemmFallback(
    pipes: *const cuda_pipelines.Pipelines,
    stream: cuda.Stream,
    a_ptr: u64,
    b_ptr: u64,
    c_ptr: u64,
    k_pad: usize,
    n_pad: usize,
) !void {
    var la: cuda.Args = .{};
    la.add(a_ptr);
    la.add(b_ptr);
    la.add(c_ptr);
    la.add(LdlqArgs{ .k = @intCast(k_pad), .n = @intCast(n_pad), .block_k = 0, .hat_row = 0 });
    try cuda.launch.launch(pipes.sgemm_nn, .{ .grid = .{ .x = @intCast(n_pad / 64), .y = @intCast(k_pad / 64) }, .block = .{ .x = 256 } }, stream, &la);
}

fn ldlqDrift(w: params.Width) f32 {
    return switch (w.halves) {
        2 => 1.08,
        3 => 1.035,
        4 => 1.018,
        5 => 1.009,
        6 => 1.004,
        else => 1.0,
    };
}

/// Fast GPU global trellis scale search (coarse 7-pt + fine 5-pt on <=96 sampled tiles).
pub fn searchOptimalGScale(
    driver: *const cuda.Driver,
    stream: cuda.Stream,
    pipes: *const cuda_pipelines.Pipelines,
    lut_ptr: u64,
    cost_a_ptr: u64,
    cost_b_ptr: u64,
    pred_ptr: u64,
    w_rot: []const f32,
    k_pad: usize,
    n_pad: usize,
    batch_max: usize,
    q_stride: usize,
    opts: params.Options,
    ldlq_active: bool,
) !f32 {
    const tiles_k = k_pad / params.tile_dim;
    const tiles_n = n_pad / params.tile_dim;
    const m = @min(@min(tiles_k * tiles_n, 96), @max(batch_max, 1));
    if (m == 0) return 1.0;
    const n_samp = m * params.tile_dim;
    const strip_elems = params.tile_dim * n_samp;
    const max_cands: usize = 7;

    var in_dev = try cuda.DeviceBuffer.alloc(driver, max_cands * strip_elems * @sizeOf(f32));
    defer in_dev.free();
    var out_dev = try cuda.DeviceBuffer.alloc(driver, max_cands * strip_elems * @sizeOf(f32));
    defer out_dev.free();
    var trel_dev = try cuda.DeviceBuffer.alloc(driver, max_cands * m * opts.width.tileWords() * @sizeOf(i16));
    defer trel_dev.free();

    var host_in = try cuda.HostBuffer.alloc(driver, max_cands * strip_elems * @sizeOf(f32));
    defer host_in.free();
    var host_out = try cuda.HostBuffer.alloc(driver, max_cands * strip_elems * @sizeOf(f32));
    defer host_out.free();

    const drift: f32 = if (ldlq_active) ldlqDrift(opts.width) else 1.0;
    var orig_copy: [16 * 96 * 16]f32 = undefined;
    const k_step = @max(@as(usize, 1), tiles_k / m);
    const n_step = @max(@as(usize, 1), tiles_n / m);
    for (0..m) |ti| {
        const tk = (ti * k_step + ti) % tiles_k;
        const tn = (ti * n_step + ti * 3) % tiles_n;
        const r0 = tk * params.tile_dim;
        const c0 = tn * params.tile_dim;
        for (0..params.tile_dim) |dr| {
            const src = w_rot[(r0 + dr) * n_pad + c0 ..][0..params.tile_dim];
            const dst = orig_copy[dr * n_samp + ti * params.tile_dim ..][0..params.tile_dim];
            for (dst, src) |*d, s| d.* = s * drift;
        }
    }

    const evalGrid = struct {
        fn run(
            d: *const cuda.Driver,
            st: cuda.Stream,
            p_ref: *const cuda_pipelines.Pipelines,
            lut: u64,
            ca: u64,
            cb: u64,
            pr: u64,
            in_d: cuda.DeviceBuffer,
            out_d: cuda.DeviceBuffer,
            tr_d: cuda.DeviceBuffer,
            h_in: []f32,
            h_out: []f32,
            orig: []const f32,
            n_s: usize,
            m_t: usize,
            qs: usize,
            o: params.Options,
            scales_arr: []const f32,
        ) !f32 {
            const se = params.tile_dim * n_s;
            for (scales_arr, 0..) |g, idx| {
                const dst = h_in[idx * se ..][0..se];
                for (dst, orig) |*dv, v| dv.* = v * g;
            }
            const bytes = scales_arr.len * se * @sizeOf(f32);
            try d.check(d.api.cuMemcpyHtoDAsync_v2(in_d.ptr, h_in.ptr, bytes, st.handle), "cuMemcpyHtoDAsync");
            for (0..scales_arr.len) |idx| {
                const row_off: u32 = @intCast(idx * params.tile_dim);
                try launchViterbiStrip(p_ref, lut, ca, cb, pr, st, in_d.ptr, out_d.ptr, tr_d.ptr, n_s, row_off, row_off, idx * m_t, m_t, o.width, o.codebook, qs, true, o.fast_sram);
            }
            try d.check(d.api.cuMemcpyDtoHAsync_v2(h_out.ptr, out_d.ptr, bytes, st.handle), "cuMemcpyDtoHAsync");
            try st.synchronize();

            var best_g: f32 = scales_arr[0];
            var best_mse: f64 = std.math.inf(f64);
            for (scales_arr, 0..) |g, idx| {
                const inv_g: f64 = 1.0 / @as(f64, g);
                const q_s = h_out[idx * se ..][0..se];
                var mse: f64 = 0.0;
                for (orig, q_s) |ov, qv| {
                    const diff = @as(f64, ov) - @as(f64, qv) * inv_g;
                    mse += diff * diff;
                }
                if (mse < best_mse) {
                    best_mse = mse;
                    best_g = g;
                }
            }
            return best_g;
        }
    }.run;

    const h_in_f32: []f32 = @as([*]f32, @ptrCast(@alignCast(host_in.bytes.ptr)))[0 .. max_cands * strip_elems];
    const h_out_f32: []f32 = @as([*]f32, @ptrCast(@alignCast(host_out.bytes.ptr)))[0 .. max_cands * strip_elems];
    const coarse = [_]f32{ 0.72, 0.84, 0.96, 1.08, 1.20, 1.32, 1.44 };
    const g1 = try evalGrid(driver, stream, pipes, lut_ptr, cost_a_ptr, cost_b_ptr, pred_ptr, in_dev, out_dev, trel_dev, h_in_f32, h_out_f32, orig_copy[0..strip_elems], n_samp, m, q_stride, opts, &coarse);
    const fine = [_]f32{ @max(0.55, g1 - 0.06), @max(0.55, g1 - 0.03), g1, g1 + 0.03, g1 + 0.06 };
    return evalGrid(driver, stream, pipes, lut_ptr, cost_a_ptr, cost_b_ptr, pred_ptr, in_dev, out_dev, trel_dev, h_in_f32, h_out_f32, orig_copy[0..strip_elems], n_samp, m, q_stride, opts, &fine);
}
