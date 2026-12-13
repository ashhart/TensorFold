//! Metal compute encoder dispatch helpers and shader ABI argument structs for EXL3 quantization.
const std = @import("std");
const mtl = @import("metal");
const params = @import("params.zig");
const metal_pipelines = @import("metal_pipelines.zig");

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
    flags: u32 = 0,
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
    return if (halves >= 6 and halves <= 16 and (halves & 1) == 0) (halves - 6) / 2 else null;
}

/// Buffer handle plus byte offset (256-byte aligned for Metal compute dispatches).
pub const BufSlice = struct { buf: mtl.Buffer, off: usize = 0 };

pub fn encodeFwhtRowsAt(pipes: *const metal_pipelines.Pipelines, enc: mtl.ComputeEncoder, src: BufSlice, dst: BufSlice, scale: BufSlice, k: usize, n: usize, mode: u32) void {
    enc.setPipeline(pipes.fwht_rows);
    enc.setBuffer(src.buf, src.off, 0);
    enc.setBuffer(dst.buf, dst.off, 1);
    enc.setBuffer(scale.buf, scale.off, 2);
    enc.setValue(FwhtArgs{ .k = @intCast(k), .n = @intCast(n), .scale_mode = mode }, 3);
    enc.dispatchGroups(.{ .width = n / 128, .height = k }, .{ .width = 32 });
}

pub fn encodeFwhtRows(pipes: *const metal_pipelines.Pipelines, enc: mtl.ComputeEncoder, src: mtl.Buffer, dst: mtl.Buffer, scale_buf: mtl.Buffer, k: usize, n: usize, mode: u32) void {
    encodeFwhtRowsAt(pipes, enc, .{ .buf = src }, .{ .buf = dst }, .{ .buf = scale_buf }, k, n, mode);
}

pub fn encodeFwhtColsAt(pipes: *const metal_pipelines.Pipelines, enc: mtl.ComputeEncoder, src: BufSlice, dst: BufSlice, scale: BufSlice, k: usize, n: usize, mode: u32) void {
    enc.setPipeline(pipes.fwht_cols);
    enc.setBuffer(src.buf, src.off, 0);
    enc.setBuffer(dst.buf, dst.off, 1);
    enc.setBuffer(scale.buf, scale.off, 2);
    enc.setValue(FwhtArgs{ .k = @intCast(k), .n = @intCast(n), .scale_mode = mode }, 3);
    enc.dispatchGroups(.{ .width = (n + 31) / 32, .height = k / 128 }, .{ .width = 256 });
}

pub fn encodeFwhtCols(pipes: *const metal_pipelines.Pipelines, enc: mtl.ComputeEncoder, src: mtl.Buffer, dst: mtl.Buffer, scale_buf: mtl.Buffer, k: usize, n: usize, mode: u32) void {
    encodeFwhtColsAt(pipes, enc, .{ .buf = src }, .{ .buf = dst }, .{ .buf = scale_buf }, k, n, mode);
}

pub fn dispatchViterbiAt(
    pipes: *const metal_pipelines.Pipelines,
    lut_buf: mtl.Buffer,
    cost_a: ?BufSlice,
    cost_b: ?BufSlice,
    pred: BufSlice,
    row_weights: ?BufSlice,
    enc: mtl.ComputeEncoder,
    w_in: BufSlice,
    w_hat: BufSlice,
    trellis: BufSlice,
    args_in: ViterbiArgs,
    fast_sram: bool,
) void {
    var args = args_in;
    const rw = row_weights orelse w_in;
    if (row_weights != null) args.flags |= 1 else args.flags &= ~@as(u32, 1);
    if (fast_sram) {
        var tg_w: usize = 256;
        const pipe = if (args.halves >= 4 and args.halves <= 7)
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
        enc.setPipeline(pipe);
        enc.setBuffer(w_in.buf, w_in.off, 0);
        enc.setBuffer(w_hat.buf, w_hat.off, 1);
        enc.setBuffer(trellis.buf, trellis.off, 2);
        enc.setBuffer(pred.buf, pred.off, 3);
        enc.setValue(args, 4);
        if (args.halves >= 4) {
            enc.setBuffer(lut_buf, 0, 5);
            enc.setBuffer(rw.buf, rw.off, 6);
        } else {
            enc.setBuffer(rw.buf, rw.off, 5);
        }
        enc.dispatchGroups(.{ .width = args.batch_tiles }, .{ .width = tg_w });
        return;
    }
    if (sramExactIndex(@intCast(args.halves))) |idx| {
        var tg_w: usize = 256;
        const pipe = switch (idx) {
            0 => blk: {
                if (args.batch_tiles <= 64) {
                    tg_w = 1024;
                    break :blk pipes.viterbi_sram_k3_1024;
                }
                tg_w = 512;
                break :blk pipes.viterbi_sram_k3_512;
            },
            1 => blk: {
                if (args.batch_tiles <= 64) {
                    tg_w = 1024;
                    break :blk pipes.viterbi_sram_k4_1024;
                } else if (args.batch_tiles <= 160) {
                    tg_w = 512;
                    break :blk pipes.viterbi_sram_k4_512;
                }
                break :blk pipes.viterbi_sram_k4_256;
            },
            2 => blk: {
                if (args.batch_tiles <= 160) {
                    tg_w = 512;
                    break :blk pipes.viterbi_sram_k5_512;
                }
                break :blk pipes.viterbi_sram_k5_256;
            },
            else => pipes.viterbi_sram_ge6[idx - 3],
        };
        enc.setPipeline(pipe);
        enc.setBuffer(w_in.buf, w_in.off, 0);
        enc.setBuffer(w_hat.buf, w_hat.off, 1);
        enc.setBuffer(trellis.buf, trellis.off, 2);
        enc.setBuffer(pred.buf, pred.off, 3);
        enc.setValue(args, 4);
        enc.setBuffer(lut_buf, 0, 5);
        enc.setBuffer(rw.buf, rw.off, 6);
        enc.dispatchGroups(.{ .width = args.batch_tiles }, .{ .width = tg_w });
        return;
    }
    enc.setPipeline(if (args.halves > 8) pipes.viterbi_tiles_f32 else pipes.viterbi_tiles);
    enc.setBuffer(w_in.buf, w_in.off, 0);
    enc.setBuffer(w_hat.buf, w_hat.off, 1);
    enc.setBuffer(trellis.buf, trellis.off, 2);
    enc.setBuffer(lut_buf, 0, 3);
    enc.setBuffer(cost_a.?.buf, cost_a.?.off, 4);
    enc.setBuffer(cost_b.?.buf, cost_b.?.off, 5);
    enc.setBuffer(pred.buf, pred.off, 6);
    enc.setValue(args, 7);
    enc.setBuffer(rw.buf, rw.off, 8);
    enc.dispatchGroups(.{ .width = args.batch_tiles }, .{ .width = 256 });
}

pub fn dispatchViterbi(
    pipes: *const metal_pipelines.Pipelines,
    lut_buf: mtl.Buffer,
    cost_a_buf: ?mtl.Buffer,
    cost_b_buf: ?mtl.Buffer,
    pred_buf: mtl.Buffer,
    row_weights_buf: ?mtl.Buffer,
    enc: mtl.ComputeEncoder,
    w_in: mtl.Buffer,
    w_hat: mtl.Buffer,
    trellis: mtl.Buffer,
    args_in: ViterbiArgs,
    fast_sram: bool,
) void {
    dispatchViterbiAt(
        pipes,
        lut_buf,
        if (cost_a_buf) |b| .{ .buf = b } else null,
        if (cost_b_buf) |b| .{ .buf = b } else null,
        .{ .buf = pred_buf },
        if (row_weights_buf) |b| .{ .buf = b } else null,
        enc,
        .{ .buf = w_in },
        .{ .buf = w_hat },
        .{ .buf = trellis },
        args_in,
        fast_sram,
    );
}

pub fn encodeViterbiStrip(
    pipes: *const metal_pipelines.Pipelines,
    lut_buf: mtl.Buffer,
    cost_a_buf: ?mtl.Buffer,
    cost_b_buf: ?mtl.Buffer,
    pred_buf: mtl.Buffer,
    row_weights_buf: ?mtl.Buffer,
    enc: mtl.ComputeEncoder,
    w_in: mtl.Buffer,
    w_hat: mtl.Buffer,
    trellis: mtl.Buffer,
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
) void {
    const tiles_n = n / params.tile_dim;
    var t0: usize = 0;
    while (t0 < tiles_n) : (t0 += batch) {
        const cnt = @min(batch, tiles_n - t0);
        dispatchViterbi(pipes, lut_buf, cost_a_buf, cost_b_buf, pred_buf, row_weights_buf, enc, w_in, w_hat, trellis, .{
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

/// Encodes one 128-row LDLQ superblock (8 strips of 16 rows + intra-superblock and cross-superblock updates).
pub fn encodeLdlqSuperblock(
    pipes: *const metal_pipelines.Pipelines,
    lut_buf: mtl.Buffer,
    cost_a_buf: ?mtl.Buffer,
    cost_b_buf: ?mtl.Buffer,
    pred_buf: mtl.Buffer,
    row_weights_buf: ?mtl.Buffer,
    enc: mtl.ComputeEncoder,
    t_buf: mtl.Buffer,
    u_buf: mtl.Buffer,
    w_rot_buf: mtl.Buffer,
    w_hat_buf: mtl.Buffer,
    trellis_buf: mtl.Buffer,
    k_pad: usize,
    n_pad: usize,
    sb: usize,
    batch: usize,
    width: params.Width,
    codebook: params.Codebook,
    q_stride: usize,
    fast_sram: bool,
) void {
    const tiles_n = n_pad / params.tile_dim;
    const sb_start = sb * 128;
    var s: usize = 8;
    while (s > 0) {
        s -= 1;
        const strip_idx = sb * 8 + s;
        const strip_row: u32 = @intCast(strip_idx * params.tile_dim);
        encodeViterbiStrip(pipes, lut_buf, cost_a_buf, cost_b_buf, pred_buf, row_weights_buf, enc, t_buf, w_hat_buf, trellis_buf, n_pad, strip_row, strip_row, strip_idx * tiles_n, batch, width, codebook, q_stride, true, fast_sram);
        if (s > 0) {
            const span = strip_row - @as(u32, @intCast(sb_start));
            enc.setPipeline(pipes.ldlq_update);
            enc.setBuffer(t_buf, 0, 0);
            enc.setBuffer(u_buf, 0, 1);
            enc.setBuffer(w_rot_buf, 0, 2);
            enc.setBuffer(w_hat_buf, 0, 3);
            enc.setValue(LdlqArgs{ .k = @intCast(k_pad), .n = @intCast(n_pad), .block_k = strip_row, .hat_row = strip_row, .row_start = @intCast(sb_start) }, 4);
            enc.dispatchGroups(.{ .width = (n_pad + 31) / 32, .height = (span + 31) / 32 }, .{ .width = 256 });
        }
    }
    if (sb > 0) {
        enc.setPipeline(pipes.ldlq_update_128);
        enc.setBuffer(t_buf, 0, 0);
        enc.setBuffer(u_buf, 0, 1);
        enc.setBuffer(w_rot_buf, 0, 2);
        enc.setBuffer(w_hat_buf, 0, 3);
        enc.setValue(LdlqArgs{ .k = @intCast(k_pad), .n = @intCast(n_pad), .block_k = @intCast(sb_start), .hat_row = @intCast(sb_start) }, 4);
        enc.dispatchGroups(.{ .width = n_pad / 64, .height = sb_start / 64 }, .{ .width = 256 });
    }
}

/// Encodes fused GPU sgemm computing H @ W_hat and H @ W_orig at arbitrary buffer offsets.
pub fn encodeSgemmPairAt(
    pipes: *const metal_pipelines.Pipelines,
    enc: mtl.ComputeEncoder,
    h_f32: BufSlice,
    w_hat: BufSlice,
    w_orig: BufSlice,
    hw_hat: BufSlice,
    hw: BufSlice,
    k_pad: usize,
    n_pad: usize,
) void {
    enc.setPipeline(pipes.sgemm_nn_pair);
    enc.setBuffer(h_f32.buf, h_f32.off, 0);
    enc.setBuffer(w_hat.buf, w_hat.off, 1);
    enc.setBuffer(w_orig.buf, w_orig.off, 2);
    enc.setBuffer(hw_hat.buf, hw_hat.off, 3);
    enc.setBuffer(hw.buf, hw.off, 4);
    enc.setValue(LdlqArgs{ .k = @intCast(k_pad), .n = @intCast(n_pad), .block_k = 0, .hat_row = 0 }, 5);
    enc.dispatchGroups(.{ .width = n_pad / 32, .height = k_pad / 64 }, .{ .width = 256 });
}

/// Encodes fused GPU sgemm computing H @ W_hat and H @ W_orig in one kernel dispatch.
pub fn encodeSgemmPair(
    pipes: *const metal_pipelines.Pipelines,
    enc: mtl.ComputeEncoder,
    h_f32_buf: mtl.Buffer,
    w_hat_buf: mtl.Buffer,
    w_orig_buf: mtl.Buffer,
    hw_hat_buf: mtl.Buffer,
    hw_buf: mtl.Buffer,
    k_pad: usize,
    n_pad: usize,
) void {
    encodeSgemmPairAt(pipes, enc, .{ .buf = h_f32_buf }, .{ .buf = w_hat_buf }, .{ .buf = w_orig_buf }, .{ .buf = hw_hat_buf }, .{ .buf = hw_buf }, k_pad, n_pad);
}

/// Encodes rank-16 intra-superblock LDLQ update at arbitrary buffer offsets.
pub fn encodeLdlqUpdateAt(pipes: *const metal_pipelines.Pipelines, enc: mtl.ComputeEncoder, t_s: BufSlice, u_s: BufSlice, wr_s: BufSlice, wh_s: BufSlice, k_pad: usize, n_pad: usize, strip_row: u32, sb_start: u32) void {
    const span = strip_row - sb_start;
    enc.setPipeline(pipes.ldlq_update);
    enc.setBuffer(t_s.buf, t_s.off, 0);
    enc.setBuffer(u_s.buf, u_s.off, 1);
    enc.setBuffer(wr_s.buf, wr_s.off, 2);
    enc.setBuffer(wh_s.buf, wh_s.off, 3);
    enc.setValue(LdlqArgs{ .k = @intCast(k_pad), .n = @intCast(n_pad), .block_k = strip_row, .hat_row = strip_row, .row_start = sb_start }, 4);
    enc.dispatchGroups(.{ .width = (n_pad + 31) / 32, .height = (span + 31) / 32 }, .{ .width = 256 });
}

/// Encodes rank-128 cross-superblock LDLQ update at arbitrary buffer offsets.
pub fn encodeLdlqUpdate128At(pipes: *const metal_pipelines.Pipelines, enc: mtl.ComputeEncoder, t_s: BufSlice, u_s: BufSlice, wr_s: BufSlice, wh_s: BufSlice, k_pad: usize, n_pad: usize, sb_start: u32) void {
    enc.setPipeline(pipes.ldlq_update_128);
    enc.setBuffer(t_s.buf, t_s.off, 0);
    enc.setBuffer(u_s.buf, u_s.off, 1);
    enc.setBuffer(wr_s.buf, wr_s.off, 2);
    enc.setBuffer(wh_s.buf, wh_s.off, 3);
    enc.setValue(LdlqArgs{ .k = @intCast(k_pad), .n = @intCast(n_pad), .block_k = sb_start, .hat_row = sb_start }, 4);
    enc.dispatchGroups(.{ .width = n_pad / 64, .height = sb_start / 64 }, .{ .width = 256 });
}

/// Encodes one wave of data-free Viterbi dispatches across [t0 .. total_tiles) up to waves_per_cb batches.
pub fn encodeDataFreeWaves(
    pipes: *const metal_pipelines.Pipelines,
    lut_buf: mtl.Buffer,
    cost_a_buf: ?mtl.Buffer,
    cost_b_buf: ?mtl.Buffer,
    pred_buf: mtl.Buffer,
    enc: mtl.ComputeEncoder,
    w_rot_buf: mtl.Buffer,
    w_hat_buf: mtl.Buffer,
    trellis_buf: mtl.Buffer,
    n_pad: usize,
    total_tiles: usize,
    batch: usize,
    q_stride: usize,
    opts: params.Options,
    t0: *usize,
) void {
    const waves_per_cb: usize = @max(@as(usize, 1), @min(@as(usize, 8), 4096 / @max(batch, 1)));
    const cb_id = codebookId(opts.codebook);
    const pack_shift = predPackShift(opts.width);
    var w_idx: usize = 0;
    while (t0.* < total_tiles and w_idx < waves_per_cb) : (w_idx += 1) {
        const cnt = @min(batch, total_tiles - t0.*);
        dispatchViterbi(pipes, lut_buf, cost_a_buf, cost_b_buf, pred_buf, null, enc, w_rot_buf, w_hat_buf, trellis_buf, .{
            .n = @intCast(n_pad),
            .strip_row = 0xFFFF_FFFF,
            .hat_row = 0,
            .tile_n_start = 0,
            .batch_tiles = @intCast(cnt),
            .halves = opts.width.halves,
            .q_stride = @intCast(q_stride),
            .trellis_base = @intCast(t0.*),
            .write_deq = 1,
            .codebook = cb_id,
            .pred_pack_shift = pack_shift,
        }, opts.fast_sram);
        t0.* += cnt;
    }
}
