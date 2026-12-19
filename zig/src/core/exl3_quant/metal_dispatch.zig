//! Metal compute encoder dispatch helpers and shader ABI argument structs for EXL3 quantization.
const std = @import("std");
const mtl = @import("metal");
const params = @import("params.zig");
const metal_pipelines = @import("metal_pipelines.zig");
const ops = @import("metal_dispatch_ops.zig");

pub const FwhtArgs = ops.FwhtArgs;
pub const LdlqArgs = ops.LdlqArgs;
pub const RefitArgs = ops.RefitArgs;
pub const GsearchMseArgs = ops.GsearchMseArgs;
pub const BufSlice = ops.BufSlice;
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
    if (@sizeOf(ViterbiArgs) != 48) @compileError("ViterbiArgs ABI size mismatch");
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

/// Returns true when `halves` is served by a zero-DRAM-cost exact TG-SRAM Viterbi kernel (2.0..8.0 bpw).
pub fn hasSramExact(halves: u16) bool {
    return halves >= 4 and halves <= 16 and (halves <= 8 or (halves & 1) == 0);
}

/// Returns true when the exact TG-SRAM Viterbi kernel requires the per-tile `sg_scratch` buffer at buffer(7).
pub fn needsSgScratch(halves: u16, fast_sram: bool) bool {
    return !fast_sram and (halves == 4 or halves == 5);
}

pub fn encodeFwhtRowsAt(pipes: *const metal_pipelines.Pipelines, enc: mtl.ComputeEncoder, src: BufSlice, dst: BufSlice, scale: BufSlice, k: usize, n: usize, mode: u32) void {
    enc.setPipeline(pipes.fwht_rows_256);
    enc.setBuffer(src.buf, src.off, 0);
    enc.setBuffer(dst.buf, dst.off, 1);
    enc.setBuffer(scale.buf, scale.off, 2);
    enc.setValue(FwhtArgs{ .k = @intCast(k), .n = @intCast(n), .scale_mode = mode }, 3);
    enc.dispatchGroups(.{ .width = n / 128, .height = (k + 7) / 8 }, .{ .width = 256 });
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
    sg_scratch: ?BufSlice,
    row_weights: ?BufSlice,
    enc: mtl.ComputeEncoder,
    w_in: BufSlice,
    w_hat: BufSlice,
    trellis: BufSlice,
    args_in: ViterbiArgs,
    fast_sram: bool,
    wide_gpu: bool,
    concurrent_tiles: u32,
) void {
    var args = args_in;
    const rw = row_weights orelse w_in;
    if (row_weights != null) args.flags |= 1 else args.flags &= ~@as(u32, 1);
    const eff_tiles = @max(args.batch_tiles, concurrent_tiles);
    const t_1024: u32 = if (wide_gpu) 80 else 64;
    const t_512: u32 = 160;

    if (fast_sram) {
        var tg_w: usize = 256;
        const pipe = if (args.halves >= 4 and args.halves <= 7)
            pipes.viterbi_beam[args.halves - 4]
        else if (args.halves == 8) blk: {
            if (eff_tiles <= t_1024) {
                tg_w = 1024;
                break :blk pipes.viterbi_fast_k4_1024;
            } else if (eff_tiles <= t_512) {
                tg_w = 512;
                break :blk pipes.viterbi_fast_k4_512;
            }
            break :blk pipes.viterbi_fast_k4_256;
        } else if (args.halves == 10) blk: {
            if (eff_tiles <= t_512) {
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

    if (hasSramExact(@intCast(args.halves))) {
        var tg_w: usize = 256;
        const need_sg = args.halves == 4 or args.halves == 5;
        // k2/h5/k3/h7 use >= 17.8 KiB TG SRAM (1 TG/core); TG=1024 wins <= 160 tiles, TG=512 cuts overhead above.
        const t_heavy_1024: u32 = if (wide_gpu) 160 else 64;
        const pipe = switch (args.halves) {
            4 => blk: {
                if (eff_tiles <= t_heavy_1024) {
                    tg_w = 1024;
                    break :blk pipes.viterbi_sram_k2_1024;
                }
                tg_w = 512;
                break :blk pipes.viterbi_sram_k2_512;
            },
            5 => blk: {
                if (eff_tiles <= t_heavy_1024) {
                    tg_w = 1024;
                    break :blk pipes.viterbi_sram_h5_1024;
                }
                tg_w = 512;
                break :blk pipes.viterbi_sram_h5_512;
            },
            6 => blk: {
                if (eff_tiles <= t_heavy_1024) {
                    tg_w = 1024;
                    break :blk pipes.viterbi_sram_k3_1024;
                }
                tg_w = 512;
                break :blk pipes.viterbi_sram_k3_512;
            },
            7 => blk: {
                if (eff_tiles <= t_heavy_1024) {
                    tg_w = 1024;
                    break :blk pipes.viterbi_sram_h7_1024;
                }
                tg_w = 512;
                break :blk pipes.viterbi_sram_h7_512;
            },
            8 => blk: {
                if (eff_tiles <= t_1024) {
                    tg_w = 1024;
                    break :blk pipes.viterbi_sram_k4_1024;
                } else if (eff_tiles <= t_512) {
                    tg_w = 512;
                    break :blk pipes.viterbi_sram_k4_512;
                }
                break :blk pipes.viterbi_sram_k4_256;
            },
            10 => blk: {
                if (eff_tiles <= t_512) {
                    tg_w = 512;
                    break :blk pipes.viterbi_sram_k5_512;
                }
                break :blk pipes.viterbi_sram_k5_256;
            },
            12 => blk: {
                if (eff_tiles <= t_512) {
                    tg_w = 512;
                    break :blk pipes.viterbi_sram_k6_512;
                }
                break :blk pipes.viterbi_sram_ge6[0];
            },
            14 => blk: {
                if (eff_tiles <= t_512) {
                    tg_w = 512;
                    break :blk pipes.viterbi_sram_k7_512;
                }
                break :blk pipes.viterbi_sram_ge6[1];
            },
            else => pipes.viterbi_sram_ge6[2],
        };
        enc.setPipeline(pipe);
        enc.setBuffer(w_in.buf, w_in.off, 0);
        enc.setBuffer(w_hat.buf, w_hat.off, 1);
        enc.setBuffer(trellis.buf, trellis.off, 2);
        enc.setBuffer(pred.buf, pred.off, 3);
        enc.setValue(args, 4);
        enc.setBuffer(lut_buf, 0, 5);
        enc.setBuffer(rw.buf, rw.off, 6);
        if (need_sg) {
            const sg = sg_scratch.?;
            enc.setBuffer(sg.buf, sg.off, 7);
        }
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
    sg_scratch_buf: ?mtl.Buffer,
    row_weights_buf: ?mtl.Buffer,
    enc: mtl.ComputeEncoder,
    w_in: mtl.Buffer,
    w_hat: mtl.Buffer,
    trellis: mtl.Buffer,
    args_in: ViterbiArgs,
    fast_sram: bool,
    wide_gpu: bool,
) void {
    dispatchViterbiAt(
        pipes,
        lut_buf,
        if (cost_a_buf) |b| .{ .buf = b } else null,
        if (cost_b_buf) |b| .{ .buf = b } else null,
        .{ .buf = pred_buf },
        if (sg_scratch_buf) |b| .{ .buf = b } else null,
        if (row_weights_buf) |b| .{ .buf = b } else null,
        enc,
        .{ .buf = w_in },
        .{ .buf = w_hat },
        .{ .buf = trellis },
        args_in,
        fast_sram,
        wide_gpu,
        args_in.batch_tiles,
    );
}

pub fn encodeViterbiStrip(
    pipes: *const metal_pipelines.Pipelines,
    lut_buf: mtl.Buffer,
    cost_a_buf: ?mtl.Buffer,
    cost_b_buf: ?mtl.Buffer,
    pred_buf: mtl.Buffer,
    sg_scratch_buf: ?mtl.Buffer,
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
    wide_gpu: bool,
) void {
    const tiles_n = n / params.tile_dim;
    var t0: usize = 0;
    while (t0 < tiles_n) : (t0 += batch) {
        const cnt = @min(batch, tiles_n - t0);
        dispatchViterbi(pipes, lut_buf, cost_a_buf, cost_b_buf, pred_buf, sg_scratch_buf, row_weights_buf, enc, w_in, w_hat, trellis, .{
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
        }, fast_sram, wide_gpu);
    }
}

/// Encodes one 128-row LDLQ superblock (8 strips of 16 rows + intra-superblock and cross-superblock updates).
pub fn encodeLdlqSuperblock(
    pipes: *const metal_pipelines.Pipelines,
    lut_buf: mtl.Buffer,
    cost_a_buf: ?mtl.Buffer,
    cost_b_buf: ?mtl.Buffer,
    pred_buf: mtl.Buffer,
    sg_scratch_buf: ?mtl.Buffer,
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
    wide_gpu: bool,
) void {
    const tiles_n = n_pad / params.tile_dim;
    const sb_start: u32 = @intCast(sb * 128);
    var s: usize = 8;
    while (s > 0) {
        s -= 1;
        const strip_idx = sb * 8 + s;
        const strip_row: u32 = @intCast(strip_idx * params.tile_dim);
        encodeViterbiStrip(pipes, lut_buf, cost_a_buf, cost_b_buf, pred_buf, sg_scratch_buf, row_weights_buf, enc, t_buf, w_hat_buf, trellis_buf, n_pad, strip_row, strip_row, strip_idx * tiles_n, batch, width, codebook, q_stride, true, fast_sram, wide_gpu);
        if (s > 0) {
            encodeLdlqUpdateAt(pipes, enc, .{ .buf = t_buf }, .{ .buf = u_buf }, .{ .buf = w_rot_buf }, .{ .buf = w_hat_buf }, k_pad, n_pad, strip_row, sb_start);
        }
    }
    if (sb > 0) {
        encodeLdlqUpdate128At(pipes, enc, .{ .buf = t_buf }, .{ .buf = u_buf }, .{ .buf = w_rot_buf }, .{ .buf = w_hat_buf }, k_pad, n_pad, sb_start);
    }
}

pub const encodeSgemmPairAt = ops.encodeSgemmPairAt;
pub const encodeSgemmPair = ops.encodeSgemmPair;
pub const encodeGramWwtAt = ops.encodeGramWwtAt;
pub const encodeRefitColStatsAt = ops.encodeRefitColStatsAt;
pub const encodeScaleColsAt = ops.encodeScaleColsAt;
pub const encodeScaleRowsAt = ops.encodeScaleRowsAt;
pub const encodeSuhRhsRowsAt = ops.encodeSuhRhsRowsAt;
pub const encodePermRowsAt = ops.encodePermRowsAt;
pub const encodeScaleGroupsCopyAt = ops.encodeScaleGroupsCopyAt;
pub const encodeGsearchMseAt = ops.encodeGsearchMseAt;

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

/// Encodes rank-128 cross-superblock LDLQ update at arbitrary buffer offsets (uses M5 NAX when available).
pub fn encodeLdlqUpdate128At(pipes: *const metal_pipelines.Pipelines, enc: mtl.ComputeEncoder, t_s: BufSlice, u_s: BufSlice, wr_s: BufSlice, wh_s: BufSlice, k_pad: usize, n_pad: usize, sb_start: u32) void {
    enc.setPipeline(pipes.ldlq_update_128_nax orelse pipes.ldlq_update_128);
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
    sg_scratch_buf: ?mtl.Buffer,
    enc: mtl.ComputeEncoder,
    w_rot_buf: mtl.Buffer,
    w_hat_buf: mtl.Buffer,
    trellis_buf: mtl.Buffer,
    n_pad: usize,
    total_tiles: usize,
    batch: usize,
    q_stride: usize,
    opts: params.Options,
    wide_gpu: bool,
    t0: *usize,
) void {
    const waves_per_cb: usize = @max(@as(usize, 1), @min(@as(usize, 8), 4096 / @max(batch, 1)));
    const cb_id = codebookId(opts.codebook);
    const pack_shift = predPackShift(opts.width);
    var w_idx: usize = 0;
    while (t0.* < total_tiles and w_idx < waves_per_cb) : (w_idx += 1) {
        const cnt = @min(batch, total_tiles - t0.*);
        dispatchViterbi(pipes, lut_buf, cost_a_buf, cost_b_buf, pred_buf, sg_scratch_buf, null, enc, w_rot_buf, w_hat_buf, trellis_buf, .{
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
        }, opts.fast_sram, wide_gpu);
        t0.* += cnt;
    }
}
