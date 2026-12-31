//! Target block-readout tap plan & Metal dispatch for NemoChonk DFlash2 (`tap_mode = "block_readout"`).
const std = @import("std");
const mtl = @import("metal");
const kernels = @import("kernels.zig");
const tap_plan = @import("tap_plan.zig");

const Ref = kernels.Ref;

pub const max_taps = tap_plan.max_taps;
pub const max_blocks = tap_plan.max_blocks;
pub const TapArgs = tap_plan.TapArgs;
pub const TapPlan = tap_plan.TapPlan;

pub const TapReadoutArgs = extern struct {
    rows: u32,
    width: u32,
    taps: u32,
    at: u32,
    f0: f32,
    f1: f32,
    f2: f32,
    _pad: u32 = 0,
};

/// Per-forward tap capture context passed into `forward.encodeTarget` (null when no drafter is active).
pub const TapCtx = struct {
    plan: *const TapPlan,
    dst: Ref,
    pipe: mtl.Pipeline,
    readout_pipe: mtl.Pipeline,
    raw_readout: bool = false,
};

/// Scatter `[rows, width]` BF16 (`x_mixer` for bi < 39, `h_final` for bi == 39) into `[rows, taps, width]` slot `at`.
pub fn encodeTap(ctx: TapCtx, e: mtl.ComputeEncoder, src: Ref, rows: u32, width: u32, at: u32) void {
    const a = TapArgs{ .rows = rows, .width = width, .taps = ctx.plan.n_taps, .at = at };
    e.setPipeline(ctx.pipe);
    e.setBuffer(src.buf, src.off, 0);
    e.setValue(a, 1);
    e.setBuffer(ctx.dst.buf, ctx.dst.off, 2);
    const w4 = (width + 3) / 4;
    e.dispatchGroups(mtl.Size.of((w4 + 63) / 64, rows, 1), mtl.Size.of(64, 1, 1));
}

/// Un-normalized post-block wide_residual_readout tap (`sigmoid(read_logit) @ streams[rows, 3, H]`).
pub fn encodeTapReadout(ctx: TapCtx, e: mtl.ComputeEncoder, streams: Ref, read_sc: [3]f32, rows: u32, width: u32, at: u32) void {
    const a = TapReadoutArgs{ .rows = rows, .width = width, .taps = ctx.plan.n_taps, .at = at, .f0 = read_sc[0], .f1 = read_sc[1], .f2 = read_sc[2] };
    e.setPipeline(ctx.readout_pipe);
    e.setBuffer(streams.buf, streams.off, 0);
    e.setValue(a, 1);
    e.setBuffer(ctx.dst.buf, ctx.dst.off, 2);
    const w4 = (width + 3) / 4;
    e.dispatchGroups(mtl.Size.of((w4 + 63) / 64, rows, 1), mtl.Size.of(64, 1, 1));
}

test "TapReadoutArgs ABI size and shared tap_plan" {
    _ = tap_plan;
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(TapReadoutArgs));
}
