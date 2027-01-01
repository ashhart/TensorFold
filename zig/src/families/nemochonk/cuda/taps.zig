//! Target block-readout tap plan & CUDA dispatch for NemoChonk DFlash2 (`tap_mode = "block_readout"`).
const std = @import("std");
const cuda = @import("cuda");
const kernels = @import("kernels.zig");
const tap_plan = @import("../tap_plan.zig");

const Ref = kernels.Ref;
const Stream = cuda.Stream;

pub const max_taps = tap_plan.max_taps;
pub const max_blocks = tap_plan.max_blocks;
pub const TapArgs = tap_plan.TapArgs;
pub const TapPlan = tap_plan.TapPlan;

/// Per-forward tap capture context passed into `forward.encodeTarget` (null when no drafter is active).
pub const TapCtx = struct {
    plan: *const TapPlan,
    dst: Ref,
    fn_tap: cuda.Function,
};

/// Scatter `[rows, width]` BF16 (`x_mixer` for bi < 39, `h_final` for bi == 39) into `[rows, taps, width]` slot `at`.
pub fn encodeTap(ctx: TapCtx, s: Stream, src: Ref, rows: u32, width: u32, at: u32) !void {
    const a = TapArgs{ .rows = rows, .width = width, .taps = ctx.plan.n_taps, .at = at };
    var args = cuda.Args{};
    args.add(src.ptr);
    args.add(a);
    args.add(ctx.dst.ptr);
    const w4 = (width + 3) / 4;
    try cuda.launch.launch(ctx.fn_tap, .{ .grid = .{ .x = (w4 + 63) / 64, .y = rows }, .block = .{ .x = 64 } }, s, &args);
}

test "TapPlan maps NemoChonk DFlash2 block_readout targets [0, 10, 19, 29, 39]" {
    const t = std.testing;
    const plan = try TapPlan.init(40, &.{ 0, 10, 19, 29, 39 });
    try t.expectEqual(@as(u32, 5), plan.n_taps);
    try t.expectEqual(@as(?u32, 0), plan.slotOf(0));
    try t.expectEqual(@as(?u32, 4), plan.slotOf(39));
    try t.expectEqual(@as(?u32, null), plan.slotOf(1));
    try t.expectError(error.DuplicateNemochonkTaps, TapPlan.init(40, &.{ 0, 10, 10 }));
}
