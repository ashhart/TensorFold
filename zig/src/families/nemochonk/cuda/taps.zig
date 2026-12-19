//! Target block-readout tap plan & CUDA dispatch for NemoChonk DFlash2 (`tap_mode = "block_readout"`).
const std = @import("std");
const cuda = @import("cuda");
const kernels = @import("kernels.zig");

const Ref = kernels.Ref;
const Stream = cuda.Stream;

pub const max_taps: usize = 8;
pub const max_blocks: usize = 64;

pub const TapArgs = extern struct {
    rows: u32,
    width: u32,
    taps: u32,
    at: u32,
};

/// Maps each target decoder block index `bi in 0..num_blocks-1` to its packed tap slot `0..n_taps-1` (or null).
pub const TapPlan = struct {
    n_taps: u32 = 0,
    layers: [max_taps]u32 = @splat(0),
    slot_for_block: [max_blocks]u8 = @splat(0xff),

    pub fn init(num_blocks: u32, taps: []const u32) !TapPlan {
        if (taps.len == 0 or taps.len > max_taps or num_blocks > max_blocks) return error.UnsupportedNemochonkTaps;
        var p = TapPlan{ .n_taps = @intCast(taps.len) };
        for (taps, 0..) |bi, slot| {
            if (bi >= num_blocks) return error.UnsupportedNemochonkTaps;
            if (p.slot_for_block[bi] != 0xff) return error.DuplicateNemochonkTaps;
            p.layers[slot] = bi;
            p.slot_for_block[bi] = @intCast(slot);
        }
        return p;
    }

    pub inline fn slotOf(p: *const TapPlan, bi: u32) ?u32 {
        if (bi >= max_blocks) return null;
        const s = p.slot_for_block[bi];
        return if (s == 0xff) null else @as(u32, s);
    }

    pub fn matches(p: *const TapPlan, taps: []const u32) bool {
        if (taps.len != p.n_taps) return false;
        return std.mem.eql(u32, p.layers[0..p.n_taps], taps);
    }
};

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
