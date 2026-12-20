//! Target block-readout tap plan & Metal dispatch for NemoChonk DFlash2 (`tap_mode = "block_readout"`).
const std = @import("std");
const mtl = @import("metal");
const kernels = @import("kernels.zig");

const Ref = kernels.Ref;

pub const max_taps: usize = 8;
pub const max_blocks: usize = 64;

pub const TapArgs = extern struct {
    rows: u32,
    width: u32,
    taps: u32,
    at: u32,
};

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

test "TapPlan maps NemoChonk DFlash2 block_readout targets [0, 10, 19, 29, 39] and rejects invalid taps" {
    const t = std.testing;
    const plan = try TapPlan.init(40, &.{ 0, 10, 19, 29, 39 });
    try t.expectEqual(@as(u32, 5), plan.n_taps);
    try t.expectEqual(@as(?u32, 0), plan.slotOf(0));
    try t.expectEqual(@as(?u32, 1), plan.slotOf(10));
    try t.expectEqual(@as(?u32, 2), plan.slotOf(19));
    try t.expectEqual(@as(?u32, 3), plan.slotOf(29));
    try t.expectEqual(@as(?u32, 4), plan.slotOf(39));
    try t.expectEqual(@as(?u32, null), plan.slotOf(1));
    try t.expectEqual(@as(?u32, null), plan.slotOf(38));
    try t.expect(plan.matches(&.{ 0, 10, 19, 29, 39 }));
    try t.expect(!plan.matches(&.{ 0, 10, 19, 29, 38 }));
    try t.expectError(error.UnsupportedNemochonkTaps, TapPlan.init(40, &.{}));
    try t.expectError(error.UnsupportedNemochonkTaps, TapPlan.init(40, &.{ 0, 40 }));
    try t.expectError(error.DuplicateNemochonkTaps, TapPlan.init(40, &.{ 0, 10, 10 }));
    try t.expectEqual(@as(usize, 16), @sizeOf(TapArgs));
    try t.expectEqual(@as(usize, 32), @sizeOf(TapReadoutArgs));
}
