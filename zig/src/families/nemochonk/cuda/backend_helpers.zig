// Slot metadata, calibrated verify window costs, and greedy/position helpers for NemoChonk CUDA.
const std = @import("std");
const lanes = @import("lanes");
const State = @import("state.zig").State;

pub const window: u32 = 16;

pub const Slot = struct {
    stream: ?*lanes.Stream = null,
    start: u32 = 0,
    first: usize = 0,
    verified: usize = 0,
    last_argmax: u32 = 0,
    mtp_pos: u32 = 0,
    held: [16]u32 = @splat(0),
    held_parents: [16]i32 = @splat(-1),
    held_count: u32 = 0,
    held_is_tree: bool = false,
};

// Calibrated verify window costs (ms) for bit-exact LBF11 BF16 + native MXFP4 with CUDA Graphs.
pub const mtp_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 28.25 },
    .{ .width = 2, .ms = 31.80 },
    .{ .width = 3, .ms = 35.30 },
    .{ .width = 4, .ms = 39.60 },
    .{ .width = 5, .ms = 43.15 },
    .{ .width = 6, .ms = 46.20 },
    .{ .width = 7, .ms = 49.20 },
    .{ .width = 8, .ms = 52.20 },
};
pub const mtp_prior = [_]f64{ 0.56, 0.36, 0.24, 0.16 };

pub fn greedy(values: []const f32) u32 {
    var best: f32 = -std.math.inf(f32);
    var id: u32 = 0;
    for (values, 0..) |v, i| if (v > best) {
        best = v;
        id = @intCast(i);
    };
    return id;
}

pub fn windowPosition(state: *State, slot: u32, record: Slot, kept: u32) void {
    state.streams[slot].pos = record.start;
    state.advance(slot, @intCast(record.verified), false, kept);
}
