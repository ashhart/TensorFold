// Slot metadata, calibrated verify window costs, and greedy/position helpers for NemoChonk CUDA.
const std = @import("std");
const cuda = @import("cuda");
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
    .{ .width = 1, .ms = 26.61 },
    .{ .width = 2, .ms = 30.25 },
    .{ .width = 3, .ms = 32.66 },
    .{ .width = 4, .ms = 34.62 },
    .{ .width = 5, .ms = 37.84 },
    .{ .width = 6, .ms = 40.30 },
    .{ .width = 7, .ms = 42.50 },
    .{ .width = 8, .ms = 44.50 },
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

pub fn copyVerifyRows(
    dst: *const cuda.DeviceBuffer,
    slot_verify_h: *const cuda.DeviceBuffer,
    slot: u32,
    rows: []const u32,
    H: usize,
    stream: cuda.Stream,
) !void {
    const slot_base_ptr = try slot_verify_h.at(@as(usize, slot) * window * H * 2);
    var contiguous = true;
    for (rows, 0..) |row_idx, j| {
        if (row_idx >= window) return error.NemochonkDraftArgs;
        if (row_idx != j) contiguous = false;
    }
    if (contiguous) {
        try dst.copyFrom(0, slot_base_ptr, rows.len * H * 2, stream.handle);
    } else {
        for (rows, 0..) |row_idx, j| {
            try dst.copyFrom(j * H * 2, slot_base_ptr + @as(usize, row_idx) * H * 2, H * 2, stream.handle);
        }
    }
}

pub fn copyHeldSlots(slots: []const Slot, slot: usize, out: []u32) !void {
    if (out.len > slots[slot].held_count) return error.TooFewDrafts;
    @memcpy(out, slots[slot].held[0..out.len]);
}

pub fn dupeHeldTree(rec: *const Slot, gpa: std.mem.Allocator) !?lanes.stream.Held {
    if (!rec.held_is_tree or rec.held_count == 0) return null;
    const toks = try gpa.dupe(u32, rec.held[0..rec.held_count]);
    errdefer gpa.free(toks);
    const pars = try gpa.dupe(i32, rec.held_parents[0..rec.held_count]);
    return .{ .count = rec.held_count, .tokens = toks, .parents = pars };
}
