//! The dispatch gate: a variant serves, and is counted in `witness_calls`, only at the row counts it was checked at.
const std = @import("std");
const lane = @import("../lane_projection.zig");
const fg = @import("genome.zig");
const st = @import("state.zig");
const bench = @import("bench.zig");
const runtime = @import("runtime.zig");

fn stubRows(max_rows: u32) lane.Projection {
    return .{
        .pipe = undefined,
        .n = 64,
        .k = 64,
        .group_count = 1,
        .weight_bytes = 0,
        .metadata_bytes = 0,
        .output_bytes = 0,
        .y_stride = 64,
        .tile_count = 2,
        .sk = 1,
        .max_rows = max_rows,
    };
}

fn rig(a: std.mem.Allocator, io: std.Io) runtime.Myelin {
    return .{
        .gpa = a,
        .io = io,
        .device = undefined,
        .queue = undefined,
        .state = st.State.init(a, io, "Apple M5 Pro", "w92-test", false, null),
    };
}

const wt: bench.WeightSet = .{ .w = .{ .buf = undefined }, .sb = .{ .buf = undefined } };

test "a witness call counts only a dispatch the variant serves" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var my = rig(a, io);
    defer my.state.deinit();

    const base = stubRows(lane.max_reg_rows);
    const key: fg.ShapeKey = .{ .n = 64, .k = 64, .phase = .prefill };
    try std.testing.expectEqual(&base, my.observeAndDispatch(key, 16, false, wt, &base));
    try std.testing.expectEqual(@as(usize, 1), my.slot_count);

    my.slots[0].evolved = stubRows(64); // checked to 64 rows: serves no more
    const ev = &my.slots[0].evolved.?;

    try std.testing.expectEqual(ev, my.observeAndDispatch(key, 16, false, wt, &base));
    try std.testing.expectEqual(@as(u64, 1), my.slots[0].witness_calls.load(.monotonic));

    // Past the checked rows the dispatch takes main's kernel and counts nothing.
    try std.testing.expectEqual(&base, my.observeAndDispatch(key, 128, false, wt, &base));
    try std.testing.expectEqual(@as(u64, 1), my.slots[0].witness_calls.load(.monotonic));
}
