//! Recording-only checks for paired GU dispatch without Metal or Objective-C.
const std = @import("std");
const mtl = @import("metal");
const e = @import("src/families/inkling2/metal/experts.zig");

const FakePipelines = struct {
    interleave_gu: bool,

    pub fn get(_: *const @This(), op: e.Operation) u32 {
        return @backingInt(op);
    }
};

fn refs() [7]e.Ref {
    var result: [7]e.Ref = undefined;
    for (&result, 1..) |*ref, id| ref.* = .{ .buf = .{ .id = id }, .off = id * 16 };
    return result;
}

fn expectBindings(record: *const mtl.Record, slots: []const usize) !void {
    try std.testing.expectEqual(@as(usize, 1), record.n);
    for (slots) |slot| {
        try std.testing.expectEqual(slot + 1, record.current.buffers[slot].id);
        try std.testing.expectEqual((slot + 1) * 16, record.current.buffers[slot].off);
    }
}

fn expectScalarSlot(record: *const mtl.Record, args: usize) !void {
    try std.testing.expect(record.current.lengths[args] != 0);
}

fn expectGrid(record: *const mtl.Record, width: usize, height: usize, threads: usize) !void {
    try std.testing.expectEqual(width, record.current.grid.width);
    try std.testing.expectEqual(height, record.current.grid.height);
    try std.testing.expectEqual(threads, record.current.threads.width);
}

test "recording GU dispatch selects paired NVFP4 kernels by default and serial kernels on opt-out" {
    const buffers = refs();
    for ([_]bool{ false, true }) |interleave| {
        const pipes = FakePipelines{ .interleave_gu = interleave };
        var record: mtl.Record = .{};
        const encoder = mtl.ComputeEncoder{ .r = &record };
        try e.encodeNvfp4Gu(
            FakePipelines,
            &pipes,
            encoder,
            buffers[0],
            buffers[1],
            buffers[2],
            buffers[3],
            buffers[4],
            buffers[5],
            buffers[6],
            .{ .rows = 1, .k = 2304, .n = 1152, .format = .nvfp4 },
        );
        try std.testing.expectEqual(@backingInt(if (interleave) e.Operation.nvfp4_gu else e.Operation.nvfp4_gu_serial), record.current.pipe);
        try expectBindings(&record, &.{ 0, 1, 2, 3, 4, 5, 6 });
        try expectScalarSlot(&record, 7);
        try expectGrid(&record, 36, 8, 32);
    }
}

test "recording GU dispatch selects paired MXFP8 kernels by default and serial kernels on opt-out" {
    const buffers = refs();
    for ([_]bool{ false, true }) |interleave| {
        const pipes = FakePipelines{ .interleave_gu = interleave };
        var record: mtl.Record = .{};
        const encoder = mtl.ComputeEncoder{ .r = &record };
        try e.encodeMxfp8Gu(
            FakePipelines,
            &pipes,
            encoder,
            buffers[0],
            buffers[1],
            buffers[2],
            buffers[3],
            buffers[4],
            .{ .rows = 1, .k = 2304, .n = 1152, .format = .mxfp8 },
        );
        try std.testing.expectEqual(@backingInt(if (interleave) e.Operation.mxfp8_gu else e.Operation.mxfp8_gu_serial), record.current.pipe);
        try expectBindings(&record, &.{ 0, 1, 2, 3, 4 });
        try expectScalarSlot(&record, 5);
        try expectGrid(&record, 36, 8, 32);
    }
}
