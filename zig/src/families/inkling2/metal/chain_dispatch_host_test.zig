//! Recording proof of the real router and loop-gate dispatch selectors.
const std = @import("std");
const mtl = @import("metal");
const glue = @import("glue.zig");
const loop = @import("loop.zig");

const Recorder = struct {
    expected_slot: usize,
    pipeline: usize = 0,
    rows: u32 = 0,
    groups: mtl.Size = mtl.Size.of(0, 0, 0),
    threads: mtl.Size = mtl.Size.of(0, 0, 0),

    pub fn setPipeline(r: *Recorder, pipe: mtl.Pipeline) void {
        r.pipeline = @intFromPtr(pipe.id);
    }
    pub fn setBuffer(_: *Recorder, _: mtl.Buffer, _: usize, _: usize) void {}
    pub fn setValue(r: *Recorder, value: anytype, slot: usize) void {
        std.debug.assert(slot == r.expected_slot);
        r.rows = value.rows;
    }
    pub fn dispatchGroups(r: *Recorder, groups: mtl.Size, threads: mtl.Size) void {
        r.groups = groups;
        r.threads = threads;
    }
};

test "Inkling chains: router selects each pipeline and records rows with 256 threads" {
    var pipes: glue.Pipelines = undefined;
    pipes.router = .{ .id = @ptrFromInt(0x1000) };
    pipes.router_chains2 = .{ .id = @ptrFromInt(0x2000) };
    const ref: glue.Ref = .{ .buf = .{ .id = @ptrFromInt(0x3000) }, .off = 64 };
    for ([_]bool{ false, true }) |serial| {
        var rec: Recorder = .{ .expected_slot = 5 };
        glue.encodeRouter(*Recorder, &pipes, &rec, ref, ref, ref, ref, ref, 5, serial);
        try std.testing.expectEqual(if (serial) @as(usize, 0x1000) else @as(usize, 0x2000), rec.pipeline);
        try std.testing.expectEqual(@as(u32, 5), rec.rows);
        try std.testing.expectEqual(mtl.Size.of(5, 1, 1), rec.groups);
        try std.testing.expectEqual(mtl.Size.of(256, 1, 1), rec.threads);
    }
}

test "Inkling chains: loop gates select each pipeline and record rows with 256 threads" {
    var pipes: loop.Pipelines = undefined;
    pipes.gates = .{ .id = @ptrFromInt(0x1000) };
    pipes.gates_chains2 = .{ .id = @ptrFromInt(0x2000) };
    const ref: loop.Ref = .{ .buf = .{ .id = @ptrFromInt(0x3000) }, .off = 64 };
    for ([_]bool{ false, true }) |serial| {
        var rec: Recorder = .{ .expected_slot = 6 };
        loop.encodeGates(*Recorder, &pipes, &rec, ref, ref, ref, ref, ref, ref, 7, serial);
        try std.testing.expectEqual(if (serial) @as(usize, 0x1000) else @as(usize, 0x2000), rec.pipeline);
        try std.testing.expectEqual(@as(u32, 7), rec.rows);
        try std.testing.expectEqual(mtl.Size.of(7, 1, 1), rec.groups);
        try std.testing.expectEqual(mtl.Size.of(256, 1, 1), rec.threads);
    }
}
