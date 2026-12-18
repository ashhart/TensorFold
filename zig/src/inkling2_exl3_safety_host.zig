//! The actual EXL3 matvec constructors under counted Metal acquisition faults, without a device.
const std = @import("std");
const metal = @import("metal");
const mv = @import("families/inkling2/metal_exl3/mv.zig");
const mma = @import("families/inkling2/metal_exl3/mv_mma.zig");
const steps = @import("families/inkling2/metal_exl3/prefill_steps.zig");

fn empty() !void {
    try std.testing.expectEqual(@as(usize, 0), metal.libraries);
    for (metal.live) |held| try std.testing.expect(!held);
}

fn failures(comptime P: type, count: usize) !void {
    for (0..count) |at| {
        metal.reset(at);
        try std.testing.expectError(error.PlantedPipeline, P.loadSource(.{}, ""));
        try empty();
    }
    metal.reset(count);
    var p = try P.loadSource(.{}, "");
    try std.testing.expectEqual(count, metal.calls);
    p.deinit();
    try empty();
    metal.reset(0);
    metal.fail_library = true;
    try std.testing.expectError(error.PlantedLibrary, P.loadSource(.{}, ""));
    try empty();
}

test "EXL3 safety: every partial matvec pipeline acquisition unwinds exactly once" {
    try failures(mv.Pipelines, mv.names.len);
}

test "EXL3 safety: MMA already unwinds the first pipeline when the second acquisition fails" {
    try failures(mma.Pipelines, mma.names.len);
}

test "EXL3 safety: valid prompt steps advance at exact marks and every long tail boundary" {
    for ([_]usize{ 0, 37, 257, 1024 }) |base| {
        for ([_]usize{ 1, 64, 127, 128, 129, 256, 257, 600, 2571 }) |len| {
            for ([_]usize{ 128, 512, 1024, 2048, 4096 }) |rows| {
                const a = [_]u32{ @intCast(base), @intCast(base + @min(len, 128)), @intCast(base + len) };
                const marks = [_][]const u32{ &a, &a };
                var at: usize = 0;
                while (at < len) {
                    const end = steps.stepEnd(base, at, len, rows, 64, &marks);
                    try std.testing.expect(end > at and end <= len and end - at <= rows);
                    for (a) |mark| try std.testing.expect(mark <= base + at or mark >= base + end);
                    at = end;
                }
            }
        }
    }
}
