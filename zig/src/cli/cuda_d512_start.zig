//! The standalone CUDA CLI refuses unwired MLA tiles before its device or checkpoint operation.
const std = @import("std");
const setting = @import("sys").d512_osplit;

pub fn admit(a: std.mem.Allocator, env: anytype, start: anytype) !?[]const u8 {
    if (try setting.refusal(a, env, "CUDA CLI")) |why| return why;
    try start.run();
    return null;
}

test "d512 osplit startup: actual CLI admission calls no device or checkpoint operation when refused" {
    const Map = struct {
        raw: ?[]const u8,
        pub fn get(m: @This(), _: []const u8) ?[]const u8 {
            return m.raw;
        }
    };
    const Start = struct {
        driver: usize = 0,
        checkpoint: usize = 0,
        pub fn run(s: *@This()) !void {
            s.driver += 1;
            s.checkpoint += 1;
        }
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    for ([_][]const u8{ "1", "", " ", "2", "01", "true", "on" }) |raw| {
        var next: Start = .{};
        const why = (try admit(arena.allocator(), Map{ .raw = raw }, &next)).?;
        try std.testing.expect(std.mem.indexOf(u8, why, setting.name) != null);
        try std.testing.expectEqual(@as(usize, 0), next.driver + next.checkpoint);
    }
    for ([_]?[]const u8{ null, "0" }) |raw| {
        var next: Start = .{};
        try std.testing.expect(try admit(std.testing.failing_allocator, Map{ .raw = raw }, &next) == null);
        try std.testing.expectEqual(@as(usize, 1), next.driver);
        try std.testing.expectEqual(@as(usize, 1), next.checkpoint);
    }
}
