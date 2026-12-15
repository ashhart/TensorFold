//! The direct XPU open refuses TF_VERIFY_SINK_AUDIT, malformed or an unwired 1, before any checkpoint or device work.
const std = @import("std");
const native = @import("xpu.zig");
const name = "TF_VERIFY_SINK_AUDIT";

const Saved = struct {
    value: ?[:0]u8,
    fn take() !Saved {
        return .{ .value = if (std.c.getenv(name)) |v| try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null };
    }
    fn restore(s: Saved) void {
        const setters = @import("sys").env;
        if (s.value) |v| {
            _ = setters.setenv(name, v, 1);
            std.testing.allocator.free(v);
        } else _ = setters.unsetenv(name);
    }
};

/// The problem `native.open` leaves for every XPU family with the setting at `raw` (null: unset).
fn openEach(a: std.mem.Allocator, raw: ?[:0]const u8, check: *const fn ([]const u8) anyerror!void) !void {
    const setters = @import("sys").env;
    if (raw) |v| try std.testing.expectEqual(@as(c_int, 0), setters.setenv(name, v, 1)) else _ = setters.unsetenv(name);
    for (native.families) |f| for ([_]u32{ 1, 2 }) |tp| {
        var problem: []const u8 = "";
        try std.testing.expect(try native.open(a, std.testing.allocator, std.testing.io, .{ .dir = "does-not-exist", .model_type = f.model_type, .tp = tp }, &problem) == null);
        check(problem) catch |err| {
            std.debug.print("{s} tp {d} with {s}={?s}: {s}\n", .{ f.model_type, tp, name, raw, problem });
            return err;
        };
    };
}

fn unwired(problem: []const u8) !void {
    try std.testing.expectEqualStrings(name ++ "=1: this engine's verify rounds do not run the sink audit; unset it or set 0", problem);
}
fn malformed(problem: []const u8) !void {
    try std.testing.expect(std.mem.startsWith(u8, problem, name ++ "="));
    try std.testing.expect(std.mem.indexOf(u8, problem, "verify rounds do not run") == null);
}
fn admitted(problem: []const u8) !void {
    try std.testing.expect(std.mem.indexOf(u8, problem, name) == null);
}

test "verify sink startup: the direct XPU open refuses an unwired or malformed audit before checkpoint or device work" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const saved = try Saved.take();
    defer saved.restore();
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try openEach(a, "1", unwired);
    for ([_][:0]const u8{ "", " ", "2", "01", "true", "on" }) |raw| try openEach(a, raw, malformed);
    try openEach(a, null, admitted);
    try openEach(a, "0", admitted);
}
