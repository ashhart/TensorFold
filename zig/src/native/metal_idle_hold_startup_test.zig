//! Exercise the native CUDA startup boundary with injected values opposite to the process environment.
const std = @import("std");
const sys = @import("sys");
const gate = sys.metal_idle_hold;
const t = std.testing;

const Fixture = struct {
    raw: ?[]const u8,
    pub fn get(f: @This(), name: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, name, gate.name)) f.raw else null;
    }
};

pub fn check(comptime startup: anytype) !void {
    const saved = if (sys.environment.rawText(gate.name)) |v| try t.allocator.dupeSentinel(u8, v, 0) else null;
    defer if (saved) |v| t.allocator.free(v);
    defer {
        if (saved) |v| {
            _ = sys.env.setenv(gate.name, v, 1);
        } else _ = sys.env.unsetenv(gate.name);
    }
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    for ([_][:0]const u8{ "1", "0" }) |process| {
        try t.expectEqual(@as(c_int, 0), sys.env.setenv(gate.name, process, 1));
        for ([_]?[]const u8{ null, "0", "1", "1500", "600000", "600001", "yes", "" }) |raw| {
            var problem: []const u8 = "";
            const refused = try startup(gpa, Fixture{ .raw = raw }, .{ .dir = "d", .model_type = "nemotron_h" }, &problem);
            const enabled = if (raw) |v| !std.mem.eql(u8, v, "0") else false;
            try t.expectEqual(enabled, refused);
            if (refused) try t.expectStringStartsWith(problem, gate.name ++ ":");
        }
    }
}
