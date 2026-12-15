//! Strict admission before the direct Metal loader can inspect a checkpoint or create a device.
const std = @import("std");
const env = @import("sys").environment;

fn Admission(comptime T: type) type {
    const result = @typeInfo(T).error_union;
    return (env.Error || result.error_set)!result.payload;
}

pub fn check(raw: ?[]const u8) env.Error!void {
    _ = try env.value(bool, "TF_GLM_MIXED_NAX", raw, false);
}

pub fn load(raw: ?[]const u8, comptime loader: anytype, args: anytype) Admission(@TypeOf(@call(.auto, loader, args))) {
    try check(raw);
    return @call(.auto, loader, args);
}

const Probe = struct {
    const Layout = enum { native4_64, wide5_64 };
    calls: usize = 0,
    fn open(p: *Probe, layout: Layout) !Layout {
        p.calls += 1;
        return layout;
    }
};

test "GLM gathers: malformed or blank mixed NAX refuses native and wide loaders before work" {
    for (std.enums.values(Probe.Layout)) |layout| {
        for ([_][]const u8{ "bad", "", " ", "\t\n", "2", "true", "-1" }) |raw| {
            var p: Probe = .{};
            try std.testing.expectError(error.InvalidEnvironment, load(raw, Probe.open, .{ &p, layout }));
            try std.testing.expectEqual(@as(usize, 0), p.calls);
        }
        for ([_]?[]const u8{ null, "0", "1" }) |raw| {
            var p: Probe = .{};
            try std.testing.expectEqual(layout, try load(raw, Probe.open, .{ &p, layout }));
            try std.testing.expectEqual(@as(usize, 1), p.calls);
        }
    }
}

test "GLM gathers: the actual direct Metal loader enters mixed NAX admission first" {
    const source = @embedFile("engine.zig");
    const begin = std.mem.indexOf(u8, source, "    pub fn loadWith(").?;
    const body = source[begin..];
    const first = std.mem.indexOf(u8, body, " {\n").? + 3;
    try std.testing.expect(std.mem.startsWith(u8, std.mem.trimStart(u8, body[first..], " \n"), "try @import(\"mixed_nax_gate.zig\").check(platform.environment.rawText(\"TF_GLM_MIXED_NAX\"));"));
}
