//! The native CUDA server refuses TF_CUDA_EP_SHARED_OVERLAP=1 by name before MOSS-Image, families or devices.
const std = @import("std");
const sys = @import("sys");
const ep = sys.cuda_ep_overlap;
const native = @import("cuda.zig");
const t = std.testing;
const name = "TF_CUDA_EP_SHARED_OVERLAP";

const Env = struct {
    raw: ?[]const u8,
    pub fn get(e: Env, key: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, key, name)) e.raw else null;
    }
};

test "EP shared overlap entry: the registry and the switch agree on every form" {
    for ([_]?[]const u8{ null, "0", "1", "", " 1", "2", "yes", "on" }) |raw| {
        const registry = sys.environment.value(bool, name, raw, false);
        if (ep.mode(raw)) |m| {
            try t.expectEqual(m == .on, try registry);
        } else |_| try t.expectError(error.InvalidEnvironment, registry);
    }
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    for ([_][]const u8{ "yes", "", "2" }) |raw| {
        const why = (try sys.environment.refusal(arena.allocator(), Env{ .raw = raw }, .{ .cuda = true })).?;
        try t.expect(std.mem.indexOf(u8, why, name) != null);
    }
    for ([_]?[]const u8{ null, "0", "1" }) |raw| try t.expect(try sys.environment.refusal(arena.allocator(), Env{ .raw = raw }, .{ .cuda = true }) == null);
}

fn opened(raw: ?[:0]const u8) ![]const u8 {
    if (raw) |v| try t.expectEqual(@as(c_int, 0), sys.env.setenv(name, v, 1)) else _ = sys.env.unsetenv(name);
    defer _ = sys.env.unsetenv(name);
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var problem: []const u8 = "";
    const o: @import("engine_api").Open = .{ .dir = "/missing-ep-overlap-checkpoint", .model_type = "glm5_next" };
    try t.expect(try native.open(arena.allocator(), t.allocator, t.io, o, &problem) == null);
    return t.allocator.dupe(u8, problem);
}

test "EP shared overlap entry: native open refuses 1 by name and leaves 0 and unset to the default path" {
    const on = try opened("1");
    defer t.allocator.free(on);
    try t.expectEqualStrings(ep.unwired, on);
    const bad = try opened("yes");
    defer t.allocator.free(bad);
    try t.expect(std.mem.indexOf(u8, bad, name) != null);
    for ([_]?[:0]const u8{ "0", null }) |raw| {
        const off = try opened(raw);
        defer t.allocator.free(off);
        try t.expect(std.mem.indexOf(u8, off, name) == null);
    }
}

test "EP shared overlap entry: native open checks the switch after startup refusals and before MOSS-Image opens" {
    const src = @embedFile("cuda.zig");
    const begin = std.mem.indexOf(u8, src, "pub fn open(a: Allocator") orelse return error.TestUnexpectedResult;
    const startup = std.mem.indexOfPos(u8, src, begin, "if (try refusals.startup(a, o, problem)) return null;") orelse return error.TestUnexpectedResult;
    const gate = std.mem.indexOfPos(u8, src, begin, "platform.cuda_ep_overlap.refusal(platform.environment.rawText(\"" ++ name ++ "\"))") orelse return error.TestUnexpectedResult;
    const admit = std.mem.indexOfPos(u8, src, begin, "@import(\"cuda_pipeline.zig\").admit(") orelse return error.TestUnexpectedResult;
    const moss = std.mem.indexOfPos(u8, src, begin, "@import(\"moss_image_host.zig\").open(") orelse return error.TestUnexpectedResult;
    try t.expect(startup < gate and gate < admit and admit < moss);
}

test "EP shared overlap entry: the gate reads 0 and unset as off, refuses 1 while unwired and other text by name" {
    try t.expectEqual(ep.Mode.off, try ep.mode(null));
    try t.expectEqual(ep.Mode.off, try ep.mode("0"));
    try t.expectEqual(ep.Mode.on, try ep.mode("1"));
    for ([_][]const u8{ "", " 1", "1 ", "2", "true", "on", "01" }) |raw| {
        try t.expectError(error.InvalidEnvironment, ep.mode(raw));
        try t.expectEqualStrings(ep.malformed, ep.refusal(raw).?);
    }
    try t.expect(ep.refusal(null) == null and ep.refusal("0") == null);
    try t.expectEqualStrings(ep.unwired, ep.refusal("1").?);
    try t.expect(std.mem.startsWith(u8, ep.unwired, name) and std.mem.startsWith(u8, ep.malformed, name));
}
