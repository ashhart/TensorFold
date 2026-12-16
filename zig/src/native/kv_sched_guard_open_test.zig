//! Direct native opener checks for TF_KV_SCHED_FUZZ_GUARD before missing-file or GPU errors.
const std = @import("std");
const api = @import("engine_api");
const sys = @import("sys");
const gate = sys.kv_sched_guard;
const t = std.testing;

fn restore(saved: ?[:0]u8) void {
    if (saved) |v| {
        _ = sys.env.setenv(gate.name, v.ptr, 1);
        std.heap.c_allocator.free(v);
    } else {
        _ = sys.env.unsetenv(gate.name);
    }
}

fn saveCurrent() !?[:0]u8 {
    return if (sys.environment.rawText(gate.name)) |v| try std.heap.c_allocator.dupeSentinel(u8, v, 0) else null;
}

/// Exercise a direct `open` entry point across unset, "0", "1", blank, and malformed values.
pub fn checkOpen(comptime open_fn: anytype, model_type: []const u8) !void {
    const saved = try saveCurrent();
    defer restore(saved);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const o: api.Open = .{ .dir = "missing-kv-sched-guard-checkpoint", .model_type = model_type };

    _ = sys.env.setenv(gate.name, "1", 1);
    var why: []const u8 = "";
    try t.expect((try open_fn(a, t.allocator, t.io, o, &why)) == null);
    try t.expectEqualStrings(gate.unwired, why);

    for ([_][:0]const u8{ "", " ", "2", "yes" }) |bad| {
        _ = sys.env.setenv(gate.name, bad, 1);
        why = "";
        try t.expect((try open_fn(a, t.allocator, t.io, o, &why)) == null);
        try t.expect(try malformedRefusal(a, why, bad));
    }

    for ([_]?[:0]const u8{ null, "0" }) |off| {
        if (off) |v| _ = sys.env.setenv(gate.name, v, 1) else _ = sys.env.unsetenv(gate.name);
        why = "";
        const res = open_fn(a, t.allocator, t.io, o, &why) catch {
            try t.expect(std.mem.indexOf(u8, why, gate.name) == null);
            continue;
        };
        if (res) |opened| opened.close(opened.ctx);
        try t.expect(std.mem.indexOf(u8, why, gate.name) == null);
    }
}

/// Exercise a direct `follow` entry point across unset, "0", "1", blank, and malformed values.
pub fn checkFollow(comptime follow_fn: anytype, model_type: []const u8) !void {
    const saved = try saveCurrent();
    defer restore(saved);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const o: api.Open = .{ .dir = "missing-kv-sched-guard-checkpoint", .model_type = model_type, .tp = 2, .rank = 1 };

    _ = sys.env.setenv(gate.name, "1", 1);
    var why: []const u8 = "";
    try t.expect(!try follow_fn(a, t.allocator, t.io, o, &why));
    try t.expectEqualStrings(gate.unwired, why);

    for ([_][:0]const u8{ "", " ", "2", "yes" }) |bad| {
        _ = sys.env.setenv(gate.name, bad, 1);
        why = "";
        try t.expect(!try follow_fn(a, t.allocator, t.io, o, &why));
        try t.expect(try malformedRefusal(a, why, bad));
    }

    for ([_]?[:0]const u8{ null, "0" }) |off| {
        if (off) |v| _ = sys.env.setenv(gate.name, v, 1) else _ = sys.env.unsetenv(gate.name);
        why = "";
        _ = follow_fn(a, t.allocator, t.io, o, &why) catch {
            try t.expect(std.mem.indexOf(u8, why, gate.name) == null);
            continue;
        };
        try t.expect(std.mem.indexOf(u8, why, gate.name) == null);
    }
}

/// The CUDA startup helper uses its supplied environment even when the process holds the opposite value.
pub fn checkStartup(comptime startup: anytype) !void {
    const Fixture = struct {
        raw: ?[]const u8,
        pub fn get(e: @This(), key: []const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, gate.name)) e.raw else null;
        }
    };
    const saved = try saveCurrent();
    defer restore(saved);
    var why: []const u8 = "";
    _ = sys.env.setenv(gate.name, "0", 1);
    try t.expect(try startup(t.allocator, Fixture{ .raw = "1" }, .{ .dir = "d", .model_type = "qwen3_5" }, &why));
    try t.expectEqualStrings(gate.unwired, why);
    _ = sys.env.setenv(gate.name, "1", 1);
    try t.expect(!try startup(t.allocator, Fixture{ .raw = "0" }, .{ .dir = "d", .model_type = "qwen3_5" }, &why));
}

/// Strict startup validation or the guard itself may own the malformed-value refusal.
fn malformedRefusal(a: std.mem.Allocator, why: []const u8, raw: []const u8) !bool {
    if (std.mem.eql(u8, why, gate.malformed)) return true;
    const full = try sys.environment.describe(a, gate.name, raw);
    defer a.free(full);
    return std.mem.eql(u8, why, full);
}

test "kv sched guard startup: malformed refusals retain the registry or guard owner" {
    try t.expect(try malformedRefusal(t.allocator, gate.malformed, "yes"));
    const full = try sys.environment.describe(t.allocator, gate.name, "yes");
    defer t.allocator.free(full);
    try t.expect(try malformedRefusal(t.allocator, full, "yes"));
    try t.expect(!try malformedRefusal(t.allocator, "NoDevice", "yes"));
    try t.expect(!try malformedRefusal(t.allocator, full, "2"));
}

pub fn checkStartupValues(comptime startup: anytype, model_types: []const []const u8) !void {
    const Settings = struct {
        raw: ?[]const u8,
        pub fn get(s: @This(), key: []const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, gate.name)) s.raw else null;
        }
    };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (model_types) |model_type| {
        const o: api.Open = .{ .dir = "missing-kv-sched-guard-checkpoint", .model_type = model_type };
        for ([_]?[]const u8{ null, "0", "1", "", " ", "2", "yes" }) |raw| {
            var why: []const u8 = "";
            const refused = try startup(a, Settings{ .raw = raw }, o, &why);
            try t.expectEqual(gate.refusal(raw) != null, refused);
            if (refused) try t.expectStringStartsWith(why, gate.name);
            if (raw != null and std.mem.eql(u8, raw.?, "1")) try t.expectEqualStrings(gate.unwired, why);
        }
    }
}
