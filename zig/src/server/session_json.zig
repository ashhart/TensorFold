//! JSON reading and writing shared by the /v1/sessions routes.
const std = @import("std");
const core = @import("core");
const hib = core.agent_hibernate;
const json = @import("json");
const routes = @import("routes.zig");
const Conn = @import("http_conn.zig").Conn;
const Value = json.Value;
const Allocator = std.mem.Allocator;

pub fn sendErr(conn: *Conn, a: Allocator, status: u16, code: []const u8, msg: []const u8) void {
    const val = routes.errorValue(a, msg, "invalid_request_error", code) catch return;
    routes.sendValue(conn, a, status, val);
}

pub fn appendJsonStr(a: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(a, '"');
    for (s) |ch| switch (ch) {
        '"' => try out.appendSlice(a, "\\\""),
        '\\' => try out.appendSlice(a, "\\\\"),
        '\n' => try out.appendSlice(a, "\\n"),
        '\r' => try out.appendSlice(a, "\\r"),
        '\t' => try out.appendSlice(a, "\\t"),
        else => if (ch < 0x20) {
            var tmp: [6]u8 = undefined;
            const esc = std.fmt.bufPrint(&tmp, "\\u{x:0>4}", .{ch}) catch unreachable;
            try out.appendSlice(a, esc);
        } else try out.append(a, ch),
    };
    try out.append(a, '"');
}

pub fn appendU32Array(a: Allocator, out: *std.ArrayList(u8), items: []const u32) !void {
    try out.append(a, '[');
    for (items, 0..) |v, i| {
        if (i > 0) try out.append(a, ',');
        const txt = try std.fmt.allocPrint(a, "{d}", .{v});
        try out.appendSlice(a, txt);
    }
    try out.append(a, ']');
}

pub fn optU32(body: Value, key: []const u8, default: u32) u32 {
    const f = body.field(key) orelse return default;
    const v = f.float64() orelse return default;
    if (!std.math.isFinite(v) or v < 0.0) return default;
    return @intFromFloat(@min(v, @as(f64, @floatFromInt(std.math.maxInt(u32)))));
}

pub fn optU64(body: Value, key: []const u8, default: u64) u64 {
    const f = body.field(key) orelse return default;
    if (f == .int) return std.fmt.parseInt(u64, f.int, 10) catch default;
    const v = f.float64() orelse return default;
    if (!std.math.isFinite(v) or v < 0.0) return default;
    if (v >= @as(f64, @floatFromInt(std.math.maxInt(u64)))) return std.math.maxInt(u64);
    return @intFromFloat(v);
}

pub fn optF64(body: Value, key: []const u8, default: f64) f64 {
    const f = body.field(key) orelse return default;
    const v = f.float64() orelse return default;
    return if (std.math.isFinite(v)) v else default;
}

pub fn samplingFromBody(body: Value) hib.SamplingState {
    const temp = optF64(body, "temperature", 0.0);
    return .{
        .enabled = temp > 0.0,
        .seed = optU64(body, "seed", 0),
        .temperature = temp,
        .top_k = optU32(body, "top_k", 20),
        .top_p = optF64(body, "top_p", 0.95),
        .min_p = optF64(body, "min_p", 0.0),
    };
}

pub fn appendOptU64(a: Allocator, out: *std.ArrayList(u8), value: ?u64) !void {
    if (value) |n| {
        try out.appendSlice(a, try std.fmt.allocPrint(a, "{d}", .{n}));
    } else {
        try out.appendSlice(a, "null");
    }
}

/// `key` in ms as whole µs: 0 when absent or null; null (a 400) unless finite, non-negative and within u64.
pub fn millisToMicros(body: Value, key: []const u8) ?u64 {
    const f = body.field(key) orelse return 0;
    if (f == .null) return 0;
    const v = f.float64() orelse return null;
    return hib.receipt.scaledU64(v, 1000.0);
}

test "security: session routes optU64 clamps huge floats without panic" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const parsed = switch (try json.parse(arena.allocator(), "{\"deadline_ms\":1e30,\"neg\":-5,\"ok\":42}")) {
        .ok => |v| v,
        .err => return error.InvalidJson,
    };
    try std.testing.expectEqual(std.math.maxInt(u64), optU64(parsed, "deadline_ms", 0));
    try std.testing.expectEqual(@as(u64, 7), optU64(parsed, "neg", 7));
    try std.testing.expectEqual(@as(u64, 42), optU64(parsed, "ok", 0));
}

test "security: session millisecond fields refuse values a cast cannot hold" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const parsed = switch (try json.parse(arena.allocator(), "{\"ok\":1.5,\"huge\":1e300,\"neg\":-1,\"text\":\"5\",\"nil\":null}")) {
        .ok => |v| v,
        .err => return error.InvalidJson,
    };
    try std.testing.expectEqual(@as(?u64, 1500), millisToMicros(parsed, "ok"));
    try std.testing.expectEqual(@as(?u64, 0), millisToMicros(parsed, "absent"));
    try std.testing.expectEqual(@as(?u64, 0), millisToMicros(parsed, "nil"));
    for ([_][]const u8{ "huge", "neg", "text" }) |k| try std.testing.expectEqual(@as(?u64, null), millisToMicros(parsed, k));
}
