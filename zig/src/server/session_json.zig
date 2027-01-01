//! JSON reading and writing shared by the /v1/sessions routes.
const std = @import("std");
const core = @import("core");
const hib = core.agent_hibernate;
const json = @import("json");
const routes = @import("routes.zig");
const Conn = @import("http_conn.zig").Conn;
const Value = json.Value;
const Allocator = std.mem.Allocator;
const simd_lanes = 16;
const SimdVec = @Vector(simd_lanes, u8);
const hex_digits = "0123456789abcdef";

fn findJsonEscape(s: []const u8, start: usize) usize {
    var i = start;
    while (s.len - i >= simd_lanes) : (i += simd_lanes) {
        const blk: SimdVec = s[i..][0..simd_lanes].*;
        const bits: u16 = @as(u16, @bitCast(blk == @as(SimdVec, @splat('"')))) |
            @as(u16, @bitCast(blk == @as(SimdVec, @splat('\\')))) |
            @as(u16, @bitCast(blk < @as(SimdVec, @splat(0x20))));
        if (bits != 0) return i + @ctz(bits);
    }
    while (i < s.len) : (i += 1) {
        const ch = s[i];
        if (ch == '"' or ch == '\\' or ch < 0x20) return i;
    }
    return s.len;
}

fn formatUintDec(buf: *[20]u8, value: u64) []const u8 {
    var i: usize = buf.len;
    var rest = value;
    while (rest >= 100) : (rest /= 100) {
        i -= 2;
        buf[i..][0..2].* = std.fmt.digits2(@intCast(rest % 100));
    }
    if (rest < 10) {
        i -= 1;
        buf[i] = '0' + @as(u8, @intCast(rest));
    } else {
        i -= 2;
        buf[i..][0..2].* = std.fmt.digits2(@intCast(rest));
    }
    return buf[i..];
}

pub fn sendErr(conn: *Conn, a: Allocator, status: u16, code: []const u8, msg: []const u8) void {
    const val = routes.errorValue(a, msg, "invalid_request_error", code) catch return;
    routes.sendValue(conn, a, status, val);
}

pub fn appendJsonStr(a: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.ensureUnusedCapacity(a, s.len + 2);
    out.appendAssumeCapacity('"');
    var i: usize = 0;
    while (i < s.len) {
        const next = findJsonEscape(s, i);
        if (next > i) try out.appendSlice(a, s[i..next]);
        if (next == s.len) break;
        const ch = s[next];
        switch (ch) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            else => try out.appendSlice(a, &.{ '\\', 'u', '0', '0', hex_digits[ch >> 4], hex_digits[ch & 0xf] }),
        }
        i = next + 1;
    }
    try out.append(a, '"');
}

pub fn appendU32Array(a: Allocator, out: *std.ArrayList(u8), items: []const u32) !void {
    const est = std.math.mul(usize, items.len, 4) catch items.len;
    try out.ensureUnusedCapacity(a, est +| 2);
    out.appendAssumeCapacity('[');
    var num: [20]u8 = undefined;
    for (items, 0..) |v, i| {
        const digits = formatUintDec(&num, v);
        try out.ensureUnusedCapacity(a, digits.len + 2);
        if (i > 0) out.appendAssumeCapacity(',');
        out.appendSliceAssumeCapacity(digits);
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
        var num: [20]u8 = undefined;
        try out.appendSlice(a, formatUintDec(&num, n));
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

test "session_json SIMD appendJsonStr and zero-extra-alloc appendU32Array/appendOptU64 match exact wire format" {
    const a = std.testing.allocator;
    // Plain long string makes exactly one output allocation.
    var one_str = std.testing.FailingAllocator.init(a, .{ .fail_index = 1 });
    var plain: std.ArrayList(u8) = .empty;
    defer plain.deinit(one_str.allocator());
    try appendJsonStr(one_str.allocator(), &plain, "0123456789abcdef0123456789abcdef");
    try std.testing.expectEqual(@as(usize, 1), one_str.alloc_index);
    try std.testing.expectEqualStrings("\"0123456789abcdef0123456789abcdef\"", plain.items);

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try appendJsonStr(a, &out, "0123456789abcdef\x00\x08\x1f\"\\\n\r\t0123456789abcdef");
    try std.testing.expectEqualStrings(
        "\"0123456789abcdef\\u0000\\u0008\\u001f\\\"\\\\\\n\\r\\t0123456789abcdef\"",
        out.items,
    );

    // Pre-reserved buffer receives appendU32Array and appendOptU64 with zero extra allocations.
    try out.ensureTotalCapacity(a, 256);
    out.clearRetainingCapacity();
    var fail = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    try appendU32Array(fail.allocator(), &out, &.{ 0, 9, 10, 99, 100, 999999, std.math.maxInt(u32) });
    try std.testing.expectEqualStrings("[0,9,10,99,100,999999,4294967295]", out.items);
    out.clearRetainingCapacity();
    try appendU32Array(fail.allocator(), &out, &.{});
    try std.testing.expectEqualStrings("[]", out.items);
    out.clearRetainingCapacity();
    try appendOptU64(fail.allocator(), &out, std.math.maxInt(u64));
    try std.testing.expectEqualStrings("18446744073709551615", out.items);
    out.clearRetainingCapacity();
    try appendOptU64(fail.allocator(), &out, null);
    try std.testing.expectEqualStrings("null", out.items);
    try std.testing.expectEqual(@as(usize, 0), fail.alloc_index);
}
