//! keep_seconds: under --confidential-keep-seconds a request's kept states live memory-only, per key (#6460).
const std = @import("std");
const json = @import("json");
const errors = @import("errors.zig");
const Key = @import("ids.zig").Key;
const Cx = errors.Cx;
const salt = @import("cache_salt.zig");

/// The request's ``keep_seconds``: 0 when absent, else a whole count within the bound; else refused.
pub fn field(bound: u32, cx: *Cx, body: json.Value) errors.Refused!u32 {
    const v = body.field("keep_seconds") orelse return 0;
    const n = v.int64() orelse
        return cx.fail(.request, "keep_seconds must be a nonnegative whole number of seconds", .{});
    if (n < 0 or n > std.math.maxInt(u32))
        return cx.fail(.request, "keep_seconds must be a nonnegative whole number of seconds", .{});
    if (n > 0 and bound == 0)
        return cx.fail(.request, "keep_seconds is not served: this server keeps no prompt states (--confidential-keep-seconds is 0)", .{});
    if (n > bound)
        return cx.fail(.request, "keep_seconds exceeds this server's --confidential-keep-seconds {d}", .{bound});
    return @intCast(n);
}

/// A kept state's tenant salt: per key when a key matched, else one fixed tenant; never 0.
pub fn keepSalt(secret: *const Key, salt_in: u64, digest: ?[32]u8) u64 {
    if (digest) |d| return salt.withKey(secret, true, salt_in, d);
    if (salt_in != 0) return salt_in;
    return salt.withKey(secret, true, salt_in, @splat(0));
}

test "keep_seconds: absent is 0, a whole count within the bound serves, every other ask is refused" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    const a = cx.a;
    try std.testing.expectEqual(@as(u32, 0), try field(60, &cx, (try json.parse(a, "{}")).ok));
    try std.testing.expectEqual(@as(u32, 0), try field(0, &cx, (try json.parse(a, "{}")).ok));
    try std.testing.expectEqual(@as(u32, 30), try field(60, &cx, (try json.parse(a, "{\"keep_seconds\":30}")).ok));
    try std.testing.expectEqual(@as(u32, 60), try field(60, &cx, (try json.parse(a, "{\"keep_seconds\":60}")).ok));
    try std.testing.expectEqual(@as(u32, 0), try field(60, &cx, (try json.parse(a, "{\"keep_seconds\":0}")).ok));
    try std.testing.expectEqual(@as(u32, 0), try field(60, &cx, (try json.parse(a, "{\"keep_seconds\":null}")).ok));
    for ([_][]const u8{ "{\"keep_seconds\":61}", "{\"keep_seconds\":-1}", "{\"keep_seconds\":\"30\"}", "{\"keep_seconds\":1.5}", "{\"keep_seconds\":4294967296}" }) |b|
        try std.testing.expectError(error.Refused, field(60, &cx, (try json.parse(a, b)).ok));
    try std.testing.expectError(error.Refused, field(0, &cx, (try json.parse(a, "{\"keep_seconds\":1}")).ok)); // bound 0: the field is refused
    try std.testing.expectEqual(@as(u32, 0), try field(0, &cx, (try json.parse(a, "{\"keep_seconds\":0}")).ok)); // 0 asks nothing
}

test "keep salt: keyed per API key, a salt-free keep still keys, a keyless server has one tenant" {
    const k = Key.of("one server's secret");
    const d1: [32]u8 = @splat(1);
    const d2: [32]u8 = @splat(2);
    const tenant1 = keepSalt(&k, 0, d1);
    const tenant2 = keepSalt(&k, 0, d2);
    try std.testing.expect(tenant1 != 0 and tenant2 != 0 and tenant1 != tenant2); // two keys never share
    try std.testing.expectEqual(keepSalt(&k, 42, null), 42); // no key matched: the request's own salt stands
    const keyless = keepSalt(&k, 0, null);
    try std.testing.expect(keyless != 0 and keyless == keepSalt(&k, 0, null)); // keyless: one fixed tenant
}
