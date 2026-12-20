//! `--usage-spec`: a reply's draft counters as `usage.spec`, only when it drafted, so plain usage stays as it was.
const std = @import("std");
const json = @import("json");
const Value = json.Value;
const Allocator = std.mem.Allocator;

/// The counters `usage.spec` carries, in wire order.
pub const keys = [_][]const u8{ "drafted", "accepted", "rounds" };

/// `{"drafted", "accepted", "rounds"}` from a reply's `speculative` object; null when it drafted nothing.
pub fn of(a: Allocator, speculative: Value) Allocator.Error!?Value {
    var counts: [keys.len]i64 = undefined;
    for (keys, &counts) |k, *n| n.* = count(speculative, k);
    return object(a, counts);
}

/// The `spec` of several usages (prompt lists, n choices) summed; null when none of them drafted.
pub fn sum(a: Allocator, each: []const Value) Allocator.Error!?Value {
    var counts: [keys.len]i64 = @splat(0);
    for (each) |u| if (u.get("spec")) |s| for (keys, &counts) |k, *n| {
        n.* +|= count(s, k);
    };
    return object(a, counts);
}

fn object(a: Allocator, counts: [keys.len]i64) Allocator.Error!?Value {
    if (counts[0] <= 0) return null;
    const o = try json.newObject(a);
    for (keys, counts) |k, n| try o.put(a, k, try json.intValue(a, @max(0, n)));
    return .{ .object = o };
}

fn count(v: Value, key: []const u8) i64 {
    if (v != .object) return 0;
    const n = v.get(key) orelse return 0;
    return n.int64() orelse 0;
}

test {
    _ = @import("usage_spec_test.zig");
}
