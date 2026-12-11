//! A tensor's bf16 (scale, bias) pairs as one 16-bit index a group into a table of its distinct pairs.
const std = @import("std");

/// Distinct pairs a table holds at most: what a 16-bit index reaches.
pub const most = 1 << 16;
pub const slots = 1 << 18;

/// Append `scales` and `biases` into an open-addressed `table`/`seen` state of `n.*` pairs, writing `out`.
pub fn indexInto(scales: []align(1) const u16, biases: []align(1) const u16, out: []align(1) u16, table: *[most]u32, seen: *[slots]u32, n: *usize) !void {
    for (scales, biases, out) |s, b, *o| {
        const pair = @as(u32, b) << 16 | s;
        var h: usize = (pair *% 2654435761) >> 14;
        while (true) : (h = (h + 1) & (slots - 1)) {
            const at = seen[h];
            if (at == 0) {
                if (n.* == most) return error.TooManyPairs;
                table[n.*] = pair;
                n.* += 1;
                seen[h] = @intCast(n.*);
                o.* = @intCast(n.* - 1);
                break;
            }
            if (table[at - 1] == pair) {
                o.* = @intCast(at - 1);
                break;
            }
        }
    }
}

/// `groups` (scale, bias) pairs as indices into `table` (pairs in first-seen order); the count of distinct pairs.
pub fn index(scales: []align(1) const u16, biases: []align(1) const u16, out: []align(1) u16, table: *[most]u32, seen: *[slots]u32) !usize {
    @memset(seen, 0);
    var n: usize = 0;
    try indexInto(scales, biases, out, table, seen, &n);
    return n;
}

test "pairs index in first-seen order and give back each group's scale and bias" {
    const s = [_]u16{ 7, 9, 7, 7, 1 };
    const b = [_]u16{ 3, 3, 3, 4, 0 };
    var out: [5]u16 = undefined;
    const table = try std.testing.allocator.create([most]u32);
    defer std.testing.allocator.destroy(table);
    const seen = try std.testing.allocator.create([slots]u32);
    defer std.testing.allocator.destroy(seen);
    try std.testing.expectEqual(@as(usize, 4), try index(&s, &b, &out, table, seen));
    try std.testing.expectEqualSlices(u16, &.{ 0, 1, 0, 2, 3 }, &out);
    for (s, b, out) |sv, bv, o| try std.testing.expectEqual(@as(u32, bv) << 16 | sv, table[o]);
}

test "indexInto shares one table across multiple tensors" {
    const s1 = [_]u16{ 7, 9 };
    const b1 = [_]u16{ 3, 3 };
    const s2 = [_]u16{ 9, 1 };
    const b2 = [_]u16{ 3, 0 };
    var o1: [2]u16 = undefined;
    var o2: [2]u16 = undefined;
    const table = try std.testing.allocator.create([most]u32);
    defer std.testing.allocator.destroy(table);
    const seen = try std.testing.allocator.create([slots]u32);
    defer std.testing.allocator.destroy(seen);
    @memset(seen, 0);
    var n: usize = 0;
    try indexInto(&s1, &b1, &o1, table, seen, &n);
    try indexInto(&s2, &b2, &o2, table, seen, &n);
    try std.testing.expectEqual(@as(usize, 3), n);
    try std.testing.expectEqualSlices(u16, &.{ 0, 1 }, &o1);
    try std.testing.expectEqualSlices(u16, &.{ 1, 2 }, &o2);
}
