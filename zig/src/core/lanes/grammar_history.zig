const std = @import("std");

pub fn propose(s: anytype, limit: usize) []const u32 {
    const c = s.grammar orelse return &.{};
    if (limit == 0 or c.budget != null or c.after != null) return &.{};
    const tokens = s.emitted();
    if (tokens.len < 3 or tokens[tokens.len - 1] != s.pending.?) return &.{};
    return continuation(tokens[tokens.len -| 192..], limit);
}

fn continuation(history: []const u32, limit: usize) []const u32 {
    const n = history.len;
    var width = @min(6, n / 2);
    while (width > 0) : (width -= 1) {
        const before = history[0 .. n - width];
        const at = std.mem.lastIndexOf(u32, before, history[n - width ..]) orelse continue;
        const next = before[at + width ..];
        if (next.len > 0) return next[0..@min(limit, next.len)];
    }
    return &.{};
}

test "grammar history: use recent committed tokens outside the suffix and respect remaining room" {
    const t = std.testing;
    try t.expectEqualSlices(u32, &.{ 8, 9 }, continuation(&.{ 4, 5, 8, 9, 5, 0, 4, 5 }, 2));
    try t.expectEqualSlices(u32, &.{7}, continuation(&.{ 5, 2, 3, 5, 7, 5 }, 5));
    try t.expectEqual(0, continuation(&.{ 1, 2, 3 }, 2).len);
    try t.expectEqual(0, continuation(&.{ 5, 9, 5 }, 0).len);
}
