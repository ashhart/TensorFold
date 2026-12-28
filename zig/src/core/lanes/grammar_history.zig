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
    const widest = @min(6, n / 2);
    if (widest == 0 or limit == 0) return &.{};

    var next: []const u32 = &.{};
    var untried = throughWidth(widest);
    var before = n - 1;
    while (untried != 0) {
        const at = std.mem.findScalarLast(u32, history[0..before], history[n - 1]) orelse break;
        before = at;
        const end = at + 1;
        const room = n - end;
        const cap = @min(widest, end, room);
        var width: usize = 1;
        while (width < cap and history[at - width] == history[n - 1 - width]) : (width += 1) {}
        // A match abutting the suffix shadows older matches of exactly this width.
        if (width == room) untried &= ~(@as(u8, 1) << @intCast(width));
        const hits = untried & throughWidth(width);
        if (hits == 0) continue;
        const best = 7 - @clz(hits);
        next = history[end..][0..@min(limit, room - best)];
        untried &= ~throughWidth(best);
    }
    return next;
}

fn throughWidth(width: usize) u8 {
    return (@as(u8, 2) << @intCast(width)) - 2;
}

test "grammar history: use recent committed tokens outside the suffix and respect remaining room" {
    const t = std.testing;
    try t.expectEqualSlices(u32, &.{ 8, 9 }, continuation(&.{ 4, 5, 8, 9, 5, 0, 4, 5 }, 2));
    try t.expectEqualSlices(u32, &.{7}, continuation(&.{ 5, 2, 3, 5, 7, 5 }, 5));
    try t.expectEqual(0, continuation(&.{ 1, 2, 3 }, 2).len);
    try t.expectEqual(0, continuation(&.{ 5, 9, 5 }, 0).len);
}

test "grammar history: preserve the latest match for each nonoverlapping width" {
    const t = std.testing;
    // The newest width-two hit abuts the suffix; an older width-two hit must not win.
    try t.expectEqualSlices(u32, &.{1}, continuation(&.{ 1, 2, 3, 1, 2, 1, 2 }, 6));

    var history: [12]u32 = undefined;
    for (0..history.len + 1) |len| {
        for (0..@as(usize, 1) << @intCast(len)) |bits| {
            for (history[0..len], 0..) |*token, i| token.* = @intCast((bits >> @intCast(i)) & 1);
            const tokens = history[0..len];
            const expected = for (0..@min(6, len / 2)) |i| {
                const width = @min(6, len / 2) - i;
                const before = tokens[0 .. len - width];
                const at = std.mem.findLast(u32, before, tokens[len - width ..]) orelse continue;
                if (at + width < before.len) break before[at + width ..];
            } else &.{};
            for ([_]usize{ 0, 1, 6 }) |limit| {
                try t.expectEqualSlices(u32, expected[0..@min(limit, expected.len)], continuation(tokens, limit));
            }
        }
    }
}
