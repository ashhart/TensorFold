//! Draft-only row selection; zero retains the established stock head exactly.
const std = @import("std");
pub const stock = [_][2]u32{ .{ 0, 98304 }, .{ 248032, 248320 } };
pub const stock_width: u32 = 98592;
pub const Plan = struct {
    spans: [stock.len][2]u32,
    width: u32,
    pub fn token(p: Plan, index: u32) error{BadDraftToken}!u32 {
        if (index >= p.width) return error.BadDraftToken;
        var at = index;
        for (p.spans) |span| {
            const count = span[1] - span[0];
            if (at < count) return span[0] + at;
            at -= count;
        }
        return error.BadDraftToken;
    }
    pub fn column(p: Plan, token_id: u32) ?u32 {
        var at: u32 = 0;
        for (p.spans) |span| {
            if (token_id >= span[0] and token_id < span[1]) return at + token_id - span[0];
            at += span[1] - span[0];
        }
        return null;
    }
};
/// Null means borrow the unmodified source; positive caps select only complete stored32-row tiles.
pub fn select(vocab: u32, cap: u32) ?Plan {
    if (vocab % 32 != 0) return null;
    if (cap == 0) return if (vocab == 248320) .{ .spans = stock, .width = stock_width } else null;
    const count = std.mem.alignBackward(u32, @min(vocab, cap), 32);
    if (count < 32 or count >= vocab) return select(vocab, 0);
    return .{ .spans = .{ .{ 0, count }, .{ count, count } }, .width = count };
}

test "draft vocabulary policy keeps the stock default and bounds explicit whole-tile prefixes" {
    const t = std.testing;
    try t.expectEqual(stock_width, select(248320, 0).?.width);
    try t.expect(select(151936, 0) == null);
    for ([_]u32{ 1, 31, 248320, std.math.maxInt(u32) }) |cap| try t.expectEqual(stock_width, select(248320, cap).?.width);
    for ([_]u32{ 65536, 98304, 131072 }) |cap| try t.expectEqual(cap, select(248320, cap).?.width);
    try t.expectEqual(@as(u32, 65536), select(248320, 65567).?.width);
    try t.expect(select(16, 32) == null);
}

test "draft vocabulary columns recover exact full IDs and reject gaps and out-of-range values" {
    const t = std.testing;
    for ([_]u32{ 0, 65536, 98304, 131072 }) |cap| {
        const p = select(248320, cap).?;
        for (0..p.width) |i| {
            const id = try p.token(@intCast(i));
            try t.expect(id < 248320);
            try t.expectEqual(@as(u32, @intCast(i)), p.column(id).?);
        }
        try t.expectError(error.BadDraftToken, p.token(p.width));
        try t.expectError(error.BadDraftToken, p.token(std.math.maxInt(u32)));
        try t.expect(p.column(248320) == null);
        try t.expect(p.column(200000) == null);
    }
}
