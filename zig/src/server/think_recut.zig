//! A reply the thinking budget closed that the model then closes itself: its reasoning runs to the model's close.
const std = @import("std");
const api = @import("engine_api");
const reply_text = @import("reply_text.zig");
const Allocator = std.mem.Allocator;

/// A request's thinking budget as the engine enforces it (core/lanes/stream.zig `thinkCut` and `startClose`).
pub const Budget = struct {
    prefix: []const u32, // the thought header the reply opens with before the budget counts
    at: usize, // the reply index the cut writes `close[0]` at: prefix.len + think_budget - 1
    close: []const u32, // the tokens the cut writes, `end` among them
    end: u32,

    /// The budget `request` sets, or null when the engine forces no close for it.
    pub fn of(request: *const api.Request) ?Budget {
        const end = request.think_end orelse return null;
        if (request.think_budget == 0 or std.mem.indexOfScalar(u32, request.think_close, end) == null) return null;
        const at = request.think_prefix.len + request.think_budget - 1;
        return .{ .prefix = request.think_prefix, .at = at, .close = request.think_close, .end = end };
    }

    /// The forced close token and the model's next close token, as reply indexes; null for any other reply.
    fn find(b: Budget, tokens: []const u32) ?[2]usize {
        if (!std.mem.startsWith(u32, tokens, b.prefix) or tokens.len < b.at + b.close.len) return null;
        if (!std.mem.eql(u32, tokens[b.at..][0..b.close.len], b.close)) return null;
        if (std.mem.indexOfScalar(u32, tokens[0..b.at], b.end) != null) return null; // the model closed before the cut
        const forced = b.at + std.mem.indexOfScalar(u32, b.close, b.end).?;
        return .{ forced, std.mem.indexOfScalarPos(u32, tokens, forced + 1, b.end) orelse return null };
    }
};

/// Both closes of a budget-cut reply: the model's close token's reply index and each close's offset in the text.
pub const Recut = struct {
    own: usize, // the reasoning count ends at this token
    forced_at: usize,
    own_at: usize, // the split ends here

    /// The reply's reasoning `thought`, a slice of `text`, without the forced close marker the engine wrote.
    pub fn reasoning(r: Recut, a: Allocator, text: []const u8, thought: []const u8, marker: []const u8) Allocator.Error![]const u8 {
        const base = @intFromPtr(thought.ptr) -% @intFromPtr(text.ptr);
        if (base > text.len or r.forced_at < base or r.forced_at - base + marker.len > thought.len) return thought;
        const at = r.forced_at - base;
        if (marker.len == 0 or !std.mem.startsWith(u8, thought[at..], marker)) return thought;
        return std.mem.concat(a, u8, &.{ thought[0..at], thought[at + marker.len ..] });
    }
};

/// A whole (not streamed) reply's recut: null unless the budget cut it and the model's close followed in its text.
pub fn of(g: anytype, a: Allocator, tokens: []const u32, raw_visible: []const u8) Allocator.Error!?Recut {
    if (g.sink != null or g.recipient != null or !g.thinking) return null;
    const b = g.budget orelse return null;
    if (g.srv.close_id != b.end) return null;
    const closes = b.find(tokens) orelse return null;
    const marker = g.srv.markers.close;
    var at: [2]usize = undefined;
    for (closes, &at) |from, *slot| {
        const where = try reply_text.closeWhere(a, reply_text.decodeText, g.srv.text, tokens, b.end, from);
        const v = switch (where) {
            .token => |v| v,
            else => return null,
        };
        if (v + marker.len > raw_visible.len or !std.mem.startsWith(u8, raw_visible[v..], marker)) return null;
        slot.* = switch (try @import("tool_minimax.zig").closeAfterRewrite(a, raw_visible, g.tools, where)) {
            .token => |w| w,
            else => return null,
        };
    }
    return .{ .own = closes[1], .forced_at = at[0], .own_at = at[1] };
}

/// A plain (not native) reply's recut, then its think close: at the model's own close when recut, else the first.
pub fn closeAt(g: anytype, a: Allocator, plain: bool, tokens: []const u32, raw_visible: []const u8) !struct { ?Recut, ?reply_text.Close } {
    const recut = if (plain) try of(g, a, tokens, raw_visible) else null;
    if (recut) |r| return .{ recut, .{ .token = r.own_at } };
    if (!plain or !g.thinking) return .{ null, null };
    const first = try reply_text.closeWhere(a, reply_text.decodeText, g.srv.text, tokens, g.srv.close_id, 0);
    return .{ null, try @import("tool_minimax.zig").closeAfterRewrite(a, raw_visible, g.tools, first) };
}

test {
    _ = @import("think_recut_test.zig");
}
