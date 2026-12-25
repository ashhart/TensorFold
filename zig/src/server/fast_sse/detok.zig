//! Reply text as tokens arrive: a character split across tokens waits until it is whole.
const std = @import("std");
const reply_text = @import("../reply_text.zig");
const Source = @import("source.zig").Source;
const Close = reply_text.Close;
const Allocator = std.mem.Allocator;

/// Reads each token's bytes once through `source`, or without one decodes the new tokens after the previous chunk.
pub const Incremental = struct {
    tokens: std.ArrayList(u32) = .empty,
    text: std.ArrayList(u8) = .empty,
    prefix: usize = 0,
    read: usize = 0,
    close: ?Close = null, // where the reasoning ends, once the close token has arrived
    scanned: usize = 0, // tokens already searched for the close token: a pending close searches only newer ones
    source: ?Source = null, // set before the first token, or not at all
    held: std.ArrayList(u8) = .empty, // the bytes of tokens[read..], which may end inside a character
    broken: bool = false, // `source` refused an id: to ``decode`` the text ends in U+FFFD from there on

    /// Where the reply's reasoning ends: the close token's bytes once it arrives, or the text's spelling of it.
    pub fn closeOf(inc: *Incremental, a: Allocator, decode: anytype, ctx: anytype, close_id: ?u32) !Close {
        if (inc.close) |c| return c;
        const c = try reply_text.closeWhere(a, decode, ctx, inc.tokens.items, close_id, inc.scanned);
        if (c != .pending) inc.close = c else inc.scanned = inc.tokens.items.len; // the token may still arrive
        return c;
    }

    pub fn extend(inc: *Incremental, a: Allocator, ctx: anytype, decode: anytype, more: []const u32) ![]const u8 {
        try inc.tokens.appendSlice(a, more);
        if (inc.source) |source| return inc.join(a, source, more);
        const before = try decode(ctx, a, inc.tokens.items[inc.prefix..inc.read]);
        const after = try decode(ctx, a, inc.tokens.items[inc.prefix..]);
        const nb = reply_text.charCount(before);
        if (reply_text.charCount(after) > nb and !std.mem.endsWith(u8, after, "\u{fffd}")) {
            try inc.text.appendSlice(a, reply_text.afterChars(after, nb));
            inc.prefix = inc.read;
            inc.read = inc.tokens.items.len;
        }
        return inc.text.items;
    }

    /// The text those two decodes add: `text` ends in a whole character, so the held bytes read alike without it.
    fn join(inc: *Incremental, a: Allocator, source: Source, more: []const u32) Allocator.Error![]const u8 {
        for (more) |id| {
            if (inc.broken) break;
            inc.broken = !try source.append(source.ctx, &inc.held, a, id);
        }
        if (inc.broken or !endsWhole(inc.held.items)) return inc.text.items;
        try @import("tokenizer").unicode.appendLossy(&inc.text, a, inc.held.items);
        inc.held.clearRetainingCapacity();
        inc.prefix = inc.read;
        inc.read = inc.tokens.items.len;
        return inc.text.items;
    }

    /// A character is still split across tokens, so streaming waits for the rest.
    pub fn pending(inc: *const Incremental) bool {
        return inc.tokens.items.len > 0 and inc.read < inc.tokens.items.len;
    }
};

/// Whether `bytes` read as lossy UTF-8 end in a character of their own, not in U+FFFD; its last four bytes decide.
pub fn endsWhole(bytes: []const u8) bool {
    var at = bytes.len;
    while (at > 0 and bytes.len - at < 4) {
        at -= 1;
        if (bytes[at] & 0xc0 == 0x80) continue; // inside a character, which starts further back
        const last = @import("tokenizer").unicode.scan(bytes, at);
        return at + last.len == bytes.len and last.cp != null and last.cp.? != 0xfffd;
    }
    return false;
}
