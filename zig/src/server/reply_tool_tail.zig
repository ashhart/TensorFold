//! The first byte of a suffix made only of whole call envelopes and whitespace.
const std = @import("std");
const reply = @import("reply_text.zig");
const reply_code = @import("reply_code.zig");
const tool_mistral_scan = @import("tool_mistral_scan.zig");

pub fn start(a: std.mem.Allocator, text: []const u8, openers: reply.Openers) std.mem.Allocator.Error!?usize {
    var pos: usize = 0;
    var tail: ?usize = null;
    var code: reply_code.Scanner = .{};
    while (true) {
        var next: ?usize = null;
        var which: usize = 0;
        for (openers.calls, 0..) |c, i| if (reply.findTag(text, pos, c[0])) |at| {
            if (next == null or at < next.?) {
                next = at;
                which = i;
            }
        };
        const at = next orelse return if (reply.pyStrip(text[pos..]).len == 0) tail else null;
        if (code.check(text, at, true) == .skip) {
            tail = null;
            pos = code.skip_end;
            continue;
        }
        const tags = openers.calls[which];
        const payload = at + tags[0].len;
        if (reply.payloadOf(text[payload..], openers, which, true) != .call) {
            tail = null;
            pos = payload;
            continue;
        }
        const after = if (std.mem.eql(u8, tags[1], "\x00"))
            try tool_mistral_scan.envelopeEnd(a, text, payload) orelse return null
        else
            (reply.findTag(text, payload, tags[1]) orelse return null) + tags[1].len;
        if (tail == null or reply.pyStrip(text[pos..at]).len > 0) tail = at;
        pos = after;
        code.jumpTo(pos);
    }
}
