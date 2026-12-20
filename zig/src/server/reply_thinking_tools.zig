//! Separate call envelopes from prose without moving post-tool text out of an unclosed thinking block.
const std = @import("std");
const reply = @import("reply_text.zig");

pub fn split(a: std.mem.Allocator, initial: reply.Split, tools: []const @import("json").Value) std.mem.Allocator.Error!reply.Split {
    const text = initial.answer;
    const parse = @import("tool_parse.zig");
    const envelopes = try parse.envelopes(a, text);
    if (envelopes.len == 0 or tools.len == 0) return initial;
    var reasoning: std.ArrayList(u8) = .empty;
    errdefer reasoning.deinit(a);
    try reasoning.appendSlice(a, initial.reasoning);
    var content: std.ArrayList(u8) = .empty;
    errdefer content.deinit(a);
    var pos: usize = 0;
    var accepted = false;
    for (envelopes) |env| {
        try (if (accepted) &reasoning else &content).appendSlice(a, text[pos..env.start]);
        const block = text[env.start..env.end];
        const parsed = try parse.parseEnvelopes(a, block, tools, null);
        accepted = env.complete and parsed.calls != null and parsed.rejected_envelopes == 0;
        try content.appendSlice(a, block);
        pos = env.end;
    }
    try (if (accepted) &reasoning else &content).appendSlice(a, text[pos..]);
    return .{ .reasoning = reasoning.items, .answer = content.items };
}

pub fn hide(a: std.mem.Allocator, text: []const u8, finished: bool) std.mem.Allocator.Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    return reply.hideInto(a, &out, text, finished, false, reply.shared_openers);
}
