//! Reply text as it streams: think blocks, tool markup held back, Harmony channels, stop strings.
const std = @import("std");
const json = @import("json");
const Value = json.Value;
const Allocator = std.mem.Allocator;

pub const Markers = struct { open: []const u8, close: []const u8, optional: bool = false };
/// Qwen's prompt opens the think block; Gemma 4's reply opens its thought channel.
pub const think_markers: Markers = .{ .open = "", .close = "</think>" };
/// MiniMax-M3's adaptive thinking: the reply writes `<mm:think>...</mm:think>` itself, or `</mm:think>` alone.
pub const mm_markers: Markers = .{ .open = "", .close = "</mm:think>" };
/// The opener a reply writes itself when its template leaves the think block to it (Kolibri 1's and MiniMax-M3's do).
const think_open = "<think>";

fn openerOf(m: Markers) []const u8 {
    return if (std.mem.eql(u8, m.close, mm_markers.close)) "<mm:think>" else think_open;
}
pub const channel_markers: Markers = .{ .open = "<|channel>thought", .close = "<channel|>" };
/// (opener, closer) of a tool call's markup: Qwen's, Gemma 4's, DeepSeek-V4's DSML block, LFM2's, V4.1's spaced DSML.
pub const calls = [_][2][]const u8{
    .{ "<tool_call>", "</tool_call>" },
    .{ "<|tool_call>", "<tool_call|>" },
    .{ "<\u{ff5c}DSML\u{ff5c}tool_calls>", "</\u{ff5c}DSML\u{ff5c}tool_calls>" },
    .{ "<|tool_call_start|>", "<|tool_call_end|>" },
    .{ "<\u{ff5c}DSML\u{ff5c} calls>", "</\u{ff5c}DSML\u{ff5c} calls>" },
    .{ "<｜DSML｜function_calls>", "</｜DSML｜function_calls>" },
};
/// Each opener's payload lead: Gemma 4's ``call:`` (26B: ``:``), DSML's invoke; the other openers have none.
const leads = [calls.len][]const []const u8{ &.{}, &.{ "call:", ":" }, &.{"<\u{ff5c}DSML\u{ff5c}invoke"}, &.{}, &.{"<\u{ff5c}DSML\u{ff5c} invoke"}, &.{"<｜DSML｜invoke"} };

/// The call openers a stream watches for, with their payload leads.
pub const Openers = struct { calls: []const [2][]const u8, leads: []const []const []const u8 };
pub const shared_openers: Openers = .{ .calls = &calls, .leads = &leads };
/// MiniMax-M3's servers also watch for its own block, which tool_minimax.zig rewrites as DSML once it closes.
const mm_calls = calls ++ [_][2][]const u8{.{ "]<]minimax[>[<tool_call>", "]<]minimax[>[</tool_call>" }};
const mm_leads = leads ++ [_][]const []const u8{&.{}};
const mm_openers: Openers = .{ .calls = &mm_calls, .leads = &mm_leads };

/// The openers for a server's markers: MiniMax-M3's block only where the markers are MiniMax-M3's.
pub fn openersOf(m: Markers) Openers {
    return if (std.mem.eql(u8, m.close, mm_markers.close)) mm_openers else shared_openers;
}

/// Whether the text after an opener is a call's payload, may still become one, or is prose that names the opener.
pub fn payloadOf(rest: []const u8, o: Openers, which: usize, finished: bool) enum { call, wait, prose } {
    if (o.leads[which].len == 0) return .call;
    const body = std.mem.trimStart(u8, rest, " \t\r\n");
    for (o.leads[which]) |lead| if (std.mem.startsWith(u8, body, lead)) return .call;
    if (!finished) for (o.leads[which]) |lead| if (std.mem.startsWith(u8, lead, body)) return .wait;
    return .prose;
}

/// ``text.find(tag, from)`` led by a vector scan for the tag's first byte: markup is rare in prose, so it is fast.
pub fn findTag(text: []const u8, from: usize, tag: []const u8) ?usize {
    if (tag.len == 0) return if (from <= text.len) from else null;
    var at = from;
    while (at < text.len) {
        const i = std.mem.indexOfScalarPos(u8, text, at, tag[0]) orelse return null;
        if (std.mem.startsWith(u8, text[i..], tag)) return i;
        at = i + 1;
    }
    return null;
}

fn find(text: []const u8, tag: []const u8) ?usize {
    return findTag(text, 0, tag);
}

pub fn isChannel(m: Markers) bool {
    return std.mem.eql(u8, m.close, channel_markers.close);
}

/// How many bytes at the end of ``text`` could begin ``tag``.
pub fn partialTag(text: []const u8, tag: []const u8) usize {
    if (tag.len == 0) return 0;
    var k = @min(tag.len - 1, text.len);
    while (k > 0) : (k -= 1) if (std.mem.endsWith(u8, text, tag[0..k])) return k;
    return 0;
}

fn trimNewlines(s: []const u8) []const u8 {
    return std.mem.trimStart(u8, s, "\n");
}

pub const Split = struct { reasoning: []const u8, answer: []const u8 };

/// Where a reply's reasoning ends: the model's own close token, or the text's first spelling of the marker.
pub const Close = union(enum) {
    /// The close marker is not one token in this tokenizer: the first spelling of it in the text ends the reasoning.
    spelled,
    /// The close token's bytes begin here: the reasoning ends there, and a marker the reply quotes stays text.
    token: usize,
    /// The close marker is one token and the reply has not written it yet: all of the text so far is reasoning.
    pending,
};

/// Where the reply's reasoning ends, from its tokens: the close token's bytes, the text's spelling, or all of it.
pub fn closeWhere(a: Allocator, decode: anytype, ctx: anytype, tokens: []const u32, close_id: ?u32) !Close {
    const id = close_id orelse return .spelled;
    const at = std.mem.indexOfScalar(u32, tokens, id) orelse return .pending;
    if (at == 0) return .{ .token = 0 };
    const through = try decode(ctx, a, tokens[0 .. at + 1]);
    defer a.free(through);
    const marker = try decode(ctx, a, tokens[at .. at + 1]);
    defer a.free(marker);
    // Include separators the decoder inserts before the selected token, without searching for a quoted spelling.
    return .{ .token = through.len -| marker.len };
}

/// (reasoning, answer) of a thinking reply; while it streams, a tail that could begin a marker is held back.
pub fn splitThinking(a: Allocator, full: []const u8, finished: bool, m: Markers) Allocator.Error!Split {
    return splitThinkingAt(a, full, finished, m, .spelled);
}

/// As `splitThinkingAt`, but the close is found in the reply's tokens: the close token's own bytes end the reasoning.
pub fn splitThinkingTokens(a: Allocator, decode: anytype, ctx: anytype, full: []const u8, finished: bool, m: Markers, tokens: []const u32, close_id: ?u32) !Split {
    return splitThinkingAt(a, full, finished, m, try closeWhere(a, decode, ctx, tokens, close_id));
}

/// As `splitThinking`, but the close marker is the model's own close token: the reasoning ends at that token's bytes.
pub fn splitThinkingAt(a: Allocator, full: []const u8, finished: bool, m: Markers, close: Close) Allocator.Error!Split {
    const o = openersOf(m);
    var text = full;
    var at: ?usize = switch (close) {
        .spelled, .pending => null,
        .token => |v| v,
    };
    if (m.open.len > 0 and !std.mem.startsWith(u8, text, m.open)) {
        if (find(text, m.open)) |start| if (start > 0) {
            var prefix = text[0..start];
            prefix = prefix[0 .. prefix.len - partialTag(prefix, m.open)]; // a stray partial opener
            const inner = try splitThinkingAt(a, text[start..], finished, m, switch (close) {
                .spelled, .pending => close,
                .token => |v| .{ .token = if (v >= start) v - start else 0 },
            });
            return .{ .reasoning = inner.reasoning, .answer = try std.mem.concat(a, u8, &.{ prefix, inner.answer }) };
        };
        if (!finished) {
            var held = @max(partialTag(text, m.open), partialTag(text, m.close));
            for (o.calls) |c| held = @max(held, partialTag(text, c[0]));
            return .{ .reasoning = "", .answer = text[0 .. text.len - held] };
        }
        return .{ .reasoning = "", .answer = text };
    }
    var shift: usize = 0;
    if (m.open.len > 0) {
        const rest = text[m.open.len..];
        const trimmed = trimNewlines(rest);
        shift = m.open.len + (rest.len - trimmed.len);
        text = trimmed;
    } else if (std.mem.startsWith(u8, text, openerOf(m))) {
        const rest = text[openerOf(m).len..];
        const trimmed = trimNewlines(rest);
        shift = openerOf(m).len + (rest.len - trimmed.len);
        text = trimmed;
    } else if (!finished and std.mem.startsWith(u8, openerOf(m), text)) {
        return .{ .reasoning = "", .answer = "" }; // held while the reply may still be writing that opener
    } else if (m.optional) {
        var held: usize = 0; // a reply without the opener answers: only a partial call opener is held while it streams
        for (o.calls) |c| held = @max(held, if (finished) 0 else partialTag(text, c[0]));
        return .{ .reasoning = "", .answer = text[0 .. text.len - held] };
    }
    if (at) |v| at = if (v >= shift) v - shift else null;
    const end: ?usize = switch (close) {
        .spelled => find(text, m.close),
        .pending => null,
        .token => at,
    };
    if (end) |at_end| {
        if (at_end + m.close.len <= text.len and std.mem.startsWith(u8, text[at_end..], m.close)) {
            const reasoning = text[0..at_end];
            const answer = trimNewlines(text[at_end + m.close.len ..]);
            if (pyStrip(answer).len == 0) if (@import("reply_tool_tail.zig").start(reasoning, o)) |call_start|
                return .{ .reasoning = reasoning[0..call_start], .answer = if (finished) reasoning[call_start..] else "" };
            return .{ .reasoning = reasoning, .answer = answer };
        }
        // the close token's bytes are not where the text says: the whole text is reasoning
    }
    var call: ?usize = null;
    for (o.calls) |c| if (find(text, c[0])) |at_call| {
        if (call == null or at_call < call.?) call = at_call;
    };
    if (call) |at_call| {
        // a call written before the block closes: held while the block may still close, the answer if the reply ends
        if (!finished) return .{ .reasoning = text[0..at_call], .answer = "" };
        for (o.calls) |c| if (std.mem.startsWith(u8, text[at_call..], c[0]) and find(text[at_call..], c[1]) != null)
            return .{ .reasoning = text[0..at_call], .answer = text[at_call..] };
        return .{ .reasoning = text, .answer = "" };
    }
    var held: usize = 0;
    if (!finished) {
        held = partialTag(text, m.close);
        for (o.calls) |c| held = @max(held, partialTag(text, c[0]));
    }
    return .{ .reasoning = text[0 .. text.len - held], .answer = "" };
}

/// Hides tool-call blocks and partial opening tags while streaming, so calls arrive as deltas instead.
pub fn hideToolCalls(a: Allocator, text: []const u8, finished: bool) Allocator.Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    return hideInto(a, &out, text, finished, false, shared_openers);
}

/// ``hideToolCalls`` into ``out`` (cleared first) for openers ``o``; text without a call block is a slice of ``text``.
pub fn hideInto(a: Allocator, out: *std.ArrayList(u8), text: []const u8, finished: bool, defer_closed: bool, o: Openers) Allocator.Error![]const u8 {
    out.clearRetainingCapacity();
    var pos: usize = 0;
    var search: usize = 0;
    var code: @import("reply_code.zig").Scanner = .{};
    var next_buf: [mm_calls.len]?usize = undefined; // each opener at or after `search`, re-searched when passed
    const next = next_buf[0..o.calls.len];
    for (o.calls, next) |c, *n| n.* = findTag(text, 0, c[0]);
    while (true) {
        var start: ?usize = null;
        var which: usize = 0;
        for (o.calls, next, 0..) |c, *n, i| {
            if (n.* != null and n.*.? < search) n.* = findTag(text, search, c[0]);
            if (n.*) |at| if (start == null or at < start.?) {
                start = at;
                which = i;
            };
        }
        if (start == null) {
            const tail = text[pos..];
            var held: usize = 0;
            if (!finished) {
                const scan = text[@min(text.len, @max(pos, search))..];
                for (o.calls) |c| held = @max(held, partialTag(scan, c[0]));
            }
            if (pos == 0) return text[0 .. text.len - held];
            try out.appendSlice(a, tail[0 .. tail.len - held]);
            return out.items;
        }
        const st = code.check(text, start.?, finished);
        if (st == .skip) {
            search = st.skip;
            continue;
        }
        const after = start.? + o.calls[which][0].len;
        switch (if (st == .pending) .wait else payloadOf(text[after..], o, which, finished)) {
            .call => {},
            .wait => {
                if (pos == 0) return text[0..start.?];
                try out.appendSlice(a, text[pos..start.?]);
                return out.items;
            },
            .prose => {
                search = after;
                continue;
            },
        }
        try out.appendSlice(a, text[pos..start.?]);
        const end = findTag(text, after, o.calls[which][1]) orelse {
            // a finished reply's envelope that never closed is text, as tool_parse.parse keeps it in the content
            if (finished) try out.appendSlice(a, text[start.?..]);
            return out.items;
        };
        // Final parsing may retain this envelope, so later prose must not overtake it.
        if (defer_closed) return out.items;
        pos = end + o.calls[which][1].len;
        search = pos;
        code.jumpTo(pos);
    }
}

/// With tools, a stream holds trailing whitespace back until more text comes: a reply with a call does not show it.
pub fn heldBack(text: []const u8, tools: bool) []const u8 {
    // Only final call acceptance decides whether leading whitespace survives.
    if (tools and pyLstrip(text).len != text.len) return text[0..0];
    return if (tools) text[0..pyRstrip(text).len] else text; // a prefix, so the stream's pointer checks still hold
}

/// Prose safe to send before final parsing settles the first hidden closed envelope.
pub fn finishedProse(a: Allocator, text: []const u8) Allocator.Error![]const u8 {
    // attachCalls has not yet decided whether to strip the reply's content.
    if (pyLstrip(text).len != text.len) return text[0..0];
    var out: std.ArrayList(u8) = .empty;
    const prose = try hideInto(a, &out, text, true, true, shared_openers);
    return if (prose.len != text.len) prose[0..pyRstrip(prose).len] else prose;
}

/// A reply max_tokens cut inside a call it returns: the open envelope is that call, not text (#1238).
pub fn cutProse(a: Allocator, text: []const u8) Allocator.Error![]const u8 {
    const prose = try hideToolCalls(a, text, false);
    return if (prose.len != text.len) prose[0..pyRstrip(prose).len] else prose;
}

const harmony_final = "<|channel|>final<|message|>";
const harmony_analysis = "<|channel|>analysis<|message|>";
const harmony_ends = [_][]const u8{ "<|return|>", "<|end|>", "<|call|>", "<|start|>" };

fn cutAt(s: []const u8, marker: []const u8) []const u8 {
    return if (find(s, marker)) |i| s[0..i] else s;
}

pub const Harmony = struct { content: []const u8, reasoning: ?[]const u8 };

/// Harmony's final and analysis channels; other text passes unchanged.
pub fn parseHarmony(text: []const u8) Harmony {
    if (find(text, "<|channel|>") == null) return .{ .content = text, .reasoning = null };
    var reasoning: ?[]const u8 = null;
    if (find(text, harmony_analysis)) |i| {
        var r = text[i + harmony_analysis.len ..];
        r = cutAt(r, harmony_final);
        for (harmony_ends) |e| r = cutAt(r, e);
        reasoning = r;
    }
    const f = find(text, harmony_final) orelse return .{ .content = "", .reasoning = reasoning };
    var content = text[f + harmony_final.len ..];
    for (harmony_ends) |e| content = cutAt(content, e);
    return .{ .content = content, .reasoning = reasoning };
}

/// The part of partly decoded output that should stream.
pub fn streamingVisible(text: []const u8) []const u8 {
    if (find(text, "<|channel|>") == null) return text;
    return parseHarmony(text).content;
}

pub fn stripTrailing(tokens: []const u32, stops: []const u32) []const u32 {
    var end = tokens.len;
    while (end > 0 and std.mem.indexOfScalar(u32, stops, tokens[end - 1]) != null) end -= 1;
    return tokens[0..end];
}

/// A thinking reply's reasoning tokens: through its close, else all of them.
pub fn reasoningCount(tokens: []const u32, think_end: ?u32) usize {
    const end = think_end orelse return 0;
    return if (std.mem.indexOfScalar(u32, tokens, end)) |i| i + 1 else tokens.len;
}

/// Python's ``s[n:]`` with ``n`` counted in characters.
pub fn afterChars(s: []const u8, n: usize) []const u8 {
    var seen: usize = 0;
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        if (s[i] & 0xc0 == 0x80) continue;
        if (seen == n) return s[i..];
        seen += 1;
    }
    return "";
}

pub fn charCount(s: []const u8) usize {
    var n: usize = 0;
    for (s) |b| n += @intFromBool(b & 0xc0 != 0x80);
    return n;
}

/// Python's ``str.strip()`` for the whitespace replies hold.
pub fn pyStrip(s: []const u8) []const u8 {
    var start: usize = 0;
    var end = s.len;
    while (start < end) {
        const n = spaceAt(s, start);
        if (n == 0) break;
        start += n;
    }
    while (end > start) {
        var back: usize = 1;
        while (back < 4 and end - back > start and s[end - back] & 0xc0 == 0x80) back += 1;
        if (spaceAt(s[0..end], end - back) != back) break;
        end -= back;
    }
    return s[start..end];
}

/// ``str.lstrip()``: the leading whitespace off.
pub fn pyLstrip(s: []const u8) []const u8 {
    return s[@intFromPtr(pyStrip(s).ptr) - @intFromPtr(s.ptr) ..];
}

/// ``str.rstrip()``: the trailing whitespace off.
pub fn pyRstrip(s: []const u8) []const u8 {
    const stripped = pyStrip(s);
    if (stripped.len == 0) return "";
    return s[0 .. @intFromPtr(stripped.ptr) - @intFromPtr(s.ptr) + stripped.len];
}

/// Python's ``\s`` on one byte (ASCII whitespace and the separators below space).
pub fn isSpaceByte(ch: u8) bool {
    return ch == ' ' or (ch >= 0x09 and ch <= 0x0d) or (ch >= 0x1c and ch <= 0x1f);
}

pub fn spaceAt(s: []const u8, i: usize) usize {
    const c = s[i];
    if (c == ' ' or (c >= 0x09 and c <= 0x0d) or (c >= 0x1c and c <= 0x1f)) return 1;
    if (c < 0x80) return 0;
    const n = std.unicode.utf8ByteSequenceLength(c) catch return 0;
    if (i + n > s.len) return 0;
    const cp = std.unicode.utf8Decode(s[i .. i + n]) catch return 0;
    return switch (cp) {
        0x85, 0xa0, 0x1680, 0x2000...0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000 => n,
        else => 0,
    };
}

/// Request stop strings: the visible text ends before the first, and a possible start is held while streaming.
pub const Stops = struct {
    strings: []const []const u8,

    /// Overlapping streaming stop holdback (credit: @Blackwellboy, ALDRISE PR #16, Apache-2.0):
    /// While `partial` is true, even if a later-starting stop already matched at `first`, hold back any
    /// proper prefix of another stop ending at `text.len` that starts strictly earlier (`start < cut`),
    /// guaranteeing 100% streaming vs. non-streaming parity across overlapping stop sets like `["ABC", "B"]`.
    pub fn visible(s: Stops, text: []const u8, partial: bool) []const u8 {
        var first: ?usize = null;
        for (s.strings) |stop| if (std.mem.indexOf(u8, text, stop)) |at| {
            if (first == null or at < first.?) first = at;
        };
        if (!partial) return if (first) |at| text[0..at] else text;
        var cut: usize = first orelse text.len;
        for (s.strings) |stop| {
            if (stop.len <= 1) continue;
            var size: usize = 1;
            while (size < stop.len and size <= text.len) : (size += 1) {
                const start = text.len - size;
                if (start < cut and std.mem.endsWith(u8, text, stop[0..size])) {
                    cut = start;
                }
            }
        }
        return text[0..cut];
    }

    /// The first stop the text holds, ties in request order (``matched_stop``).
    pub fn matched(s: Stops, text: []const u8) ?[]const u8 {
        var best: ?usize = null;
        var which: []const u8 = "";
        for (s.strings) |stop| if (std.mem.indexOf(u8, text, stop)) |at| {
            if (best == null or at < best.?) {
                best = at;
                which = stop;
            }
        };
        return if (best != null) which else null;
    }

    /// Tokens the engine's stop check decodes: the longest stop's length plus 8.
    pub fn tail(s: Stops) usize {
        var longest: usize = 0;
        for (s.strings) |stop| longest = @max(longest, charCount(stop));
        return longest + 8;
    }
};

/// The text a stream has sent: Python's ``streamed = visible``, grown by its delta while it only grows.
pub const Shown = struct {
    text: std.ArrayList(u8) = .empty,
    chars: usize = 0,
    at: ?[*]const u8 = null, // where the last shown text lay; the decode buffer only grows, so that prefix holds
    extends: bool = false,

    /// Python's ``now[len(shown):]``; ``stable``: ``now`` lies in the append-only decode buffer.
    pub fn after(s: *Shown, now: []const u8, stable: bool) []const u8 {
        const sent = s.text.items;
        s.extends = (stable and s.at == now.ptr and now.len >= sent.len) or std.mem.startsWith(u8, now, sent);
        if (!s.extends) return afterChars(now, s.chars);
        if (stable) s.at = now.ptr; // the buffer moved but kept its bytes: the next check is free again
        return now[sent.len..];
    }

    pub fn set(s: *Shown, a: Allocator, now: []const u8, delta: []const u8) Allocator.Error!void {
        if (s.extends) {
            try s.text.appendSlice(a, delta);
            s.chars += charCount(delta);
        } else {
            s.text = .empty;
            try s.text.appendSlice(a, now);
            s.chars = charCount(now);
        }
        s.at = now.ptr;
    }
};

/// Decodes only new tokens with the previous chunk as context, so characters split across tokens stay whole.
pub const Incremental = struct {
    tokens: std.ArrayList(u32) = .empty,
    text: std.ArrayList(u8) = .empty,
    prefix: usize = 0,
    read: usize = 0,
    close: ?Close = null, // where the reasoning ends, once the close token has arrived

    /// Where the reply's reasoning ends: the close token's bytes once it has arrived, or the text's spelling of it.
    pub fn closeOf(inc: *Incremental, a: Allocator, decode: anytype, ctx: anytype, close_id: ?u32) !Close {
        if (inc.close) |c| return c;
        const c = try closeWhere(a, decode, ctx, inc.tokens.items, close_id);
        if (c != .pending) inc.close = c; // a pending close is not kept: the token may still arrive
        return c;
    }

    pub fn extend(inc: *Incremental, a: Allocator, ctx: anytype, decode: anytype, more: []const u32) ![]const u8 {
        try inc.tokens.appendSlice(a, more);
        const before = try decode(ctx, a, inc.tokens.items[inc.prefix..inc.read]);
        const after = try decode(ctx, a, inc.tokens.items[inc.prefix..]);
        const nb = charCount(before);
        if (charCount(after) > nb and !std.mem.endsWith(u8, after, "\u{fffd}")) {
            try inc.text.appendSlice(a, afterChars(after, nb));
            inc.prefix = inc.read;
            inc.read = inc.tokens.items.len;
        }
        return inc.text.items;
    }

    /// A character is still split across tokens, so streaming waits for the rest.
    pub fn pending(inc: *const Incremental) bool {
        return inc.tokens.items.len > 0 and inc.read < inc.tokens.items.len;
    }
};

/// The decode callback `Incremental.extend` takes: any tokenizer's text decode, as `decode(ctx, a, tokens)`.
pub fn decodeText(t: anytype, a: Allocator, tokens: []const u32) ![]u8 {
    return t.decode(a, tokens);
}

test "splits and holds" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s = try splitThinking(a, "plan</think>\n\nHi", true, think_markers);
    try std.testing.expectEqualStrings("plan", s.reasoning);
    try std.testing.expectEqualStrings("Hi", s.answer);
    const held = try splitThinking(a, "plan</thi", false, think_markers);
    try std.testing.expectEqualStrings("plan", held.reasoning);
    try std.testing.expectEqualStrings("a b", try hideToolCalls(a, "a <tool_call>x</tool_call>b<tool", false));
    const stops: Stops = .{ .strings = &.{"END"} };
    try std.testing.expectEqualStrings("ab", stops.visible("abEN", true));
    try std.testing.expectEqualStrings("x", pyStrip(" \u{3000}x\u{a0}\n"));
    try std.testing.expectEqualStrings("lo", afterChars("h\u{e9}lo", 2));
}

test "a reply that writes its own think opener keeps the tag out of its reasoning" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const reply = "<think>\nPlan.\n</think>\n\nDone.";
    var sent: []const u8 = "";
    for (1..reply.len + 1) |n| {
        const s = try splitThinking(a, reply[0..n], false, think_markers);
        try std.testing.expect(std.mem.indexOfScalar(u8, s.reasoning, '<') == null and std.mem.startsWith(u8, s.reasoning, sent));
        sent = s.reasoning;
    }
    for ([_][]const u8{ reply, "Plan.\n</think>\n\nDone." }) |text| {
        const s = try splitThinking(a, text, true, think_markers);
        try std.testing.expectEqualStrings("Plan.\n", s.reasoning);
        try std.testing.expectEqualStrings("Done.", s.answer);
    }
}

test "an opener the reply names in prose keeps the text after it, streamed and whole" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const prose = "Gemma writes <|tool_call>call:f{...} and DSML uses <\u{ff5c}DSML\u{ff5c}tool_calls>. The rest of my answer.";
    try std.testing.expectEqualStrings(prose, try finishedProse(a, prose));
    const named = "Gemma opens a call with <|tool_call> and DSML with <\u{ff5c}DSML\u{ff5c}tool_calls> too.";
    try std.testing.expectEqualStrings(named, try hideToolCalls(a, named, false));
    const spaced = "DeepSeek-V4.1 opens its block with <\u{ff5c}DSML\u{ff5c} calls> instead.";
    try std.testing.expectEqualStrings(spaced, try hideToolCalls(a, spaced, false));
    try std.testing.expectEqualStrings("x ", try hideToolCalls(a, "x <\u{ff5c}DSML\u{ff5c} calls>\n<\u{ff5c}DSML\u{ff5c} inv", false));
    try std.testing.expectEqualStrings("x ", try hideToolCalls(a, "x <\u{ff5c}DSML\u{ff5c} ca", false));
    for ([_][]const u8{ prose, named, spaced, "a <tool_call>{\"name\"", "a <|tool_call>call:f{x:1}<tool_call|>b" }) |reply| {
        const whole = try hideToolCalls(a, reply, true);
        for (0..reply.len + 1) |n| try std.testing.expect(std.mem.startsWith(u8, whole, try hideToolCalls(a, reply[0..n], false)));
    }
    // a call being written still hides: its payload's lead, a partial lead, or a <tool_call> block that has not closed
    try std.testing.expectEqualStrings("x ", try hideToolCalls(a, "x <|tool_call>call:f{", false));
    try std.testing.expectEqualStrings("x ", try hideToolCalls(a, "x <|tool_call> ca", false));
    try std.testing.expectEqualStrings("x ", try hideToolCalls(a, "x <\u{ff5c}DSML\u{ff5c}tool_calls>\n<\u{ff5c}DSML\u{ff5c}inv", false));
    try std.testing.expectEqualStrings("a ", try hideToolCalls(a, "a <tool_call>{\"name\"", false));
    try std.testing.expectEqualStrings("a b", try hideToolCalls(a, "a <|tool_call>call:f{x:1}<tool_call|>b", false));
    // a finished reply's unclosed envelope is text, as tool_parse.parse keeps it in the content
    try std.testing.expectEqualStrings("a <tool_call>{\"name\"", try finishedProse(a, "a <tool_call>{\"name\""));
}

test "reply text: MiniMax-M3's adaptive think block, written by the reply or skipped with its close alone" {
    const a = std.testing.allocator;
    const full = try splitThinking(a, "<mm:think>17 * 23 = 391.</mm:think>391", true, mm_markers);
    try std.testing.expectEqualStrings("17 * 23 = 391.", full.reasoning);
    try std.testing.expectEqualStrings("391", full.answer);
    const bare = try splitThinking(a, "</mm:think>Hello there", true, mm_markers);
    try std.testing.expectEqualStrings("", bare.reasoning);
    try std.testing.expectEqualStrings("Hello there", bare.answer);
    const held = try splitThinking(a, "<mm:th", false, mm_markers);
    try std.testing.expectEqualStrings("", held.answer);
}

test "reply text: MiniMax-M3's call opener is watched for only under MiniMax-M3's markers" {
    const a = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    // other models' streams keep a trailing `]`, as on main
    try std.testing.expectEqualStrings("x = a[i]", try hideToolCalls(a, "x = a[i]", false));
    try std.testing.expectEqualStrings("x = a[i]", try hideInto(a, &out, "x = a[i]", false, false, openersOf(think_markers)));
    // MiniMax-M3's stream holds a partial opener back and hides an open block
    const mm = openersOf(mm_markers);
    try std.testing.expectEqualStrings("x = a[i", try hideInto(a, &out, "x = a[i]", false, false, mm));
    try std.testing.expectEqualStrings("Checking. ", try hideInto(a, &out, "Checking. ]<]minimax[>[<tool_call>]<]minimax[>[<invoke", false, false, mm));
}

/// ``{key: text}``: a streamed delta (role, content or reasoning_content).
pub fn deltaOf(a: Allocator, key: []const u8, text: []const u8) Allocator.Error!Value {
    const o = try json.newObject(a);
    try o.put(a, key, .{ .string = text });
    return .{ .object = o };
}

test "PR #16 overlapping streaming stops hold back earlier-starting prefixes across all chunk partitions" {
    // Credit: @Blackwellboy (ALDRISE PR #16, Apache-2.0) — 286+ partition parity check.
    const t = std.testing;
    const Cases = struct {
        stops: []const []const u8,
        full: []const u8,
    };
    const cases = [_]Cases{
        .{ .stops = &.{ "ABC", "B" }, .full = "hello ABC!" },
        .{ .stops = &.{ "ABC", "B" }, .full = "hello ABD!" },
        .{ .stops = &.{ "ABCD", "BC", "CD" }, .full = "xxABCDyy" },
        .{ .stops = &.{ "ABCD", "BC", "CD" }, .full = "xxABCEyy" },
        .{ .stops = &.{ "aba", "ba", "a" }, .full = "zzabaz" },
        .{ .stops = &.{ "XYZ", "YZ", "Z" }, .full = "pXYqXYZ" },
    };

    // Direct regression check for `stops = ["ABC", "B"]` on chunk 1 = "hello AB"
    const s0: Stops = .{ .strings = &.{ "ABC", "B" } };
    try t.expectEqualStrings("hello ", s0.visible("hello AB", true));
    try t.expectEqualStrings("hello ", s0.visible("hello ABC!", false));
    try t.expectEqualStrings("hello A", s0.visible("hello ABD!", false));

    // Exhaustive 1..4-split streaming partition parity across all overlapping cases (>286 partitions).
    var partitions_checked: usize = 0;
    for (cases) |c| {
        const st: Stops = .{ .strings = c.stops };
        const expected = st.visible(c.full, false);
        const n = c.full.len;
        // All 2-way splits (1 cut) and 3-way splits (2 cuts) and 4-way splits (3 cuts)
        var i: usize = 1;
        while (i <= n) : (i += 1) {
            var j: usize = i;
            while (j <= n) : (j += 1) {
                var k: usize = j;
                while (k <= n) : (k += 1) {
                    const cuts = [_]usize{ i, j, k, n };
                    var prev_vis: []const u8 = "";
                    for (cuts, 0..) |end, idx| {
                        const is_partial = idx + 1 < cuts.len;
                        const vis = st.visible(c.full[0..end], is_partial);
                        // Monotonic prefix invariant: streamed visible text must never retract!
                        try t.expect(vis.len >= prev_vis.len);
                        try t.expect(std.mem.startsWith(u8, vis, prev_vis));
                        prev_vis = vis;
                    }
                    try t.expectEqualStrings(expected, prev_vis);
                    partitions_checked += 1;
                }
            }
        }
    }
    try t.expect(partitions_checked >= 286);
}
