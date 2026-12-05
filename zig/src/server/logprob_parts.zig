//! Target rows projected onto a reply's prose, reasoning and tool envelopes: whole, or as a stream settles them.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const rt = @import("reply_text.zig");
const lp = @import("logprobs.zig");
const Options = @import("kept_probs.zig").Opts;
const tp = @import("tool_parse.zig");
const mm = @import("tool_minimax.zig");
const errors = @import("errors.zig");
const Server = @import("server.zig").Server;
const Cx = errors.Cx;
const A = std.mem.Allocator;
const V = json.Value;
const Error = error{ Failed, OutOfMemory };

/// Entries a stream already sent with its text, by channel.
pub const Sent = struct { content: usize = 0, reasoning: usize = 0 };

/// A finished reply's tokens and rows, projected once its text and calls are final; `closer` ends a call EOS cut.
pub const Capture = struct { tokens: []const u32, rows: []const api.LogprobRow, thinking: bool, stops: rt.Stops, closer: []const u8 = "", sent: Sent = .{}, positions: bool = false, opts: Options = .{} };

/// What a projection lists: the entries, or each entry's raw token position (a token stream's anchor).
pub const Form = enum { entries, positions };

const Channel = enum { content, reasoning, tool, dropped };
/// Visible bytes of one channel; an open range may still grow while the reply streams.
const Range = struct { start: usize, end: usize, channel: Channel, index: usize = 0, open: bool = false };
/// One entry: token `token` shows bytes [lo, hi); settled once later text cannot change it.
const Piece = struct { token: usize, lo: usize, hi: usize, settled: bool, range: usize = 0 };
/// Where a channel's un-emitted pieces begin, and how many rebuilt pieces ahead of them were already sent.
const Tail = struct { range: usize = 0, token: usize = 0, skip: usize = 0 };
/// What the reply shows: its prose, reasoning and, for a whole reply, the calls the tool policy kept.
const Shown = struct { content: []const u8, reasoning: ?[]const u8, tools: []const V = &.{}, calls: ?usize = null };

/// Each token's exact bytes, joined, and where each token ends.
const Spelled = struct {
    raw: std.ArrayList(u8) = .empty,
    ends: std.ArrayList(usize) = .empty,

    fn add(s: *Spelled, srv: *Server, a: A, tokens: []const u32) Error!void {
        for (tokens) |id| {
            try s.raw.appendSlice(a, (try srv.text.tokenBytes(a, id)) orelse return error.Failed);
            try s.ends.append(a, s.raw.items.len);
        }
    }

    fn from(s: *const Spelled, i: usize) usize {
        return if (i == 0) 0 else s.ends.items[i - 1];
    }
};

/// A streamed reply's rows and bytes, and the entries its chunks already carried.
pub const Live = struct {
    rows: std.ArrayList(api.LogprobRow) = .empty, // copied with each round's tokens
    spelled: Spelled = .{},
    sent: Sent = .{},
    positions: bool = false, // a token stream: settled entries also name their raw token positions
    opts: Options = .{},
    // Per-chunk scan state: `spelled` and the shown text only grow, so every cursor moves only forward.
    scan: rt.Stops.Scan = .{},
    split_scan: rt.SplitScan = .{},
    close: ?rt.Close = null,
    close_tag: ?usize = null, // a .spelled close's position, once it lands
    open_tag: ?usize = null,
    reasoning_at: ?usize = null,
    reasoning_len: usize = 0,
    ranges: std.ArrayList(Range) = .empty, // reasoning at 0 when found, then content in text order
    held: usize = 0,
    cursor: usize = 0,
    wanted: usize = 0,
    tail: [2]Tail = .{ .{}, .{} }, // piece frontier per channel: content, reasoning

    pub fn add(l: *Live, srv: *Server, a: A, tokens: []const u32) Error!void {
        return l.spelled.add(srv, a, tokens);
    }

    /// ``{content, reasoning_content}`` entries the text now settles, and a token stream's ``positions``; null if none.
    pub fn settle(l: *Live, srv: *Server, a: A, tokens: []const u32, thinking: bool, stops: rt.Stops, content: []const u8, reasoning: []const u8) Error!?V {
        const visible = stops.visibleScan(l.spelled.raw.items, false, &l.scan);
        try l.liveRanges(srv, a, visible, tokens, thinking, .{ .content = content, .reasoning = reasoning });
        const prose = try fresh(a, &l.spelled, l.ranges.items, .content, &l.sent.content, &l.tail[0]);
        const thought = try fresh(a, &l.spelled, l.ranges.items, .reasoning, &l.sent.reasoning, &l.tail[1]);
        if (prose.len == 0 and thought.len == 0) return null;
        const out = try json.newObject(a);
        try out.put(a, "content", .{ .array = try values(srv, a, &l.spelled, tokens, l.rows.items, prose, .entries, l.opts) });
        if (thought.len > 0) try out.put(a, "reasoning_content", .{ .array = try values(srv, a, &l.spelled, tokens, l.rows.items, thought, .entries, l.opts) });
        if (l.positions) {
            const at = try json.newObject(a);
            try at.put(a, "content", .{ .array = try values(srv, a, &l.spelled, tokens, l.rows.items, prose, .positions, l.opts) });
            if (thought.len > 0) try at.put(a, "reasoning_content", .{ .array = try values(srv, a, &l.spelled, tokens, l.rows.items, thought, .positions, l.opts) });
            try out.put(a, "positions", .{ .object = at });
        }
        return .{ .object = out };
    }

    /// `layout` for a stream: the same ranges, rebuilt only over text added per chunk. `whole` keeps `layout`.
    fn liveRanges(l: *Live, srv: *Server, a: A, visible: []const u8, tokens: []const u32, thinking: bool, shown: Shown) Error!void {
        var answer_at: usize = 0;
        var prose_end: usize = visible.len; // stray prose before a think block ends where the block starts
        var resume_at: usize = visible.len;
        var reasoning_from: usize = 0;
        var closed = true;
        if (thinking) {
            const m = srv.markers;
            if (l.close == null or l.close.? == .pending) l.close = try rt.closeWhere(a, rt.decodeText, srv.text, tokens, srv.close_id);
            const close = l.close.?;
            const split = try rt.splitThinkingAt(a, visible, false, m, close, &l.split_scan);
            const seen = switch (close) {
                .token => true,
                .spelled => blk: {
                    if (l.close_tag == null) l.close_tag = rt.findTag(visible, 0, m.close);
                    break :blk l.close_tag != null;
                },
                .pending => false,
            };
            closed = seen and split.answer.len > 0;
            reasoning_from = offset(visible, split.reasoning) orelse 0;
            answer_at = offset(visible, split.answer) orelse visible.len;
            if (split.answer.len > 0 and answer_at == visible.len) {
                // the answer joins prose written before the block to the text after its close
                const open_at = if (l.open_tag) |p| p else if (rt.findTag(visible, 0, m.open)) |p| blk: {
                    l.open_tag = p;
                    break :blk p;
                } else 0;
                const stray = open_at - rt.partialTag(visible[0..open_at], m.open);
                answer_at = 0;
                prose_end = stray;
                resume_at = visible.len -| (split.answer.len -| stray);
            }
        }
        // a stop cut can freeze `visible` short of a range end set on longer text
        for (l.ranges.items) |*r| r.end = @min(r.end, visible.len);
        if (shown.reasoning) |r| if (r.len > 0) {
            var at: ?usize = null;
            if (l.reasoning_at) |p| {
                // `r` only extends since `p` was found; a stop cut can freeze `visible` short of
                // `p + r.len`, so only the tail that still fits inside `visible` can be re-verified
                const fit = @min(p + r.len, visible.len);
                if (p + l.reasoning_len <= fit and std.mem.eql(u8, visible[p + l.reasoning_len .. fit], r[l.reasoning_len .. fit - p])) at = p else l.reasoning_at = null;
            }
            if (at == null) {
                if (std.mem.indexOfPos(u8, visible, reasoning_from, r)) |f| {
                    if (f < visible.len) at = f;
                }
            }
            if (at) |p| {
                l.reasoning_at = p;
                l.reasoning_len = @min(r.len, visible.len - p); // the share of `r` `visible` still shows
                if (l.held == 0) {
                    try l.ranges.insert(a, 0, .{ .start = p, .end = @min(p + r.len, visible.len), .channel = .reasoning, .open = !closed });
                    // content's ranges each moved one; reasoning's frontier stays at 0, where its range now is
                    l.tail[0].range += 1;
                    l.held = 1;
                }
                l.ranges.items[0].end = @min(p + r.len, visible.len);
                l.ranges.items[0].open = !closed;
            }
        };
        // settle sees no calls: `shown.calls` stays null, `whole` lays the call ranges out at finish
        var cursor = @max(l.cursor, answer_at);
        if (prose_end < visible.len and cursor > prose_end and cursor < resume_at) cursor = resume_at; // `resume_at` moved since the last chunk
        var wanted = l.wanted;
        while (wanted < shown.content.len and cursor < visible.len) {
            if (cursor == prose_end) cursor = @max(cursor, resume_at);
            if (cursor >= visible.len) break;
            if (heldBy(l.ranges.items[0..l.held], cursor)) |end| {
                cursor = end;
                continue;
            }
            if (visible[cursor] != shown.content[wanted]) {
                cursor += 1;
                continue;
            }
            const start = cursor;
            while (wanted < shown.content.len and cursor < visible.len and cursor != prose_end and visible[cursor] == shown.content[wanted] and heldBy(l.ranges.items[0..l.held], cursor) == null) {
                wanted += 1;
                cursor += 1;
            }
            const last = if (l.ranges.items.len > l.held) &l.ranges.items[l.ranges.items.len - 1] else null;
            if (last != null and last.?.channel == .content and last.?.open and last.?.end == start) {
                last.?.end = cursor; // the run only paused at the chunk edge: one range, as `layout` draws it
            } else {
                if (last != null) last.?.open = false;
                try l.ranges.append(a, .{ .start = start, .end = cursor, .channel = .content });
            }
        }
        l.cursor = cursor;
        l.wanted = wanted;
        if (l.ranges.items.len > l.held) l.ranges.items[l.ranges.items.len - 1].open = true;
    }
};

/// The newly settled pieces of one channel past `sent`, which grows by their count; `tail` skips what was sent.
fn fresh(a: A, s: *const Spelled, ranges: []const Range, channel: Channel, sent: *usize, tail: *Tail) Error![]const Piece {
    const all = try pieces(a, s, ranges, channel, 0, tail.*);
    var end = tail.skip;
    while (end < all.len and all[end].settled) end += 1;
    if (end <= tail.skip) return &.{};
    const batch = all[tail.skip..end];
    sent.* += batch.len;
    const at = if (end < all.len) all[end] else batch[batch.len - 1]; // first un-emitted, else the edge of what was sent
    tail.* = .{ .range = at.range, .token = at.token, .skip = 0 };
    for (all[0..end]) |p| tail.skip += @intFromBool(p.range == at.range and p.token == at.token);
    if (end == all.len and at.hi == s.ends.items[at.token] and !ranges[at.range].open) {
        // an open range may still grow past this piece — keep the frontier on it so the
        // next chunk re-derives the token instead of trusting a range-edge `hi`
        tail.token += 1;
        tail.skip = 0;
    }
    return batch;
}

/// ``choices[0].logprobs``: prose in ``content``, ``reasoning_content``, and one ``{index, content}`` group a call.
pub fn project(srv: *Server, cx: *Cx, c: Capture, content: []const u8, reasoning: ?[]const u8, tools: []const V, calls: ?[]V, form: Form) errors.Refused!V {
    const a = cx.a;
    if (c.rows.len < c.tokens.len) return cx.other("the engine gave fewer logprob rows than reply tokens");
    return whole(srv, a, c, .{ .content = content, .reasoning = reasoning, .tools = tools, .calls = if (calls) |list| list.len else null }, form) catch |e| switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Failed => cx.other("the logprob rows are out of step with the reply's tokens, or a token has no exact bytes"),
    };
}

fn whole(srv: *Server, a: A, c: Capture, shown: Shown, form: Form) Error!V {
    var s: Spelled = .{};
    try s.add(srv, a, c.tokens);
    const visible = c.stops.visible(s.raw.items, false);
    // the reply's text splits with the closer it was given, as chat_generation's finish splits it
    const text = if (c.closer.len > 0) try std.mem.concat(a, u8, &.{ visible, c.closer }) else visible;
    const ranges = try layout(srv, a, text, c.tokens, c.thinking, true, shown);
    const out = try json.newObject(a);
    try out.put(a, "content", .{ .array = try values(srv, a, &s, c.tokens, c.rows, try pieces(a, &s, ranges, .content, 0, .{}), form, c.opts) });
    if (shown.reasoning != null or c.thinking) try out.put(a, "reasoning_content", .{ .array = try values(srv, a, &s, c.tokens, c.rows, try pieces(a, &s, ranges, .reasoning, 0, .{}), form, c.opts) });
    const count = shown.calls orelse return .{ .object = out };
    const groups = try a.alloc(V, count);
    for (groups, 0..) |*slot, i| {
        const o = try json.newObject(a);
        try o.put(a, "index", try json.intValue(a, i));
        try o.put(a, "content", .{ .array = try values(srv, a, &s, c.tokens, c.rows, try pieces(a, &s, ranges, .tool, i, .{}), form, c.opts) });
        slot.* = .{ .object = o };
    }
    try out.put(a, "tool_calls", .{ .array = groups });
    return .{ .object = out };
}

/// A streamed reply's last logprobs: the whole reply's entries past those its chunks carried; null when none are left.
pub fn rest(a: A, rows: V, sent: Sent) A.Error!?V {
    const out = try json.newObject(a);
    var left = false;
    for ([_]struct { []const u8, usize }{ .{ "content", sent.content }, .{ "reasoning_content", sent.reasoning } }) |key| {
        const list = (rows.get(key[0]) orelse continue).items() orelse continue;
        const tail = list[@min(key[1], list.len)..];
        left = left or tail.len > 0;
        if (tail.len > 0 or std.mem.eql(u8, key[0], "content")) try out.put(a, key[0], .{ .array = tail });
    }
    if (rows.get("tool_calls")) |groups| {
        try out.put(a, "tool_calls", groups);
        left = true;
    }
    return if (left) .{ .object = out } else null;
}

/// The last chunk's delta: entries no chunk carried yet, with a token stream's positions; null when none are left.
pub fn restDelta(a: A, reply: *const @import("chat.zig").Reply) A.Error!?V {
    const sent = (reply.probability_rows orelse return null).sent;
    const left = (try rest(a, reply.logprobs orelse return null, sent)) orelse return null;
    const out = try json.newObject(a);
    try out.put(a, "logprobs", left);
    if (reply.logprob_positions) |at| if (try rest(a, at, sent)) |p| try out.put(a, "logprob_positions", p);
    return .{ .object = out };
}

fn values(srv: *Server, a: A, s: *const Spelled, tokens: []const u32, rows: []const api.LogprobRow, list: []const Piece, form: Form, opts: Options) Error![]V {
    const out = try a.alloc(V, list.len);
    for (list, out) |p, *slot| {
        if (form == .positions) {
            slot.* = try json.intValue(a, p.token);
            continue;
        }
        const cropped = p.lo != s.from(p.token) or p.hi != s.ends.items[p.token];
        slot.* = try lp.rowValue(srv, a, tokens[p.token], rows[p.token], s.raw.items[p.lo..p.hi], cropped, opts);
    }
    return out;
}

/// One channel's entries in token order: each token's overlap with each of the channel's ranges, from `from` onward.
fn pieces(a: A, s: *const Spelled, ranges: []const Range, channel: Channel, index: usize, from: Tail) A.Error![]Piece {
    var out: std.ArrayList(Piece) = .empty;
    var i: usize = from.token;
    const at = @min(from.range, ranges.len);
    for (ranges[at..], at..) |r, ri| {
        if (r.channel != channel or r.index != index) continue;
        while (i < s.ends.items.len and s.ends.items[i] <= r.start) i += 1;
        var j = i;
        while (j < s.ends.items.len and s.from(j) < r.end) : (j += 1) {
            const lo = @max(s.from(j), r.start);
            const hi = @min(s.ends.items[j], r.end);
            if (lo < hi) try out.append(a, .{ .token = j, .lo = lo, .hi = hi, .settled = !r.open or hi == s.ends.items[j], .range = ri });
        }
    }
    return out.items;
}

/// Where `part` lies in `whole` when it is a slice of it.
fn offset(all: []const u8, part: []const u8) ?usize {
    const at = @intFromPtr(part.ptr);
    const base = @intFromPtr(all.ptr);
    return if (part.len > 0 and at >= base and at + part.len <= base + all.len) at - base else null;
}

/// The ranges of each channel in the visible text; a reply still streaming (`finished` false) leaves growing ones open.
fn layout(srv: *Server, a: A, visible: []const u8, tokens: []const u32, thinking: bool, finished: bool, shown: Shown) A.Error![]Range {
    var ranges: std.ArrayList(Range) = .empty;
    var answer_at: usize = 0;
    var prose_end: usize = visible.len; // stray prose before a think block ends where the block starts
    var resume_at: usize = visible.len;
    var reasoning_from: usize = 0;
    var closed = true;
    if (thinking) {
        const m = srv.markers;
        const close = try rt.closeWhere(a, rt.decodeText, srv.text, tokens, srv.close_id);
        const split = try rt.splitThinkingAt(a, visible, finished, m, close, null);
        const seen = switch (close) {
            .token => true,
            .spelled => rt.findTag(visible, 0, m.close) != null,
            .pending => false,
        };
        closed = finished or (seen and split.answer.len > 0);
        reasoning_from = offset(visible, split.reasoning) orelse 0;
        answer_at = offset(visible, split.answer) orelse visible.len;
        if (split.answer.len > 0 and answer_at == visible.len) {
            // the answer joins prose written before the block to the text after its close
            const open_at = rt.findTag(visible, 0, m.open) orelse 0;
            const stray = open_at - rt.partialTag(visible[0..open_at], m.open);
            answer_at = 0;
            prose_end = stray;
            resume_at = visible.len -| (split.answer.len -| stray);
        }
    }
    if (shown.reasoning) |r| if (r.len > 0) {
        const at = std.mem.indexOfPos(u8, visible, reasoning_from, r) orelse visible.len;
        if (at < visible.len) try ranges.append(a, .{ .start = at, .end = at + r.len, .channel = .reasoning, .open = !closed });
    };
    const calls_at = if (prose_end < visible.len) resume_at else answer_at;
    if (shown.calls) |count| if (shown.tools.len > 0) try toolRanges(a, visible[calls_at..], shown.tools, count, calls_at, &ranges);
    const held = ranges.items.len;
    var cursor = answer_at;
    var wanted: usize = 0;
    while (wanted < shown.content.len and cursor < visible.len) {
        if (cursor == prose_end) cursor = @max(cursor, resume_at);
        if (cursor >= visible.len) break;
        if (heldBy(ranges.items[0..held], cursor)) |end| {
            cursor = end;
            continue;
        }
        if (visible[cursor] != shown.content[wanted]) {
            cursor += 1;
            continue;
        }
        const start = cursor;
        while (wanted < shown.content.len and cursor < visible.len and cursor != prose_end and visible[cursor] == shown.content[wanted] and heldBy(ranges.items[0..held], cursor) == null) {
            wanted += 1;
            cursor += 1;
        }
        try ranges.append(a, .{ .start = start, .end = cursor, .channel = .content });
    }
    if (!finished and ranges.items.len > held) ranges.items[ranges.items.len - 1].open = true;
    return ranges.items;
}

/// The end of the reasoning, call or dropped range holding `at`, which prose matching skips.
fn heldBy(ranges: []const Range, at: usize) ?usize {
    for (ranges) |r| if (at >= r.start and at < r.end) return r.end;
    return null;
}

/// Ranges of the calls `answer` makes: the first `count` are the reply's calls, those past the policy are dropped.
fn toolRanges(a: A, answer: []const u8, tools: []const V, count: usize, offset_at: usize, out: *std.ArrayList(Range)) A.Error!void {
    var envelopes: std.ArrayList(tp.Envelope) = .empty;
    try envelopes.appendSlice(a, try tp.envelopes(a, answer));
    const lfm = rt.calls[3];
    var pos: usize = 0;
    var code: @import("reply_code.zig").Scanner = .{};
    while (std.mem.indexOfPos(u8, answer, pos, lfm[0])) |at| {
        if (code.check(answer, at, true) == .skip) {
            pos = code.skip_end;
            continue;
        }
        const end = if (std.mem.indexOfPos(u8, answer, at + lfm[0].len, lfm[1])) |e| e + lfm[1].len else answer.len;
        try envelopes.append(a, .{ .start = at, .end = end, .payload = answer[at..end] });
        pos = end;
        code.jumpTo(pos);
    }
    if (tp.openCall(answer)) |at| try envelopes.append(a, .{ .start = at, .end = answer.len, .payload = answer[at..] });
    std.mem.sort(tp.Envelope, envelopes.items, {}, struct {
        fn less(_: void, x: tp.Envelope, y: tp.Envelope) bool {
            return x.start < y.start;
        }
    }.less);
    var index: usize = 0;
    var consumed: usize = 0;
    for (envelopes.items) |env| {
        if (env.start < consumed) continue;
        consumed = env.end;
        var start = env.start;
        var end = env.end;
        if (start >= mm.ns.len and std.mem.endsWith(u8, answer[0..start], mm.ns)) start -= mm.ns.len;
        if (std.mem.indexOfPos(u8, answer, start, mm.close)) |at| if (at < end) {
            end = at + mm.close.len;
        };
        const normalized = try mm.dsml(a, answer[start..end], tools);
        const text = try @import("tool_lfm2.zig").dsml(a, normalized, tools, true);
        const closed = try tp.closeCall(a, text, tools);
        const parsed = try tp.parse(a, try std.mem.concat(a, u8, &.{ text, closed }), tools, null);
        const found = parsed.calls orelse (try @import("tool_stream.zig").cutCalls(a, text, tools)) orelse continue;
        // A DSML envelope can hold several invokes: each call's range starts at its own opening tag.
        var at = start;
        for (found, 0..) |_, j| {
            var next = end;
            if (j + 1 < found.len) {
                const needle = if (std.mem.startsWith(u8, answer[start..], mm.open)) mm.ns ++ "<invoke" else if (std.mem.indexOf(u8, answer[start..end], "<｜DSML｜ invoke") != null) "<｜DSML｜ invoke" else "<｜DSML｜invoke";
                if (std.mem.indexOfPos(u8, answer[0..end], at, needle)) |first| {
                    if (std.mem.indexOfPos(u8, answer[0..end], first + needle.len, needle)) |n| next = n;
                }
            }
            const kept = index < count;
            try out.append(a, .{ .start = offset_at + at, .end = offset_at + next, .channel = if (kept) .tool else .dropped, .index = if (kept) index else 0 });
            at = next;
            index += 1;
        }
    }
    if (index == 0 and count > 0) {
        const normalized = try @import("tool_lfm2.zig").dsml(a, answer, tools, true);
        if ((try tp.parse(a, normalized, tools, null)).calls != null) try out.append(a, .{ .start = offset_at, .end = offset_at + answer.len, .channel = .tool });
    }
}

test "fresh: the tail frontier holds on a token-edge piece in an open range" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var s: Spelled = .{};
    try s.raw.appendSlice(a, "abcdef");
    try s.ends.append(a, 3); // token 0: "abc"
    try s.ends.append(a, 6); // token 1: "def"

    // every byte emitted, but the only range is still open — the frontier stays on the edge
    var sent: usize = 0;
    var tail: Tail = .{};
    const open = [_]Range{.{ .start = 0, .end = 6, .channel = .content, .open = true }};
    const batch = try fresh(a, &s, &open, .content, &sent, &tail);
    try std.testing.expectEqual(@as(usize, 2), batch.len);
    try std.testing.expectEqual(@as(usize, 1), tail.token);
    try std.testing.expectEqual(@as(usize, 1), tail.skip);

    // a closed range lets the frontier step past a token-edge piece
    var sent2: usize = 0;
    var tail2: Tail = .{};
    const shut = [_]Range{.{ .start = 0, .end = 6, .channel = .content }};
    _ = try fresh(a, &s, &shut, .content, &sent2, &tail2);
    try std.testing.expectEqual(@as(usize, 2), sent2);
    try std.testing.expectEqual(@as(usize, 2), tail2.token);
    try std.testing.expectEqual(@as(usize, 0), tail2.skip);

    // the parked frontier re-derives, skips what was sent, and emits only what is new
    try s.raw.appendSlice(a, "ghi");
    try s.ends.append(a, 9); // token 2 lands as the open range grows
    const grown = [_]Range{.{ .start = 0, .end = 9, .channel = .content, .open = true }};
    const third = try fresh(a, &s, &grown, .content, &sent, &tail);
    try std.testing.expectEqual(@as(usize, 1), third.len);
    try std.testing.expectEqual(@as(usize, 2), third[0].token);
    try std.testing.expectEqual(@as(usize, 3), sent);
}

test "live ranges: a stop-frozen visible never leaves an end past its edge" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var live: Live = .{};
    const srv: *Server = undefined; // thinking=false never dereferences it

    // chunk 1: reasoning found whole inside visible
    try live.liveRanges(srv, a, "prose DEEP THOUGHT more", &.{}, false, .{
        .content = "prose DEEP THOUGHT more",
        .reasoning = "DEEP THOUGHT",
    });
    try std.testing.expectEqual(@as(usize, 18), live.ranges.items[0].end);

    // chunk 2: a stop cut froze visible inside the reasoning growth — `r` ran past it
    try live.liveRanges(srv, a, "prose DEEP THOUGHT END", &.{}, false, .{
        .content = "prose DEEP THOUGHT END",
        .reasoning = "DEEP THOUGHT ENDS",
    });
    try std.testing.expectEqual(@as(usize, 22), live.ranges.items[0].end); // clamped, not 23
    try std.testing.expectEqual(@as(?usize, 6), live.reasoning_at); // tail still verified to the edge

    // chunk 3: the cut froze deeper — inside the old reasoning end
    try live.liveRanges(srv, a, "prose DE", &.{}, false, .{
        .content = "prose DE",
        .reasoning = "DEEP THOUGHT ENDS",
    });
    try std.testing.expectEqual(@as(usize, 8), live.ranges.items[0].end);

    // pieces never reach past the frozen edge
    var s: Spelled = .{};
    try s.raw.appendSlice(a, "prose DEEP THOUGHT ENDS tail");
    try s.ends.appendSlice(a, &.{ 5, 9, 16, 21, 26 });
    const list = try pieces(a, &s, live.ranges.items, .reasoning, 0, .{});
    for (list) |p| try std.testing.expect(p.hi <= 8);
}
