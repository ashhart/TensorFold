//! DSML invokes as written: a call goes out at its invoke name, then its values' JSON bytes as they arrive.
const std = @import("std");
const json = @import("json");
const reply_text = @import("reply_text.zig");
const tool_dsml = @import("tool_dsml.zig");
const tool_closers = @import("tool_closers.zig");
const Value = json.Value;
const tool_params = @import("tool_params.zig");
const Allocator = std.mem.Allocator;

const string_flag = "\" string=\"true\">";
const json_flag = "\" string=\"false\">";
const bare_flag = "\">";

/// What the Streamer does after the DSML state machine ran: go on, wait for text, or parse the block at its closer.
pub const Next = enum { more, wait, rejected, invalid, outside };

/// A DSML block's place: between invokes, in a name, between parameters, in a key, or in a value.
pub const Stage = enum { invokes, name, params, key, value };

/// The DSML block the Streamer is inside; every index is into the reply text, resumed and never rescanned.
pub const Dsml = struct {
    sp: *const tool_dsml.Spelling = &tool_dsml.spellings[0],
    start: usize = 0, // the block opener's first byte
    stage: Stage = .invokes,
    at: usize = 0, // where the stage's reading resumes
    from: usize = 0, // the open name's, key's or value's first byte
    name: []const u8 = "", // the open invoke's offered name
    sent: usize = 0, // the block's headers that went out
    typed: bool = false, // the open value is JSON (``string="false"``)
    inferred: bool = false,
    emitted_end: usize = 0,
    flushed: bool = false,
    spelling_fixed: bool = false,
    scan: tool_dsml.ValueScan = .{},
    value_sent: usize = 0, // the open value's next byte to send
    output_start: usize = 0, // deltas belonging to earlier blocks stay if this one is invalid
    index_start: i64 = -1,
    streamed_start: bool = false,
    skipped_orphan: bool = false,
    checked: bool = false, // a refused block's opener was found not to be prose that names it
};

/// The reply's ``text`` so far: the deltas the open DSML block adds, and what the Streamer should do next.
pub fn feed(s: anytype, text: []const u8, out: *std.ArrayList(Value)) Allocator.Error!Next {
    if (s.state == .dsml and out.items.len < s.dsml.emitted_end) {
        if (s.dsml.sent > 0) s.dsml.flushed = true;
        s.dsml.output_start = out.items.len;
    }
    defer if (s.state == .dsml) {
        s.dsml.emitted_end = out.items.len;
    };
    while (true) {
        const next = switch (s.dsml.stage) {
            .invokes => invokes(s, text),
            .name => try name(s, text, out),
            .params => try params(s, text, out),
            .key => try key(s, text, out),
            .value => try value(s, text, out),
        };
        if (next != .more) return next;
    }
}

/// A block the stream refused: open, or where its text ends as tool_parse reads it (``named``: prose names it).
pub const Refused = union(enum) { wait, named: usize, closed: usize };

/// The refused block at `start`, read on from the last read: its closer outside its values, as tool_dsml finds it.
pub fn refused(s: anytype, text: []const u8, start: usize) Refused {
    const sp = s.dsml.sp;
    const body = start + sp.open.len;
    const from = @max(body, s.dsml_searched -| (@max(tool_dsml.open_max, sp.close.len) - 1));
    s.dsml_searched = text.len;
    if (!s.dsml.checked) {
        if (tool_dsml.named(text, .{ .at = start, .spelling = sp }, from, s.finished) orelse return .wait) return .{ .named = body };
        s.dsml.checked = true;
    }
    // no closer since the last read
    if (!s.finished and reply_text.findTag(text, from, sp.close) == null) return .wait;
    const past = tool_dsml.pastValues(text, body, sp.close, tool_dsml.choose(text[body..], sp), s.finished);
    return if (tool_closers.found(past)) |at| .{ .closed = at + sp.close.len } else .wait;
}

/// The cut the reply's end left inside a streamed value: the bytes held back for a closer that never came.
pub fn cut(s: anytype, text: []const u8, out: *std.ArrayList(Value)) Allocator.Error!void {
    const d = &s.dsml;
    if (d.stage != .value) return;
    const end = text.len - closerTail(text[@min(d.from, text.len)..], d.sp);
    try sendValue(s, text, end, out);
    if (d.typed or d.inferred) try send(s, out, try s.a.dupe(u8, s.buffer.items)); // the value never closed
    s.pos = end;
}

/// Between invokes: the next whole invoke opener, or the block's closer once it made a call.
fn invokes(s: anytype, text: []const u8) Next {
    const d = &s.dsml;
    const i = word(text, &d.at) orelse return .wait;
    const open = tagAt(text, i, d.sp.invoke_open);
    const close = tagAt(text, i, d.sp.close);
    if (open == .whole) {
        // a rewritten block is read whole: one refused for a later call must not have sent its first
        if (d.sent == 0 and tool_dsml.rewritten(text[d.start..])) return .rejected;
        d.from = i + d.sp.invoke_open.len;
        d.at = d.from;
        d.stage = .name;
        return .more;
    }
    if (close == .whole) {
        if (d.sent == 0) return .rejected; // a block without a call
        s.pos = i + d.sp.close.len;
        s.searched = s.pos;
        s.state = .outside;
        return .outside;
    }
    return if (open == .part or close == .part) .wait else .rejected;
}

/// An invoke's name: the bytes to the first quote, then ``>``; an offered name sends its header.
fn name(s: anytype, text: []const u8, out: *std.ArrayList(Value)) Allocator.Error!Next {
    const d = &s.dsml;
    const q = std.mem.indexOfScalarPos(u8, text, d.at, '"');
    if (has(text, d.from, d.at, q orelse text.len, d.sp.close)) return .rejected; // the block closed in the name
    const at = q orelse {
        d.at = text.len;
        return .wait;
    };
    d.at = at;
    if (at + 1 >= text.len) return .wait;
    if (text[at + 1] != '>') return .rejected;
    const written = reply_text.pyStrip(text[d.from..at]);
    d.name = s.known.get(try std.ascii.allocLowerString(s.a, written)) orelse return .rejected;
    try s.begin(d.name, out);
    d.sent += 1;
    d.at = at + 2;
    d.skipped_orphan = false;
    d.stage = .params;
    return .more;
}

/// Between parameters: the next whole parameter opener, or the invoke's closer.
fn params(s: anytype, text: []const u8, out: *std.ArrayList(Value)) Allocator.Error!Next {
    const d = &s.dsml;
    const i = word(text, &d.at) orelse return .wait;
    if (!d.spelling_fixed and tool_dsml.alternate(d.sp)) {
        switch (tagAt(text, i, tool_dsml.native.param_open)) {
            .part => return .wait,
            .whole => d.sp = &tool_dsml.native,
            .no => {},
        }
    }
    const param = tagAt(text, i, d.sp.param_open);
    const close = tagAt(text, i, d.sp.invoke_close);
    if (param == .whole) {
        d.spelling_fixed = true;
        d.from = i + d.sp.param_open.len;
        d.at = d.from;
        d.stage = .key;
        return .more;
    }
    if (close == .whole) {
        if (d.skipped_orphan and !s.args_open) return .invalid;
        try send(s, out, if (s.args_open) "}" else "{}");
        d.at = i + d.sp.invoke_close.len;
        d.stage = .invokes;
        return .more;
    }
    if (param == .part or close == .part) return .wait;
    switch (tool_dsml.abortedParamEnd(text, i, d.sp)) {
        .skip => |next| {
            d.skipped_orphan = true;
            d.at = next;
            return .more;
        },
        .wait => return .wait,
        .no => return .rejected,
    }
}

/// A parameter's key: the bytes to the first quote, then its ``string`` flag; its JSON key goes out.
fn key(s: anytype, text: []const u8, out: *std.ArrayList(Value)) Allocator.Error!Next {
    const d = &s.dsml;
    const q = std.mem.indexOfScalarPos(u8, text, d.at, '"');
    const end = q orelse text.len;
    if (has(text, d.from, d.at, end, d.sp.invoke_close) or has(text, d.from, d.at, end, d.sp.close)) return .rejected;
    const at = q orelse {
        d.at = text.len;
        return .wait;
    };
    d.at = at;
    const flag = text[at..];
    const typed = std.mem.startsWith(u8, flag, json_flag);
    const is_string = std.mem.startsWith(u8, flag, string_flag);
    const inferred = !typed and !is_string and std.mem.startsWith(u8, flag, bare_flag);
    if (!typed and !is_string and !inferred) {
        return if (std.mem.startsWith(u8, string_flag, flag) or std.mem.startsWith(u8, json_flag, flag) or
            std.mem.startsWith(u8, bare_flag, flag)) .wait else .rejected;
    }
    const quoted = try json.quote(s.a, text[d.from..at], .{ .ascii = false });
    try send(s, out, try std.mem.concat(s.a, u8, &.{ if (s.args_open) "," else "{", quoted, if (typed or inferred) ":" else ":\"" }));
    s.args_open = true;
    d.typed = typed;
    d.inferred = inferred;
    d.from = at + (if (typed) json_flag.len else if (is_string) string_flag.len else bare_flag.len);
    d.at = d.from;
    d.value_sent = d.from;
    d.scan = .{ .at = d.from };
    s.buffer.clearRetainingCapacity();
    d.stage = .value;
    return .more;
}

/// A parameter's value: a string's JSON bytes as they arrive, or a JSON value whole at its closer.
fn value(s: anytype, text: []const u8, out: *std.ArrayList(Value)) Allocator.Error!Next {
    const d = &s.dsml;
    const end = d.scan.end(text, d.sp);
    const e = end orelse {
        const raw_end = text.len - closerTail(text[@min(d.from, text.len)..], d.sp);
        const safe_end = if (d.typed or d.inferred or raw_end <= d.value_sent) raw_end else d.value_sent + @import("tool_stream_utf8.zig").completePrefix(text[d.value_sent..raw_end]);
        try sendValue(s, text, safe_end, out);
        d.at = text.len;
        return .wait;
    };
    try sendValue(s, text, e, out);
    if (d.typed) {
        const v = switch (try json.parseText(s.a, s.buffer.items)) {
            .ok => |v| v,
            .err => return .rejected,
        };
        if (!tool_params.finiteJson(s.buffer.items) or !tool_params.finiteDecoded(v)) return .invalid;
        try send(s, out, try json.stringify(s.a, v, .{ .ascii = false, .compact = true }));
    } else if (d.inferred) {
        switch (try json.parseText(s.a, s.buffer.items)) {
            .ok => |v| {
                if (!tool_params.finiteJson(s.buffer.items) or !tool_dsml.allFiniteFloats(v)) return .invalid;
                try send(s, out, try json.stringify(s.a, v, .{ .ascii = false, .compact = true }));
            },
            .err => try send(s, out, try json.quote(s.a, s.buffer.items, .{ .ascii = false })),
        }
    } else try send(s, out, "\"");
    d.at = e + d.sp.param_close.len;
    d.stage = .params;
    return .more;
}

/// An arguments piece: out under the invoke's header, which went out before any key or value wrote one.
fn send(s: anytype, out: *std.ArrayList(Value), piece: []const u8) Allocator.Error!void {
    try out.append(s.a, try s.args(piece));
}

/// The value's bytes from ``value_sent`` to ``end``: escaped into the arguments, or into the buffer JSON decodes.
fn sendValue(s: anytype, text: []const u8, end: usize, out: *std.ArrayList(Value)) Allocator.Error!void {
    const d = &s.dsml;
    if (end <= d.value_sent) return;
    if (d.typed or d.inferred) try s.buffer.appendSlice(s.a, text[d.value_sent..end]) else try send(s, out, try s.esc(text[d.value_sent..end]));
    d.value_sent = end;
}

/// The first byte at or after ``at`` that is not whitespace, ``at`` moved to it; null while none is whole yet.
fn word(text: []const u8, at: *usize) ?usize {
    var i = at.*;
    defer at.* = i;
    while (i < text.len) {
        const n = reply_text.spaceAt(text, i);
        if (n > 0) {
            i += n;
            continue;
        }
        const full = if (text[i] < 0x80) 1 else std.unicode.utf8ByteSequenceLength(text[i]) catch 1;
        return if (i + full > text.len) null else i; // a cut sequence may still be whitespace
    }
    return null;
}

const Tag = enum { whole, part, no };

/// Whether ``text`` at ``i`` is ``tag`` whole, all of the text so far is its start, or neither.
fn tagAt(text: []const u8, i: usize, tag: []const u8) Tag {
    const rest = text[i..];
    if (std.mem.startsWith(u8, rest, tag)) return .whole;
    return if (rest.len < tag.len and std.mem.startsWith(u8, tag, rest)) .part else .no;
}

/// Whether ``tag`` lies whole in ``text[from..end]``, searched from ``at`` back by its length.
fn has(text: []const u8, from: usize, at: usize, end: usize, tag: []const u8) bool {
    const lo = @max(from, at -| (tag.len - 1));
    return lo < end and std.mem.indexOf(u8, text[lo..end], tag) != null;
}

/// How many bytes at the end of a value could begin one of the closers it watches for.
fn closerTail(written: []const u8, sp: *const tool_dsml.Spelling) usize {
    var tail: usize = 0;
    for ([_][]const u8{ sp.param_close, sp.invoke_close, sp.close }) |tag| tail = @max(tail, reply_text.partialTag(written, tag));
    return tail;
}

test {
    _ = @import("tool_stream_utf8_test.zig");
}
