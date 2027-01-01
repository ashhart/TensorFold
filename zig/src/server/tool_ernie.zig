//! ERNIE 5.5's tool calls (`<invoke name>` and `<parameter name>` in a `<tool_call>` block) as DSML, typed by schema.
const std = @import("std");
const json = @import("json");
const tool_params = @import("tool_params.zig");
const reply_text = @import("reply_text.zig");
const reply_code = @import("reply_code.zig");
const tool_closers = @import("tool_closers.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;

const open = reply_text.calls[0][0];
const close = reply_text.calls[0][1];
const dsml_open = reply_text.calls[2][0];
const dsml_close = reply_text.calls[2][1];
const invoke = "<invoke name=\"";
const invoke_end = "</invoke>";
const param = "<parameter name=\"";
const param_end = "</parameter>";

/// `dsml` on a server whose tokenizer is ERNIE 5.5's; any other family's reply is returned as it was written.
pub fn dsmlFor(srv: anytype, a: Allocator, text: []const u8, tools: []const Value, finished: bool) Allocator.Error![]const u8 {
    return if (srv.text.native_ernie) dsml(a, text, tools, finished) else text;
}

/// Complete ERNIE blocks out of Markdown code as DSML; an open one, or one that may be in code, is cut while streaming.
pub fn dsml(a: Allocator, text: []const u8, tools: []const Value, finished: bool) Allocator.Error![]const u8 {
    if (tools.len == 0) return text;
    var at = std.mem.indexOf(u8, text, open) orelse return text;
    var schemas: ?tool_params.Schemas = null;
    var out: std.ArrayList(u8) = .empty;
    var pos: usize = 0;
    var end = text.len;
    var rewrote = false;
    var code: reply_code.Scanner = .{};
    while (true) {
        switch (code.check(text, at, finished)) {
            .skip => |to| {
                at = std.mem.indexOfPos(u8, text, to, open) orelse break;
                continue;
            },
            .pending => {
                if (oursFrom(text, at)) end = at;
                break;
            },
            .outside => {},
        }
        const body = at + open.len;
        const mine = ours(text[body..]);
        // an invoke block's closer is the first outside its values (one inside a value is text); prose's the first
        const closed = if (mine) tool_closers.found(tool_closers.pastValues(text, body, close, param, param_end, finished)) else std.mem.indexOfPos(u8, text, body, close);
        // prose naming the opener: a nearer one claims the closer, as tool_parse_bounds.openedBefore reads it
        if (!mine) if (std.mem.indexOfPos(u8, text, body, open)) |near| if (closed == null or near < closed.?) {
            switch (readCode(&code, text, body, near, finished)) {
                .read => at = near,
                .pending => {
                    if (oursFrom(text, at)) end = at;
                    break;
                },
                .past => |to| at = std.mem.indexOfPos(u8, text, to, open) orelse break,
            }
            continue;
        };
        const e = closed orelse {
            if (!finished and mine) end = at;
            break;
        };
        const was = pos;
        if (ours(text[body..e])) {
            if (schemas == null) schemas = try tool_params.schemas(a, tools);
            if (try block(a, text[body..e], &schemas.?)) |b| {
                if (!rewrote) try out.ensureTotalCapacity(a, text.len + 64);
                try out.appendSlice(a, text[pos..at]);
                try out.appendSlice(a, b);
                pos = e + close.len;
                rewrote = true;
            }
        }
        // a block left as text: the code it opens holds later markup, as tool_parse's bound reads it; held until known
        if (pos == was) switch (readCode(&code, text, body, e, finished)) {
            .read => {},
            .pending => {
                if (oursFrom(text, at)) end = at;
                break;
            },
            .past => |to| { // the closer is in code that has not ended: what follows is in it until `to`
                at = std.mem.indexOfPos(u8, text, to, open) orelse break;
                continue;
            },
        };
        code.jumpTo(e + close.len);
        at = std.mem.indexOfPos(u8, text, e + close.len, open) orelse break;
    }
    if (!rewrote) return text[0..end];
    try out.appendSlice(a, text[pos..end]);
    return out.items;
}

/// Whether a block's body so far is, or may still become, ERNIE's invokes.
fn ours(body: []const u8) bool {
    const rest = std.mem.trimStart(u8, body, " \t\r\n");
    return std.mem.startsWith(u8, rest, invoke) or std.mem.startsWith(u8, invoke, rest);
}

/// Whether the block at `at` or a later one may be ours.
fn oursFrom(text: []const u8, at: usize) bool {
    var i: ?usize = at;
    while (i) |o| : (i = std.mem.indexOfPos(u8, text, o + open.len, open)) if (ours(text[o + open.len ..])) return true;
    return false;
}

/// Each `<` in `[from, e)` through the scanner, as tool_parse_bounds.openedBefore checks it; `past`: code over `e`.
fn readCode(code: *reply_code.Scanner, text: []const u8, from: usize, e: usize, finished: bool) union(enum) { read, pending, past: usize } {
    var i = from;
    while (std.mem.indexOfScalarPos(u8, text[0..e], i, '<')) |lt| switch (code.check(text, lt, finished)) {
        .skip => |to| if (to > e) return .{ .past = to } else {
            i = to;
        },
        .pending => return .pending,
        .outside => i = lt + 1,
    };
    return .read;
}

fn skip(s: []const u8, from: usize) usize {
    var i = from;
    while (i < s.len and (s[i] == ' ' or s[i] == '\t' or s[i] == '\r' or s[i] == '\n')) : (i += 1) {}
    return i;
}

/// Text safe in a DSML name attribute.
fn safe(name: []const u8) bool {
    return name.len > 0 and std.mem.indexOfScalar(u8, name, '"') == null and std.mem.indexOf(u8, name, "\u{ff5c}DSML\u{ff5c}") == null;
}

/// One block's invokes as DSML, or null when anything in it is not a well-formed invoke.
fn block(a: Allocator, body: []const u8, schemas: *const tool_params.Schemas) Allocator.Error!?[]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.ensureTotalCapacity(a, body.len + 64);
    try out.appendSlice(a, dsml_open);
    var p = skip(body, 0);
    var calls: usize = 0;
    while (p < body.len) : (p = skip(body, p)) {
        if (!std.mem.startsWith(u8, body[p..], invoke)) return null;
        const n0 = p + invoke.len;
        const q = std.mem.indexOfPos(u8, body, n0, "\">") orelse return null;
        const name = body[n0..q];
        if (!safe(name)) return null;
        try out.appendSlice(a, "\n<\u{ff5c}DSML\u{ff5c}invoke name=\"");
        try out.appendSlice(a, name);
        try out.appendSlice(a, "\">");
        var k = skip(body, q + 2);
        while (!std.mem.startsWith(u8, body[k..], invoke_end)) : (k = skip(body, k)) {
            if (!std.mem.startsWith(u8, body[k..], param)) return null;
            const k0 = k + param.len;
            const kq = std.mem.indexOfPos(u8, body, k0, "\">") orelse return null;
            const key = body[k0..kq];
            if (!safe(key)) return null;
            const ve = std.mem.indexOfPos(u8, body, kq + 2, param_end) orelse return null;
            const value = try tool_params.decode(a, body[kq + 2 .. ve], try tool_params.schemaOf(schemas, name, key, a), false);
            const spelled = json.stringify(a, value, .{ .ascii = true }) catch return error.OutOfMemory;
            try out.appendSlice(a, "<\u{ff5c}DSML\u{ff5c}parameter name=\"");
            try out.appendSlice(a, key);
            try out.appendSlice(a, "\" string=\"false\">");
            try out.appendSlice(a, spelled);
            try out.appendSlice(a, "</\u{ff5c}DSML\u{ff5c}parameter>");
            k = ve + param_end.len;
        }
        try out.appendSlice(a, "</\u{ff5c}DSML\u{ff5c}invoke>");
        p = k + invoke_end.len;
        calls += 1;
    }
    if (calls == 0) return null;
    try out.appendSlice(a, "\n" ++ dsml_close);
    return out.items;
}

const test_tools =
    \\[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"},"where":{"type":"object"}}}}},
    \\ {"type":"function","function":{"name":"add","parameters":{"type":"object","properties":{"a":{"type":"number"},"b":{"type":"number"},"Note":{"type":"string"}}}}}]
;
/// encoding_ernie.py's block for two calls, its tokens in hf_marks.zig's spellings.
const two_calls = "Two calls.<tool_call>\n<invoke name=\"get_weather\"><parameter name=\"city\">Paris</parameter><parameter name=\"days\">3</parameter><parameter name=\"metric\">true</parameter><parameter name=\"where\">{\"lat\": 48.86, \"lon\": 2.35}</parameter></invoke>\n<invoke name=\"add\"><parameter name=\"Note\">42</parameter><parameter name=\"a\">2.5</parameter><parameter name=\"b\">3</parameter></invoke>\n</tool_call>";

test "ERNIE 5.5 chat: the release encoder's calls as DSML, each value typed by its schema" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, test_tools)).ok;
    const text = two_calls;
    const parsed = try @import("tool_parse.zig").parse(a, try dsml(a, text, tools.array, true), tools.array, null);
    try std.testing.expectEqualStrings("Two calls.", parsed.content);
    try std.testing.expectEqual(@as(usize, 2), parsed.calls.?.len);
    const w = parsed.calls.?[0].get("function").?;
    try std.testing.expectEqualStrings("get_weather", w.get("name").?.string);
    const wa = (try json.parse(a, w.get("arguments").?.string)).ok;
    try std.testing.expectEqualStrings("Paris", wa.get("city").?.string);
    try std.testing.expectEqualStrings("3", wa.get("days").?.int);
    try std.testing.expect(wa.get("metric").?.bool);
    try std.testing.expectEqualStrings("48.86", try json.stringify(a, wa.get("where").?.get("lat").?, .{}));
    const s = (try json.parse(a, parsed.calls.?[1].get("function").?.get("arguments").?.string)).ok;
    try std.testing.expectEqualStrings("42", s.get("Note").?.string); // a string by its schema, though it reads as JSON
    try std.testing.expectEqualStrings("2.5", try json.stringify(a, s.get("a").?, .{}));
    // a block still being written, and one of Qwen's JSON calls, stay as written
    const partial = "x<tool_call>\n<invoke name=\"add\"><parameter name=\"a\">1";
    try std.testing.expectEqualStrings(partial, try dsml(a, partial, tools.array, true));
    try std.testing.expectEqualStrings("x", try dsml(a, partial, tools.array, false));
    const qwen = "<tool_call>\n{\"name\": \"add\", \"arguments\": {\"a\": 1}}\n</tool_call>";
    try std.testing.expectEqualStrings(qwen, try dsml(a, qwen, tools.array, false));
}

test "ERNIE 5.5 chat: a block streams as the whole reply's calls, its text held back until it closes" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, test_tools)).ok.array;
    var want: std.ArrayList([]const u8) = .empty;
    for ((try @import("tool_parse.zig").parse(a, try dsml(a, two_calls, tools, true), tools, null)).calls.?) |c| {
        const f = c.get("function").?;
        try want.append(a, try std.fmt.allocPrint(a, "{s} {s}", .{ f.get("name").?.string, f.get("arguments").?.string }));
    }
    var s = try @import("tool_stream.zig").Streamer.init(a, tools);
    var deltas: std.ArrayList(Value) = .empty;
    const opened = std.mem.indexOf(u8, two_calls, open).?;
    for (1..two_calls.len + 1) |n| {
        const seen = try dsml(a, two_calls[0..n], tools, n == two_calls.len);
        try s.feed(seen, &deltas);
        // the prose a stream shows never reaches into the block
        if (n < two_calls.len) try std.testing.expect((try reply_text.hideToolCalls(a, seen, false)).len <= opened);
    }
    var got: std.ArrayList(std.ArrayList(u8)) = .empty;
    for (deltas.items) |d| for (d.get("tool_calls").?.array) |one| {
        const f = one.get("function").?;
        if (f.get("name")) |name| {
            try got.append(a, .empty);
            try got.items[got.items.len - 1].print(a, "{s} ", .{name.string});
        }
        try std.testing.expect(got.items.len > 0);
        try got.items[got.items.len - 1].appendSlice(a, f.get("arguments").?.string);
    };
    try std.testing.expectEqual(want.items.len, got.items.len);
    for (want.items, got.items) |w, g| try std.testing.expectEqualStrings(w, g.items);
}

/// The shared reply path's rewrites on an ERNIE 5.5 server: ERNIE's, then LFM2's (chat_generation.zig).
fn shared(a: Allocator, text: []const u8, tools: []const Value, finished: bool) Allocator.Error![]const u8 {
    return sharedFor(true, a, text, tools, finished);
}

/// The shared reply path's rewrites as chat_generation.zig makes them, on an ERNIE 5.5 server or another family's.
fn sharedFor(ernie: bool, a: Allocator, text: []const u8, tools: []const Value, finished: bool) Allocator.Error![]const u8 {
    const srv: struct { text: struct { native_ernie: bool } } = .{ .text = .{ .native_ernie = ernie } };
    return @import("tool_lfm2.zig").dsml(a, try dsmlFor(srv, a, text, tools, finished), tools, finished);
}

/// A reply quoting ERNIE's markup in Markdown code: in a fence, and in a span.
const quoted = [_][]const u8{
    "An example:\n```xml\n<tool_call>\n<invoke name=\"add\"><parameter name=\"a\">1</parameter></invoke>\n</tool_call>\n```\nThat is all.",
    "Write `<tool_call><invoke name=\"add\"><parameter name=\"a\">1</parameter></invoke></tool_call>` to add one.",
};

test "ERNIE 5.5 chat: markup in Markdown code stays the reply's bytes, whole and at every byte of a stream" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, test_tools)).ok.array;
    for (quoted) |reply| {
        try std.testing.expectEqualStrings(reply, try shared(a, reply, tools, true));
        try std.testing.expect((try @import("tool_parse.zig").parse(a, reply, tools, null)).calls == null);
        var s = try @import("tool_stream.zig").Streamer.init(a, tools);
        var deltas: std.ArrayList(Value) = .empty;
        for (1..reply.len + 1) |n| {
            const seen = try shared(a, reply[0..n], tools, n == reply.len);
            try std.testing.expect(std.mem.startsWith(u8, reply, seen)); // a prefix, never DSML
            try s.feed(seen, &deltas);
        }
        try std.testing.expectEqual(@as(usize, 0), deltas.items.len); // no call streams
    }
    // a call after the quoted one is still made
    const after = try @import("tool_parse.zig").parse(a, try shared(a, quoted[0] ++ two_calls, tools, true), tools, null);
    try std.testing.expectEqual(@as(usize, 2), after.calls.?.len);
    try std.testing.expectEqualStrings(quoted[0] ++ "Two calls.", after.content);
}

/// Code a block left as text opens: a stray opener pairs with the first closer, inside the fence or span after it.
const stray = [_][]const u8{
    "Use <tool_call> as:\n~~~\n" ++ quoted_call ++ "\n" ++ quoted_call ++ "\n~~~\nDone.",
    "Use <tool_call> as `" ++ quoted_call ++ " " ++ quoted_call ++ "` to add.",
};
const quoted_call = "<tool_call>\n<invoke name=\"add\"><parameter name=\"a\">1</parameter></invoke>\n</tool_call>";

test "ERNIE 5.5 chat: code a block left as text opens holds the markup after it, whole and at every byte of a stream" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const parse = @import("tool_parse.zig").parse;
    const tools = (try json.parse(a, test_tools)).ok.array;
    inline for (stray) |reply| {
        // the finished reply: the reply's bytes, no call
        try std.testing.expectEqualStrings(reply, try shared(a, reply, tools, true));
        const whole = try parse(a, try shared(a, reply, tools, true), tools, null);
        try std.testing.expect(whole.calls == null);
        try std.testing.expectEqualStrings(reply, whole.content);
        var s = try @import("tool_stream.zig").Streamer.init(a, tools);
        var deltas: std.ArrayList(Value) = .empty;
        for (1..reply.len + 1) |n| {
            const seen = try shared(a, reply[0..n], tools, n == reply.len);
            try std.testing.expect(std.mem.startsWith(u8, reply, seen)); // a prefix, never DSML
            try s.feed(seen, &deltas);
        }
        try std.testing.expectEqual(@as(usize, 0), deltas.items.len); // no call streams
        // a call after the code is still made
        const after = try parse(a, try shared(a, reply ++ two_calls, tools, true), tools, null);
        try std.testing.expectEqual(@as(usize, 2), after.calls.?.len);
    }
}

test "ERNIE 5.5 chat: another family's reply in ERNIE's shape stays text, whole and at every byte of a stream" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const parse = @import("tool_parse.zig").parse;
    const lfm2 = @import("tool_lfm2.zig").dsml;
    const tools = (try json.parse(a, test_tools)).ok.array;
    const reply = "<tool_call><invoke name=\"add\"><parameter name=\"a\">1</parameter></invoke></tool_call>";
    // before ERNIE's rewrite existed the shared path was LFM2's alone: no call, the envelope kept and counted refused
    const was = try parse(a, try lfm2(a, reply, tools, true), tools, null);
    try std.testing.expect(was.calls == null);
    try std.testing.expectEqualStrings(reply, was.content);
    const now = try parse(a, try sharedFor(false, a, reply, tools, true), tools, null);
    try std.testing.expect(now.calls == null);
    try std.testing.expectEqualStrings(was.content, now.content);
    try std.testing.expectEqual(was.rejected_envelopes, now.rejected_envelopes);
    var s = try @import("tool_stream.zig").Streamer.init(a, tools);
    var deltas: std.ArrayList(Value) = .empty;
    for (1..reply.len + 1) |n| {
        const seen = try sharedFor(false, a, reply[0..n], tools, n == reply.len);
        try std.testing.expectEqualStrings(try lfm2(a, reply[0..n], tools, n == reply.len), seen);
        try s.feed(seen, &deltas);
    }
    try std.testing.expectEqual(@as(usize, 0), deltas.items.len); // no call streams
    // the same bytes on an ERNIE 5.5 server are the call
    const ernie = try parse(a, try sharedFor(true, a, reply, tools, true), tools, null);
    try std.testing.expectEqual(@as(usize, 1), ernie.calls.?.len);
    try std.testing.expectEqualStrings("", ernie.content);
}

test "ERNIE 5.5 chat: direct DSML writer and skip match exact output under OOM" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 4), skip(" \t\r\nabc", 0));
    try t.expectEqual(@as(usize, 4), skip(" \t\r\n", 0));
    const Run = struct {
        fn go(alloc: Allocator) !void {
            var arena: std.heap.ArenaAllocator = .init(alloc);
            defer arena.deinit();
            const a = arena.allocator();
            const tools = (try json.parse(a, test_tools)).ok.array;
            const got = try dsml(a, two_calls, tools, true);
            try t.expect(std.mem.startsWith(u8, got, "Two calls."));
            try t.expect(std.mem.indexOf(u8, got, "<\u{ff5c}DSML\u{ff5c}invoke name=\"get_weather\">") != null);
            try t.expect(std.mem.indexOf(u8, got, "<\u{ff5c}DSML\u{ff5c}parameter name=\"days\" string=\"false\">3</\u{ff5c}DSML\u{ff5c}parameter>") != null);
        }
    };
    try t.checkAllAllocationFailures(t.allocator, Run.go, .{});
}
