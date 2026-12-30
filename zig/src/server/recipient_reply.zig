//! Replies written as messages to recipients: `<|start|>assistant to=R<|message|>body<|eom|>`, the last one `<|eot|>`.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const reply_code = @import("reply_code.zig");
const reply_text = @import("reply_text.zig");
const tool_specs = @import("tool_specs.zig");
const tool_params = @import("tool_params.zig");
const tool_closers = @import("tool_closers.zig");
const Allocator = std.mem.Allocator;
const Value = json.Value;
const Split = reply_text.Split;
const findTag = reply_text.findTag;

const start = "<|start|>";
const message = "<|message|>";
const ends = [_][]const u8{ "<|eom|>", "<|eot|>" };
const closers = ends ++ [_][]const u8{start};
const block = "<atem:function_calls>";
const block_close = "</atem:function_calls>";
const invoke_open = "<atem:invoke";
const invoke_close = "</atem:invoke>";
const parameter = "<atem:parameter name=\"";
const parameter_close = "</atem:parameter>";

/// Whether replies take this form: every marker is one token and the template writes `to=self` messages.
pub fn detect(text: anytype) bool {
    for ([_][]const u8{ start, message, ends[0], ends[1] }) |m| if (text.tokenId(m) == null) return false;
    return std.mem.indexOf(u8, text.templateSource(), "to=self") != null;
}

/// How the text ends: still streaming, at the model's end token, cut by max_tokens, or at a stop string.
pub const End = enum { streaming, ended, cut, stopped };

/// `self` is reasoning; `user`, `commentary` and no recipient are the answer; any other recipient is a tool call.
const Kind = enum { reasoning, answer, call };

/// The recipient a message header names (`to=R`); null: none.
fn recipientOf(header: []const u8) ?[]const u8 {
    const at = std.mem.indexOf(u8, header, "to=") orelse return null;
    const rest = header[at + 3 ..];
    return rest[0 .. std.mem.indexOfAny(u8, rest, " \t\r\n") orelse rest.len];
}

fn kindOf(header: []const u8) Kind {
    const r = recipientOf(header) orelse return .answer;
    if (std.mem.eql(u8, r, "self")) return .reasoning;
    if (r.len == 0 or std.mem.eql(u8, r, "user") or std.mem.eql(u8, r, "commentary")) return .answer;
    return .call;
}

/// What a prompt leaves its reply to write next: a header, the rest of a thought, or an open message's text.
pub const Place = enum { header, thought, text };

/// The place after `lead`, the prompt from its last `<|start|>` (`Reading.of`).
pub fn placeAfter(lead: []const u8) Place {
    const m = findTag(lead, 0, message) orelse return if (std.mem.eql(u8, lead, "assistant")) .header else .text;
    return if (kindOf(lead[0..m]) == .reasoning) .thought else .text;
}

/// `placeAfter` for a chat's rendered `prompt`.
pub fn placeOf(a: Allocator, text: anytype, prompt: []const u32) Allocator.Error!Place {
    return placeAfter((try Reading.of(a, text, prompt, &.{}, true)).lead);
}

/// What ends a thought early: the tokens the engine writes, the one that ends it, and the header it opened with.
pub const Close = struct { tokens: []const u32 = &.{}, end: ?u32 = null, header: []const u32 = &.{} };

/// `<|eom|><|start|>assistant`: the model writes the next header. None where `<|eom|>` ends the whole reply.
pub fn thoughtClose(a: Allocator, text: anytype, eos: []const u32) !Close {
    const end = text.tokenId(ends[0]) orelse return .{};
    const next = text.tokenId(start) orelse return .{};
    const open = text.tokenId(message) orelse return .{};
    if (std.mem.indexOfScalar(u32, eos, end) != null) return .{};
    const role = try text.encode(a, "assistant", false);
    const to_self = try text.encode(a, " to=self", false);
    if (role.len == 0 or to_self.len == 0) return .{};
    return .{
        .tokens = try std.mem.concat(a, u32, &.{ &.{ end, next }, role }),
        .end = end,
        .header = try std.mem.concat(a, u32, &.{ to_self, &.{open} }),
    };
}

/// The template's attribute escapes (`esc_attr`) undone.
fn unescape(a: Allocator, s: []const u8) Allocator.Error![]const u8 {
    if (std.mem.indexOfScalar(u8, s, '&') == null) return s;
    const escapes = [_][2][]const u8{ .{ "&amp;", "&" }, .{ "&quot;", "\"" }, .{ "&#39;", "'" }, .{ "&lt;", "<" }, .{ "&gt;", ">" } };
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    outer: while (i < s.len) {
        for (escapes) |e| if (std.mem.startsWith(u8, s[i..], e[0])) {
            try out.appendSlice(a, e[1]);
            i += e[0].len;
            continue :outer;
        };
        try out.append(a, s[i]);
        i += 1;
    }
    return out.items;
}

/// The offered tool's spelling of `name`, unwrapping a doubled `x.x` name; null: not offered.
fn offered(a: Allocator, name: []const u8, tools: []const Value) Allocator.Error!?[]const u8 {
    for (tools) |tool| {
        const spelled = try tool_specs.toolName(a, tool);
        if (spelled.len > 0 and std.ascii.eqlIgnoreCase(spelled, name)) return spelled;
    }
    if (name.len < 3 or name.len % 2 == 0) return null;
    const mid = name.len / 2;
    if (name[mid] != '.' or !std.ascii.eqlIgnoreCase(name[0..mid], name[mid + 1 ..])) return null;
    for (tools) |tool| {
        const spelled = try tool_specs.toolName(a, tool);
        if (spelled.len > 0 and std.ascii.eqlIgnoreCase(spelled, name[mid + 1 ..])) return spelled;
    }
    return null;
}

/// The first `<atem:function_calls>` outside Markdown code spans and fences; null: none (or only quoted).
fn findBlock(text: []const u8, finished: bool) ?usize {
    var code: reply_code.Scanner = .{};
    var pos: usize = 0;
    while (findTag(text, pos, block)) |at| {
        switch (code.check(text, at, finished)) {
            .outside, .pending => return at,
            .skip => |end| pos = @max(end, at + 1),
        }
    }
    return null;
}

/// Rewrites unfenced offered `<atem:function_calls>` blocks in `tail` in place, keeping prose and code fences intact.
fn extractInline(a: Allocator, tail: []const u8, has_prose_before: bool, tools: []const Value, as: End) Allocator.Error!?[]const u8 {
    var code: reply_code.Scanner = .{};
    var out: std.ArrayList(u8) = .empty;
    var has_prose = has_prose_before;
    var found_call = false;
    var pos: usize = 0;
    while (pos < tail.len) {
        const next_at = blk: {
            var p = pos;
            while (findTag(tail, p, block)) |s| {
                switch (code.check(tail, s, true)) {
                    .outside, .pending => break :blk s,
                    .skip => |end| p = @max(end, s + 1),
                }
            }
            break :blk null;
        };
        const s = next_at orelse {
            const rest = reply_text.pyStrip(tail[pos..]);
            if (rest.len > 0) {
                if (has_prose) try out.appendSlice(a, "\n\n");
                try out.appendSlice(a, rest);
            }
            break;
        };
        const between = reply_text.pyStrip(tail[pos..s]);
        if (between.len > 0) {
            if (has_prose) try out.appendSlice(a, "\n\n");
            try out.appendSlice(a, between);
            has_prose = true;
        }
        const close = tool_closers.found(tool_closers.pastValues(tail, s + block.len, block_close, parameter, parameter_close, true));
        const block_end = if (close) |c| c + block_close.len else tail.len;
        const slice = tail[s..block_end];
        if (try calls(a, slice, "", tools, as)) |tc| {
            try out.appendSlice(a, tc);
            found_call = true;
        } else {
            const raw = reply_text.pyStrip(slice);
            if (raw.len > 0) {
                if (has_prose) try out.appendSlice(a, "\n\n");
                try out.appendSlice(a, raw);
                has_prose = true;
            }
        }
        pos = block_end;
        code.jumpTo(pos);
    }
    return if (found_call) out.items else null;
}

/// Next `<atem:invoke` opening tag followed by whitespace or `>`; null: none.
fn findInvoke(text: []const u8, from: usize) ?usize {
    var p = from;
    while (findTag(text, p, invoke_open)) |s| {
        const next = s + invoke_open.len;
        if (next >= text.len) return s;
        const c = text[next];
        if (c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == '>') return s;
        p = next;
    }
    return null;
}

/// Offered `name="..."` from the last attribute inside `<atem:invoke ...>`, tolerating stuttered prefixes.
fn invokeTagName(a: Allocator, tag_inner: []const u8, tools: []const Value) Allocator.Error!?[]const u8 {
    const attr = "name=\"";
    const at = std.mem.lastIndexOf(u8, tag_inner, attr) orelse return null;
    const val_start = at + attr.len;
    const val_end = std.mem.indexOfScalarPos(u8, tag_inner, val_start, '"') orelse return null;
    return offered(a, try unescape(a, tag_inner[val_start..val_end]), tools);
}

/// A call message as the `<tool_call>` markup tool_parse reads, a cut one left open; null: keep the model's text.
pub fn calls(a: Allocator, body: []const u8, recipient: []const u8, tools: []const Value, end: End) Allocator.Error!?[]const u8 {
    if (tools.len == 0 or end == .stopped) return null; // no tools offered, or a stop string inside the call
    const cut = end == .cut;
    const lead = reply_text.pyLstrip(body);
    const has_open = std.mem.startsWith(u8, lead, block) or
        (recipient.len > 0 and std.mem.startsWith(u8, lead, invoke_open));
    const cut_open = cut and (std.mem.startsWith(u8, block, lead) or
        (recipient.len > 0 and std.mem.startsWith(u8, invoke_open, lead)));
    if (!has_open and !cut_open) return null;
    var out: std.ArrayList(u8) = .empty;
    var pos: usize = 0;
    while (findInvoke(body, pos)) |s| {
        const inner_start = s + invoke_open.len;
        // Its tag is still being written unless another tag starts before '>'.
        const gt = std.mem.indexOfScalarPos(u8, body, inner_start, '>') orelse {
            if (std.mem.indexOfScalarPos(u8, body, inner_start, '<') != null) return null;
            break;
        };
        const tag_inner = body[inner_start..gt];
        if (std.mem.indexOfScalar(u8, tag_inner, '<') != null) return null;
        const close = tool_closers.found(tool_closers.pastValues(
            body,
            gt + 1,
            invoke_close,
            parameter,
            parameter_close,
            !cut,
        ));
        const stop = close orelse body.len;
        const name = (try invokeTagName(a, tag_inner, tools)) orelse blk: {
            if (std.mem.indexOf(u8, tag_inner, "name=\"") != null) return null;
            const fallback = (try offered(a, recipient, tools)) orelse return null;
            if (findTag(body[0..stop], gt + 1, parameter) == null) return null;
            break :blk fallback;
        };
        if (out.items.len > 0) try out.append(a, '\n');
        // a value Qwen's XML cannot hold
        if (!cut and std.ascii.findIgnoreCase(body[gt + 1 .. stop], "</parameter>") != null) {
            try out.appendSlice(a, try jsonCall(a, name, body[0..stop], gt + 1, tools));
            pos = if (close) |c| c + invoke_close.len else stop;
            continue;
        }
        try out.print(a, "<tool_call>\n<function={s}>\n", .{name});
        var p = gt + 1;
        while (findTag(body[0..stop], p, parameter)) |ps| {
            const pq = std.mem.indexOfPos(u8, body[0..stop], ps + parameter.len, "\">") orelse break; // a cut name
            const pe = std.mem.indexOfPos(u8, body[0..stop], pq + 2, parameter_close);
            const value = body[pq + 2 .. pe orelse stop - (if (cut) reply_text.partialTag(body[pq + 2 .. stop], parameter_close) else 0)];
            try out.print(a, "<parameter={s}>\n{s}", .{ try unescape(a, body[ps + parameter.len .. pq]), value });
            if (pe == null and cut) return out.items; // a cut value: its closers never came
            try out.appendSlice(a, "\n</parameter>\n");
            p = pe orelse stop;
        }
        if (close == null and cut) return out.items; // cut between its parameters
        try out.appendSlice(a, "</function>\n");
        pos = if (close) |c| c + invoke_close.len else stop;
        // block open
        if (cut and findInvoke(body, pos) == null and findTag(body, pos, block_close) == null) return out.items;
        try out.appendSlice(a, "</tool_call>");
    }
    if (out.items.len == 0 and cut and findTag(body, 0, block_close) == null) { // cut before its invoke names it
        const name = (try offered(a, recipient, tools)) orelse return null;
        return try std.fmt.allocPrint(a, "<tool_call>\n<function={s}>\n", .{name});
    }
    return if (out.items.len > 0) out.items else null;
}

/// One invoke as a JSON envelope, its values decoded by schema as tool_parse decodes the XML form's.
fn jsonCall(a: Allocator, name: []const u8, body: []const u8, from: usize, tools: []const Value) Allocator.Error![]const u8 {
    const schemas = try tool_params.schemas(a, tools);
    const arguments = try json.newObject(a);
    var p = from;
    while (findTag(body, p, parameter)) |ps| {
        const pq = std.mem.indexOfPos(u8, body, ps + parameter.len, "\">") orelse break;
        const pe = std.mem.indexOfPos(u8, body, pq + 2, parameter_close) orelse body.len;
        const key = reply_text.pyStrip(try unescape(a, body[ps + parameter.len .. pq]));
        try arguments.put(a, key, try tool_params.decode(a, body[pq + 2 .. pe], try tool_params.schemaOf(&schemas, name, key, a), true));
        p = @min(pe + parameter_close.len, body.len);
    }
    const object = try json.stringify(a, .{ .object = arguments }, .{ .ascii = false });
    return std.fmt.allocPrint(a, "<tool_call>\n{{\"name\": {s}, \"arguments\": {s}}}\n</tool_call>", .{ try json.quote(a, name, .{ .ascii = false }), object });
}

/// The open message of a reply being read: its kind, recipient and body start, how far it was scanned and sent.
const Open = struct { kind: Kind, recipient: []const u8, b0: usize, scan: usize, sent: usize = 0, begun: bool = false };

/// The longest closer less a byte: a closer that began before a scan's end is found from this far back.
const reach = blk: {
    var n: usize = 0;
    for (closers) |e| n = @max(n, e.len);
    break :blk n - 1;
};

/// `bytes` after `out`'s; a full list moves to a buffer twice the size, the old left intact for earlier splits.
fn keep(a: Allocator, out: *std.ArrayList(u8), bytes: []const u8) Allocator.Error!void {
    if (out.items.len + bytes.len > out.capacity) {
        const cap = @max(256, 2 * (out.items.len + bytes.len));
        const mem = try a.alloc(u8, cap);
        @memcpy(mem[0..out.items.len], out.items);
        out.items = mem[0..out.items.len];
        out.capacity = cap;
    }
    out.appendSliceAssumeCapacity(bytes);
}

/// One message a split shows: the reply's bytes [start, end), and where they begin in the reasoning or the answer.
pub const Part = struct { thought: bool = false, start: usize, end: usize, at: usize = 0 };

/// A message's new text since the last call, its end's whitespace held back; `made`: no byte of the reply's own.
fn grow(a: Allocator, st: *Reading.State, o: *Open, text: []const u8, made: bool) Allocator.Error!void {
    const thought = o.kind == .reasoning;
    const out = if (thought) &st.reasoning else &st.answer;
    const body = reply_text.pyRstrip(text);
    var piece = body[@min(o.sent, body.len)..];
    o.sent = @max(o.sent, body.len);
    if (!o.begun) {
        piece = reply_text.pyLstrip(piece);
        if (piece.len == 0) return;
        o.begun = true;
        if (out.items.len > 0) try keep(a, out, "\n\n");
        const from = o.b0 + body.len - piece.len;
        if (!made) try st.parts.append(a, .{ .thought = thought, .start = from, .end = from, .at = out.items.len });
    }
    if (!made) st.parts.items[st.parts.items.len - 1].end = o.b0 + o.sent;
    try keep(a, out, piece);
}

/// How one chat's reply reads: the message its prompt left open, the request's tools and thinking switch.
pub const Reading = struct {
    /// The prompt after its last `<|start|>` when no end follows it (`assistant`, or `assistant to=self<|message|>`).
    lead: []const u8 = "",
    tools: []const Value = &.{},
    /// Thinking on: `self` messages are the reasoning; off, they stay out of the reply.
    reasoning: bool = true,
    /// What the request's grammar holds: under one, an answer's text may spell any marker and never holds a call.
    holds: @FieldType(api.Structure, "holds") = .reply,
    /// How the text of the last split ended.
    end: End = .streaming,
    /// What a streamed reply's text gave so far: each call reads only the bytes after the last (the reply grows).
    st: State = .{},

    const State = struct {
        ready: bool = false,
        at: usize = 0, // the reply read up to here: closed messages before it, or the open message's body start
        open: ?Open = null,
        any: bool = false, // a message seen
        first: bool = true, // the next header is the reply's first, which the prompt's lead begins
        reasoning: std.ArrayList(u8) = .empty,
        answer: std.ArrayList(u8) = .empty,
        thoughts: std.ArrayList([2]usize) = .empty, // untrimmed self bodies in the generated text
        parts: std.ArrayList(Part) = .empty, // the messages both show, in the reply's order
        len: usize = 0, // the reply's length at the last call, and its last bytes (the same reply grew since)
        tail: [32]u8 = undefined,
        tail_n: usize = 0,
    };

    pub fn of(a: Allocator, text: anytype, prompt: []const u32, tools: []const Value, thinking: bool) Allocator.Error!Reading {
        var r: Reading = .{ .tools = tools, .reasoning = thinking };
        const id = text.tokenId(start) orelse return r;
        const at = std.mem.lastIndexOfScalar(u32, prompt, id) orelse return r;
        const lead = try text.decode(a, prompt[at + 1 ..]);
        for (ends) |e| if (std.mem.indexOf(u8, lead, e) != null) return r;
        r.lead = lead;
        return r;
    }

    /// A fresh read: new lists (an earlier split's text stays as it was), the lead's open message if it has one.
    fn restart(r: *Reading, a: Allocator) Allocator.Error!void {
        r.st = .{ .ready = true };
        const m = findTag(r.lead, 0, message) orelse return;
        var header = r.lead[0..m];
        if (std.mem.startsWith(u8, header, start)) header = header[start.len..];
        r.st.open = .{ .kind = kindOf(header), .recipient = try a.dupe(u8, recipientOf(header) orelse ""), .b0 = 0, .scan = 0 };
        r.st.any = true;
        r.st.first = false;
    }

    /// Whether `reply` is the last call's reply grown (else the read starts over).
    fn grew(r: *const Reading, reply: []const u8) bool {
        const st = &r.st;
        if (!st.ready or reply.len < st.len) return false;
        return std.mem.eql(u8, reply[st.len - st.tail_n .. st.len], st.tail[0..st.tail_n]);
    }

    fn mark(r: *Reading, reply: []const u8) void {
        r.st.len = reply.len;
        r.st.tail_n = @min(reply.len, r.st.tail.len);
        @memcpy(r.st.tail[0..r.st.tail_n], reply[reply.len - r.st.tail_n ..]);
    }

    /// A reply with no header at its start (none in the prompt's lead): all of it is the answer, streamed as it comes.
    fn plain(r: *const Reading, reply: []const u8, end: End) ?[]const u8 {
        if (r.st.any) return null;
        const p = reply_text.pyLstrip(reply);
        if (std.mem.startsWith(u8, p, "<|") or std.mem.startsWith(u8, p, "to=")) return null;
        if (end == .streaming and (p.len == 0 or std.mem.startsWith(u8, "<|", p) or std.mem.startsWith(u8, "to=", p))) return "";
        return reply_text.pyStrip(p);
    }

    /// An answer message's text, extracting an inline `<atem:function_calls>` block when tools are offered.
    fn answerBody(r: *Reading, a: Allocator, o: *Open, text: []const u8, done: bool, as: End) Allocator.Error!void {
        if (r.tools.len == 0) return grow(a, &r.st, o, text, false);
        if (findBlock(text, done)) |at| {
            try grow(a, &r.st, o, text[0..at], false);
            if (!done) return;
            if (try extractInline(a, text[at..], r.st.answer.items.len > 0, r.tools, as)) |rewritten| {
                try keep(a, &r.st.answer, rewritten);
                o.begun = true;
                return;
            }
            return grow(a, &r.st, o, text, false);
        }
        if (!done) return grow(a, &r.st, o, text[0 .. text.len - reply_text.partialTag(text, block)], false);
        return grow(a, &r.st, o, text, false);
    }

    /// An open message's text into the split: reasoning and answer as they grow, a call once closed or at the end.
    fn body(r: *Reading, a: Allocator, o: *Open, text: []const u8, done: bool, as: End) Allocator.Error!void {
        switch (o.kind) {
            .reasoning => if (r.reasoning) {
                if (done and text.len > 0) try r.st.thoughts.append(a, .{ o.b0, o.b0 + text.len });
                try grow(a, &r.st, o, text, false);
            },
            .answer => try r.answerBody(a, o, text, done, as),
            .call => if (done and !o.begun) {
                const made = try calls(a, text, o.recipient, r.tools, as);
                try grow(a, &r.st, o, made orelse text, made != null);
            },
        }
    }

    /// `text`, a slice of `reply`, as all the split shows of it.
    fn only(r: *Reading, a: Allocator, reply: []const u8, text: []const u8) Allocator.Error!Split {
        const at = @intFromPtr(text.ptr) -% @intFromPtr(reply.ptr);
        r.st.parts.clearRetainingCapacity();
        if (text.len > 0) try r.st.parts.append(a, .{ .start = at, .end = at + text.len });
        return .{ .reasoning = "", .answer = text };
    }

    /// Count original tokens in self bodies before the split trims whitespace and joins messages.
    pub fn reasoningCount(r: *const Reading, a: Allocator, text: anytype, ids: []const u32) Allocator.Error!usize {
        var bodies = r.st.thoughts.items;
        var at: usize = 0;
        var count: usize = 0;
        for (ids) |id| {
            while (bodies.len > 0 and at >= bodies[0][1]) bodies = bodies[1..];
            if (bodies.len == 0) break;
            const bytes = try text.tokenBytes(a, id) orelse try text.decode(a, &.{id});
            defer a.free(bytes);
            at += bytes.len;
            if (bytes.len > 0 and at > bodies[0][0]) count += 1;
        }
        return count;
    }

    /// The messages `reply` shows, read from its start as the last split read its own text.
    pub fn messages(r: *const Reading, a: Allocator, reply: []const u8) Allocator.Error![]const Part {
        var over: Reading = .{ .lead = r.lead, .tools = r.tools, .reasoning = r.reasoning, .holds = r.holds };
        _ = try over.split(a, reply, r.end);
        return over.st.parts.items;
    }

    /// (reasoning, answer) so far; a stream holds back open headers, calls and partial markers, so each split grows.
    pub fn split(r: *Reading, a: Allocator, reply: []const u8, end: End) Allocator.Error!Split {
        r.end = end;
        if (r.holds == .answer) return r.only(a, reply, reply_text.pyStrip(reply));
        if (!r.grew(reply)) try r.restart(a);
        defer r.mark(reply);
        if (r.plain(reply, end)) |p| {
            if (r.tools.len == 0) return r.only(a, reply, p);
            if (findBlock(p, end != .streaming)) |at| {
                const head = try r.only(a, reply, reply_text.pyRstrip(p[0..at]));
                if (end == .streaming) return head;
                if (try extractInline(a, p[at..], head.answer.len > 0, r.tools, end)) |rewritten| {
                    const ans = if (head.answer.len > 0) try std.mem.concat(a, u8, &.{ head.answer, rewritten }) else rewritten;
                    return .{ .reasoning = "", .answer = ans };
                }
            } else if (end == .streaming) {
                return r.only(a, reply, reply_text.pyRstrip(p[0 .. p.len - reply_text.partialTag(p, block)]));
            }
            return r.only(a, reply, p);
        }
        const st = &r.st;
        while (true) {
            if (st.open == null) { // the next header, the lead before the reply's first
                const m = findTag(reply, st.at, message) orelse break;
                var header = reply[st.at..m];
                if (st.first) header = try std.mem.concat(a, u8, &.{ r.lead, header });
                if (std.mem.startsWith(u8, header, start)) header = header[start.len..];
                st.first = false;
                st.any = true;
                st.open = .{ .kind = kindOf(header), .recipient = try a.dupe(u8, recipientOf(header) orelse ""), .b0 = m + message.len, .scan = m + message.len };
                st.at = m + message.len;
            }
            const o = &st.open.?;
            if (r.holds == .messages and o.kind == .answer) { // its grammar ends the reply, no marker does
                try grow(a, st, o, reply[o.b0..], false);
                break;
            }
            var b1 = reply.len;
            var next = reply.len;
            var closed = false;
            for (closers) |e| if (findTag(reply[0..b1], o.scan, e)) |at| {
                b1 = at;
                next = if (std.mem.eql(u8, e, start)) at else at + e.len;
                closed = true;
            };
            if (closed) {
                try r.body(a, o, reply[o.b0..b1], true, .ended);
                st.open = null;
                st.at = next;
                continue;
            }
            o.scan = @max(o.b0, reply.len -| reach); // a closer begun before the end is found next call
            if (end == .streaming) {
                var held: usize = 0;
                for (closers) |e| held = @max(held, reply_text.partialTag(reply[o.b0..], e));
                try r.body(a, o, reply[o.b0 .. reply.len - held], false, end);
            } else try r.body(a, o, reply[o.b0..], true, end);
            break;
        }
        if (!st.any and end != .streaming) { // no message markup at all; a header the reply was cut in is no answer
            const p = reply_text.pyStrip(reply);
            return r.only(a, reply, if (std.mem.startsWith(u8, p, "to=")) "" else p);
        }
        return .{ .reasoning = st.reasoning.items, .answer = st.answer.items };
    }
};
