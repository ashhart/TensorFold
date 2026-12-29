//! Tool-call deltas: XML and DSML as written, GLM after its envelope is validated.
const std = @import("std");
const json = @import("json");
const ids = @import("ids.zig");
const reply_code = @import("reply_code.zig");
const reply_text = @import("reply_text.zig");
const tool_dsml = @import("tool_dsml.zig");
const tool_dsml_stream = @import("tool_dsml_stream.zig");
const tool_glm_cut = @import("tool_glm_cut.zig");
const tool_json_cut = @import("tool_json_cut.zig");
const tool_minimax = @import("tool_minimax.zig");
const tool_json_close = @import("tool_json_close.zig");
const tool_glm_stream = @import("tool_glm_stream.zig");
const xml = @import("tool_xml_stream.zig");
const tool_params = @import("tool_params.zig");
const tool_policy = @import("tool_policy.zig");
const tool_specs = @import("tool_specs.zig");
const tool_parse = @import("tool_parse.zig");
const tool_closers = @import("tool_closers.zig");
const bounds = @import("tool_parse_bounds.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;
pub const TextFilter = tool_policy.TextFilter;
pub const Policy = tool_policy.Policy;
const space = reply_text.isSpaceByte;
/// Streams XML, GLM and DSML argument deltas, else whole envelopes at their closers, matching the final parser.
pub const Streamer = struct {
    a: Allocator,
    schemas: tool_params.Schemas,
    known: std.StringHashMapUnmanaged([]const u8) = .empty,
    current: []const u8 = "",
    value_schema: tool_params.Schema = .{ .value = .null, .root = .null },
    typed: bool = false,
    buffer: std.ArrayList(u8) = .empty,
    pos: usize = 0,
    state: enum { outside, call, buffered, function, value, closing, glm, dsml, minimax, abort } = .outside,
    index: i64 = -1,
    args_open: bool = false,
    lead: bool = false,
    held: usize = 0, // trailing value bytes retained in the reply
    streamed: bool = false,
    opening_scanned: usize = 0, // relative bytes of an incomplete XML name already examined
    xml_value: xml.Value = .{ .at = 0 }, // the open XML value's end, read once from where the last feed stopped
    searched: usize = 0, // prose scanned up to the next possible opener or rewrite
    tools: []const Value,
    dsml_start: ?usize = null,
    dsml_close: []const u8 = "", // the closer of the open DSML block's spelling
    dsml_searched: usize = 0,
    dsml_seen: bool = false,
    buffered_start: usize = 0,
    buffered_close: []const u8 = "",
    glm: tool_glm_stream.Glm = .{},
    minimax: tool_minimax.Memo = .{}, // the open MiniMax block, read on from where the last feed stopped
    dsml: tool_dsml_stream.Dsml = .{},
    json_closer: tool_json_close.Closer = .{ .at = 0 },
    code: reply_code.Scanner = .{},
    finished: bool = false,
    cutting: bool = false,
    deferred: bool = false,
    pub fn init(a: Allocator, tools: []const Value) Allocator.Error!Streamer {
        var s: Streamer = .{ .a = a, .schemas = try tool_params.schemas(a, tools), .tools = tools };
        for (tools) |tool| {
            if (tool != .object) continue;
            const name = try tool_specs.toolName(a, tool);
            if (name.len == 0) continue;
            try s.known.put(a, try std.ascii.allocLowerString(a, name), name);
        }
        return s;
    }
    /// One arguments delta under the open call.
    pub fn args(s: *Streamer, fragment: []const u8) Allocator.Error!Value {
        const function = try json.newObject(s.a);
        try function.put(s.a, "arguments", .{ .string = fragment });
        const one = try json.newObject(s.a);
        try one.put(s.a, "index", try json.intValue(s.a, s.index));
        try one.put(s.a, "function", .{ .object = function });
        return wrap(s.a, .{ .object = one });
    }
    /// ``text`` as the bytes of a JSON string, its quotes off.
    pub fn esc(s: *Streamer, text: []const u8) Allocator.Error![]const u8 {
        const q = try json.quote(s.a, text, .{ .ascii = false });
        return q[1 .. q.len - 1];
    }

    /// The delta that opens call ``name``: an XML, GLM or DSML call's header, before its arguments.
    pub fn begin(s: *Streamer, name: []const u8, out: *std.ArrayList(Value)) Allocator.Error!void {
        s.current = name;
        s.index += 1;
        s.streamed = true;
        const function = try json.newObject(s.a);
        try function.put(s.a, "name", .{ .string = name });
        try function.put(s.a, "arguments", .{ .string = "" });
        const one = try json.newObject(s.a);
        try one.put(s.a, "index", try json.intValue(s.a, s.index));
        try one.put(s.a, "id", .{ .string = try ids.make(s.a, "call_", 24) });
        try one.put(s.a, "type", .{ .string = "function" });
        try one.put(s.a, "function", .{ .object = function });
        try out.append(s.a, try wrap(s.a, .{ .object = one }));
        s.args_open = false;
    }

    pub fn emitCalls(s: *Streamer, calls: []const Value, out: *std.ArrayList(Value)) Allocator.Error!void {
        for (try tool_parse.deltas(s.a, calls)) |delta| {
            const one = delta.get("tool_calls").?.array[0];
            const index = one.get("index").?.int64().?;
            try one.object.put(s.a, "index", try json.intValue(s.a, index + s.index + 1));
            try out.append(s.a, delta);
        }
        s.index += @intCast(calls.len);
        s.streamed = true;
    }

    /// The deltas the reply's ``text`` (its whole answer so far) adds.
    pub fn feed(s: *Streamer, text: []const u8, out: *std.ArrayList(Value)) Allocator.Error!void {
        while (s.state != .abort) {
            const rest = text[@min(s.pos, text.len)..];
            switch (s.state) {
                .outside => {
                    if (s.pos == 0) {
                        const trimmed = reply_text.pyStrip(text);
                        if (trimmed.len > 0 and (trimmed[0] == '{' or trimmed[0] == '[' or
                            std.mem.startsWith(u8, trimmed, "```")))
                        {
                            s.state = .abort;
                            return;
                        }
                    }
                    if (s.dsml_start) |start| {
                        const read = tool_dsml_stream.refused(s, text, start);
                        if (read == .wait) return;
                        s.pos = if (read == .named) read.named else read.closed;
                        s.searched = s.pos;
                        s.dsml_start = null;
                        // prose naming the opener is text, as tool_parse reads it: a later block may be the call
                        if (read == .closed) if ((try tool_parse.parse(s.a, text[start..s.pos], s.tools, null)).calls) |calls| try s.emitCalls(calls, out);
                    }
                    s.code.jumpTo(s.pos);
                    if (text.len < s.searched) s.searched = s.pos;
                    const from = @min(text.len, @max(@max(s.pos, s.code.skip_end), s.searched -| (tool_dsml.open_max - 1)));
                    const marker = @import("tool_mistral.zig").open;
                    // Both a marked opener and a bare header can be rewritten before the next feed.
                    const marked = reply_text.findTag(text, from, marker) orelse text.len - reply_text.partialTag(text[from..], marker);
                    const stable = @min(marked, s.pos + @import("tool_mistral_bare.zig").pendingStart(text[@min(s.pos, text.len)..], s.tools));
                    var at = from;
                    while (std.mem.indexOfScalarPos(u8, text, at, '<')) |start| {
                        switch (s.code.check(text, start, s.finished)) {
                            .skip => |to| {
                                at = to;
                                continue;
                            },
                            .pending => {
                                s.searched = @min(start, stable);
                                return;
                            },
                            .outside => {},
                        }
                        if (tool_dsml.openedBy(text[start..])) |sp| {
                            s.dsml_seen = true;
                            s.pos = start + sp.open.len;
                            s.dsml = .{ .sp = sp, .start = start, .at = s.pos, .output_start = out.items.len, .index_start = s.index, .streamed_start = s.streamed };
                            s.state = .dsml;
                            break;
                        }
                        const mm = tool_minimax.open[1..];
                        if (start > 0 and text[start - 1] == ']' and std.mem.startsWith(u8, text[start..], mm)) {
                            s.buffered_start = start - 1;
                            s.pos = start + mm.len;
                            s.state = .minimax;
                            break;
                        }
                        if (start > 0 and text[start - 1] == ']' and text[start..].len < mm.len and std.mem.startsWith(u8, mm, text[start..])) {
                            s.searched = @min(start, stable);
                            return;
                        }
                        if (std.mem.startsWith(u8, text[start..], "<tool_call>")) {
                            s.buffered_start = start;
                            s.pos = start + "<tool_call>".len;
                            s.glm = .{ .base = s.pos, .scan = s.pos, .closer = .{ .at = s.pos } };
                            s.state = .call;
                            break;
                        }
                        if (std.mem.startsWith(u8, text[start..], "<|tool_call>")) {
                            s.buffered_start = start;
                            s.buffered_close = "<tool_call|>";
                            s.pos = start + "<|tool_call>".len;
                            s.dsml_searched = s.pos;
                            if (!s.giveUp()) return;
                            break;
                        }
                        const end = std.mem.indexOfAnyPos(u8, text, start + 1, "<>") orelse {
                            s.searched = @min(start, stable);
                            return;
                        };
                        if (text[end] == '<') {
                            at = end;
                            continue;
                        }
                        if (tool_policy.callTag(text[start + 1 .. end])) {
                            s.buffered_start = start;
                            s.buffered_close = try std.mem.concat(s.a, u8, &.{ "</", text[start + 1 .. end], ">" });
                            s.pos = end + 1;
                            s.dsml_searched = s.pos;
                            if (!s.giveUp()) return;
                            break;
                        }
                        at = end + 1;
                    } else {
                        s.searched = stable;
                        return;
                    }
                },
                .call => {
                    if (xml.opening(rest, "<function=", &s.opening_scanned)) |m| {
                        const lower = try std.ascii.allocLowerString(s.a, reply_text.pyStrip(m.name));
                        const name = s.known.get(lower) orelse {
                            s.buffered_close = "</tool_call>";
                            s.dsml_searched = s.pos;
                            if (!s.giveUp()) return;
                            continue;
                        };
                        try s.begin(name, out);
                        s.pos += m.len;
                        s.state = .function;
                        continue;
                    }
                    const trimmed = reply_text.pyStrip(rest);
                    // GLM's header waits until its complete envelope passes the same parser as the final reply
                    if (!s.dsml_seen and !std.mem.startsWith(u8, trimmed, "<function=")) {
                        if (!try s.glmStep(text, out)) return;
                        continue;
                    }
                    if (reply_text.charCount(rest) > 256 or (trimmed.len > 0 and trimmed[0] != '<') or
                        (s.dsml_seen and std.ascii.findIgnoreCase(rest, "</tool_call>") != null))
                    {
                        s.buffered_close = "</tool_call>";
                        s.dsml_searched = s.pos;
                        if (!s.giveUp()) return;
                        continue;
                    }
                    return;
                },
                .glm => {
                    if (!try s.glmStep(text, out)) return;
                    continue;
                },
                .dsml => {
                    if (!try s.dsmlStep(text, out)) return;
                    continue;
                },
                .buffered => {
                    const tail = s.buffered_close;
                    // Gemma's closer outside its strings, any other envelope's as tool_parse.envelopes finds it
                    const gemma = std.mem.eql(u8, tail, "<tool_call|>");
                    const end = (if (!gemma) s.json_closer.next(text, s.finished) else blk: {
                        const from = @max(s.pos, s.dsml_searched -| (tail.len - 1));
                        s.dsml_searched = text.len; // read again only once another closer arrives, or at the end
                        if (!s.finished and reply_text.findTag(text, from, tail) == null) break :blk null;
                        break :blk tool_closers.found(bounds.gemmaClose(text, s.pos, s.finished));
                    }) orelse if (s.textAtEnd()) continue else return;
                    s.pos = end + tail.len;
                    s.searched = s.pos;
                    s.state = .outside;
                    const parsed = try tool_parse.parse(s.a, text[s.buffered_start..s.pos], s.tools, null);
                    if (parsed.calls) |calls| try s.emitCalls(calls, out);
                },
                .minimax => {
                    const kept = s.buffered_start <= text.len and std.mem.startsWith(u8, text[s.buffered_start..], tool_minimax.open);
                    // read as tool_minimax.dsml reads it; rewritten since, or refused, read on past its own text
                    const read: tool_minimax.Read = if (kept) try s.minimax.read(s.a, text, s.buffered_start, &s.schemas) else .{ .refused = s.buffered_start };
                    if (read == .more) return;
                    s.pos = @min(if (read == .done) read.done.end else read.refused, text.len);
                    s.searched = s.pos;
                    s.state = .outside;
                    if (read == .refused) {
                        s.code.jumpTo(s.pos);
                        continue;
                    }
                    const parsed = try tool_parse.parse(s.a, read.done.dsml, s.tools, null);
                    if (parsed.calls) |calls| try s.emitCalls(calls, out);
                },
                .function => {
                    const before = s.pos;
                    while (s.pos < text.len and space(text[s.pos])) s.pos += 1;
                    if (s.pos != before) s.opening_scanned = 0;
                    const between = text[s.pos..];
                    if (xml.opening(between, "<parameter=", &s.opening_scanned)) |m| {
                        const key = reply_text.pyStrip(m.name);
                        s.value_schema = try tool_params.schemaOf(&s.schemas, s.current, key, s.a);
                        s.typed = try typedSchema(s.a, s.value_schema);
                        s.buffer.clearRetainingCapacity();
                        const quoted = try json.quote(s.a, key, .{ .ascii = false });
                        try out.append(s.a, try s.args(try std.mem.concat(s.a, u8, &.{ if (s.args_open) "," else "{", quoted, if (s.typed) ":" else ":\"" })));
                        s.args_open = true;
                        s.pos += m.len;
                        s.xml_value = .init(s.pos, m.name);
                        s.state = .value;
                        s.lead = !m.newline;
                        s.held = 0;
                        continue;
                    }
                    if (xml.closing(between, "</function>")) |n| {
                        try out.append(s.a, try s.args(if (s.args_open) "}" else "{}"));
                        s.pos += n;
                        s.state = .closing;
                        continue;
                    }
                    if (xml.moreTag(between, s.opening_scanned != 0)) return;
                    // the parser rejects this envelope: its rest is text, and the next call can still stream
                    if (s.args_open) {
                        try out.append(s.a, try s.args("}"));
                        s.args_open = false;
                    }
                    s.state = .outside;
                    continue;
                },
                .value => {
                    const tail = "</parameter>";
                    const seen = s.xml_value.read(text, s.finished and !s.cutting);
                    const end: ?usize = switch (seen) {
                        .more => null,
                        .closed, .ended => |at| at - s.pos,
                    };
                    // the bytes from a stray closer on wait for the value's end: value text, or past the envelope
                    const open_len = if (s.xml_value.stray) |at| at - s.pos else trimTail(rest, tail.len);
                    const chunk = if (end) |e| rest[0..e] else rest[0..open_len];
                    const held_from = s.pos - s.held;
                    s.pos += chunk.len;
                    var piece = text[held_from..s.pos];
                    var lead_cut: usize = 0;
                    if (s.lead and piece.len > 0) {
                        if (piece[0] == '\n') {
                            piece = piece[1..];
                            lead_cut = 1;
                        }
                        s.lead = false;
                    }
                    var keep: []const u8 = undefined;
                    if (end != null) {
                        keep = if (std.mem.endsWith(u8, piece, "\n")) piece[0 .. piece.len - 1] else piece; // the framing newline
                        s.held = 0;
                    } else {
                        const fresh = piece[piece.len + lead_cut - chunk.len ..];
                        const trailing = fresh.len - reply_text.pyRstrip(fresh).len;
                        keep = if (trailing == fresh.len) piece[0..0] else piece[0..if (s.typed) piece.len - trailing else @import("tool_stream_utf8.zig").completePrefix(piece[0 .. piece.len - trailing])];
                        s.held = piece.len - keep.len;
                    }
                    if (s.typed) {
                        try s.buffer.appendSlice(s.a, keep);
                    } else if (keep.len > 0) try out.append(s.a, try s.args(try s.esc(keep)));
                    if (end == null) return;
                    if (s.typed) {
                        const v = try tool_params.decode(s.a, s.buffer.items, s.value_schema, true);
                        try out.append(s.a, try s.args(try json.stringify(s.a, v, .{ .ascii = false, .compact = true })));
                    } else try out.append(s.a, try s.args("\""));
                    if (seen == .ended) {
                        // the whole reply ends the envelope at its stray closer, so the next call can still stream
                        try out.append(s.a, try s.args("}"));
                        s.args_open = false;
                        s.pos += "</tool_call>".len;
                        s.state = .outside;
                        continue;
                    }
                    s.pos += tail.len;
                    s.state = .function;
                },
                .closing => {
                    if (xml.closing(rest, "</tool_call>")) |n| {
                        s.pos += n;
                        s.state = .outside;
                        continue;
                    }
                    var i: usize = 0;
                    while (i < rest.len and space(rest[i])) i += 1;
                    if (std.mem.startsWith(u8, "</tool_call>", rest[i..])) return;
                    s.state = .outside;
                },
                .abort => return,
            }
        }
    }

    /// A call that the reply's end left open: its name streamed, its envelope not closed.
    pub fn open(s: *const Streamer) bool {
        if (s.state == .dsml) return s.dsml.sent > 0; // the block's whole parse would keep it all as text
        return s.index >= 0 and (s.state == .glm or s.state == .function or s.state == .value or s.state == .closing);
    }

    /// An envelope this stream cannot stream: with nothing sent yet the finish sends every call, else its closer does.
    fn giveUp(s: *Streamer) bool {
        if (!s.dsml_seen and !s.streamed) {
            s.state = .abort;
            return false;
        }
        s.state = .buffered;
        // ``</NAME:tool_call>``: no data spans
        const ns = std.mem.indexOfScalar(u8, s.buffered_close, ':') != null;
        s.json_closer = .{ .at = if (ns) s.pos else s.buffered_start + "<tool_call>".len, .tag = s.buffered_close, .spans = !ns };
        return true;
    }

    /// At the reply's end (no length cut) an unclosed envelope is text as tool_parse reads it: a later one counts.
    fn textAtEnd(s: *Streamer) bool {
        if (!s.finished or s.cutting) return false;
        s.pos = s.buffered_start + 1;
        s.searched = s.pos;
        s.state = .outside;
        return true;
    }

    /// One GLM state-machine step: whether ``feed`` goes on with the state the step left.
    fn glmStep(s: *Streamer, text: []const u8, out: *std.ArrayList(Value)) Allocator.Error!bool {
        if (!s.cutting and tool_glm_stream.candidate(s.glm, text)) {
            const end = tool_glm_stream.complete(&s.glm, text, s.finished) orelse return s.textAtEnd();
            const parsed = try tool_parse.parse(s.a, text[s.buffered_start..end], s.tools, null);
            if (parsed.calls != null) {
                const before = out.items.len;
                const index = s.index;
                const streamed = s.streamed;
                if (try tool_glm_stream.feed(s, text[0..end], out) != .outside) {
                    out.items.len = before;
                    s.index = index;
                    s.streamed = streamed;
                    s.buffered_close = "</tool_call>";
                    s.dsml_searched = s.pos;
                    return s.giveUp();
                }
                if (!try s.sameArguments(parsed.calls.?, out.items[before..])) {
                    out.items.len = before;
                    s.index = index;
                    s.streamed = streamed;
                    s.deferred = true;
                    s.state = .abort;
                    return false;
                }
            }
            s.pos = end;
            s.searched = end;
            s.state = .outside;
            return true;
        }
        switch (try tool_glm_stream.feed(s, text, out)) {
            .wait => return false,
            .outside => return true,
            .unstreamable => {
                s.buffered_close = "</tool_call>";
                s.dsml_searched = s.pos;
                return s.giveUp();
            },
            .more => unreachable,
        }
    }

    /// Repeated keys or repaired spellings can serialize differently; they wait for the final reply policy.
    fn sameArguments(s: *Streamer, calls: []const Value, deltas: []const Value) Allocator.Error!bool {
        if (calls.len != 1) return false;
        var arguments: std.ArrayList(u8) = .empty;
        for (deltas) |d| for (d.get("tool_calls").?.array) |one| {
            try arguments.appendSlice(s.a, one.get("function").?.get("arguments").?.string);
        };
        return std.mem.eql(u8, arguments.items, calls[0].get("function").?.get("arguments").?.string);
    }

    /// Only calls not already committed: the unchanged whole-reply cut policy wins when the token cap ends it.
    fn deferredCalls(s: *Streamer, text: []const u8, out: *std.ArrayList(Value), cut: bool) Allocator.Error!void {
        const parsed = try tool_parse.parse(s.a, text, s.tools, null);
        const calls = if (cut) (try cutCalls(s.a, text, s.tools)) orelse parsed.calls else parsed.calls;
        const sent: usize = @intCast(s.index + 1);
        if (calls) |list| if (list.len > sent) try s.emitCalls(list[sent..], out);
        s.deferred = false;
        s.pos = text.len;
        s.searched = text.len;
        s.state = .outside;
    }

    /// One DSML state-machine step: whether ``feed`` goes on; a block it cannot stream parses whole at its closer.
    fn dsmlStep(s: *Streamer, text: []const u8, out: *std.ArrayList(Value)) Allocator.Error!bool {
        switch (try tool_dsml_stream.feed(s, text, out)) {
            .wait => return false,
            .outside => return true,
            .invalid => {
                out.items.len = @min(out.items.len, s.dsml.output_start);
                if (!s.dsml.flushed) {
                    s.index = s.dsml.index_start;
                    s.streamed = s.dsml.streamed_start;
                }
                s.state = .abort;
                return false;
            },
            .rejected => {
                s.dsml_start = s.dsml.start;
                s.dsml_close = s.dsml.sp.close;
                s.pos = s.dsml.start + s.dsml.sp.open.len;
                s.dsml_searched = s.pos;
                s.state = .outside;
                return true;
            },
            .more => unreachable,
        }
    }

    /// ``feed`` at the reply's end: resolves any open backtick ambiguity without cutting open values.
    pub fn finish(s: *Streamer, text: []const u8, out: *std.ArrayList(Value)) Allocator.Error!void {
        s.finished = true;
        if (s.deferred) return s.deferredCalls(text, out, false);
        return s.feed(text, out);
    }

    /// ``feed`` of the reply's final text; a value it cuts sends the bytes held back for a closer that never came.
    pub fn finishCut(s: *Streamer, text: []const u8, out: *std.ArrayList(Value)) Allocator.Error!void {
        s.cutting = true;
        if (s.deferred) return s.deferredCalls(text, out, true);
        try s.finish(text, out);
        if (s.state == .buffered or s.state == .call) {
            const calls = (try tool_glm_cut.cutCalls(s.a, text, s.tools)) orelse
                (try tool_json_cut.cutCalls(s.a, text, s.tools)) orelse return;
            const sent: usize = @intCast(s.index + 1);
            if (calls.len > sent) try s.emitCalls(calls[sent..], out);
            return;
        }
        if (s.state == .glm) return tool_glm_stream.cut(s, text, out); // a GLM value's held bytes
        if (s.state == .dsml) return tool_dsml_stream.cut(s, text, out); // a DSML value's held bytes
        if (s.state != .value) return;
        var cut = try std.mem.concat(s.a, u8, &.{ if (s.typed) s.buffer.items else "", text[s.pos - s.held .. s.pos], text[@min(s.pos, text.len)..] });
        if (s.lead and cut.len > 0 and cut[0] == '\n') cut = cut[1..];
        s.lead = false;
        s.pos = text.len;
        s.held = 0;
        s.buffer.clearRetainingCapacity();
        if (cut.len > 0) try out.append(s.a, try s.args(if (s.typed) cut else try s.esc(cut)));
    }
};

/// ``reply_text.cutProse`` that keeps a closed envelope the tools reject, as finished prose does.
pub fn cutProse(a: Allocator, content: []const u8, tools: []const Value) Allocator.Error![]const u8 {
    const start = tool_parse.openCall(content) orelse return reply_text.cutProse(a, content);
    const kept = reply_text.pyStrip((try tool_parse.parseEnvelopes(a, content[0..start], tools, null)).content);
    if (kept.len == 0) return "";
    const body = reply_text.pyStrip(content[0..start]);
    return std.mem.concat(a, u8, &.{ content[0 .. @intFromPtr(body.ptr) - @intFromPtr(content.ptr)], kept });
}

/// Streamed reply final prose: schema-aware ``cutProse`` for a cut call, else ``finishedProse``.
pub fn endProse(a: Allocator, content: []const u8, text: []const u8, tools: []const Value, reason: []const u8, single: bool) Allocator.Error![]const u8 {
    if (single) return reply_text.pyRstrip(try reply_text.finishedProse(a, content));
    const cut = std.mem.eql(u8, reason, "length") and (try cutCalls(a, text, tools)) != null;
    return if (cut) cutProse(a, content, tools) else reply_text.finishedProse(a, content);
}

/// A reply max_tokens cut inside a call: the calls its stream sent, the cut one included; null when none was left open.
pub fn cutCalls(a: Allocator, text: []const u8, tools: []const Value) Allocator.Error!?[]Value {
    var s: Streamer = try .init(a, tools);
    var deltas: std.ArrayList(Value) = .empty;
    try s.finishCut(text, &deltas);
    // Canonical JSON recovery reparses earlier calls and preserves null refusal.
    if (s.state == .glm and tool_glm_stream.isJsonStage(s.glm.stage)) return try tool_json_cut.cutCalls(a, text, tools);
    // GLM and JSON envelopes stream no call before they close
    if (!s.open()) return (try tool_glm_cut.cutCalls(a, text, tools)) orelse try tool_json_cut.cutCalls(a, text, tools);
    const Call = struct { id: []const u8 = "", name: []const u8 = "", args: std.ArrayList(u8) = .empty };
    const built = try a.alloc(Call, @intCast(s.index + 1));
    for (built) |*c| c.* = .{};
    for (deltas.items) |d| {
        const one = d.get("tool_calls").?.array[0];
        const c = &built[@intCast(one.get("index").?.int64().?)];
        if (one.strField("id")) |id| c.id = id;
        const f = one.get("function").?;
        if (f.strField("name")) |n| c.name = n;
        if (f.strField("arguments")) |piece| try c.args.appendSlice(a, piece);
    }
    const calls = try a.alloc(Value, built.len);
    for (built, calls) |*c, *slot| {
        const function = try json.newObject(a);
        try function.put(a, "name", .{ .string = c.name });
        try function.put(a, "arguments", .{ .string = c.args.items });
        const one = try json.newObject(a);
        try one.put(a, "id", .{ .string = if (c.id.len > 0) c.id else try ids.make(a, "call_", 24) });
        try one.put(a, "type", .{ .string = "function" });
        try one.put(a, "function", .{ .object = function });
        slot.* = .{ .object = one };
    }
    return calls;
}

/// Bytes of ``rest`` that cannot be the start of a ``tail``-byte closer (Python slices characters).
fn trimTail(rest: []const u8, tail: usize) usize {
    const chars = reply_text.charCount(rest);
    if (chars <= tail) return 0;
    return rest.len - reply_text.afterChars(rest, chars - tail).len;
}

fn typedSchema(a: Allocator, schema: tool_params.Schema) Allocator.Error!bool {
    return tool_params.schemaTakesJson(a, schema);
}

const wrap = @import("tool_parse.zig").wrapCalls;

test {
    _ = @import("tool_stream_test.zig");
    _ = @import("tool_stream_scale_test.zig");
    _ = @import("tool_xml_stream.zig");
}
