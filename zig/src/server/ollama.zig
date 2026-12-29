//! Ollama's HTTP API on the native server: chat, generate, embeddings and discovery, translated onto the OpenAI seam.
const std = @import("std");
const output = @import("confidential_output.zig");
const json = @import("json");
const openai = @import("openai.zig");
const embeddings = @import("embeddings.zig");
const http_body = @import("http_body.zig");
const routes = @import("routes.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Cx = @import("errors.zig").Cx;
const errors = @import("errors.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;

const mapped = [_][]const u8{ "temperature", "top_k", "top_p", "min_p", "stop", "seed", "presence_penalty", "frequency_penalty" };

/// Translate Ollama's `options` and `think` onto the chat request the engine already reads.
pub fn options(a: Allocator, window: u32, raw: Value, out: *json.Object, cx: *Cx) errors.Refused!void {
    _ = a;
    if (raw.get("options")) |opts| {
        if (opts != .object) return cx.refuse("options must be an object");
        var it = opts.object.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            if (std.mem.eql(u8, key, "num_ctx")) {
                const v = entry.value_ptr.*;
                if (v == .int) {
                    const requested = std.fmt.parseInt(i64, v.int, 10) catch |err| switch (err) {
                        error.Overflow => if (v.int.len > 0 and v.int[0] != '-')
                            return cx.refuse("num_ctx is above this model's context window")
                        else
                            continue,
                        else => continue,
                    };
                    if (requested > @as(i64, @intCast(window)))
                        return cx.refuse("num_ctx is above this model's context window");
                } else if (v == .float and (!std.math.isFinite(v.float) or v.float > @as(f64, @floatFromInt(window)))) {
                    return cx.refuse("num_ctx is above this model's context window");
                }
                continue;
            }
            var known = std.mem.eql(u8, key, "num_predict");
            for (mapped) |name| known = known or std.mem.eql(u8, key, name);
            if (!known) return cx.refuse(std.fmt.allocPrint(cx.a, "option {s} is not supported by this engine", .{key}) catch return error.OutOfMemory);
        }
        for (mapped) |key| if (opts.get(key)) |v| try out.put(cx.a, key, v);
        if (opts.get("num_predict")) |v| try out.put(cx.a, "max_tokens", v);
    }
    if (raw.get("think")) |think| {
        if (think != .bool) return cx.refuse("think must be a boolean");
        const kwargs = try json.newObject(cx.a);
        try kwargs.put(cx.a, "enable_thinking", think);
        try out.put(cx.a, "chat_template_kwargs", .{ .object = kwargs });
    }
}

/// `/api/chat` and `/api/generate` body as a chat request with `return_token_ids` on.
pub fn chatBody(a: Allocator, model: []const u8, window: u32, raw: Value, cx: *Cx) errors.Refused!Value {
    if (raw != .object) return cx.refuse("request body must be an object");
    if (json.truthyField(raw, "execution_witness")) return cx.refuse("execution_witness is supported on /v1/chat/completions and /v1/completions only");
    const out = try json.newObject(a);
    try out.put(a, "model", .{ .string = model });
    if (raw.get("messages")) |messages| {
        if (messages != .array) return cx.refuse("messages must be an array");
        try @import("ollama_history.zig").normalize(a, messages.array);
        try out.put(a, "messages", messages);
    } else if (raw.get("prompt")) |prompt| {
        if (prompt != .string) return cx.refuse("prompt must be a string");
        const list = try a.alloc(Value, 1);
        const message = try json.newObject(a);
        try message.put(a, "role", .{ .string = "user" });
        try message.put(a, "content", prompt);
        list[0] = .{ .object = message };
        try out.put(a, "messages", .{ .array = list });
    } else return cx.refuse("a chat request needs messages; a generate request needs a prompt");
    if (raw.get("system")) |system| {
        if (system != .string) return cx.refuse("system must be a string");
        const messages = out.get("messages").?.array;
        const list = try a.alloc(Value, messages.len + 1);
        const first = try json.newObject(a);
        try first.put(a, "role", .{ .string = "system" });
        try first.put(a, "content", system);
        list[0] = .{ .object = first };
        @memcpy(list[1..], messages);
        try out.put(a, "messages", .{ .array = list });
    }
    if (raw.get("format")) |format| switch (format) {
        .string => |name| {
            if (!std.mem.eql(u8, name, "json")) return cx.refuse("format must be \"json\" or a JSON schema object");
            const rf = try json.newObject(a);
            try rf.put(a, "type", .{ .string = "json_object" });
            try out.put(a, "response_format", .{ .object = rf });
        },
        .object => {
            const rf = try json.newObject(a);
            try rf.put(a, "type", .{ .string = "json_schema" });
            const js = try json.newObject(a);
            try js.put(a, "schema", format);
            try rf.put(a, "json_schema", .{ .object = js });
            try out.put(a, "response_format", .{ .object = rf });
        },
        else => return cx.refuse("format must be \"json\" or a JSON schema object"),
    };
    if (raw.get("tools")) |tools| {
        if (tools != .array) return cx.refuse("tools must be an array");
        try out.put(a, "tools", tools);
        if (raw.get("tool_choice")) |choice| try out.put(a, "tool_choice", choice);
    } else if (raw.get("tool_choice") != null) return cx.refuse("tool_choice needs tools");
    if (raw.get("images") != null) return cx.refuse("images are not supported by this engine");
    if (raw.get("stream")) |stream| {
        if (stream != .bool) return cx.refuse("stream must be true, false or absent");
        try out.put(a, "stream", stream);
    }
    try out.put(a, "return_token_ids", .{ .bool = true });
    try options(a, window, raw, out, cx);
    return .{ .object = out };
}

/// Byte sink for Ollama NDJSON lines (a live HTTP connection or a host test buffer).
pub const Sink = struct {
    ctx: *anyopaque,
    write: *const fn (ctx: *anyopaque, bytes: []const u8) error{Closed}!void,
};

const PendingCall = struct {
    index: i64,
    id: []const u8 = "",
    name: []const u8 = "",
    args: std.ArrayList(u8) = .empty,
    supplied: ?Value = null,
};

fn nonEmptyStr(v: ?Value) ?[]const u8 {
    const x = v orelse return null;
    return if (x == .string and x.string.len > 0) x.string else null;
}

fn reasoningOf(v: Value) ?[]const u8 {
    if (v != .object) return null;
    return nonEmptyStr(v.get("reasoning_content")) orelse nonEmptyStr(v.get("reasoning"));
}

/// Only complete argument objects can be represented as an Ollama function call.
fn parseArguments(a: Allocator, raw: Value, truncated: bool) Allocator.Error!?Value {
    if (raw == .object) return raw;
    if (raw != .string) return null;
    const trimmed = std.mem.trim(u8, raw.string, " \t\r\n");
    if (trimmed.len == 0) return if (truncated) null else .{ .object = try json.newObject(a) };
    const parsed = try json.parseText(a, trimmed);
    return if (parsed == .ok and parsed.ok == .object) parsed.ok else null;
}

fn buildCall(a: Allocator, index: i64, id: []const u8, name: []const u8, args: Value) Allocator.Error!Value {
    const func = try json.newObject(a);
    try func.put(a, "index", try json.intValue(a, index));
    try func.put(a, "name", .{ .string = name });
    try func.put(a, "arguments", args);
    const item = try json.newObject(a);
    if (id.len > 0) try item.put(a, "id", .{ .string = id });
    try item.put(a, "function", .{ .object = func });
    return .{ .object = item };
}

fn writeConn(ctx: *anyopaque, bytes: []const u8) error{Closed}!void {
    const conn: *Conn = @ptrCast(@alignCast(ctx));
    return conn.writeAll(bytes);
}

/// The NDJSON sink: one JSON object per line, no SSE framing.
pub const Wire = struct {
    sink: Sink,
    a: Allocator,
    model: []const u8,
    created: i64,
    generated: []const u8 = "",
    thinking: []const u8 = "",
    calls: std.ArrayList(PendingCall) = .empty,
    tensorfold: ?Value = null,
    usage: ?Value = null,
    done_reason: ?[]const u8 = null,
    streaming: bool = false,
    generate: bool = false,
    finished: bool = false,

    fn out(w: *Wire) openai.Out {
        return .{ .ctx = w, .vt = &.{ .open = open, .event = event, .reply = reply } };
    }
    fn open(_: *anyopaque, _: usize) error{Closed}!void {}
    fn line(w: *Wire, value: Value) error{Closed}!void {
        const text = json.stringify(w.a, value, .{ .compact = true }) catch return error.Closed;
        try w.sink.write(w.sink.ctx, text);
        try w.sink.write(w.sink.ctx, "\n");
    }
    fn base(w: *Wire, a: Allocator) !*json.Object {
        const o = try json.newObject(a);
        try o.put(a, "model", .{ .string = w.model });
        try o.put(a, "created_at", .{ .string = try rfc3339(a, w.created) });
        return o;
    }
    fn recordMeta(w: *Wire, value: Value) void {
        if (value != .object) return;
        if (value.get("tensorfold")) |t| if (t == .object) {
            w.tensorfold = t;
        };
        if (value.get("usage")) |u| if (u == .object) {
            w.usage = u;
        };
        if (value.get("choices")) |choices| if (choices == .array and choices.array.len > 0) {
            if (nonEmptyStr(choices.array[0].get("finish_reason"))) |reason| w.done_reason = reason;
        };
    }
    fn putContent(w: *Wire, o: *json.Object, text: []const u8, thought: []const u8, calls: ?[]Value) !void {
        if (w.generate) {
            try o.put(w.a, "response", .{ .string = text });
            if (thought.len > 0) try o.put(w.a, "thinking", .{ .string = thought });
            return;
        }
        const m = try json.newObject(w.a);
        try m.put(w.a, "role", .{ .string = "assistant" });
        try m.put(w.a, "content", .{ .string = text });
        if (thought.len > 0) try m.put(w.a, "thinking", .{ .string = thought });
        if (calls) |list| if (list.len > 0) try m.put(w.a, "tool_calls", .{ .array = list });
        try o.put(w.a, "message", .{ .object = m });
    }
    fn callSlot(w: *Wire, index: i64) Allocator.Error!*PendingCall {
        for (w.calls.items) |*c| {
            if (c.index == index) return c;
        }
        var pos: usize = w.calls.items.len;
        while (pos > 0 and w.calls.items[pos - 1].index > index) : (pos -= 1) {}
        try w.calls.insert(w.a, pos, .{ .index = index });
        return &w.calls.items[pos];
    }
    fn addCalls(w: *Wire, list: []const Value) Allocator.Error!void {
        for (list, 0..) |call, i| {
            const func = call.get("function") orelse continue;
            const idx = call.get("index") orelse func.get("index");
            const index = if (idx) |v| v.int64() orelse continue else @as(i64, @intCast(i));
            if (index < 0) continue;
            const slot = try w.callSlot(index);
            if (nonEmptyStr(call.get("id"))) |id| slot.id = try w.a.dupe(u8, id);
            if (nonEmptyStr(func.get("name"))) |name| slot.name = try w.a.dupe(u8, name);
            if (func.get("arguments")) |args| {
                if (args == .string) {
                    try slot.args.appendSlice(w.a, args.string);
                    slot.supplied = .{ .string = slot.args.items };
                } else slot.supplied = args;
            }
        }
    }
    fn completedCalls(w: *Wire) Allocator.Error![]Value {
        var list: std.ArrayList(Value) = .empty;
        const truncated = std.mem.eql(u8, w.done_reason orelse "", "length");
        for (w.calls.items) |call| {
            if (call.name.len == 0) continue;
            const args = try parseArguments(w.a, call.supplied orelse continue, truncated) orelse continue;
            try list.append(w.a, try buildCall(w.a, call.index, call.id, call.name, args));
        }
        return list.items;
    }
    fn flushStreamCalls(w: *Wire) !void {
        const list = try w.completedCalls();
        if (list.len == 0) return;
        const o = try w.base(w.a);
        try w.putContent(o, "", "", list);
        try o.put(w.a, "done", .{ .bool = false });
        try w.line(.{ .object = o });
    }
    fn event(ctx: *anyopaque, payload: ?Value) error{Closed}!void {
        const w: *Wire = @ptrCast(@alignCast(ctx));
        return w.feedEvent(payload);
    }
    /// Consume one streamed OpenAI chunk (or null for stream completion) and emit Ollama NDJSON lines.
    pub fn feedEvent(w: *Wire, payload: ?Value) error{Closed}!void {
        const p = payload orelse {
            if (!w.finished) {
                w.flushStreamCalls() catch return error.Closed;
                w.doneLine() catch return error.Closed;
            }
            return;
        };
        // A stream that opened and then failed ends with an error line, never a success line.
        if (p == .object) if (p.get("error")) |e| {
            const message: []const u8 = if (e == .object)
                (e.strField("message") orelse "the request failed")
            else if (e == .string)
                e.string
            else
                "the request failed";
            const shown = if (output.active()) output.lineMessage(null, e) else message; // fixed words, same line
            const o = json.newObject(w.a) catch return error.Closed;
            o.put(w.a, "error", .{ .string = shown }) catch return error.Closed;
            w.line(.{ .object = o }) catch return error.Closed;
            w.finished = true;
            return;
        };
        w.recordMeta(p);
        if (p != .object) return;
        const choices = p.get("choices") orelse return;
        if (choices != .array or choices.array.len == 0) return;
        const delta = choices.array[0].get("delta") orelse choices.array[0].get("text") orelse return;
        if (delta == .object and !w.generate) if (delta.get("tool_calls")) |tc| if (tc == .array) {
            w.addCalls(tc.array) catch return error.Closed;
        };
        const thought: []const u8 = reasoningOf(delta) orelse "";
        const text: []const u8 = if (delta == .string) delta.string else delta.strField("content") orelse "";
        if (text.len == 0 and thought.len == 0) return;
        const o = w.base(w.a) catch return error.Closed;
        w.putContent(o, text, thought, null) catch return error.Closed;
        o.put(w.a, "done", .{ .bool = false }) catch return error.Closed;
        w.line(.{ .object = o }) catch return error.Closed;
    }
    fn reply(ctx: *anyopaque, status: u16, payload: Value) void {
        const w: *Wire = @ptrCast(@alignCast(ctx));
        w.feedReply(status, payload);
    }
    /// Consume one whole OpenAI reply and emit its final Ollama NDJSON line.
    pub fn feedReply(w: *Wire, status: u16, payload: Value) void {
        if (status != 200) {
            const o = json.newObject(w.a) catch return;
            const message = if (payload == .object)
                (if (payload.get("error")) |e| (if (e == .object) e.strField("message") else e.str()) else payload.strField("message")) orelse "the request failed"
            else
                "the request failed";
            const shown = if (output.active()) output.lineMessage(status, payload.get("error")) else message;
            o.put(w.a, "error", .{ .string = shown }) catch return;
            w.line(.{ .object = o }) catch return;
            w.finished = true;
            return;
        }
        w.recordMeta(payload);
        if (payload.get("choices")) |choices| {
            if (choices == .array and choices.array.len > 0) {
                const first = choices.array[0];
                if (first.get("message")) |m| {
                    w.generated = m.strField("content") orelse "";
                    w.thinking = reasoningOf(m) orelse "";
                    if (!w.generate) if (m.get("tool_calls")) |tc| if (tc == .array) {
                        w.addCalls(tc.array) catch return;
                    };
                } else w.generated = first.strField("text") orelse "";
            }
        }
        w.doneLine() catch {};
    }
    fn doneLine(w: *Wire) !void {
        if (w.finished) return;
        w.finished = true;
        const o = try w.base(w.a);
        try w.putContent(
            o,
            w.generated,
            w.thinking,
            if (w.streaming) null else try w.completedCalls(),
        );
        if (w.tensorfold) |t| {
            if (t.get("prefill_seconds")) |v| try o.put(w.a, "prompt_eval_duration", try duration(w.a, v));
            if (t.get("seconds")) |v| try o.put(w.a, "eval_duration", try duration(w.a, v));
            if (t.get("token_ids")) |ids| if (ids == .array) {
                try o.put(w.a, "eval_count", try json.intValue(w.a, ids.array.len));
                try o.put(w.a, "token_ids", ids);
            };
        }
        if (w.usage) |u| {
            if (u.get("prompt_tokens")) |v| try o.put(w.a, "prompt_eval_count", v);
            if (o.get("eval_count") == null) if (u.get("completion_tokens")) |v| try o.put(w.a, "eval_count", v);
        }
        try o.put(w.a, "done_reason", .{ .string = w.done_reason orelse "stop" });
        try o.put(w.a, "done", .{ .bool = true });
        try w.line(.{ .object = o });
    }
};

/// RFC 3339 UTC time from Unix seconds, as Ollama's `created_at` field.
fn rfc3339(a: Allocator, secs: i64) ![]const u8 {
    const es = std.time.epoch.EpochSeconds{ .secs = if (secs < 0) 0 else @intCast(secs) };
    const yd = es.getEpochDay().calculateYearDay();
    const md = yd.calculateMonthDay();
    const ds = es.getDaySeconds();
    return std.fmt.allocPrint(a, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z", .{
        yd.year,              md.month.numeric(),      @as(u8, md.day_index) + 1,
        ds.getHoursIntoDay(), ds.getMinutesIntoHour(), ds.getSecondsIntoMinute(),
    });
}

fn duration(a: Allocator, seconds: Value) !Value {
    const value: f64 = switch (seconds) {
        .float => |f| f,
        .int => std.fmt.parseFloat(f64, seconds.int) catch 0,
        else => 0,
    };
    if (!std.math.isFinite(value) or value <= 0) return json.intValue(a, @as(i64, 0));
    const nanos = value * 1e9;
    if (!std.math.isFinite(nanos) or nanos >= @as(f64, 0x1p63))
        return json.intValue(a, std.math.maxInt(i64));
    return json.intValue(a, @as(i64, @intFromFloat(nanos)));
}

pub fn chat(srv: *Server, conn: *Conn, a: Allocator) void {
    serve(srv, conn, a, false);
}

pub fn generate(srv: *Server, conn: *Conn, a: Allocator) void {
    serve(srv, conn, a, true);
}

fn serve(srv: *Server, conn: *Conn, a: Allocator, is_generate: bool) void {
    var cx: Cx = .{ .a = a };
    const raw = http_body.readJsonMax(conn, &cx, srv.requestBodyLimit(http_body.limit)) catch {
        const err = openai.errorBody(a, &cx, "messages") catch return;
        return routes.sendValue(conn, a, cx.status(), openai.wrapError(a, err) catch return);
    };
    const translated = chatBody(a, srv.config.served_name, @intCast(srv.info.context_window), raw, &cx) catch {
        const err = openai.errorBody(a, &cx, "messages") catch return;
        return routes.sendValue(conn, a, cx.status(), openai.wrapError(a, err) catch return);
    };
    // A refusal keeps its status: plan decides it before the 200 head; the request line is written once in runNamed.
    var pre: Cx = .{ .a = a, .skip_request_log = true };
    _ = openai.plan(srv, &pre, true, translated, null, true) catch {
        const err = openai.errorBody(a, &pre, "messages") catch return;
        return routes.sendValue(conn, a, pre.status(), openai.wrapError(a, err) catch return);
    };
    const streaming = if (raw.get("stream")) |v| v.truthy() else false;
    var wire: Wire = .{
        .sink = .{ .ctx = conn, .write = writeConn },
        .a = a,
        .model = srv.config.served_name,
        .created = std.Io.Clock.real.now(srv.io).toSeconds(),
        .streaming = streaming,
        .generate = is_generate,
    };
    conn.startResponse(200, null) catch return;
    conn.addHeader("Content-Type", "application/x-ndjson") catch return;
    conn.addHeader("Connection", "close") catch return;
    conn.finish("") catch return;
    openai.runNamed(srv, a, wire.out(), .{ .conn = conn }, true, translated, null, true, false, false);
}

pub fn embed(srv: *Server, conn: *Conn, a: Allocator) void {
    var cx: Cx = .{ .a = a };
    const raw = http_body.readJson(conn, &cx) catch {
        const err = openai.errorBody(a, &cx, "input") catch return;
        return routes.sendValue(conn, a, cx.status(), openai.wrapError(a, err) catch return);
    };
    const Gone = struct {
        c: *Conn,
        pub fn check(g: @This()) bool {
            return g.c.peerGone();
        }
    };
    const value = embeddings.reply(srv, &cx, raw, Gone{ .c = conn }) catch {
        const err = openai.errorBody(a, &cx, "input") catch return;
        return routes.sendValue(conn, a, cx.status(), openai.wrapError(a, err) catch return);
    };
    const out = json.newObject(a) catch return;
    out.put(a, "model", .{ .string = srv.config.served_name }) catch return;
    const source = if (value == .object) value.get("data") else null;
    const rows: []const Value = if (source != null and source.? == .array) source.?.array else &.{};
    const list = a.alloc(Value, rows.len) catch return;
    for (rows, list) |item, *slot| slot.* = if (item == .object) item.get("embedding") orelse Value{ .array = &.{} } else .{ .array = &.{} };
    out.put(a, "embeddings", .{ .array = list }) catch return;
    if (value == .object) if (value.get("usage")) |u| if (u == .object) if (u.get("prompt_tokens")) |v|
        out.put(a, "prompt_eval_count", v) catch return;
    return routes.sendValue(conn, a, 200, .{ .object = out });
}

pub fn tags(srv: *Server, conn: *Conn, a: Allocator) void {
    const model_switch = @import("model_switch.zig");
    _ = model_switch.lockRead(srv);
    const built = tagsBody(srv, a);
    model_switch.unlockRead(srv);
    const o = built catch return;
    routes.sendValue(conn, a, 200, o);
}

fn tagsBody(srv: *Server, a: Allocator) !Value {
    const model_switch = @import("model_switch.zig");
    const ids = if (srv.switch_state) |sw| model_switch.modelIds(sw) else srv.config.model_ids;
    const list = try a.alloc(Value, ids.len);
    for (ids, list) |id, *slot| {
        const model = try json.newObject(a);
        try model.put(a, "name", .{ .string = id });
        try model.put(a, "model", .{ .string = id });
        slot.* = .{ .object = model };
    }
    const o = try json.newObject(a);
    try o.put(a, "models", .{ .array = list });
    return .{ .object = o };
}

pub fn show(srv: *Server, conn: *Conn, a: Allocator) void {
    // show is reached by GET and POST: only a POST's body is unread at this point
    if (std.mem.eql(u8, conn.method, "POST")) _ = http_body.read(conn, a, http_body.limit) catch {};
    const o = json.newObject(a) catch return;
    o.put(a, "modelfile", .{ .string = "" }) catch return;
    o.put(a, "parameters", .{ .string = "" }) catch return;
    o.put(a, "template", .{ .string = srv.text.templateSource() }) catch return;
    o.put(a, "details", .{ .object = json.newObject(a) catch return }) catch return;
    routes.sendValue(conn, a, 200, .{ .object = o });
}

pub fn ps(srv: *Server, conn: *Conn, a: Allocator) void {
    const model_switch = @import("model_switch.zig");
    _ = model_switch.lockRead(srv);
    const built = psBody(srv, a);
    model_switch.unlockRead(srv);
    const o = built catch return;
    routes.sendValue(conn, a, 200, o);
}

fn psBody(srv: *Server, a: Allocator) !Value {
    const model_switch = @import("model_switch.zig");
    // between models nothing is loaded: the listing is empty, as /v1/models is
    const name = if (srv.switch_state) |sw| blk: {
        if (model_switch.switching(sw)) break :blk null;
        break :blk if (sw.gen) |g| g.name else srv.config.served_name;
    } else srv.config.served_name;
    const o = try json.newObject(a);
    const list = try a.alloc(Value, if (name == null) 0 else 1);
    if (name) |served| {
        const model = try json.newObject(a);
        try model.put(a, "name", .{ .string = served });
        try model.put(a, "model", .{ .string = served });
        list[0] = .{ .object = model };
    }
    try o.put(a, "models", .{ .array = list });
    return .{ .object = o };
}

pub fn version(srv: *const Server, conn: *Conn, a: Allocator) void {
    const o = json.newObject(a) catch return;
    o.put(a, "version", .{ .string = srv.config.identity.version }) catch return;
    routes.sendValue(conn, a, 200, .{ .object = o });
}

/// Translates legacy Ollama `/api/embeddings` (`prompt` -> `input`), refusing unknown fields by name.
pub fn legacyEmbedBody(a: Allocator, raw: Value, cx: *Cx) errors.Refused!Value {
    if (raw != .object) return cx.refuse("request body must be an object");
    var it = raw.object.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        if (!std.mem.eql(u8, key, "model") and !std.mem.eql(u8, key, "prompt")) {
            return cx.refuse(std.fmt.allocPrint(cx.a, "field {s} is not supported by this engine", .{key}) catch return error.OutOfMemory);
        }
    }
    const prompt = raw.get("prompt") orelse return cx.refuse("prompt is required for /api/embeddings");
    if (prompt != .string) return cx.refuse("prompt must be a string");
    const out = try json.newObject(a);
    if (raw.get("model")) |m| {
        if (m != .string) return cx.refuse("model must be a string");
        try out.put(a, "model", m);
    }
    try out.put(a, "input", prompt);
    return .{ .object = out };
}

fn sendOllamaError(conn: *Conn, a: Allocator, status: u16, cx: *const Cx) void {
    const raw_msg = if (cx.message.len > 0) cx.message else "the request failed";
    const shown = if (output.active()) output.lineMessage(status, null) else raw_msg;
    const o = json.newObject(a) catch return;
    o.put(a, "error", .{ .string = shown }) catch return;
    routes.sendValue(conn, a, status, .{ .object = o });
}

/// Legacy Ollama `POST /api/embeddings` returning `{"embedding": [...]}` with Ollama-shaped errors.
pub fn embeddingsLegacy(srv: *Server, conn: *Conn, a: Allocator) void {
    var cx: Cx = .{ .a = a };
    const raw = http_body.readJson(conn, &cx) catch return sendOllamaError(conn, a, cx.status(), &cx);
    const req = legacyEmbedBody(a, raw, &cx) catch return sendOllamaError(conn, a, cx.status(), &cx);
    const Gone = struct {
        c: *Conn,
        pub fn check(g: @This()) bool {
            return g.c.peerGone();
        }
    };
    const value = embeddings.reply(srv, &cx, req, Gone{ .c = conn }) catch return sendOllamaError(conn, a, cx.status(), &cx);
    const out = json.newObject(a) catch return;
    const source = if (value == .object) value.get("data") else null;
    const rows: []const Value = if (source != null and source.? == .array) source.?.array else &.{};
    const vec = if (rows.len > 0 and rows[0] == .object) rows[0].get("embedding") orelse Value{ .array = &.{} } else Value{ .array = &.{} };
    out.put(a, "embedding", vec) catch return;
    return routes.sendValue(conn, a, 200, .{ .object = out });
}
