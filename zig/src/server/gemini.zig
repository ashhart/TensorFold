//! Native Gemini v1beta HTTP surface over TensorFold's chat engine: models, generateContent, streamGenerateContent.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const http_body = @import("http_body.zig");
const openai = @import("openai.zig");
const query = @import("query.zig");
const routes = @import("routes.zig");
const sse = @import("sse.zig");
const model_switch = @import("model_switch.zig");
const model_switch_install = @import("model_switch_install.zig");
const request_limits = @import("request_limits.zig");
const output = @import("confidential_output.zig");
const gemini_route = @import("gemini_route.zig");
const translate_mod = @import("gemini_translate.zig");
const response_mod = @import("gemini_response.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;

/// Builds a single Gemini Model resource object for a served model id.
pub fn modelObject(a: Allocator, id: []const u8, info: api.Info, default_max_tokens: i64) Allocator.Error!Value {
    const m = try json.newObject(a);
    try m.put(a, "name", .{ .string = try std.fmt.allocPrint(a, "models/{s}", .{id}) });
    try m.put(a, "baseModelId", .{ .string = id });
    try m.put(a, "version", .{ .string = "1.0" });
    try m.put(a, "displayName", .{ .string = id });
    try m.put(a, "description", .{ .string = "TensorFold served model" });
    const window = info.reported_context_window orelse info.context_window;
    if (window > 0) {
        try m.put(a, "inputTokenLimit", try json.intValue(a, window));
        const out_limit = request_limits.Limits.of(info, default_max_tokens, false).outputTokens() orelse window;
        try m.put(a, "outputTokenLimit", try json.intValue(a, out_limit));
    } else if (default_max_tokens > 0) {
        try m.put(a, "outputTokenLimit", try json.intValue(a, default_max_tokens));
    }
    const methods = try a.alloc(Value, 2);
    methods[0] = .{ .string = "generateContent" };
    methods[1] = .{ .string = "streamGenerateContent" };
    try m.put(a, "supportedGenerationMethods", .{ .array = methods });
    return .{ .object = m };
}

/// GET /v1beta/models
pub fn models(srv: *Server, conn: *Conn, a: Allocator) void {
    _ = model_switch.lockRead(srv);
    const owned = if (srv.switch_state != null and srv.switch_sched != null)
        (srv.switch_sched.?.listModelIds(a) catch {
            model_switch.unlockRead(srv);
            return;
        })
    else
        null;
    defer if (owned) |list| {
        for (list) |s| a.free(s);
        a.free(list);
    };
    const built = modelsBody(srv, a, owned);
    model_switch.unlockRead(srv);
    const body = built catch return;
    routes.sendValue(conn, a, 200, body);
}

fn modelsBody(srv: *Server, a: Allocator, owned_ids: ?[]const []const u8) Allocator.Error!Value {
    const ids: []const []const u8 = if (owned_ids) |list|
        list
    else if (srv.switch_state) |sw|
        model_switch.modelIds(sw)
    else
        srv.config.model_ids;
    const info = if (srv.idle_manager) |m| m.readInfo(srv) else srv.info;
    const list = try a.alloc(Value, ids.len);
    for (ids, list) |id, *slot| slot.* = try modelObject(a, id, info, srv.config.default_max_tokens);
    const o = try json.newObject(a);
    try o.put(a, "models", .{ .array = list });
    return .{ .object = o };
}

/// GET /v1beta/models/{model}
pub fn model(srv: *Server, conn: *Conn, a: Allocator, route: []const u8) void {
    const id = switch (gemini_route.parseLookup(a, route) catch return) {
        .none => return gemini_route.sendError(conn, a, 404, "model not found"),
        .invalid => |msg| return gemini_route.sendError(conn, a, 400, msg),
        .ok => |decoded| decoded,
    };
    _ = model_switch.lockRead(srv);
    const built = modelLookupBody(srv, a, id);
    model_switch.unlockRead(srv);
    const result = built catch return;
    routes.sendValue(conn, a, result.code, result.value);
}

const LookupReply = struct { code: u16, value: Value };

fn modelLookupBody(srv: *Server, a: Allocator, id: []const u8) Allocator.Error!LookupReply {
    if (srv.switch_state) |sw| if (model_switch.switching(sw)) {
        const msg = if (model_switch_install.healthy(sw)) "model switch in progress; retry shortly" else "model unavailable";
        return .{ .code = 503, .value = try gemini_route.errorValue(a, 503, msg) };
    };
    const info = if (srv.idle_manager) |m| m.readInfo(srv) else srv.info;
    for (srv.config.model_ids) |known| {
        if (std.mem.eql(u8, known, id))
            return .{ .code = 200, .value = try modelObject(a, known, info, srv.config.default_max_tokens) };
    }
    const msg = try std.fmt.allocPrint(a, "models/{s} is not found", .{id});
    return .{ .code = 404, .value = try gemini_route.errorValue(a, 404, msg) };
}

/// POST /v1beta/models/{model}:generateContent and :streamGenerateContent
pub fn post(srv: *Server, conn: *Conn, a: Allocator, parsed: gemini_route.ParsedPost) void {
    const is_stream = parsed.action == .stream_generate_content;
    var wire_format: response_mod.WireFormat = .json_array;
    if (is_stream) {
        const alt = query.get(a, conn.path, "alt") catch |e| {
            _ = http_body.read(conn, a, http_body.limit) catch {};
            const msg = if (e == error.Repeated) "duplicate alt query parameter" else "malformed alt query parameter";
            return gemini_route.sendError(conn, a, 400, msg);
        };
        if (alt) |v| {
            if (std.mem.eql(u8, v, "sse")) {
                wire_format = .sse;
            } else if (std.mem.eql(u8, v, "json")) {
                wire_format = .json_array;
            } else {
                _ = http_body.read(conn, a, http_body.limit) catch {};
                return gemini_route.sendError(conn, a, 400, "unsupported alt query parameter; expected sse or json");
            }
        }
    }

    const raw = switch (http_body.read(conn, a, srv.requestBodyLimit(http_body.limit)) catch return) {
        .ok => |b| b,
        .refused => |m| return gemini_route.sendError(conn, a, 400, m),
    };
    const body = switch (json.parse(a, if (raw.len == 0) "{}" else raw) catch return) {
        .ok => |v| v,
        .err => |m| return gemini_route.sendError(conn, a, 400, m),
    };
    var cx: Cx = .{ .a = a };
    const translated = translate_mod.translate(&cx, body, parsed.model, is_stream) catch
        return gemini_route.sendError(conn, a, cx.status(), cx.message);

    const served_model = openai.replyModel(srv, translated.chat);
    var wire: Wire = .{
        .conn = conn,
        .writer = .{
            .sink = .{ .ctx = conn, .write = writeConn },
            .a = a,
            .model = served_model,
            .format = wire_format,
        },
    };
    openai.runNamed(srv, a, wire.out(), .{ .conn = conn }, true, translated.chat, translated.format_name, translated.thinking_sent, false, false);
    if (wire.opened or wire.status == null or conn.broken) return;
    if (wire.status.? != 200) {
        const msg = extractPayloadError(wire.payload);
        return gemini_route.sendError(conn, a, wire.status.?, msg);
    }
    var problem: ?[]const u8 = null;
    const whole = response_mod.completion(a, served_model, wire.payload, &problem) catch |e| {
        const msg = std.fmt.allocPrint(a, "invalid model response: {s}", .{problem orelse @errorName(e)}) catch return;
        return gemini_route.sendError(conn, a, 500, msg);
    };
    routes.sendValue(conn, a, 200, whole);
}

fn extractPayloadError(payload: Value) []const u8 {
    if (payload != .object) return "request failed";
    const err = payload.get("error") orelse return "request failed";
    return if (err == .object) (err.strField("message") orelse "request failed") else (err.str() orelse "request failed");
}

fn writeConn(ctx: *anyopaque, bytes: []const u8) error{Closed}!void {
    const conn: *Conn = @ptrCast(@alignCast(ctx));
    return conn.writeAll(bytes);
}

const Wire = struct {
    conn: *Conn,
    writer: response_mod.StreamWriter,
    opened: bool = false,
    status: ?u16 = null,
    payload: Value = .null,

    fn out(w: *Wire) openai.Out {
        return .{ .ctx = w, .vt = &.{ .open = open, .event = event, .reply = whole, .keepalive = ping } };
    }

    fn open(ctx: *anyopaque, prompt_len: usize) error{Closed}!void {
        const w: *Wire = @ptrCast(@alignCast(ctx));
        w.opened = true;
        w.writer.prompt_len = prompt_len;
        switch (w.writer.format) {
            .sse => try sse.open(w.conn),
            .json_array => {
                w.conn.startResponse(200, null) catch return error.Closed;
                w.conn.addHeader("Content-Type", "application/json") catch return error.Closed;
                w.conn.addHeader("Connection", "close") catch return error.Closed;
                try w.conn.finish("");
            },
        }
    }

    fn event(ctx: *anyopaque, payload: ?Value) error{Closed}!void {
        const w: *Wire = @ptrCast(@alignCast(ctx));
        if (payload) |p| if (output.active() and p == .object and p.has("error")) {
            var buf: [32]u8 = undefined;
            const fixed = output.event(w.writer.a, p, output.requestId(w.conn, &buf)) catch return error.Closed;
            return w.writer.feedEvent(fixed);
        };
        return w.writer.feedEvent(payload);
    }

    fn whole(ctx: *anyopaque, status: u16, payload: Value) void {
        const w: *Wire = @ptrCast(@alignCast(ctx));
        w.status = status;
        w.payload = payload;
    }

    fn ping(ctx: *anyopaque) error{Closed}!void {
        const w: *Wire = @ptrCast(@alignCast(ctx));
        return w.writer.keepalive();
    }
};
