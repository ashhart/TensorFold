//! POST /v1/prefill: opt-in prefill-ahead warming of the prompt cache without generating tokens.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const fields = @import("fields.zig");
const http_body = @import("http_body.zig");
const routes = @import("routes.zig");
const openai = @import("openai.zig");
const chat = @import("chat.zig");
const ids = @import("ids.zig");
const cache_salt = @import("cache_salt.zig");
const cache_handle = @import("cache_handle.zig");
const log = @import("log.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Cx = errors.Cx;
const Value = json.Value;
const Allocator = std.mem.Allocator;

pub const path = "/v1/prefill";

pub fn route(p: []const u8) bool {
    return std.mem.eql(u8, p, path);
}

/// Request cache salt matching chat: keep_seconds keeps non-zero salt, else follows --cache-salt-per-key.
pub fn resolveSalt(srv: *const Server, raw_salt: u64, keep_seconds: u32, key_digest: ?[32]u8) u64 {
    return cache_salt.resolve(srv, raw_salt, keep_seconds, key_digest);
}

fn sendCoded(conn: *Conn, a: Allocator, status: u16, kind: []const u8, code: []const u8, message: []const u8) void {
    const payload = routes.errorValue(a, message, kind, code) catch return;
    routes.sendValue(conn, a, status, payload);
}

fn sendCx(conn: *Conn, a: Allocator, cx: *const Cx, param: ?[]const u8) void {
    const err = openai.errorBody(a, cx, param) catch return;
    routes.sendValue(conn, a, openai.failStatus(cx), openai.wrapError(a, err) catch return);
}

fn validateZeroMax(body: Value, field_name: []const u8) ?[]const u8 {
    const v = body.get(field_name) orelse return null;
    switch (v) {
        .null => return null,
        .int => {
            const n = v.int64() orelse return "POST /v1/prefill warms the prompt cache without generating tokens; omit max_tokens or set max_tokens: 0";
            if (n != 0) return "POST /v1/prefill warms the prompt cache without generating tokens; omit max_tokens or set max_tokens: 0";
            return null;
        },
        else => return "POST /v1/prefill warms the prompt cache without generating tokens; omit max_tokens or set max_tokens: 0",
    }
}

fn checkPinning(srv: *const Server, conn: *Conn, a: Allocator) bool {
    if (!srv.info.prompt_cache) {
        sendCoded(conn, a, 501, "invalid_request_error", "prompt_cache_unsupported", "prompt cache is not enabled on this engine; prefill-ahead requires an active prompt cache");
        return false;
    }
    if (!srv.info.warm_turns) {
        sendCoded(conn, a, 501, "invalid_request_error", "prefill_pinning_unsupported", "this engine cannot pin prompt-only prefill states without generating tokens");
        return false;
    }
    if (conn.key_digest != null and srv.config.cache_salt_per_key and !srv.info.cache_salt) {
        sendCoded(conn, a, 501, "invalid_request_error", "cache_namespace_unsupported", "per-key cache namespace isolation requires a backend with cache_salt support");
        return false;
    }
    return true;
}

/// POST /v1/prefill: renders, tokenizes, resolves cache salt, and warms the prompt cache with max_tokens=0.
pub fn post(srv: *Server, conn: *Conn, a: Allocator) void {
    var cx: Cx = .{ .a = a };
    const body = http_body.readJsonMax(conn, &cx, srv.requestBodyLimit(@import("audio.zig").bodyLimit(srv.info))) catch {
        return sendCx(conn, a, &cx, "messages");
    };
    if (body != .object) {
        return sendCoded(conn, a, 400, "invalid_request_error", "invalid_request_error", "body must be a JSON object with messages or prompt");
    }
    if (body.get("stream")) |s| if (s != .null and !(s == .bool and !s.bool)) {
        return sendCoded(conn, a, 400, "invalid_request_error", "invalid_request_error", "POST /v1/prefill does not stream tokens; omit stream or set stream: false");
    };
    if (validateZeroMax(body, "max_tokens") orelse validateZeroMax(body, "max_completion_tokens")) |msg| {
        return sendCoded(conn, a, 400, "invalid_request_error", "invalid_request_error", msg);
    }
    fields.singleChoice(&cx, body) catch return sendCx(conn, a, &cx, "n");

    const has_messages = if (body.get("messages")) |m| m != .null else false;
    const has_prompt = if (body.get("prompt")) |p| p != .null else false;
    if (has_messages == has_prompt) {
        return sendCoded(conn, a, 400, "invalid_request_error", "invalid_request_error", "POST /v1/prefill requires either messages or prompt, not both");
    }
    if (!checkPinning(srv, conn, a)) return;

    const is_chat = has_messages;
    const param: []const u8 = if (is_chat) "messages" else "prompt";
    const id = ids.make(a, "prefill-", 32) catch return conn.sendError(a, 500, "out of memory", null) catch {};
    conn.id = id;
    cx.request_id = id;
    cx.skip_request_log = true;

    var p = openai.plan(srv, &cx, is_chat, body, null, true) catch |e| {
        if (e == error.OutOfMemory) return conn.sendError(a, 500, "out of memory", null) catch {};
        log.refusedLine(id, cx.message);
        return sendCx(conn, a, &cx, param);
    };
    if (p.prompts.len > 1) {
        return sendCoded(conn, a, 400, "invalid_request_error", "invalid_request_error", "POST /v1/prefill accepts a single prompt, not a list");
    }
    p.input.id = id;
    p.input.max_tokens = null;
    p.input.cache_salt = resolveSalt(srv, p.input.cache_salt, p.input.keep_seconds, conn.key_digest);

    const gone: openai.Gone = .{ .conn = conn };
    var prepared = chat.prepare(srv, &cx, p.input, gone) catch |e| switch (e) {
        error.Cancelled => return,
        error.OutOfMemory => return conn.sendError(a, 500, "out of memory", null) catch {},
        error.Failed => return conn.sendError(a, 500, "prefill failed", null) catch {},
        error.Refused => {
            if (cx.kind == .other) cx.kind = .server;
            log.refusedLine(id, cx.message);
            return sendCx(conn, a, &cx, param);
        },
    };
    // Strictly prefill-only foreground pass: zero generated tokens, never background-yielded, no drafts/logprobs.
    prepared.request.background = false;
    prepared.request.max_tokens = 0;
    prepared.request.drafts = false;
    prepared.request.sampling = null;
    prepared.request.logprobs = null;
    prepared.request.prompt_logprobs = null;

    const rep = chat.generate(srv, &cx, prepared, null, gone) catch |e| switch (e) {
        error.Cancelled => {
            if (gone.check()) return;
            return sendCoded(conn, a, 501, "invalid_request_error", "prefill_not_retained", "this prompt could not be retained in the prompt cache");
        },
        error.OutOfMemory => return conn.sendError(a, 500, "out of memory", null) catch {},
        error.Failed => return conn.sendError(a, 500, "prefill failed", null) catch {},
        error.Refused => {
            if (cx.kind == .other) cx.kind = .server;
            return sendCx(conn, a, &cx, param);
        },
    };
    if (std.mem.eql(u8, rep.finish_reason, "cancelled")) {
        if (gone.check()) return;
        return sendCoded(conn, a, 501, "invalid_request_error", "prefill_not_retained", "this prompt could not be retained in the prompt cache");
    }

    const reply = buildReply(srv, conn, a, id, p.named, &rep) catch return conn.sendError(a, 500, "out of memory", null) catch {};
    routes.sendValue(conn, a, 200, reply);
}

fn buildReply(srv: *const Server, conn: *const Conn, a: Allocator, id: []const u8, model: []const u8, rep: *const chat.Reply) Allocator.Error!Value {
    const o = try json.newObject(a);
    try o.put(a, "id", .{ .string = id });
    try o.put(a, "object", .{ .string = "prefill" });
    try o.put(a, "created", try json.intValue(a, std.Io.Clock.real.now(srv.io).toSeconds()));
    try o.put(a, "model", .{ .string = model });
    try o.put(a, "prompt_tokens", try json.intValue(a, rep.prompt_tokens));
    const cached = @min(rep.cached_tokens, rep.prompt_tokens);
    try o.put(a, "cached_tokens", try json.intValue(a, cached));
    try o.put(a, "prefilled_tokens", try json.intValue(a, rep.prompt_tokens - cached));
    if (rep.cache_ticket) |ticket| {
        const handle = try cache_handle.encode(a, &srv.cache_handle_key, conn.key_digest, ticket);
        try o.put(a, "cache_handle", .{ .string = handle });
    }
    return .{ .object = o };
}

test {
    _ = @import("prefill_route_test.zig");
}
