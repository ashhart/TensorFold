//! POST /v1/chat/completions/render: the prompt the chat route would prefill for the same body, none generated.
const std = @import("std");
const json = @import("json");
const http_body = @import("http_body.zig");
const openai = @import("openai.zig");
const prepare = @import("openai_prepare.zig").prepare;
const compact = @import("compact.zig");
const cortheon = @import("cortheon/cortheon.zig");
const routes = @import("routes.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Cx = @import("errors.zig").Cx;
const Value = json.Value;
const Allocator = std.mem.Allocator;

/// The route's paths: the chat collection's own `render`, with or without `/v1`.
pub fn route(path: []const u8) bool {
    return std.mem.eql(u8, path, "/v1/chat/completions/render") or std.mem.eql(u8, path, "/chat/completions/render");
}

/// The rendered prompt and its ids, or the refusal the chat route would send for the same body before its run.
pub fn post(srv: *Server, conn: *Conn, a: Allocator) void {
    var cx: Cx = .{ .a = a };
    const body = http_body.readJsonMax(conn, &cx, srv.requestBodyLimit(@import("audio.zig").bodyLimit(srv.info))) catch {
        const err = openai.errorBody(a, &cx, "messages") catch return;
        return routes.sendValue(conn, a, cx.status(), openai.wrapError(a, err) catch return);
    };
    switch (prepare(srv, a, .{ .conn = conn }, body, null, true, true)) {
        .cancelled => {},
        .refused => |x| {
            // a conversation past the window is compacted by the run, not refused
            if (x.kind == .context_length and compacts(srv)) return unrendered(conn, a, compaction);
            routes.sendValue(conn, a, x.status, x.payload);
        },
        .prepared => |p| {
            srv.release(p.preparing, p.request);
            if (compacts(srv) and p.input.messages == .array and compact.over(p.prompt_len, compact.wanted(srv, p.input), srv.info.context_window, srv.config.compact_at.?))
                return unrendered(conn, a, compaction);
            if (cortheon.engages(srv, a, body, true, &p.input)) return unrendered(conn, a, "--cortheon runs it as a Cortheon turn, whose prompt adds its program, tools and research");
            const reply = rendered(srv, a, body, p.request.prompt) catch return;
            routes.sendValue(conn, a, 200, reply);
        },
    }
}

/// The reply body: the ids decoded with their special tokens, the ids themselves and their count.
pub fn rendered(srv: *Server, a: Allocator, body: Value, ids: []const u32) Allocator.Error!Value {
    const o = try json.newObject(a);
    try o.put(a, "object", .{ .string = "chat.completion.render" });
    try o.put(a, "model", .{ .string = openai.replyModel(srv, body) });
    try o.put(a, "prompt", .{ .string = try srv.text.decode(a, ids) });
    const list = try a.alloc(Value, ids.len);
    for (ids, list) |id, *slot| slot.* = try json.intValue(a, id);
    try o.put(a, "prompt_token_ids", .{ .array = list });
    try o.put(a, "prompt_tokens", try json.intValue(a, ids.len));
    return .{ .object = o };
}

/// Whether --compact-at may rewrite a conversation before its run, as compact.prepare decides it.
fn compacts(srv: *const Server) bool {
    return srv.config.compact_at != null and srv.info.context_window > 0;
}

const compaction = "--compact-at compacts its conversation first, with a note the model writes";

/// A prompt the run itself rewrites, with text the model has not written yet, has no render before that run.
fn unrendered(conn: *Conn, a: Allocator, why: []const u8) void {
    const err = json.newObject(a) catch return;
    const message = std.fmt.allocPrint(a, "render cannot show this request's prompt: {s}", .{why}) catch return;
    err.put(a, "message", .{ .string = message }) catch return;
    err.put(a, "type", .{ .string = "invalid_request_error" }) catch return;
    err.put(a, "param", .null) catch return;
    err.put(a, "code", .null) catch return;
    const o = json.newObject(a) catch return;
    o.put(a, "error", .{ .object = err }) catch return;
    routes.sendValue(conn, a, 400, .{ .object = o });
}

test {
    _ = @import("chat_render_test.zig");
}
