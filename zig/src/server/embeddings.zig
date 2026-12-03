//! Embedding requests use the model worker and keep caller-owned vectors alive through terminal completion.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const images = @import("images.zig");
const request = @import("embedding_request.zig");
const response = @import("embedding_response.zig");
const openai = @import("openai.zig");
const http_body = @import("http_body.zig");
const wait = @import("wait_reason.zig");
const refusals = @import("refusals.zig");
const Conn = @import("http_conn.zig").Conn;
const Server = @import("server.zig").Server;
pub const Failure = errors.Refused || error{Cancelled};

pub fn reply(srv: *Server, cx: *errors.Cx, body: json.Value, gone: anytype) Failure!json.Value {
    const cap = srv.info.embeddings orelse return cx.refuse("this model does not produce embeddings");
    if (srv.info.capability(.text_generation)) return cx.fail(.server, "invalid embedding model capabilities", .{});
    if (body.field("model")) |model| {
        if (model != .string) return cx.refuse("model must be a string");
        var found = false;
        for (srv.config.model_ids) |id| found = found or std.mem.eql(u8, id, model.string);
        if (!found) return cx.refuse("model is not served here");
    }
    const fetch = if (srv.info.embedding_media != null and srv.config.vision_urls) images.Fetch.network(srv.io) else null;
    // Reuse vision fetch and size limits: 10 MB per image, 20 MB request total, https://-only + data: pre-decode cap.
    const media_limits: request.MediaLimits = if (srv.info.embedding_media) |m| .{ .max_images = m.max_images } else .{};
    const parsed = try request.parseWithMediaLimits(cx, srv.text, cap, srv.info.context_window, body, srv.info.embedding_media, fetch, media_limits);
    const n = if (parsed.count > 0) parsed.count else parsed.ends.len;
    const count = std.math.mul(usize, n, cap.dimensions) catch return cx.refuse("embedding output size overflows");
    const output = try cx.a.alloc(f32, count);
    @memset(output, std.math.nan(f32));
    const tokens_out = try cx.a.alloc(u32, n);
    @memset(tokens_out, response.unset_tokens);
    const ask: api.Request = .{
        .prompt = parsed.tokens,
        .max_tokens = 0,
        .drafts = false,
        .untaught = true,
        .embedding = .{
            .ends = parsed.ends,
            .items = parsed.items,
            .dimensions = cap.dimensions,
            .output = output,
            .tokens_out = tokens_out,
        },
    };
    const id = srv.next_id.fetchAdd(1, .monotonic);
    if (gone.check()) return error.Cancelled;
    const ended = @import("prompt_only_wait.zig").run(srv.engine, srv.io, id, &ask, gone) catch |err| return switch (err) {
        error.InvalidRequest, error.InvalidSpans => refusals.count(srv, .invalid_request, cx.refuse("the embedding request does not match the model")),
        error.Busy => refusals.count(srv, .engine_busy, cx.wait(wait.engine_busy, "the embedding engine is busy; retry shortly", .{})),
        error.Closed, error.Stale => refusals.count(srv, .engine_unavailable, cx.wait(wait.engine_unavailable, "the embedding engine is unavailable", .{})),
        error.MemoryPressure => refusals.count(srv, .memory_pressure, cx.wait(wait.memory_pressure, "{s}", .{api.pressure_message})),
    };
    switch (ended) {
        .cancelled => return error.Cancelled,
        .failed => return cx.fail(.server, "embedding inference failed", .{}),
        .done => {},
    }
    return response.encodeWithTokens(cx, srv.config.served_name, parsed, output, tokens_out);
}

pub fn post(srv: *Server, conn: *Conn, a: std.mem.Allocator) void {
    var cx: errors.Cx = .{ .a = a };
    const raw = http_body.readJson(conn, &cx) catch |err| {
        if (err == error.OutOfMemory) {
            cx.kind = .server;
            cx.message = "out of memory";
        }
        return refused(conn, &cx);
    };
    const Gone = struct {
        conn: *Conn,
        pub fn check(g: @This()) bool {
            return g.conn.peerGone();
        }
    };
    const value = reply(srv, &cx, raw, Gone{ .conn = conn }) catch |err| {
        if (err == error.Cancelled) {
            conn.close = true;
            return;
        }
        if (err == error.OutOfMemory) {
            cx.kind = .server;
            cx.message = "out of memory";
        }
        return refused(conn, &cx);
    };
    @import("routes.zig").sendValue(conn, a, 200, value);
}

fn refused(conn: *Conn, cx: *errors.Cx) void {
    const body = openai.errorBody(cx.a, cx, null) catch return;
    const wrapped = openai.wrapError(cx.a, body) catch return;
    @import("routes.zig").sendValue(conn, cx.a, cx.status(), wrapped);
}
