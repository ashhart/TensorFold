//! /v1/imprint: how much of a conversation the server resumes and from where, a disk read into RAM now, and forgetting.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const http_conn = @import("http_conn.zig");
const http_body = @import("http_body.zig");
const routes = @import("routes.zig");
const openai = @import("openai.zig");
const chat = @import("chat.zig");
const log = @import("log.zig");
const Server = @import("server.zig").Server;
const Conn = http_conn.Conn;
const Value = json.Value;
const Allocator = std.mem.Allocator;
const Ask = api.ImprintAsk;

/// An answer comes from the engine thread between rounds; a long prompt pass can hold it this long.
const wait_ms = 10 * 60 * 1000;

const Never = struct {
    pub fn check(_: Never) bool {
        return false;
    }
};

/// POST /v1/imprint/resume and /v1/imprint/load: a chat body rendered as its request would be, asked of the engine.
pub fn post(srv: *Server, conn: *Conn, a: Allocator, op: api.ImprintOp) void {
    if (!srv.config.saved_conversations) {
        _ = http_body.read(conn, a, http_body.limit) catch {}; // dropped, so it cannot reach the next request
        return off(conn, a);
    }
    var cx: errors.Cx = .{ .a = a };
    const body = http_body.readJsonMax(conn, &cx, srv.requestBodyLimit(http_body.limit)) catch return refuse(conn, a, &cx);
    if (op == .forget_one) {
        if (@import("imprint_prefix.zig").request(srv, conn, &cx, body) catch return refuse(conn, a, &cx)) |r| {
            const ask = make(srv, op, r) catch return conn.sendError(a, 500, "out of memory", null) catch {};
            return answer(srv, conn, a, ask);
        }
    }
    var input = openai.chatInput(srv, &cx, body) catch return refuse(conn, a, &cx);
    input.cache_salt = @import("cache_salt.zig").ofRequest(srv, input.cache_salt, conn.key_digest); // match turn
    const p = chat.prepare(srv, &cx, input, Never{}) catch return refuse(conn, a, &cx);
    defer srv.release(p.preparing, p.request);
    const ask = make(srv, op, p.request) catch return conn.sendError(a, 500, "out of memory", null) catch {};
    answer(srv, conn, a, ask);
}

/// DELETE /v1/imprint: this model's conversation states on disk forgotten (RAM keeps what it holds).
pub fn forget(srv: *Server, conn: *Conn, a: Allocator) void {
    if (!srv.config.saved_conversations) return off(conn, a);
    const ask = make(srv, .forget, .{ .prompt = &.{}, .max_tokens = 0 }) catch return conn.sendError(a, 500, "out of memory", null) catch {};
    answer(srv, conn, a, ask);
}

/// Server-owned question; selective forgetting shares ownership with the engine across a timeout.
fn make(srv: *Server, op: api.ImprintOp, r: api.Request) !*Ask {
    const ask = try srv.gpa.create(Ask);
    ask.* = .{ .op = op, .salt = r.cacheSalt(), .owner = if (op == .forget_one) srv.gpa else null };
    errdefer free(srv, ask);
    ask.prompt = try srv.gpa.dupe(u32, askKey(r));
    ask.raw_prompt = try srv.gpa.dupe(u32, r.prompt);
    ask.starts = try srv.gpa.dupe(u32, r.chunks);
    ask.message_starts = try srv.gpa.dupe(u32, r.message_starts);
    ask.spans = try srv.gpa.dupe([2]u32, r.decode_spans);
    const prompt_len: u32 = @intCast(r.prompt.len);
    var image_count: usize = 0;
    for (r.images) |image| image_count += @intFromBool(image.at < prompt_len);
    const images = try srv.gpa.alloc(api.prompt_radix.Identity, image_count);
    var image_index: usize = 0;
    for (r.images) |image| {
        if (image.at >= prompt_len) continue;
        images[image_index] = .{ .at = image.at, .tokens = image.tokens, .gh = image.gh, .gw = image.gw, .hash = image.hash };
        image_index += 1;
    }
    ask.images = images;
    ask.prompt_only = r.promptOnly();
    ask.prompt_logprobs = r.prompt_logprobs != null;
    ask.has_audio = r.audios.len != 0;
    ask.untaught = r.untaught;
    ask.memory_modified = r.memory_query.len != 0;
    ask.scope = r.scope;
    ask.keep_seconds = r.keep_s;
    return ask;
}

/// What an ask looks up: a salted request's key (its salt's states only), else its tokens as before.
pub fn askKey(r: api.Request) []const u32 {
    return if (r.salted) r.cacheKey() else r.prompt;
}

fn free(srv: *Server, ask: *Ask) void {
    if (ask.owner != null) return ask.releaseOwned();
    srv.gpa.free(ask.prompt);
    srv.gpa.free(ask.raw_prompt);
    srv.gpa.free(ask.starts);
    srv.gpa.free(ask.message_starts);
    srv.gpa.free(ask.spans);
    srv.gpa.free(ask.images);
    srv.gpa.destroy(ask);
}

fn answer(srv: *Server, conn: *Conn, a: Allocator, ask: *Ask) void {
    const managed = ask.op == .forget_one;
    ask.retainOwned();
    if (!srv.engine.imprintAsk(ask)) {
        ask.releaseOwned();
        free(srv, ask);
        return conn.sendError(a, 501, "this engine keeps no prompt states it can report on", null) catch {};
    }
    defer if (managed) free(srv, ask);
    if (!ask.wait(srv.io, wait_ms)) {
        if (managed) _ = ask.withdraw();
        log.line("imprint: the engine did not answer in {d} s", .{wait_ms / 1000});
        return conn.sendError(a, 503, "the engine did not answer in time", null) catch {};
    }
    defer if (!managed) free(srv, ask);
    if (ask.op == .forget_one and ask.failed != null)
        return conn.sendError(a, if (ask.failed.? == error.PageDiskUnsupported) 501 else if (ask.failed.? == error.PrefixIdentityUnsupported) 400 else 500, "could not forget the saved conversation", null) catch {};
    const out = reply(a, ask) catch return conn.sendError(a, 500, "out of memory", null) catch {};
    routes.sendValue(conn, a, 200, out);
}

/// The answer as JSON: where the next request would resume, and what a load or a forget did.
fn reply(a: Allocator, ask: *const Ask) !Value {
    const o = try json.newObject(a);
    const x = ask.out;
    try o.put(a, "object", .{ .string = switch (ask.op) {
        .where => "imprint.resume",
        .load => "imprint.load",
        .forget, .forget_one, .park_one => "imprint.forget",
        .flush => "prompt_cache.flush",
        .touch => "prompt_cache.touch",
        .scope_open, .scope_drop, .export_state, .import_state => "imprint.handover",
    } });
    try o.put(a, "disk", .{ .bool = ask.disk });
    if (ask.op == .forget_one) {
        try o.put(a, "states", try json.intValue(a, ask.dropped));
        try o.put(a, "ram_bytes", try json.intValue(a, ask.ram_freed));
        try o.put(a, "disk_states", try json.intValue(a, ask.disk_dropped));
        try o.put(a, "freed_bytes", try json.intValue(a, ask.freed));
        return .{ .object = o };
    }
    if (ask.op == .forget) {
        try o.put(a, "freed_bytes", try json.intValue(a, ask.freed));
        return .{ .object = o };
    }
    try o.put(a, "tokens", try json.intValue(a, x.tokens));
    try o.put(a, "resume_from", .{ .string = @tagName(x.from) });
    try o.put(a, "ram_tokens", try json.intValue(a, x.ram));
    try o.put(a, "disk_tokens", try json.intValue(a, x.disk));
    try o.put(a, "disk_bytes", try json.intValue(a, x.disk_bytes));
    try o.put(a, "wait_seconds", .{ .float = x.seconds });
    if (ask.op == .load) {
        try o.put(a, "loaded_tokens", try json.intValue(a, ask.loaded));
        try o.put(a, "load_seconds", .{ .float = ask.load_seconds });
    }
    return .{ .object = o };
}

/// Without a conversation store each route names both disk-cache spellings, rather than answer for an unopened store.
fn off(conn: *Conn, a: Allocator) void {
    const message = "saved conversations are off: start the server with --prompt-cache-disk DIR (or --learn-conversations)";
    const quoted = json.quote(a, message, .{}) catch return;
    conn.sendJson(404, std.fmt.allocPrint(a, "{{\"error\": {{\"message\": {s}}}}}", .{quoted}) catch return);
}

fn refuse(conn: *Conn, a: Allocator, cx: *const errors.Cx) void {
    const body = openai.errorBody(a, cx, "messages") catch return;
    routes.sendValue(conn, a, cx.status(), openai.wrapError(a, body) catch return);
}

fn ownedAskAllocation(gpa: Allocator) !void {
    var srv: Server = undefined;
    srv.gpa = gpa;
    const ask = try make(&srv, .forget_one, .{ .prompt = &.{ 1, 2, 3 }, .max_tokens = 0, .chunks = &.{1}, .message_starts = &.{1}, .decode_spans = &.{.{ 1, 2 }} });
    free(&srv, ask);
}

test "imprint forget: every owned ask allocation failure releases its partial token copies" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, ownedAskAllocation, .{});
}
