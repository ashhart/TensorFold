//! #2349 routes: make and delete a scope, export and import its bundle; a chat's handover is checked before render.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const http_conn = @import("http_conn.zig");
const http_body = @import("http_body.zig");
const routes = @import("routes.zig");
const openai = @import("openai.zig");
const chat = @import("chat.zig");
const handover = @import("handover.zig");
const Server = @import("server.zig").Server;
const Conn = http_conn.Conn;
const Value = json.Value;
const Allocator = std.mem.Allocator;
const Ask = api.ImprintAsk;

const wait_ms = 10 * 60 * 1000;

pub const Route = enum { create, export_state, import_state };

pub fn postRoute(route: []const u8) ?Route {
    if (std.mem.eql(u8, route, "/v1/imprint/handover")) return .create;
    if (std.mem.eql(u8, route, "/v1/imprint/export")) return .export_state;
    if (std.mem.eql(u8, route, "/v1/imprint/import")) return .import_state;
    return null;
}

pub const delete_path = "/v1/imprint/handover";

const Never = struct {
    pub fn check(_: Never) bool {
        return false;
    }
};

fn nowNs(srv: *Server) i96 {
    return std.Io.Clock.real.now(srv.io).toNanoseconds();
}

/// A chat body's `handover` object: the scope its id and token reach, or the refusal (before anything is rendered).
pub fn scopeOf(srv: *Server, cx: *errors.Cx, v: Value) errors.Refused!u64 {
    if (!srv.config.handover) return 0;
    const pair = try parsePair(cx, v);
    return switch (srv.handovers.check(srv.io, pair.id, pair.token, nowNs(srv))) {
        .scope => |s| s,
        .refused => |r| cx.handover(r.status(), r.code(), "this handover's id and token reach no scope here"),
    };
}

const Pair = struct { id: handover.Id, token: handover.Token };

fn parsePair(cx: *errors.Cx, v: Value) errors.Refused!Pair {
    if (v != .object) return cx.refuse("handover must be an object with \"id\" and \"token\"");
    const id_v = v.get("id") orelse return cx.refuse("handover.id is required");
    const token_v = v.get("token") orelse return cx.refuse("handover.token is required");
    if (id_v != .string or token_v != .string) return cx.refuse("handover.id and handover.token must be strings");
    const id = handover.parseHex(handover.Id, id_v.string) orelse return cx.refuse("handover.id must be 32 hex digits");
    const token = handover.parseHex(handover.Token, token_v.string) orelse return cx.refuse("handover.token must be 64 hex digits");
    return .{ .id = id, .token = token };
}

/// POST /v1/imprint/handover and /v1/imprint/export and /v1/imprint/import.
pub fn post(srv: *Server, conn: *Conn, a: Allocator, route: Route) void {
    if (!srv.config.handover) {
        _ = http_body.read(conn, a, http_body.limit) catch {};
        return refuse(conn, a, 404, "handover_unsupported", "handover is off: start the server with --handover and --prompt-cache-disk DIR");
    }
    sweep(srv);
    switch (route) {
        .create => create(srv, conn, a),
        .export_state => exportState(srv, conn, a),
        .import_state => importState(srv, conn, a),
    }
}

/// DELETE /v1/imprint/handover with `{"id", "token"}`: the scope, its store and its bundle forgotten.
pub fn delete(srv: *Server, conn: *Conn, a: Allocator) void {
    var cx: errors.Cx = .{ .a = a };
    const body = http_body.readJson(conn, &cx) catch return refuseCx(conn, a, &cx);
    const pair = parsePair(&cx, body) catch return refuseCx(conn, a, &cx);
    const scope = switch (srv.handovers.drop(srv.io, pair.id, pair.token)) {
        .scope => |s| s,
        .refused => |r| return refuse(conn, a, r.status(), r.code(), "this handover's id and token reach no scope here"),
    };
    const id_hex = handover.hex(pair.id);
    const ask = ask_new(srv, .scope_drop, scope, &id_hex, "", &.{}, &.{}, &.{}) catch return refuse(conn, a, 500, "handover_failed", "out of memory");
    if (!run(srv, conn, a, ask)) return;
    defer ask_free(srv, ask);
    const o = json.newObject(a) catch return;
    o.put(a, "object", .{ .string = "imprint.handover.deleted" }) catch return;
    routes.sendValue(conn, a, 200, .{ .object = o });
}

fn create(srv: *Server, conn: *Conn, a: Allocator) void {
    _ = http_body.read(conn, a, http_body.limit) catch {};
    const made = srv.handovers.make(srv.gpa, srv.io, nowNs(srv)) catch return refuse(conn, a, 500, "handover_failed", "out of memory");
    const id_hex = handover.hex(made.id);
    const ask = ask_new(srv, .scope_open, made.scope, &id_hex, "", &.{}, &.{}, &.{}) catch {
        _ = srv.handovers.drop(srv.io, made.id, made.token);
        return refuse(conn, a, 500, "handover_failed", "out of memory");
    };
    if (!run(srv, conn, a, ask)) {
        _ = srv.handovers.drop(srv.io, made.id, made.token);
        return;
    }
    defer ask_free(srv, ask);
    if (ask.failed) |e| {
        _ = srv.handovers.drop(srv.io, made.id, made.token);
        return refuseErr(conn, a, e, &ask.detail);
    }
    const token_hex = handover.hex(made.token);
    const o = json.newObject(a) catch return;
    o.put(a, "object", .{ .string = "imprint.handover" }) catch return;
    o.put(a, "id", .{ .string = a.dupe(u8, &id_hex) catch return }) catch return;
    o.put(a, "token", .{ .string = a.dupe(u8, &token_hex) catch return }) catch return;
    o.put(a, "expires_in_seconds", json.intValue(a, @divTrunc(handover.lifetime_ns, std.time.ns_per_s)) catch return) catch return;
    routes.sendValue(conn, a, 200, .{ .object = o });
}

fn exportState(srv: *Server, conn: *Conn, a: Allocator) void {
    var cx: errors.Cx = .{ .a = a };
    const body = http_body.readJsonMax(conn, &cx, srv.requestBodyLimit(http_body.limit)) catch return refuseCx(conn, a, &cx);
    const hv = body.get("handover") orelse return refuse(conn, a, 400, "handover_required", "an export names its handover: \"handover\": {\"id\", \"token\"}");
    const pair = parsePair(&cx, hv) catch return refuseCx(conn, a, &cx);
    const input = openai.chatInput(srv, &cx, body) catch return refuseCx(conn, a, &cx); // checks the token first
    const p = chat.prepare(srv, &cx, input, Never{}) catch return refuseCx(conn, a, &cx);
    defer srv.release(p.preparing, p.request);
    const id_hex = handover.hex(pair.id);
    const digest_hex = handover.hex(handover.digestOf(pair.token));
    const ask = ask_new(srv, .export_state, p.request.scope, &id_hex, &digest_hex, p.request.prompt, p.request.chunks, p.request.decode_spans) catch return refuse(conn, a, 500, "handover_failed", "out of memory");
    const now_ms: i64 = @intCast(@divTrunc(nowNs(srv), std.time.ns_per_ms));
    ask.now_ms = now_ms;
    ask.expires_ms = now_ms + @as(i64, @intCast(@divTrunc(handover.lifetime_ns, std.time.ns_per_ms)));
    if (!run(srv, conn, a, ask)) return;
    defer ask_free(srv, ask);
    if (ask.failed) |e| return refuseErr(conn, a, e, &ask.detail);
    const o = json.newObject(a) catch return;
    o.put(a, "object", .{ .string = "imprint.export" }) catch return;
    o.put(a, "id", .{ .string = a.dupe(u8, &id_hex) catch return }) catch return;
    o.put(a, "tokens", json.intValue(a, ask.at) catch return) catch return;
    o.put(a, "identity", .{ .string = std.fmt.allocPrint(a, "{x:0>16}", .{ask.identity}) catch return }) catch return;
    routes.sendValue(conn, a, 200, .{ .object = o });
}

/// POST /v1/imprint/import: owner-only, no links; listed files are hashed while copied into a private 0700 tree.
fn importState(srv: *Server, conn: *Conn, a: Allocator) void {
    var cx: errors.Cx = .{ .a = a };
    const body = http_body.readJsonMax(conn, &cx, srv.requestBodyLimit(http_body.limit)) catch return refuseCx(conn, a, &cx);
    const hv = body.get("handover") orelse return refuse(conn, a, 400, "handover_required", "an import names its handover: \"handover\": {\"id\", \"token\"}");
    const pair = parsePair(&cx, hv) catch return refuseCx(conn, a, &cx);
    if (body == .object) _ = body.object.orderedRemove("handover"); // this server may not know the id yet: the import adopts it
    const now = nowNs(srv);
    const existed = srv.handovers.check(srv.io, pair.id, pair.token, now) == .scope;
    const scope = srv.handovers.adopt(srv.gpa, srv.io, pair.id, handover.digestOf(pair.token), now) catch |e| return switch (e) {
        error.HandoverIdTaken => refuse(conn, a, 403, "handover_denied", "this handover's id and token reach no scope here"),
        else => refuse(conn, a, 500, "handover_failed", "out of memory"),
    };
    var keep = false; // a found bundle that proved this token keeps the id, so its next chat answers 409, not 404
    defer if (!keep and !existed) {
        _ = srv.handovers.drop(srv.io, pair.id, pair.token);
    };
    const input = openai.chatInput(srv, &cx, body) catch return refuseCx(conn, a, &cx);
    const p = chat.prepare(srv, &cx, input, Never{}) catch return refuseCx(conn, a, &cx);
    defer srv.release(p.preparing, p.request);
    const id_hex = handover.hex(pair.id);
    const digest_hex = handover.hex(handover.digestOf(pair.token));
    const ask = ask_new(srv, .import_state, scope, &id_hex, &digest_hex, p.request.prompt, p.request.chunks, p.request.decode_spans) catch return refuse(conn, a, 500, "handover_failed", "out of memory");
    ask.now_ms = @intCast(@divTrunc(now, std.time.ns_per_ms));
    if (!run(srv, conn, a, ask)) return;
    defer ask_free(srv, ask);
    keep = ask.failed == null or ask.proven;
    if (ask.failed) |e| return refuseErr(conn, a, e, &ask.detail);
    const o = json.newObject(a) catch return;
    o.put(a, "object", .{ .string = "imprint.import" }) catch return;
    o.put(a, "id", .{ .string = a.dupe(u8, &id_hex) catch return }) catch return;
    o.put(a, "loaded_tokens", json.intValue(a, ask.at) catch return) catch return;
    routes.sendValue(conn, a, 200, .{ .object = o });
}

/// Scopes whose time ran out: their stores and bundles dropped on the engine.
fn sweep(srv: *Server) void {
    var gone: std.ArrayList(u64) = .empty;
    defer gone.deinit(srv.gpa);
    srv.handovers.expire(srv.gpa, srv.io, nowNs(srv), &gone) catch return;
    for (gone.items) |scope| {
        const ask = ask_new(srv, .scope_drop, scope, "", "", &.{}, &.{}, &.{}) catch continue;
        if (!srv.engine.imprintAsk(ask)) {
            ask_free(srv, ask);
            continue;
        }
        if (ask.wait(srv.io, wait_ms)) ask_free(srv, ask);
    }
}

fn ask_new(srv: *Server, op: api.ImprintOp, scope: u64, id_hex: []const u8, digest_hex: []const u8, prompt: []const u32, starts: []const u32, spans: []const [2]u32) !*Ask {
    const ask = try srv.gpa.create(Ask);
    ask.* = .{ .op = op, .scope = scope };
    errdefer ask_free(srv, ask);
    ask.prompt = try srv.gpa.dupe(u32, prompt);
    ask.starts = try srv.gpa.dupe(u32, starts);
    ask.spans = try srv.gpa.dupe([2]u32, spans);
    ask.id_hex = try srv.gpa.dupe(u8, id_hex);
    ask.token_sha256 = try srv.gpa.dupe(u8, digest_hex);
    return ask;
}

fn ask_free(srv: *Server, ask: *Ask) void {
    srv.gpa.free(ask.prompt);
    srv.gpa.free(ask.starts);
    srv.gpa.free(ask.spans);
    srv.gpa.free(ask.id_hex);
    srv.gpa.free(ask.token_sha256);
    srv.gpa.destroy(ask);
}

/// The ask answered by the engine thread; false (and the reply sent) when it couldn't be.
fn run(srv: *Server, conn: *Conn, a: Allocator, ask: *Ask) bool {
    if (!srv.engine.imprintAsk(ask)) {
        ask_free(srv, ask);
        refuse(conn, a, 501, "handover_unsupported", "this engine keeps no prompt states it can hand over");
        return false;
    }
    if (!ask.wait(srv.io, wait_ms)) {
        refuse(conn, a, 503, "handover_unanswered", "the engine did not answer in time");
        return false; // the engine may still write into it: it leaks, as /v1/imprint's do
    }
    return true;
}

fn refuseErr(conn: *Conn, a: Allocator, e: anyerror, detail: *const [128]u8) void {
    const named = std.mem.sliceTo(detail, 0);
    const r: struct { u16, []const u8, []const u8 } = switch (e) {
        error.HandoverNotFound => .{ 404, "handover_not_found", "no bundle for this handover here" },
        error.HandoverDenied => .{ 403, "handover_denied", "this handover's id and token reach no scope here" },
        error.HandoverForeignBuild => .{ 409, "handover_foreign_build", "the bundle was made by another build or model" },
        error.HandoverCorrupt => .{ 422, "handover_corrupt", "the bundle failed its check" },
        error.HandoverPromptDiffers => .{ 422, "handover_corrupt", "the bundle's state is not a prefix of this prompt" },
        error.HandoverNoState => .{ 404, "handover_no_state", "this handover's scope holds no state for this prompt" },
        error.HandoverNoRoom, error.HandoverScopes => .{ 503, "handover_no_room", "no room for another handover scope or state" },
        error.HandoverUnsupported, error.HandoverNoDisk => .{ 501, "handover_unsupported", "this engine keeps no prompt states it can hand over" },
        else => .{ 500, "handover_failed", @errorName(e) },
    };
    const message = if (named.len > 0) std.fmt.allocPrint(a, "{s}: {s}", .{ r[2], named }) catch r[2] else r[2];
    refuse(conn, a, r[0], r[1], message);
}

fn refuse(conn: *Conn, a: Allocator, status: u16, code: []const u8, message: []const u8) void {
    const err = json.newObject(a) catch return;
    err.put(a, "message", .{ .string = message }) catch return;
    err.put(a, "code", .{ .string = code }) catch return;
    const o = json.newObject(a) catch return;
    o.put(a, "error", .{ .object = err }) catch return;
    routes.sendValue(conn, a, status, .{ .object = o });
}

fn refuseCx(conn: *Conn, a: Allocator, cx: *const errors.Cx) void {
    const body = openai.errorBody(a, cx, "messages") catch return;
    routes.sendValue(conn, a, cx.status(), openai.wrapError(a, body) catch return);
}
