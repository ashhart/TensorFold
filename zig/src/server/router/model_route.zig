//! A model route: read the body, pick the child by its ``model``, start it if need be, and relay its reply.
const std = @import("std");
const json = @import("json");
const http_body = @import("../http_body.zig");
const log = @import("../log.zig");
const policy_mod = @import("../auto_router_policy.zig");
const pool_mod = @import("pool.zig");
const relay = @import("relay.zig");
const replies = @import("replies.zig");
const front = @import("front.zig");
const Conn = @import("../http_conn.zig").Conn;
const Allocator = std.mem.Allocator;

/// Seconds a refused client is told to wait while the router stops, as the server tells it while it drains.
const retry_after_s = 30;

pub fn serve(f: *front.Front, conn: *Conn, a: Allocator, route: front.ModelRoute) void {
    const shape = route.shape;
    const body = switch (http_body.read(conn, a, http_body.limit) catch return replies.send(conn, a, shape, .{ .status = 500, .kind = "server_error", .message = "out of memory" })) {
        .ok => |b| b,
        .refused => |message| return replies.send(conn, a, shape, .{ .status = 400, .message = message }),
    };
    const value = switch (json.parse(a, if (body.len == 0) "{}" else body) catch return replies.send(conn, a, shape, .{ .status = 500, .kind = "server_error", .message = "out of memory" })) {
        .ok => |v| v,
        .err => |message| return replies.send(conn, a, shape, .{ .status = 400, .message = message }),
    };
    const field = (if (value == .object) value.get("model") else null) orelse
        return replies.send(conn, a, shape, .{ .status = 400, .message = "model is required: the router picks a model by the request's model field; GET /v1/models lists them", .param = "model", .code = "model_required" });
    if (field != .string) return replies.send(conn, a, shape, .{ .status = 400, .message = "model must be a string", .param = "model" });
    var capability: ?policy_mod.Capability = null;
    if (value == .object) if (value.get("capability")) |cap_field| {
        if (cap_field != .string) return replies.send(conn, a, shape, .{ .status = 400, .message = "capability must be a string", .param = "capability" });
        capability = policy_mod.parseCapability(cap_field.string) orelse return replies.send(conn, a, shape, .{ .status = 400, .message = "unknown capability", .param = "capability" });
    };
    const resolved = f.pool.resolveModel(field.string, capability) orelse return replies.send(conn, a, shape, replies.unknownModel(a, field.string));
    const i = resolved.slot;
    // the child's own key has every scope: enforce body-level scope checks before leasing or relaying to a child
    if (route.responses) if (@import("../auth_scope.zig").responseDenial(conn.key_scopes, false, value)) |why| return @import("../auth_scope_reply.zig").deny(conn, false, why);
    if (route.completions) if (@import("../auth_scope.zig").witnessDenial(conn.key_scopes, value)) |why| return @import("../auth_scope_reply.zig").deny(conn, false, why);
    if (f.draining.load(.acquire)) return replies.send(conn, a, shape, refusal(a, f, i, .stopping));
    const lease = switch (f.pool.acquire(a, i)) {
        .lease => |l| l,
        .refused => |r| return replies.send(conn, a, shape, refusal(a, f, i, r)),
    };
    defer f.pool.release(lease);
    const id = f.entries[i].id;
    const forward_body = rewriteForwardBody(a, body, value, id, resolved.match_kind) catch
        return replies.send(conn, a, shape, .{ .status = 500, .kind = "server_error", .message = "out of memory" });
    const result = relay.forward(conn, a, lease.port, &lease.key, forward_body, f.limits);
    switch (result.outcome) {
        .done => replies.relayed(conn, result.status, id),
        .no_reply => {
            const exited = f.pool.lost(lease);
            const message = if (exited)
                std.fmt.allocPrint(a, "the server for model '{s}' exited while answering; the next request starts it again", .{id}) catch "the model's server exited"
            else
                std.fmt.allocPrint(a, "the server for model '{s}' closed the connection without a reply", .{id}) catch "the model's server sent no reply";
            replies.send(conn, a, shape, .{ .status = 502, .kind = "server_error", .message = message, .code = "model_server_failed" });
        },
        .cut => {
            conn.close = true;
            const exited = f.pool.lost(lease);
            log.line("{s} \"{s}\" {d} - model={s}: reply cut short ({s})", .{ conn.peer, conn.requestline, result.status, id, if (exited) "its server exited" else "its server stopped sending" });
        },
        .client_gone => conn.close = true,
    }
}

/// Rewrites `model` to the child's served `resolved_id` on capability/auto routes and strips router-only `capability`.
pub fn rewriteForwardBody(a: Allocator, raw_body: []const u8, value: json.Value, resolved_id: []const u8, match_kind: policy_mod.MatchKind) ![]const u8 {
    const rewrite_model = match_kind == .capability_intent or match_kind == .auto_default;
    const has_capability = value == .object and value.object.contains("capability");
    if (!rewrite_model and !has_capability) return raw_body;
    if (value != .object) return raw_body;
    const obj = try json.copyObject(a, value.object);
    if (rewrite_model) try obj.put(a, "model", .{ .string = resolved_id });
    if (has_capability) _ = obj.orderedRemove("capability");
    var out: std.Io.Writer.Allocating = .init(a);
    try json.write(&out.writer, .{ .object = obj }, .{ .compact = true });
    return out.written();
}

/// The 503 a request gets when the pool gives it no child.
fn refusal(a: Allocator, f: *const front.Front, i: usize, r: pool_mod.Refusal) replies.Refusal {
    const id = f.entries[i].id;
    const gib = 1 << 30;
    return switch (r) {
        .stopping => .{ .status = 503, .kind = "server_error", .message = "server restarting: retry shortly", .code = "server_restarting", .retry_after_s = retry_after_s },
        .busy => .{
            .status = 503,
            .kind = "server_error",
            .message = std.fmt.allocPrint(a, "every loaded model is answering a request, and --max-loaded {d} leaves no room to load '{s}'; retry shortly", .{ f.pool.options.max_loaded, id }) catch "every loaded model is busy",
            .code = "models_busy",
            .retry_after_s = 10,
        },
        .too_large => |t| .{
            .status = 503,
            .kind = "server_error",
            .message = std.fmt.allocPrint(a, "model '{s}' needs about {d:.1} GiB loaded and this machine has {d:.1} GiB, so it cannot load here", .{ id, @as(f64, @floatFromInt(t.need)) / gib, @as(f64, @floatFromInt(t.have)) / gib }) catch "the model cannot fit in this machine's memory",
            .code = "model_too_large",
        },
        .failed => |why| .{ .status = 503, .kind = "server_error", .message = std.fmt.allocPrint(a, "model '{s}' could not start: {s}", .{ id, why }) catch "the model could not start", .code = "model_load_failed" },
        .timeout => |s| .{ .status = 503, .kind = "server_error", .message = std.fmt.allocPrint(a, "model '{s}' was not ready within {d} s", .{ id, s }) catch "the model was not ready in time", .code = "model_load_timeout" },
    };
}

test "serve --router: capability and auto routes rewrite model to child id and strip capability" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const raw_auto = "{\"model\":\"auto\",\"capability\":\"embeddings\",\"input\":\"hi\"}";
    const v_auto = (try json.parse(a, raw_auto)).ok;
    const out_auto = try rewriteForwardBody(a, raw_auto, v_auto, "embed-v1", .capability_intent);
    const parsed_auto = (try json.parse(a, out_auto)).ok;
    try std.testing.expectEqualStrings("embed-v1", parsed_auto.strField("model").?);
    try std.testing.expect(parsed_auto.get("capability") == null);
    try std.testing.expectEqualStrings("hi", parsed_auto.strField("input").?);

    const raw_def = "{\"model\":\"auto\",\"query\":\"q\",\"documents\":[\"d\"]}";
    const v_def = (try json.parse(a, raw_def)).ok;
    const out_def = try rewriteForwardBody(a, raw_def, v_def, "rerank-v1", .auto_default);
    const parsed_def = (try json.parse(a, out_def)).ok;
    try std.testing.expectEqualStrings("rerank-v1", parsed_def.strField("model").?);
    try std.testing.expectEqualStrings("q", parsed_def.strField("query").?);

    const raw_exact = "{\"model\":\"embed-v1\",\"input\":\"hi\"}";
    const v_exact = (try json.parse(a, raw_exact)).ok;
    const out_exact = try rewriteForwardBody(a, raw_exact, v_exact, "embed-v1", .exact_id);
    try std.testing.expectEqual(raw_exact.ptr, out_exact.ptr);
}
