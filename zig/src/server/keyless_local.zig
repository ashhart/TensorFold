//! Without API keys, routes that delete or rewrite stored state answer only a direct loopback caller, like the flush.
const std = @import("std");
const json = @import("json");
const cancel_ids = @import("cancel_ids.zig");
const http_body = @import("http_body.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;

/// What a DELETE at `route` would wipe, in the refusal's words; null for a route this rule leaves alone.
pub fn deleting(srv: *const Server, route: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, route, "/v1/imprint")) return "forget this model's saved conversations";
    if (std.mem.eql(u8, route, "/v1/slide/graph")) return "clear the learned facts";
    if (std.mem.eql(u8, route, "/v1/slide/facts")) return "forget learned facts";
    if (std.mem.startsWith(u8, route, "/v1/slide/fact/")) return "forget a learned fact";
    if (std.mem.eql(u8, route, @import("recall_routes.zig").path)) return "empty the recall record";
    if (srv.config.voice.manage and std.mem.startsWith(u8, route, "/v1/voices/")) return "delete a voice";
    return null;
}

/// Keyed servers keep their scope rules; a keyless one takes these routes from a loopback peer no proxy relayed.
pub fn allows(srv: *const Server, conn: *const Conn) bool {
    const keyed = if (srv.keys) |k| k.enabled() else false;
    return keyed or cancel_ids.allowed(false, conn);
}

/// Handler-level defense-in-depth authorization for mutating admin endpoints (independent of middleware routing).
pub fn authorizeAdmin(srv: *const Server, conn: *Conn, a: Allocator, what: []const u8, unread: bool) bool {
    const has_store = if (srv.keys) |k| k.enabled() else false;
    const keyed = conn.auth_enabled or has_store;
    if (keyed) {
        if (conn.key_scopes.admin and (!has_store or conn.key_label != null)) return true;
        @import("auth_scope_reply.zig").deny(conn, false, .route);
        return false;
    }
    if (!conn.key_scopes.admin) {
        @import("auth_scope_reply.zig").deny(conn, false, .route);
        return false;
    }
    if (cancel_ids.allowed(false, conn)) return true;
    refuse(conn, a, what, unread);
    return false;
}

/// The 403 by name; `unread`: the body is still on the connection, so a small one is taken and a larger one closes it.
pub fn refuse(conn: *Conn, a: Allocator, what: []const u8, unread: bool) void {
    if (unread) _ = http_body.read(conn, a, http_body.unread_limit) catch {
        conn.close = true;
    };
    const message = std.fmt.allocPrint(a, "without API keys, only a direct loopback caller may {s}", .{what}) catch return;
    const err = json.newObject(a) catch return;
    err.put(a, "message", .{ .string = message }) catch return;
    err.put(a, "type", .{ .string = "permission_error" }) catch return;
    err.put(a, "code", .{ .string = "loopback_only" }) catch return;
    const o = json.newObject(a) catch return;
    o.put(a, "error", .{ .object = err }) catch return;
    @import("routes.zig").sendValue(conn, a, 403, .{ .object = o });
}
