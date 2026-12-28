//! Passive adapter for optional Myelin routes; delegates to `tf_myelin_server` only when `-Dmyelin=true`.
const std = @import("std");
const myelin_opts = @import("myelin_build_options");
const auth_scope = @import("auth_scope.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;

const Impl = if (myelin_opts.enabled) @import("tf_myelin_server").Handler(struct {
    pub const sse = @import("sse.zig");
    pub const http_body = @import("http_body.zig");
    pub const keyless_local = @import("keyless_local.zig");
    pub const routes = @import("routes.zig");
    pub const page_headers = @import("page_headers.zig");
    pub const auth_scope = @import("auth_scope.zig");
    pub const Server = @import("server.zig").Server;
    pub const Conn = @import("http_conn.zig").Conn;
}) else struct {};

fn disabled(conn: *Conn) void {
    conn.close = true; // the stub reads no body, so unread bytes must not become the next request
    conn.sendJson(404, "{\"error\":\"not_found\"}");
}

pub fn view(srv: *Server, conn: *Conn, a: Allocator) void {
    if (comptime myelin_opts.enabled) Impl.view(srv, conn, a) else disabled(conn);
}
pub fn status(srv: *Server, conn: *Conn, a: Allocator) void {
    if (comptime myelin_opts.enabled) Impl.status(srv, conn, a) else disabled(conn);
}
pub fn source(srv: *Server, conn: *Conn, a: Allocator) void {
    if (comptime myelin_opts.enabled) Impl.source(srv, conn, a) else disabled(conn);
}
pub fn receipts(srv: *Server, conn: *Conn, a: Allocator) void {
    if (comptime myelin_opts.enabled) Impl.receipts(srv, conn, a) else disabled(conn);
}
pub fn install(srv: *Server, conn: *Conn, a: Allocator) void {
    if (comptime myelin_opts.enabled) Impl.install(srv, conn, a) else disabled(conn);
}
pub fn uninstall(srv: *Server, conn: *Conn, a: Allocator) void {
    if (comptime myelin_opts.enabled) Impl.uninstall(srv, conn, a) else disabled(conn);
}
pub fn check(srv: *Server, conn: *Conn, a: Allocator) void {
    if (comptime myelin_opts.enabled) Impl.check(srv, conn, a) else disabled(conn);
}
pub fn profile(srv: *Server, conn: *Conn, a: Allocator) void {
    if (comptime myelin_opts.enabled) Impl.profile(srv, conn, a) else disabled(conn);
}
pub fn graph(srv: *Server, conn: *Conn, a: Allocator) void {
    if (comptime myelin_opts.enabled) Impl.graph(srv, conn, a) else disabled(conn);
}
pub fn inspectGraph(srv: *Server, conn: *Conn, a: Allocator) void {
    if (comptime myelin_opts.enabled) Impl.inspectGraph(srv, conn, a) else disabled(conn);
}
pub fn fuseGraph(srv: *Server, conn: *Conn, a: Allocator) void {
    if (comptime myelin_opts.enabled) Impl.fuseGraph(srv, conn, a) else disabled(conn);
}
pub fn exportPckg(srv: *Server, conn: *Conn, a: Allocator) void {
    if (comptime myelin_opts.enabled) Impl.exportPckg(srv, conn, a) else disabled(conn);
}
pub fn events(srv: *Server, conn: *Conn, a: Allocator) void {
    if (comptime myelin_opts.enabled) Impl.events(srv, conn, a) else disabled(conn);
}
pub fn mode(srv: *Server, conn: *Conn, a: Allocator) void {
    if (comptime myelin_opts.enabled) Impl.mode(srv, conn, a) else disabled(conn);
}
pub fn step(srv: *Server, conn: *Conn, a: Allocator) void {
    if (comptime myelin_opts.enabled) Impl.step(srv, conn, a) else disabled(conn);
}
pub fn reset(srv: *Server, conn: *Conn, a: Allocator) void {
    if (comptime myelin_opts.enabled) Impl.reset(srv, conn, a) else disabled(conn);
}
pub fn hiveStatus(srv: *Server, conn: *Conn, a: Allocator) void {
    if (comptime myelin_opts.enabled) Impl.hiveStatus(srv, conn, a) else disabled(conn);
}
pub fn hiveLandscape(srv: *Server, conn: *Conn, a: Allocator) void {
    if (comptime myelin_opts.enabled) Impl.hiveLandscape(srv, conn, a) else disabled(conn);
}
pub fn hiveSync(srv: *Server, conn: *Conn, a: Allocator) void {
    if (comptime myelin_opts.has_hive_v1) Impl.hiveSync(srv, conn, a) else disabled(conn);
}

/// This server's own Hive console, made by `Server.init`; Mode A compiles every Hive type away.
pub const Hive = if (myelin_opts.enabled) @import("tf_myelin_server").HiveRuntime else void;
pub fn installRefusal(allow_install: bool, auth_enabled: bool, scopes: auth_scope.Scopes) ?[]const u8 {
    if (comptime myelin_opts.enabled) return Impl.installRefusal(allow_install, auth_enabled, scopes);
    return "{\"error\":{\"code\":\"not_found\",\"message\":\"optional extension not compiled in this build\"}}";
}
