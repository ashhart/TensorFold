//! POST /v1/slide/facts/{id}/pin, a durable pin or unpin under the same lock as learning and deletion.
const std = @import("std");
const json = @import("json");
const body = @import("http_body.zig");
const slide = @import("slide.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
pub const prefix = "/v1/slide/facts/";

pub fn id(path: []const u8) !u32 {
    if (!std.mem.startsWith(u8, path, prefix) or !std.mem.endsWith(u8, path, "/pin")) return error.BadId;
    if (path.len <= prefix.len + 4) return error.BadId;
    const raw = path[prefix.len .. path.len - 4];
    const n = std.fmt.parseInt(u32, raw, 10) catch return error.BadId;
    if (n == 0) return error.BadId;
    return n;
}

pub fn value(v: json.Value) !bool {
    if (v != .object) return error.BadPin;
    const b = v.get("pinned") orelse return true;
    return if (b == .bool) b.bool else error.BadPin;
}

pub fn route(srv: *Server, conn: *Conn, a: std.mem.Allocator, path: []const u8) void {
    if (!@import("keyless_local.zig").authorizeAdmin(srv, conn, a, "pin or unpin a learned fact", true)) return;
    const raw = switch (body.read(conn, a, body.limit) catch return) {
        .ok => |v| v,
        .refused => |why| return slide.refuse(conn, a, 400, why),
    };
    const n = id(path) catch return slide.refuse(conn, a, 400, "pin needs a positive fact id");
    const v = switch (json.parse(a, if (raw.len == 0) "{}" else raw) catch return) {
        .ok => |v| v,
        .err => |why| return slide.refuse(conn, a, 400, why),
    };
    const pinned = value(v) catch return slide.refuse(conn, a, 400, "pinned must be true or false");
    if (srv.info.folded_memory) {
        if (!srv.teacher.learning.tryLock()) return slide.refuse(conn, a, 503, "a learn or delete request is running: send yours when it ends");
    } else if (@import("slide_forget.zig").admit(srv, a)) |r| return slide.refuse(conn, a, r.code, r.message);
    defer srv.teacher.learning.unlock(srv.io);
    if (srv.info.folded_memory and pinned) {
        const refusal = @import("slide_folded_delete.zig").pinRefusal(srv, a, n) catch {
            return slide.refuse(conn, a, 500, "the pin was not changed: pending deletion could not be checked");
        };
        if (refusal) |why| return slide.refuse(conn, a, 409, why);
    }
    if (!pinned) {
        srv.slide.pin(n, false) catch |e| {
            if (e != error.FactNotLearned) return refusePin(conn, a, e);
            @import("slide_graph_delete.zig").repairPinnedTombstone(&srv.slide, n) catch |re| return refusePin(conn, a, re);
        };
    } else srv.slide.pin(n, true) catch |e| return refusePin(conn, a, e);
    const out = std.fmt.allocPrint(a, "{{\"id\":{d},\"pinned\":{s}}}", .{ n, if (pinned) "true" else "false" }) catch return;
    conn.sendJson(200, out);
}

fn refusePin(conn: *Conn, a: std.mem.Allocator, e: anyerror) void {
    slide.refuse(conn, a, switch (e) {
        error.NoSuchFact => 404,
        error.FactNotLearned => 409,
        else => 500,
    }, "the pin was not changed: the fact must be learned and its graph writable");
}
