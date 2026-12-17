//! An explicit token prefix for forgetting; chat bodies use the existing renderer instead.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const salt = @import("cache_salt.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;

pub fn request(srv: *Server, conn: *const Conn, cx: *errors.Cx, body: json.Value) errors.Refused!?api.Request {
    const value = body.get("prefix") orelse return null;
    if (body.get("messages") != null) return cx.refuse("send either prefix or messages");
    if (value != .array or value.array.len == 0) return cx.refuse("prefix must be a non-empty array of token ids");
    const tokens = try cx.a.alloc(u32, value.array.len);
    for (value.array, tokens) |v, *t| {
        const n = if (v == .int) v.int64() else null;
        if (n == null or n.? < 0 or n.? > std.math.maxInt(u32)) return cx.refuse("prefix must contain unsigned token ids");
        t.* = @intCast(n.?);
    }
    const id = salt.ofRequest(srv, try salt.field(&srv.tool_ids, cx, body), conn.key_digest);
    const key = try salt.key(srv, cx, tokens, id);
    return .{ .prompt = tokens, .max_tokens = 0, .cache_key = key, .salted = id != 0, .cache_salt = id };
}
