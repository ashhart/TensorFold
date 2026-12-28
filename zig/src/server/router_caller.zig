//! A router's client on its child: the client key's scopes and digest, in headers only the router's own key may send.
const std = @import("std");
const scope = @import("auth_scope.zig");
const http_conn = @import("http_conn.zig");
const Allocator = std.mem.Allocator;

/// Every header that names a caller starts so: the router drops a client's own before it relays a request.
pub const prefix = "x-tensorfold-caller-";
pub const scopes_header = "X-TensorFold-Caller-Scopes";
pub const key_header = "X-TensorFold-Caller-Key";
/// The child's environment holds the key its router relays under: only requests under that key may name a caller.
pub const env_name = "TENSORFOLD_ROUTER_CALLER_KEY";

/// A caller as the router admitted it: its key's scopes, and its key's digest (null when the router has no keys).
pub const Caller = struct { scopes: scope.Scopes, digest: ?[32]u8 };

/// Whether `name` is one of the caller headers, in any case.
pub fn isCallerHeader(name: []const u8) bool {
    return name.len >= prefix.len and std.ascii.eqlIgnoreCase(name[0..prefix.len], prefix);
}

/// The router's header lines naming `caller` to the child.
pub fn write(out: *std.ArrayList(u8), a: Allocator, caller: Caller) !void {
    try out.print(a, "{s}: {x:0>2}\r\n", .{ scopes_header, @as(u8, @bitCast(caller.scopes)) });
    if (caller.digest) |d| {
        try out.print(a, "{s}: {s}\r\n", .{ key_header, &std.fmt.bytesToHex(d, .lower) });
    } else try out.print(a, "{s}: -\r\n", .{key_header});
}

/// The caller a request names, null when it names none; `error.Malformed` for a partial, repeated or bad one.
pub fn read(conn: *const http_conn.Conn) error{Malformed}!?Caller {
    const scopes_n = conn.headerCount(scopes_header);
    const key_n = conn.headerCount(key_header);
    if (scopes_n == 0 and key_n == 0) return null;
    if (scopes_n != 1 or key_n != 1) return error.Malformed;
    const text = conn.header(scopes_header).?;
    if (text.len != 2) return error.Malformed;
    const bits = std.fmt.parseInt(u8, text, 16) catch return error.Malformed;
    const scopes: scope.Scopes = @bitCast(bits);
    if (scopes.padding != 0) return error.Malformed;
    const key = conn.header(key_header).?;
    if (std.mem.eql(u8, key, "-")) return .{ .scopes = scopes, .digest = null };
    if (key.len != 64) return error.Malformed;
    var digest: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&digest, key) catch return error.Malformed;
    return .{ .scopes = scopes, .digest = digest };
}

/// On a child: under the router's key a request takes its named caller's scopes and digest; a bad name grants nothing.
pub fn apply(conn: *http_conn.Conn, router_key: bool) void {
    if (!router_key) return; // any other key's caller headers name no one
    const caller = (read(conn) catch Caller{ .scopes = .{ .listed = true }, .digest = null }) orelse return;
    conn.key_scopes = caller.scopes;
    conn.key_digest = caller.digest;
}
