//! The exact five /v1/videos method/path shapes, matched whole and never by suffix.
const std = @import("std");
const types = @import("video_jobs_types.zig");
const prefix = "/v1/videos/";

pub const Kind = enum { status, content, cancel };
pub const Node = struct { id: []const u8, kind: Kind };

/// Every path that starts at the video namespace, including malformed ones the routes reject.
pub fn looksLike(route: []const u8) bool {
    return std.mem.eql(u8, route, "/v1/videos") or std.mem.startsWith(u8, route, prefix);
}

/// `POST /v1/videos` only: the namespace root.
pub fn creates(route: []const u8) bool {
    return std.mem.eql(u8, route, "/v1/videos");
}

/// The id and verb behind `/v1/videos/{id}[/content|/cancel]`, or null for an invalid shape.
pub fn node(route: []const u8) ?Node {
    if (!std.mem.startsWith(u8, route, prefix)) return null;
    const rest = route[prefix.len..];
    if (rest.len == 0) return null;
    const slash = std.mem.indexOfScalar(u8, rest, '/');
    const id = if (slash) |at| rest[0..at] else rest;
    if (!types.validId(id)) return null;
    const tail = if (slash) |at| rest[at + 1 ..] else "";
    if (tail.len == 0) return .{ .id = id, .kind = .status };
    if (std.mem.eql(u8, tail, "content")) return .{ .id = id, .kind = .content };
    if (std.mem.eql(u8, tail, "cancel")) return .{ .id = id, .kind = .cancel };
    return null;
}

/// POST /v1/videos/{id}/cancel names one job.
pub fn cancelPath(route: []const u8) ?[]const u8 {
    const n = node(route) orelse return null;
    return if (n.kind == .cancel) n.id else null;
}

/// The scope's exact grant: only these five method/path shapes reach a video handler.
pub fn allowed(method: []const u8, route: []const u8) bool {
    const n = node(route);
    if (std.mem.eql(u8, method, "POST")) return creates(route) or (if (n) |x| x.kind == .cancel else false);
    if (std.mem.eql(u8, method, "GET")) return if (n) |x| x.kind == .status or x.kind == .content else false;
    if (std.mem.eql(u8, method, "DELETE")) return if (n) |x| x.kind == .status else false;
    return false;
}
