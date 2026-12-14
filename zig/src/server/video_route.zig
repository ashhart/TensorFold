//! The exact five /v1/videos method/path shapes, matched whole and never by suffix.
const std = @import("std");
const types = @import("video_jobs_types.zig");
const prefix = "/v1/videos/";

pub const Kind = enum { status, content, cancel };
pub const Node = struct { id: []const u8, kind: Kind };

/// The path with its query stripped, but trailing slashes kept: aliases are not video routes.
pub fn rawPath(path: []const u8) []const u8 {
    const q = std.mem.indexOfScalar(u8, path, '?') orelse path.len;
    return path[0..q];
}

/// Every path that starts at the video namespace, including malformed ones the routes reject.
pub fn looksLike(path: []const u8) bool {
    const route = rawPath(path);
    return std.mem.eql(u8, route, "/v1/videos") or std.mem.startsWith(u8, route, prefix);
}

/// `POST /v1/videos` only: the namespace root.
pub fn creates(path: []const u8) bool {
    return std.mem.eql(u8, rawPath(path), "/v1/videos");
}

/// The id and verb behind `/v1/videos/{id}[/content|/cancel]`, or null for an invalid shape.
pub fn node(path: []const u8) ?Node {
    const route = rawPath(path);
    if (!std.mem.startsWith(u8, route, prefix)) return null;
    const rest = route[prefix.len..];
    if (rest.len == 0) return null;
    const slash = std.mem.indexOfScalar(u8, rest, '/');
    const id = if (slash) |at| rest[0..at] else rest;
    if (!types.validId(id)) return null;
    const tail = if (slash) |at| rest[at + 1 ..] else "";
    if (slash == null) return .{ .id = id, .kind = .status };
    if (tail.len == 0) return null;
    if (std.mem.eql(u8, tail, "content")) return .{ .id = id, .kind = .content };
    if (std.mem.eql(u8, tail, "cancel")) return .{ .id = id, .kind = .cancel };
    return null;
}

/// POST /v1/videos/{id}/cancel names one job.
pub fn cancelPath(path: []const u8) ?[]const u8 {
    const n = node(path) orelse return null;
    return if (n.kind == .cancel) n.id else null;
}

/// The scope's exact grant: only these five method/path shapes reach a video handler.
pub fn allowed(method: []const u8, path: []const u8) bool {
    const n = node(path);
    if (std.mem.eql(u8, method, "POST")) return creates(path) or (if (n) |x| x.kind == .cancel else false);
    if (std.mem.eql(u8, method, "GET")) return if (n) |x| x.kind == .status or x.kind == .content else false;
    if (std.mem.eql(u8, method, "DELETE")) return if (n) |x| x.kind == .status else false;
    return false;
}
