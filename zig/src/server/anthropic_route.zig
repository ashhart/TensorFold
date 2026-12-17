//! Shared Anthropic route matching for startup and ready-state dispatch.
const std = @import("std");
const auth = @import("auth.zig");

pub fn route(path: []const u8) bool {
    const p = auth.routePath(path);
    for ([_][]const u8{ "/v1/messages", "/messages", "/v1/messages/count_tokens", "/messages/count_tokens" }) |r| if (std.mem.eql(u8, p, r)) return true;
    return false;
}
