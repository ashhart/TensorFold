//! Path B's history proposer for TF_Q27_PATH_B bit 1: drafts only, each verified before it lands.
const std = @import("std");
const Proposer = @import("tensorfold").lanes.proposer.Proposer;
const History = @import("path_b_history.zig").History;

const Request = struct {
    gpa: std.mem.Allocator,
    history: History = .{},
};

/// `ctx` is the startup's TF_Q27_PATH_SHARE (path_b_setup.zig).
pub fn make(ctx: *anyopaque, gpa: std.mem.Allocator, prompt: []const u32, _: []const u32) !Proposer {
    const floor = @as(*const u32, @ptrCast(@alignCast(ctx))).*;
    const req = try gpa.create(Request);
    req.* = .{ .gpa = gpa, .history = .{ .prompt = prompt.len } };
    return .{ .ptr = req, .minority_match = floor, .vtable = &.{
        .propose = propose,
        .propose_shared = shared,
        .require_majority = true,
        .last_match = length,
        .observe = observe,
        .priced = true,
    } };
}

fn request(ptr: *anyopaque) *Request {
    return @ptrCast(@alignCast(ptr));
}

pub fn free(_: *anyopaque, p: Proposer) void {
    const req = request(p.ptr);
    req.gpa.destroy(req);
}

fn propose(ptr: *anyopaque, tokens: []const u32, limit: i64) ![]const u32 {
    if (limit <= 1) return &.{};
    return request(ptr).history.predict(tokens, @intCast(limit - 1));
}

fn shared(ptr: *anyopaque, tokens: []const u32, limit: i64) ![]const u32 {
    if (limit <= 1) return &.{};
    return request(ptr).history.predictShared(tokens, @intCast(limit - 1));
}

fn length(ptr: *anyopaque) i64 {
    return @intCast(request(ptr).history.match);
}

fn observe(ptr: *anyopaque, proposed: i64, accepted: i64) void {
    request(ptr).history.observe(proposed, accepted);
}
