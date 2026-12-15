//! Shared direct-opener admission checks for TF_DSV41_MXFP8_TC across native backends without GPU work.
const std = @import("std");
const api = @import("engine_api");
const sys = @import("sys");
const t = std.testing;

fn setEnv(value: ?[:0]const u8) !void {
    if (value) |v| {
        try t.expectEqual(@as(c_int, 0), sys.env.setenv("TF_DSV41_MXFP8_TC", v.ptr, 1));
    } else {
        try t.expectEqual(@as(c_int, 0), sys.env.unsetenv("TF_DSV41_MXFP8_TC"));
    }
}

/// Assert unset/"0" pass the switch gate while "1" and malformed text refuse by name before checkpoint/device I/O.
pub fn checkOpen(comptime open_fn: anytype, model_type: []const u8) !void {
    const prev = sys.environment.rawText("TF_DSV41_MXFP8_TC");
    var prev_buf: [256]u8 = undefined;
    const saved: ?[:0]const u8 = if (prev) |p| blk: {
        if (p.len >= prev_buf.len) return error.OutOfMemory;
        @memcpy(prev_buf[0..p.len], p);
        prev_buf[p.len] = 0;
        break :blk prev_buf[0..p.len :0];
    } else null;
    defer setEnv(saved) catch {};

    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const req: api.Open = .{ .dir = "nonexistent-mxfp8-tc-dir", .model_type = model_type };

    for ([_][:0]const u8{ "1", "", " ", "true", "2", "01" }) |val| {
        try setEnv(val);
        var problem: []const u8 = "";
        try t.expect((try open_fn(a, t.allocator, t.io, req, &problem)) == null);
        try t.expect(std.mem.indexOf(u8, problem, "TF_DSV41_MXFP8_TC") != null);
    }

    for ([_]?[:0]const u8{ null, "0" }) |ok_val| {
        try setEnv(ok_val);
        var problem: []const u8 = "";
        const res = try open_fn(a, t.allocator, t.io, .{ .dir = "nonexistent-mxfp8-tc-dir", .model_type = "unsupported_probe_type" }, &problem);
        try t.expect(res == null);
        try t.expect(std.mem.indexOf(u8, problem, "TF_DSV41_MXFP8_TC") == null);
    }
}

/// Assert HIP follower admission refuses TF_DSV41_MXFP8_TC=1 and malformed values before joining ranks.
pub fn checkFollow(comptime follow_fn: anytype, model_type: []const u8) !void {
    const prev = sys.environment.rawText("TF_DSV41_MXFP8_TC");
    var prev_buf: [256]u8 = undefined;
    const saved: ?[:0]const u8 = if (prev) |p| blk: {
        if (p.len >= prev_buf.len) return error.OutOfMemory;
        @memcpy(prev_buf[0..p.len], p);
        prev_buf[p.len] = 0;
        break :blk prev_buf[0..p.len :0];
    } else null;
    defer setEnv(saved) catch {};

    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const req: api.Open = .{ .dir = "nonexistent-mxfp8-tc-dir", .model_type = model_type, .tp = 2, .rank = 1 };

    for ([_][:0]const u8{ "1", "", " ", "true", "2", "01" }) |val| {
        try setEnv(val);
        var problem: []const u8 = "";
        try t.expect(!(try follow_fn(a, t.allocator, t.io, req, &problem)));
        try t.expect(std.mem.indexOf(u8, problem, "TF_DSV41_MXFP8_TC") != null);
    }
}
