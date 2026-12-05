//! The server owner ends a paired follower after its lead closes, without exiting from an engine thread.
const std = @import("std");
const api = @import("engine_api");
pub const End = struct { orphaned: bool = false, pair: ?[]const u8 = null };
pub fn reason(srv: anytype) ?[]const u8 {
    if ((srv.info.benchmark_ranks orelse 1) <= 1) return null;
    var status: api.Status = .{};
    if (srv.idle_manager) |m| m.readStatus(srv, &status, &.{}) else srv.engine.status(&status, &.{});
    return status.stop;
}
pub fn wait(srv: anytype, lis: anytype, io: std.Io, stop: *const std.atomic.Value(bool)) End {
    while (!stop.load(.acquire)) {
        if (lis.inherited and !lis.parentAlive()) return .{ .orphaned = true };
        if (reason(srv)) |why| return .{ .pair = why };
        std.Io.sleep(io, .fromMilliseconds(50), .awake) catch {};
    }
    return .{};
}
