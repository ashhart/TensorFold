const std = @import("std");
comptime {
    _ = @import("src/cuda/peer_fabric_test.zig");
    _ = @import("peer_fabric_guard_test.zig");
}
const deadline = @import("src/cuda/peer_fabric_deadline.zig");
test "peer fabric watchdog: blocked work is released once and cannot certify late success" {
    const Rig = struct {
        tick: std.atomic.Value(u64) = .init(0),
        stopped: std.atomic.Value(bool) = .init(false),
        stops: std.atomic.Value(usize) = .init(0),
        pub fn now(r: *@This()) u64 {
            return r.tick.load(.acquire);
        }
        pub fn pause(r: *@This()) void {
            _ = r.tick.fetchAdd(1, .acq_rel);
        }
        pub fn expired(r: *@This()) void {
            _ = r.stops.fetchAdd(1, .acq_rel);
            r.stopped.store(true, .release);
        }
        fn work(r: *@This()) !void {
            while (!r.stopped.load(.acquire)) std.atomic.spinLoopHint();
        }
    };
    var rig: Rig = .{};
    try std.testing.expectError(error.PeerFabricTimeout, deadline.run(&rig, 10, &rig, &rig, Rig.work));
    try std.testing.expectEqual(@as(usize, 1), rig.stops.load(.acquire));
}
test "peer fabric watchdog: completed work keeps its result and does not abort" {
    const Rig = struct {
        stops: usize = 0,
        pub fn now(_: *@This()) u64 {
            return 10;
        }
        pub fn pause(_: *@This()) void {
            std.atomic.spinLoopHint();
        }
        pub fn expired(r: *@This()) void {
            r.stops += 1;
        }
        fn work(_: *@This()) !void {
            return error.PlantedCopyFailure;
        }
    };
    var rig: Rig = .{};
    try std.testing.expectError(error.PlantedCopyFailure, deadline.run(&rig, 1000, &rig, &rig, Rig.work));
    try std.testing.expectEqual(@as(usize, 0), rig.stops);
}

test "peer fabric policy: strict defaults and explicit bounds refuse malformed overrides" {
    const env = @import("sys").environment;
    try std.testing.expectEqual(false, try env.value(bool, "TF_CUDA_PEER_FORCE_HOST", null, false));
    try std.testing.expectEqual(true, try env.value(bool, "TF_CUDA_PEER_FORCE_HOST", "1", false));
    try std.testing.expectEqual(@as(u64, 120000), try env.value(u64, "TF_CUDA_PEER_TIMEOUT_MS", null, 120000));
    for ([_][]const u8{ "", " ", "true", "2", " 1", "1 " }) |raw|
        try std.testing.expectError(error.InvalidEnvironment, env.parse("TF_CUDA_PEER_FORCE_HOST", raw));
    for ([_][]const u8{ "", "0", "999", "300001", "-1", "NaN", "1000 " }) |raw|
        try std.testing.expectError(error.InvalidEnvironment, env.parse("TF_CUDA_PEER_TIMEOUT_MS", raw));
    for ([_][]const u8{ "1000", "120000", "300000" }) |raw|
        try std.testing.expect((try env.parse("TF_CUDA_PEER_TIMEOUT_MS", raw)) != null);
}
