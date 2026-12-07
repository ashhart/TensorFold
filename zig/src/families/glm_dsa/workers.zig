//! Load-time worker threads: every started worker is joined before the caller sees success or a spawn failure.
const std = @import("std");

/// The most workers one call starts.
pub const max = 8;

/// Runs `run(&tasks[i])` for each task on its own thread and joins them all, the started ones first on a spawn failure.
pub fn runAll(comptime T: type, tasks: []T, comptime run: anytype) std.Thread.SpawnError!void {
    return runWith(std.Thread.spawn, T, tasks, run);
}

fn runWith(comptime spawn: anytype, comptime T: type, tasks: []T, comptime run: anytype) std.Thread.SpawnError!void {
    std.debug.assert(tasks.len <= max);
    var threads: [max]std.Thread = undefined;
    var started: usize = 0;
    defer for (threads[0..started]) |th| th.join();
    for (tasks) |*t| {
        threads[started] = try spawn(.{}, run, .{t});
        started += 1;
    }
}

const Probe = struct {
    done: std.atomic.Value(bool) = .init(false),
    fn run(p: *Probe) void {
        var spin: u64 = 0;
        while (spin < 2_000_000) : (spin += 1) std.mem.doNotOptimizeAway(spin);
        p.done.store(true, .release);
    }
};

var spawns_left: usize = 0;
fn failingSpawn(config: std.Thread.SpawnConfig, comptime f: anytype, args: anytype) std.Thread.SpawnError!std.Thread {
    if (spawns_left == 0) return error.SystemResources;
    spawns_left -= 1;
    return std.Thread.spawn(config, f, args);
}

test "GLM DSA workers: a failure at each later spawn returns only after every started worker finished" {
    for (1..max) |fail_at| {
        var probes: [max]Probe = @splat(.{});
        spawns_left = fail_at;
        try std.testing.expectError(error.SystemResources, runWith(failingSpawn, Probe, &probes, Probe.run));
        for (&probes, 0..) |*p, i| try std.testing.expectEqual(i < fail_at, p.done.load(.acquire));
    }
    var probes: [max]Probe = @splat(.{});
    try runAll(Probe, &probes, Probe.run);
    for (&probes) |*p| try std.testing.expect(p.done.load(.acquire));
}
