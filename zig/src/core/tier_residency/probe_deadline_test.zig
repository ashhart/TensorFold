//! Caller bootstrap and operation-boundary deadline regressions with failure-safe worker draining.

const std = @import("std");
const builtin = @import("builtin");
const probe = @import("hw_probe.zig");
const bootstrap = @import("probe_bootstrap.zig");
const io = std.testing.io;
const ms = std.time.ns_per_ms;

const Gate = struct {
    target: probe.IoStage,
    entered: std.Io.Event = .unset,
    release: std.Io.Event = .unset,
    exited: std.Io.Event = .unset,
    caller_callbacks: std.atomic.Value(u32) = .init(0),

    fn stage(raw: *anyopaque, worker_io: std.Io, at: probe.IoStage) void {
        const self: *Gate = @ptrCast(@alignCast(raw));
        if (at != self.target) return;
        self.entered.set(worker_io);
        self.release.waitUncancelable(worker_io);
    }

    fn exit(raw: *anyopaque) void {
        const self: *Gate = @ptrCast(@alignCast(raw));
        self.exited.set(io);
    }

    fn drain(self: *Gate) void {
        self.release.set(io);
        self.exited.waitTimeout(io, .{ .duration = .{
            .raw = .fromSeconds(2),
            .clock = .awake,
        } }) catch @panic("probe worker did not drain");
    }

    fn callerDelay(self: *Gate) void {
        _ = self.caller_callbacks.fetchAdd(1, .monotonic);
        self.release.waitTimeout(io, .{ .duration = .{
            .raw = .fromMilliseconds(700),
            .clock = .awake,
        } }) catch {};
    }
};

var caller_gate: ?*Gate = null;

fn delayedOpen(raw: ?*anyopaque, dir: std.Io.Dir, path: []const u8, opts: std.Io.Dir.OpenOptions) std.Io.Dir.OpenError!std.Io.Dir {
    caller_gate.?.callerDelay();
    return io.vtable.dirOpenDir(raw, dir, path, opts);
}

fn delayedAwait(raw: ?*anyopaque, future: *std.Io.AnyFuture, result: []u8, alignment: std.mem.Alignment) void {
    caller_gate.?.callerDelay();
    io.vtable.await(raw, future, result, alignment);
}

fn delayedNow(raw: ?*anyopaque, clock: std.Io.Clock) std.Io.Timestamp {
    caller_gate.?.callerDelay();
    return io.vtable.now(raw, clock);
}

fn delayedConcurrent(
    _: ?*anyopaque,
    _: usize,
    _: std.mem.Alignment,
    _: []const u8,
    _: std.mem.Alignment,
    _: *const fn (*const anyopaque, *anyopaque) void,
) std.Io.ConcurrentError!*std.Io.AnyFuture {
    caller_gate.?.callerDelay();
    return error.ConcurrencyUnavailable;
}

test "hw probe: R01-2 bootstrap and pending I/O boundaries return before release with owned directory" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const sentinel = "preserve deadline sentinel";
    try tmp.dir.writeFile(io, .{ .sub_path = ".tf-hw-probe.tmp", .data = sentinel });

    for ([_]probe.IoStage{ .before_worker_setup, .before_setup_sync, .before_nvme_read }) |target| {
        var gate = Gate{ .target = target };
        caller_gate = &gate;
        defer caller_gate = null;
        var vtable = io.vtable.*;
        vtable.dirOpenDir = delayedOpen;
        vtable.await = delayedAwait;
        vtable.now = delayedNow;
        const caller_io = std.Io{ .userdata = io.userdata, .vtable = &vtable };
        var caller_dir = try tmp.dir.openDir(io, ".", .{});
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        var real = probe.RealProbe{
            .gpa = arena.allocator(),
            .io = caller_io,
            .dir = caller_dir,
            .ram_passes = 1,
            .max_duration_ns = 40 * ms,
            .forced_first_name = ".tf-hw-probe.tmp",
            .fault_hook = .{ .ctx = &gate, .onStageFn = Gate.stage, .onWorkerExitFn = Gate.exit },
        };
        const started = std.Io.Clock.awake.now(io);
        const result = real.runBounded(64 * 1024);
        const elapsed = started.untilNow(io, .awake).toNanoseconds();
        defer gate.drain();
        caller_dir.close(io);
        arena.deinit();

        const measured = try result;
        try std.testing.expect(gate.entered.isSet());
        try std.testing.expect(!gate.release.isSet() and !gate.exited.isSet());
        try std.testing.expect(measured.timed_out and !measured.probed);
        try std.testing.expect(elapsed >= 40 * ms and elapsed < 500 * ms);
        try std.testing.expectEqual(@as(u32, 0), gate.caller_callbacks.load(.acquire));
        if (target == .before_worker_setup) {
            try std.testing.expectEqual(@as(usize, 0), real.lastCreatedName().len);
        } else {
            try std.testing.expect(real.lastCreatedName().len > 0);
            const pending = try tmp.dir.openFile(io, real.lastCreatedName(), .{});
            pending.close(io);
        }
        gate.drain();
        if (real.lastCreatedName().len > 0) {
            try std.testing.expectError(error.FileNotFound, tmp.dir.openFile(io, real.lastCreatedName(), .{}));
        }
        const kept = try tmp.dir.readFileAlloc(io, ".tf-hw-probe.tmp", std.testing.allocator, .limited(128));
        defer std.testing.allocator.free(kept);
        try std.testing.expectEqualStrings(sentinel, kept);
    }
    try tmp.dir.deleteFile(io, ".tf-hw-probe.tmp");
    var iter_dir = try tmp.dir.openDir(io, ".", .{ .iterate = true });
    defer iter_dir.close(io);
    var iter = iter_dir.iterate();
    try std.testing.expect((try iter.next(io)) == null);
}

test "hw probe: R01-2 unavailable capability never executes delayed concurrency callback" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var gate = Gate{ .target = .before_worker_setup };
    caller_gate = &gate;
    defer caller_gate = null;
    defer gate.release.set(io);
    var vtable = io.vtable.*;
    vtable.concurrent = delayedConcurrent;
    vtable.now = delayedNow;
    var real = probe.RealProbe{
        .gpa = std.testing.allocator,
        .io = .{ .userdata = io.userdata, .vtable = &vtable },
        .dir = tmp.dir,
        .max_duration_ns = 40 * ms,
    };
    const started = std.Io.Clock.awake.now(io);
    const result = try real.runBounded(64 * 1024);
    try std.testing.expect(started.untilNow(io, .awake).toNanoseconds() < 500 * ms);
    try std.testing.expect(result.timed_out and !result.probed);
    try std.testing.expectEqual(@as(u32, 0), gate.caller_callbacks.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), real.lastCreatedName().len);
    const invalid: std.Io.Dir = .{ .handle = if (builtin.os.tag == .windows)
        std.os.windows.INVALID_HANDLE_VALUE
    else
        -1 };
    try std.testing.expect(bootstrap.duplicateDir(invalid) == null);
    if (builtin.os.tag == .windows) {
        try std.testing.expect(bootstrap.duplicateDir(.{ .handle = std.os.windows.GetCurrentProcess() }) == null);
        try std.testing.expect(bootstrap.duplicateDir(.{ .handle = std.os.windows.GetCurrentThread() }) == null);
    }
}
