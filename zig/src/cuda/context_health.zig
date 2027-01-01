//! Sticky device faults belong to the retained CUDA context, shared across its streams and host threads.
const std = @import("std");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const Entry = struct { driver: usize = 0, context: abi.Context = null, refs: usize = 0, fault: abi.Result = 0 };
var entries: [64]Entry = @splat(.{});
var faulted_count: std.atomic.Value(usize) = .init(0);
var mutex: std.atomic.Mutex = .unlocked;

/// CUDA reports these asynchronous execution faults as requiring context destruction before further work.
pub fn sticky(code: abi.Result) bool {
    return switch (code) {
        214, 700, 702, 709, 710, 714, 715, 716, 717, 718, 719 => true,
        else => false,
    };
}

/// Register before the context escapes; a second retain cannot clear an existing fault.
pub fn retain(d: *const Driver, context: abi.Context) !void {
    while (!mutex.tryLock()) std.Thread.yield() catch {};
    defer mutex.unlock();
    for (&entries) |*e| if (e.refs > 0 and e.driver == @intFromPtr(d) and e.context == context) {
        e.refs += 1;
        return;
    };
    for (&entries) |*e| if (e.refs == 0) {
        e.* = .{ .driver = @intFromPtr(d), .context = context, .refs = 1 };
        return;
    };
    return error.OutOfMemory;
}

/// Only the last owner removes a context; an engine close/reopen must still pass the driver's load checks.
pub fn release(d: *const Driver, context: abi.Context) void {
    while (!mutex.tryLock()) std.Thread.yield() catch {};
    defer mutex.unlock();
    for (&entries) |*e| if (e.refs > 0 and e.driver == @intFromPtr(d) and e.context == context) {
        e.refs -= 1;
        if (e.refs == 0) {
            if (e.fault != 0) _ = faulted_count.fetchSub(1, .release);
            e.* = .{};
        }
        return;
    };
}

pub fn observe(d: *const Driver, context: abi.Context, code: abi.Result) void {
    if (!sticky(code)) return;
    while (!mutex.tryLock()) std.Thread.yield() catch {};
    defer mutex.unlock();
    for (&entries) |*e| if (e.refs > 0 and e.driver == @intFromPtr(d) and e.context == context) {
        if (e.fault == 0) {
            e.fault = code;
            _ = faulted_count.fetchAdd(1, .release);
        }
        return;
    };
}

pub fn faultedCount() usize {
    return faulted_count.load(.acquire);
}

/// Host-only readiness: lock-free fast path when no context is faulted, per-context lookup otherwise.
pub fn healthy(d: *const Driver, context: abi.Context) bool {
    if (faulted_count.load(.acquire) == 0) return true;
    while (!mutex.tryLock()) std.Thread.yield() catch {};
    defer mutex.unlock();
    for (entries) |e| if (e.refs > 0 and e.driver == @intFromPtr(d) and e.context == context) return e.fault == 0;
    return true;
}

test "CUDA context health: sticky faults survive success and another retain; other contexts and 800 stay healthy" {
    var d: Driver = undefined;
    const first: abi.Context = @ptrFromInt(0x3251);
    const other: abi.Context = @ptrFromInt(0x3252);
    try retain(&d, first);
    defer release(&d, first);
    try retain(&d, other);
    defer release(&d, other);
    const old = @import("copy_source.zig").current();
    defer @import("copy_source.zig").setCurrent(old);
    @import("copy_source.zig").setCurrent(first);
    try std.testing.expectError(error.CudaFailed, d.result(800));
    try std.testing.expect(healthy(&d, first));
    try std.testing.expectError(error.OutOfDeviceMemory, d.result(2));
    try std.testing.expect(healthy(&d, first));
    try std.testing.expectError(error.CudaContextLost, d.result(700));
    try d.result(0);
    try retain(&d, first);
    try std.testing.expect(!healthy(&d, first));
    release(&d, first);
    try std.testing.expect(!healthy(&d, first));
    try std.testing.expect(healthy(&d, other));
    for ([_]abi.Result{ 214, 700, 702, 709, 710, 714, 715, 716, 717, 718, 719 }) |code| try std.testing.expect(sticky(code));
    for ([_]abi.Result{ 0, 1, 2, 600, 701, 800, 801 }) |code| try std.testing.expect(!sticky(code));
}

test "CUDA context health: exhausted custody refuses another context before it can escape" {
    var d: Driver = undefined;
    var held: usize = 0;
    defer for (0..held) |i| release(&d, @ptrFromInt(0x10000 + i));
    for (0..64) |i| {
        try retain(&d, @ptrFromInt(0x10000 + i));
        held += 1;
    }
    try std.testing.expectError(error.OutOfMemory, retain(&d, @ptrFromInt(0x20000)));
}

test "CUDA context health: faultedCount fast path tracks cross-thread faults and clears on final release" {
    var d: Driver = undefined;
    const c1: abi.Context = @ptrFromInt(0x4101);
    const c2: abi.Context = @ptrFromInt(0x4102);
    try std.testing.expectEqual(@as(usize, 0), faultedCount());
    try retain(&d, c1);
    try retain(&d, c2);
    defer release(&d, c2);
    try std.testing.expect(healthy(&d, c1) and healthy(&d, c2));

    const FaultWorker = struct {
        fn run(drv: *const Driver, ctx: abi.Context) void {
            observe(drv, ctx, 700);
            observe(drv, ctx, 719); // duplicate sticky fault on same context must not double-count
        }
    };
    const th = try std.Thread.spawn(.{}, FaultWorker.run, .{ &d, c1 });
    th.join();
    try std.testing.expectEqual(@as(usize, 1), faultedCount());
    try std.testing.expect(!healthy(&d, c1));
    try std.testing.expect(healthy(&d, c2));

    // A second retain + release keeps the fault counted until the final owner releases.
    try retain(&d, c1);
    release(&d, c1);
    try std.testing.expectEqual(@as(usize, 1), faultedCount());
    try std.testing.expect(!healthy(&d, c1));
    release(&d, c1);
    try std.testing.expectEqual(@as(usize, 0), faultedCount());
    try std.testing.expect(healthy(&d, c2));
}
