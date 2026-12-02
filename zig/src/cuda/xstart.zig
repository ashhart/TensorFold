//! Start-up marks (TF_X_START_LOG), pinned weight uploads (TF_X_START_COPY) and weight hashes (TF_X_START_HASH).
const std = @import("std");
const environment = @import("sys").environment;

var state: std.atomic.Value(u8) = .init(0); // 0 unread, 1 off, 2 on

pub fn enabled() bool {
    const s = state.load(.monotonic);
    if (s != 0) return s == 2;
    const on = environment.read(bool, "TF_X_START_LOG", false) catch false;
    state.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn hashing() bool {
    return environment.read(bool, "TF_X_START_HASH", false) catch false;
}

/// TF_X_START_COPY as a thread count (0: off, the old path).
pub fn copyThreads() usize {
    return @min(environment.read(u32, "TF_X_START_COPY", 0) catch 0, 32);
}

/// A Qwen open's first mark, TF_X_EXE_PREHASH's hashing thread and TF_X_START_COPY's upload window.
pub fn openStart() void {
    mark("qwen open begins");
    @import("sys").file_identity.prehash();
    @import("start_copy.zig").begin();
}

pub fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.REALTIME, &ts);
    return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
}

pub fn monoNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

/// Time the uploads spent, split: host copy (memcpy out of the page cache), the device copy and its wait.
pub var copy_host_ns: std.atomic.Value(u64) = .init(0);
pub var copy_dev_ns: std.atomic.Value(u64) = .init(0);
pub var copy_bytes: std.atomic.Value(u64) = .init(0);
pub var copy_calls: std.atomic.Value(u64) = .init(0);
pub var quant_ns: std.atomic.Value(u64) = .init(0);

pub fn mark(comptime what: []const u8) void {
    markf(what, .{});
}

pub fn markf(comptime fmt: []const u8, args: anytype) void {
    if (!enabled()) return;
    const t = nowNs();
    const sec: u64 = @intCast(@divFloor(t, 1_000_000_000));
    const us: u64 = @intCast(@divFloor(@mod(t, 1_000_000_000), 1000));
    std.debug.print("[x-start] {d}.{d:0>6} " ++ fmt ++ " | copies {d} {d:.3} GB host {d:.3}s dev {d:.3}s quant {d:.3}s\n", .{ sec, us } ++ args ++ .{
        copy_calls.load(.monotonic),
        @as(f64, @floatFromInt(copy_bytes.load(.monotonic))) / 1e9,
        @as(f64, @floatFromInt(copy_host_ns.load(.monotonic))) / 1e9,
        @as(f64, @floatFromInt(copy_dev_ns.load(.monotonic))) / 1e9,
        @as(f64, @floatFromInt(quant_ns.load(.monotonic))) / 1e9,
    });
}
