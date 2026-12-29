//! Optional direct header reads during Engram cache-hit runs on Linux.
const std = @import("std");
const linux = std.os.linux;
const page = @import("engram_rows.zig").page;
const nowNs = @import("engram_io.zig").nowNs;
const ms = std.time.ns_per_ms;

const Window = struct {
    interval: u64,
    until: u64 = 0,
    due: u64 = 0,

    fn touch(w: *Window, now: u64, submitted: bool) void {
        if (now >= w.until or submitted) w.due = now + w.interval;
        w.until = now + 250 * ms;
    }

    fn delay(w: Window, now: u64) ?u64 {
        if (now >= w.until) return null;
        return @min(w.until, w.due) -| now;
    }
};

pub const Keepalive = struct {
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    cv: std.c.pthread_cond_t = .{},
    fd: linux.fd_t,
    window: Window,
    stop: bool = false,
    thread: std.Thread = undefined,

    pub fn start(gpa: std.mem.Allocator, fd: linux.fd_t, interval_ms: u32) !*Keepalive {
        const k = try gpa.create(Keepalive);
        errdefer gpa.destroy(k);
        k.* = .{ .fd = fd, .window = .{ .interval = @as(u64, interval_ms) * ms } };
        k.thread = try std.Thread.spawn(.{ .stack_size = 1 << 20 }, run, .{k});
        return k;
    }

    pub fn touch(k: *Keepalive, submitted: bool) void {
        _ = std.c.pthread_mutex_lock(&k.mu);
        defer _ = std.c.pthread_mutex_unlock(&k.mu);
        const now = nowNs();
        const idle = now >= k.window.until;
        k.window.touch(now, submitted);
        if (idle) _ = std.c.pthread_cond_signal(&k.cv);
    }

    pub fn deinit(k: *Keepalive, gpa: std.mem.Allocator) void {
        _ = std.c.pthread_mutex_lock(&k.mu);
        k.stop = true;
        _ = std.c.pthread_cond_signal(&k.cv);
        _ = std.c.pthread_mutex_unlock(&k.mu);
        k.thread.join();
        _ = std.c.pthread_cond_destroy(&k.cv);
        _ = std.c.pthread_mutex_destroy(&k.mu);
        gpa.destroy(k);
    }

    fn run(k: *Keepalive) void {
        var buf: [page]u8 align(page) = undefined;
        _ = std.c.pthread_mutex_lock(&k.mu);
        defer _ = std.c.pthread_mutex_unlock(&k.mu);
        while (!k.stop) {
            const wait = k.window.delay(nowNs()) orelse {
                _ = std.c.pthread_cond_wait(&k.cv, &k.mu);
                continue;
            };
            _ = std.c.pthread_mutex_unlock(&k.mu);
            if (wait > 0) {
                _ = linux.nanosleep(&.{ .sec = 0, .nsec = @intCast(@min(wait, 25 * ms)) }, null);
                _ = std.c.pthread_mutex_lock(&k.mu);
                continue;
            }
            const n = @import("engram_dio.zig").pread(k.fd, &buf, page, 0);
            _ = std.c.pthread_mutex_lock(&k.mu);
            if (n != page) {
                if (!@import("builtin").is_test) std.log.scoped(.dsv41).warn("Engram keepalive header read failed, stopping worker", .{});
                return;
            }
            k.window.due = nowNs() + k.window.interval;
        }
    }
};

test "idle Engram reads stop and submitted reads reset the keepalive deadline" {
    var w: Window = .{ .interval = 25 * ms };
    try std.testing.expect(w.delay(0) == null);
    w.touch(0, false);
    w.touch(20 * ms, false);
    try std.testing.expectEqual(5 * ms, w.delay(20 * ms).?);
    try std.testing.expectEqual(0, w.delay(25 * ms).?);
    w.touch(25 * ms, true);
    try std.testing.expectEqual(25 * ms, w.delay(25 * ms).?);
    try std.testing.expect(w.delay(275 * ms) == null);
    w.touch(300 * ms, false);
    try std.testing.expectEqual(25 * ms, w.delay(300 * ms).?);
}

test "Engram keepalive joins on idle and active shutdown" {
    const gpa = std.testing.allocator;
    for ([_]bool{ false, true }) |active| {
        const k = try Keepalive.start(gpa, -1, 100);
        if (active) k.touch(false);
        k.deinit(gpa);
    }
}
