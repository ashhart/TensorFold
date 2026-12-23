//! Opt-in injectable clock and disk seams, so timing, spill and keepalive logic runs deterministically in tests.
const std = @import("std");

pub const MemFs = @import("mem_fs.zig").MemFs;

/// A monotonic nanosecond source; production code holds one instead of reading `std.Io.Clock` directly.
pub const Clock = struct {
    ctx: *anyopaque,
    now_fn: *const fn (*anyopaque) i96,

    pub fn nowNs(c: Clock) i96 {
        return c.now_fn(c.ctx);
    }
};

/// The production clock: the same awake clock `lane_idle_reclaim.step` reads.
pub const RealClock = struct {
    io: std.Io,

    pub fn clock(r: *RealClock) Clock {
        return .{ .ctx = r, .now_fn = now };
    }

    fn now(ctx: *anyopaque) i96 {
        const r: *RealClock = @ptrCast(@alignCast(ctx));
        return std.Io.Clock.awake.now(r.io).toNanoseconds();
    }
};

/// A clock that moves only when a test says so, including backward and to either end of the i96 range.
pub const FixedClock = struct {
    now_ns: i96,

    pub fn init(start_ns: i96) FixedClock {
        return .{ .now_ns = start_ns };
    }

    /// Saturates at the i96 range, so a walk to either extreme never trips a safety check.
    pub fn advance(f: *FixedClock, delta_ns: i96) void {
        f.now_ns +|= delta_ns;
    }

    pub fn set(f: *FixedClock, ns: i96) void {
        f.now_ns = ns;
    }

    pub fn clock(f: *FixedClock) Clock {
        return .{ .ctx = f, .now_fn = now };
    }

    fn now(ctx: *anyopaque) i96 {
        const f: *FixedClock = @ptrCast(@alignCast(ctx));
        return f.now_ns;
    }
};

/// Whole-file disk operations; `writeAtomic` either replaces the entry or leaves the old bytes in place.
pub const DiskOps = struct {
    ctx: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        readAlloc: *const fn (*anyopaque, std.mem.Allocator, []const u8) anyerror![]u8,
        writeAtomic: *const fn (*anyopaque, []const u8, []const u8) anyerror!void,
        remove: *const fn (*anyopaque, []const u8) anyerror!void,
        exists: *const fn (*anyopaque, []const u8) bool,
        totalBytes: *const fn (*anyopaque) u64,
    };

    /// Adapts any pointer whose type has the five methods, so an implementation never imports this file.
    pub fn of(impl: anytype) DiskOps {
        const T = @typeInfo(@TypeOf(impl)).pointer.child;
        const gen = struct {
            fn cast(ctx: *anyopaque) *T {
                return @ptrCast(@alignCast(ctx));
            }
            fn readImpl(ctx: *anyopaque, gpa: std.mem.Allocator, path: []const u8) anyerror![]u8 {
                return cast(ctx).readAlloc(gpa, path);
            }
            fn writeImpl(ctx: *anyopaque, path: []const u8, bytes: []const u8) anyerror!void {
                return cast(ctx).writeAtomic(path, bytes);
            }
            fn removeImpl(ctx: *anyopaque, path: []const u8) anyerror!void {
                return cast(ctx).remove(path);
            }
            fn existsImpl(ctx: *anyopaque, path: []const u8) bool {
                return cast(ctx).exists(path);
            }
            fn totalImpl(ctx: *anyopaque) u64 {
                return cast(ctx).totalBytes();
            }
            const vtable: VTable = .{
                .readAlloc = readImpl,
                .writeAtomic = writeImpl,
                .remove = removeImpl,
                .exists = existsImpl,
                .totalBytes = totalImpl,
            };
        };
        return .{ .ctx = impl, .vtable = &gen.vtable };
    }

    /// The caller owns the returned bytes.
    pub fn readAlloc(d: DiskOps, gpa: std.mem.Allocator, path: []const u8) anyerror![]u8 {
        return d.vtable.readAlloc(d.ctx, gpa, path);
    }

    pub fn writeAtomic(d: DiskOps, path: []const u8, bytes: []const u8) anyerror!void {
        return d.vtable.writeAtomic(d.ctx, path, bytes);
    }

    pub fn remove(d: DiskOps, path: []const u8) anyerror!void {
        return d.vtable.remove(d.ctx, path);
    }

    pub fn exists(d: DiskOps, path: []const u8) bool {
        return d.vtable.exists(d.ctx, path);
    }

    pub fn totalBytes(d: DiskOps) u64 {
        return d.vtable.totalBytes(d.ctx);
    }
};

/// The bundle a seam-aware component takes in place of ambient clock and filesystem access.
pub const Env = struct {
    clock: Clock,
    disk: DiskOps,
};

/// SSE keepalive keyed on bytes written to the wire, never on engine or mailbox progress (#7533).
pub const KeepaliveGate = struct {
    /// Non-positive intervals disable keepalives without panicking.
    interval_ns: i96,
    last_wire_ns: i96,

    pub fn init(interval_ns: i96, clock: Clock) KeepaliveGate {
        return .{ .interval_ns = interval_ns, .last_wire_ns = clock.nowNs() };
    }

    /// Call after any bytes reach the socket, the keepalive comment itself included.
    pub fn noteWireBytes(g: *KeepaliveGate, clock: Clock) void {
        g.last_wire_ns = clock.nowNs();
    }

    /// A clock that moved backward re-anchors the silence instead of firing; i128 keeps extremes from overflowing.
    pub fn shouldEmitKeepalive(g: *KeepaliveGate, clock: Clock) bool {
        if (g.interval_ns <= 0) return false;
        const now = clock.nowNs();
        const silent = @as(i128, now) - g.last_wire_ns;
        if (silent < 0) {
            g.last_wire_ns = now;
            return false;
        }
        return silent >= g.interval_ns;
    }
};

const testing = std.testing;
const min_ns = std.math.minInt(i96);
const max_ns = std.math.maxInt(i96);

test "env seam: FixedClock moves only on request, backward and to both i96 extremes" {
    var fixed: FixedClock = .init(-5);
    const c = fixed.clock();
    try testing.expectEqual(@as(i96, -5), c.nowNs());
    try testing.expectEqual(@as(i96, -5), c.nowNs());
    fixed.advance(7);
    try testing.expectEqual(@as(i96, 2), c.nowNs());
    fixed.advance(-10 * std.time.ns_per_s);
    try testing.expectEqual(@as(i96, 2 - 10 * std.time.ns_per_s), c.nowNs());
    fixed.set(max_ns - 1);
    fixed.advance(max_ns);
    try testing.expectEqual(@as(i96, max_ns), c.nowNs());
    fixed.set(min_ns + 1);
    fixed.advance(min_ns);
    try testing.expectEqual(@as(i96, min_ns), c.nowNs());
    var other: FixedClock = .init(0);
    try testing.expectEqual(@as(i96, 0), other.clock().nowNs());
    try testing.expectEqual(@as(i96, min_ns), c.nowNs());
}

test "env seam: RealClock reads the awake clock and never runs backward" {
    var real: RealClock = .{ .io = testing.io };
    const c = real.clock();
    const first = c.nowNs();
    const second = c.nowNs();
    try testing.expect(second >= first);
}

test "env seam: Env carries a MemFs through DiskOps" {
    var fs: MemFs = .init(testing.allocator, 16);
    defer fs.deinit();
    var fixed: FixedClock = .init(42);
    const env: Env = .{ .clock = fixed.clock(), .disk = .of(&fs) };
    try env.disk.writeAtomic("a", "abc");
    try testing.expect(env.disk.exists("a"));
    try testing.expectEqual(@as(u64, 3), env.disk.totalBytes());
    const got = try env.disk.readAlloc(testing.allocator, "a");
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("abc", got);
    try env.disk.remove("a");
    try testing.expect(!env.disk.exists("a"));
    try testing.expectError(error.FileNotFound, env.disk.remove("a"));
    try testing.expectEqual(@as(i96, 42), env.clock.nowNs());
}

test "env seam: KeepaliveGate fires at the interval, re-anchors on a backward jump, and spans the i96 range" {
    var fixed: FixedClock = .init(1000);
    const c = fixed.clock();
    var gate: KeepaliveGate = .init(15, c);
    fixed.advance(14);
    try testing.expect(!gate.shouldEmitKeepalive(c));
    fixed.advance(1);
    try testing.expect(gate.shouldEmitKeepalive(c));
    fixed.set(990);
    try testing.expect(!gate.shouldEmitKeepalive(c));
    try testing.expectEqual(@as(i96, 990), gate.last_wire_ns);
    fixed.advance(15);
    try testing.expect(gate.shouldEmitKeepalive(c));
    fixed.set(min_ns);
    gate.noteWireBytes(c);
    fixed.set(max_ns);
    try testing.expect(gate.shouldEmitKeepalive(c));
    gate.noteWireBytes(c);
    try testing.expect(!gate.shouldEmitKeepalive(c));
}

test "env seam: KeepaliveGate with a zero, negative or minInt interval never fires and never panics" {
    var fixed: FixedClock = .init(0);
    const c = fixed.clock();
    for ([_]i96{ 0, -1, min_ns }) |interval| {
        fixed.set(1000);
        var gate: KeepaliveGate = .init(interval, c);
        try testing.expectEqual(interval, gate.interval_ns);
        try testing.expectEqual(@as(i96, 1000), gate.last_wire_ns);
        try testing.expect(!gate.shouldEmitKeepalive(c));
        fixed.advance(1);
        try testing.expect(!gate.shouldEmitKeepalive(c));
        fixed.advance(900 * std.time.ns_per_s);
        try testing.expect(!gate.shouldEmitKeepalive(c));
        gate.noteWireBytes(c);
        try testing.expectEqual(@as(i96, 1000 + 1 + 900 * std.time.ns_per_s), gate.last_wire_ns);
        try testing.expect(!gate.shouldEmitKeepalive(c));
        fixed.set(-5);
        try testing.expect(!gate.shouldEmitKeepalive(c));
        fixed.advance(max_ns);
        try testing.expect(!gate.shouldEmitKeepalive(c));
        fixed.set(min_ns);
        gate.noteWireBytes(c);
        try testing.expect(!gate.shouldEmitKeepalive(c));
        fixed.set(max_ns);
        try testing.expect(!gate.shouldEmitKeepalive(c));
        gate.noteWireBytes(c);
        fixed.set(min_ns);
        try testing.expect(!gate.shouldEmitKeepalive(c));
        var edge: KeepaliveGate = .init(interval, c);
        fixed.set(max_ns);
        try testing.expect(!edge.shouldEmitKeepalive(c));
    }
}
