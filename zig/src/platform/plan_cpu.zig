//! The CPU the plan thread pinned itself to (TF_TP_PLAN_PIN), and the way off it for threads that thread starts.

const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const Set = linux.cpu_set_t;

/// Capture the parent thread's pre-pin affinity only for workers it spawns.
pub const Pin = struct {
    before: Set,
    cpu: u32,
    proxy: ?u32,
};
pub threadlocal var current: ?Pin = null;

/// The CPUs the calling thread may run on; none where Linux does not say.
pub fn allowed() Set {
    var set: Set = @splat(0);
    if (comptime builtin.os.tag == .linux) _ = linux.sched_getaffinity(0, @sizeOf(Set), &set);
    return set;
}

/// Leave the plan CPU if the worker inherited that pin.
pub fn leave(inherited: ?Pin) bool {
    if (comptime builtin.os.tag != .linux) return false;
    const pin = inherited orelse return false;
    const now = allowed();
    if (!has(now, pin.cpu)) return false;
    var count: usize = 0;
    for (now) |word| count += @popCount(word);
    if (count != 1) return false;
    const set = others(pin.before, pin.cpu, pin.proxy, capacity) orelse return false;
    linux.sched_setaffinity(0, &set) catch return false;
    return true;
}

/// Prefer faster CPUs, falling back to any available outside the plan and proxy pair.
fn others(set: Set, cpu: u32, avoid: ?u32, capacityOf: *const fn (u32) ?u32) ?Set {
    var low: u32 = std.math.maxInt(u32);
    var high: u32 = 0;
    for (0..@bitSizeOf(Set)) |i| if (has(set, i)) {
        const c = capacityOf(@intCast(i)) orelse continue;
        low = @min(low, c);
        high = @max(high, c);
    };
    var fast: Set = @splat(0);
    var any: Set = @splat(0);
    var n: [2]usize = .{ 0, 0 };
    for (0..@bitSizeOf(Set)) |i| if (has(set, i) and i != cpu and avoid != @as(u32, @intCast(i))) {
        add(&any, i);
        n[1] += 1;
        if (capacityOf(@intCast(i))) |c| if (2 * @as(u64, c) < @as(u64, low) + high) continue;
        add(&fast, i);
        n[0] += 1;
    };
    return if (n[0] > 0) fast else if (n[1] > 0) any else null;
}

fn add(set: *Set, i: usize) void {
    set[i / @bitSizeOf(usize)] |= @as(usize, 1) << @intCast(i % @bitSizeOf(usize));
}

fn has(set: Set, i: usize) bool {
    return set[i / @bitSizeOf(usize)] >> @intCast(i % @bitSizeOf(usize)) & 1 != 0;
}

/// Linux's cpu_capacity of one CPU; null where the system does not tell them apart.
pub fn capacity(cpu: u32) ?u32 {
    var pb: [64]u8 = undefined;
    const path = std.fmt.bufPrintSentinel(&pb, "/sys/devices/system/cpu/cpu{d}/cpu_capacity", .{cpu}, 0) catch return null;
    const rc = linux.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(rc) != .SUCCESS) return null;
    const fd: i32 = @intCast(rc);
    defer _ = linux.close(fd);
    var b: [16]u8 = undefined;
    const n = linux.read(fd, &b, b.len);
    if (linux.errno(n) != .SUCCESS) return null;
    return std.fmt.parseInt(u32, std.mem.trim(u8, b[0..n], " \n"), 10) catch null;
}

test "threads of the plan thread get the other fast CPUs, not its own or the proxy's" {
    const Spark = struct { // 0-4 and 10-14 slow; 5-9 and 15-19 fast, in small steps
        fn of(c: u32) ?u32 {
            return if (c % 10 < 5) 718 else 990 + c;
        }
        fn same(_: u32) ?u32 {
            return 1024;
        }
        fn unknown(_: u32) ?u32 {
            return null;
        }
    };
    var all: Set = @splat(0);
    all[0] = 0xFFFFF;
    try std.testing.expectEqual(@as(usize, 0x703E0), others(all, 19, 15, Spark.of).?[0]);
    try std.testing.expectEqual(@as(usize, 0x783E0), others(all, 19, null, Spark.of).?[0]);
    try std.testing.expectEqual(@as(usize, 0x7FFFF), others(all, 19, null, Spark.same).?[0]);
    try std.testing.expectEqual(@as(usize, 0x7FFFF), others(all, 19, null, Spark.unknown).?[0]);
    all[0] = 1 << 19;
    try std.testing.expectEqual(@as(?Set, null), others(all, 19, null, Spark.of));
    all[0] = 1 << 19 | 1 << 15 | 0x1F; // a container with slow CPUs only beside the two that are taken
    try std.testing.expectEqual(@as(usize, 0x1F), others(all, 19, 15, Spark.of).?[0]);
    all = @splat(0);
    all[2] = 0b1100; // CPUs 130 and 131
    try std.testing.expectEqual(@as(usize, 0b1000), others(all, 130, null, Spark.same).?[2]);
}
