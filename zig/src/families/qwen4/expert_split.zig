//! TF_QWEN4_EXPERT_SPLIT=1 (default off).
const std = @import("std");
const sys = @import("sys");

pub fn fromEnv() bool {
    return (sys.environment.read(bool, "TF_QWEN4_EXPERT_SPLIT", false) catch false);
}

const absent: u32 = 0xffff_ffff;
/// The most routed experts of one row this handles.
pub const max = 32;

pub const Trust = struct {
    /// Per slot: the key whose global scales it holds (those are written at a key's demand), or none.
    dressed: []usize,
    /// The late map, a row of the GPU's slot map beyond the layers.
    late: []u32,
    marked: [max]u32 = undefined,
    count: usize = 0,
    trusted: [max]bool = @splat(false),
    /// Routed experts left to the early pass, and recomputed by the late pass.
    early: u64 = 0,
    again: u64 = 0,

    pub fn init(a: std.mem.Allocator, slots: usize, late: []u32) !Trust {
        const dressed = try a.alloc(usize, slots);
        @memset(dressed, std.math.maxInt(usize));
        @memset(late, absent);
        return .{ .dressed = dressed, .late = late };
    }

    pub fn deinit(s: *Trust, a: std.mem.Allocator) void {
        std.debug.print("QWEN4_EXPERT_SPLIT early={d} late={d}\n", .{ s.early, s.again });
        a.free(s.dressed);
    }

    /// Before a decode demand (one row, or a token and its drafted successor) makes `keys` resident.
    pub fn before(s: *Trust, clock: anytype, keys: []const usize) void {
        for (keys, 0..) |key, i| {
            const at = clock.steady(key);
            s.trusted[i] = at != null and s.dressed[at.?] == key;
        }
    }

    /// Slot `at` is leased to `key`: whether its global scales still have to be written (it held another key's).
    pub fn dress(s: *Trust, at: usize, key: usize) bool {
        if (s.dressed[at] == key) return false;
        s.dressed[at] = key;
        return true;
    }

    /// After that demand: the late map names the slots of its experts that were not trusted.
    pub fn after(s: *Trust, map: []const i32, keys: []const usize, base: usize) void {
        for (s.marked[0..s.count]) |id| s.late[id] = absent;
        s.count = 0;
        for (keys, 0..) |key, i| {
            const id: u32 = @intCast(key - base);
            if (s.trusted[i]) {
                s.early += 1;
                continue;
            }
            if (s.late[id] != absent) continue;
            s.late[id] = @intCast(map[key]);
            s.marked[s.count] = id;
            s.count += 1;
            s.again += 1;
        }
    }
};

test "expert split: only an expert resident with its scales since before the last demand is left to the early pass" {
    const a = std.testing.allocator;
    const Clock = struct {
        steady_key: usize,
        pub fn steady(c: *const @This(), key: usize) ?usize {
            return if (key == c.steady_key or key == 21) key - 20 else null;
        }
    };
    var late: [9]u32 = undefined;
    var s = try Trust.init(a, 4, &late);
    defer a.free(s.dressed);
    // keys 20..22 of a layer whose keys start at 16 (ids 4..6) sit in slots 0..2; slot 0 was dressed for key 20
    try std.testing.expect(s.dress(0, 20));
    try std.testing.expect(!s.dress(0, 20));
    const map = @as([20]i32, @splat(-1)) ++ [_]i32{ 0, 1, 2 };
    // key 20: steady and dressed -> trusted; key 21: steady, never demanded in its slot -> late; key 22: not steady
    s.before(&Clock{ .steady_key = 20 }, &.{ 20, 21, 22 });
    s.after(&map, &.{ 20, 21, 22 }, 16);
    try std.testing.expectEqualSlices(u32, &.{ absent, absent, absent, absent, absent, 1, 2, absent, absent }, &late);
    try std.testing.expectEqual(1, s.early);
    // the next demand clears what it does not name
    s.before(&Clock{ .steady_key = 22 }, &.{22});
    s.after(&map, &.{22}, 16);
    try std.testing.expectEqualSlices(u32, &.{ absent, absent, absent, absent, absent, absent, 2, absent, absent }, &late);
}
