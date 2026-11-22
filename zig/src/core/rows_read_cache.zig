//! Opt-in RAM copies of checked SSD payloads; low or unknown free memory drops every copy.
const std = @import("std");
const builtin = @import("builtin");
const sys = @import("sys");
const chain = @import("rows_chain.zig");
const file = @import("rows_file.zig");

pub const Cache = struct {
    const Key = struct { name: chain.Name, kind: file.Kind };
    const Entry = struct { payload: []u8 };
    entries: std.AutoHashMapUnmanaged(Key, Entry) = .empty,
    configured: bool = false,
    floor_bytes: u64 = 0,
    test_gauge: ?*const fn () ?u64 = null,

    pub fn deinit(c: *Cache, gpa: std.mem.Allocator) void {
        c.clear(gpa);
        c.entries.deinit(gpa);
        c.entries = .empty;
    }

    /// Only payload allocations are counted; a missing gauge conservatively keeps no cache.
    pub fn get(c: *Cache, gpa: std.mem.Allocator, name: chain.Name, kind: file.Kind) ?[]const u8 {
        c.configure();
        if (c.floor_bytes == 0 or !c.room(gpa)) return null;
        return if (c.entries.get(.{ .name = name, .kind = kind })) |entry| entry.payload else null;
    }

    /// Cache failures never fail a correct SSD restore.
    pub fn remember(c: *Cache, gpa: std.mem.Allocator, name: chain.Name, kind: file.Kind, payload: []const u8) void {
        c.configure();
        if (c.floor_bytes == 0 or !c.room(gpa)) return;
        if (c.entries.contains(.{ .name = name, .kind = kind })) return;
        const copy = gpa.dupe(u8, payload) catch return;
        c.entries.put(gpa, .{ .name = name, .kind = kind }, .{ .payload = copy }) catch {
            gpa.free(copy);
            return;
        };
        _ = c.room(gpa);
    }

    /// Optional retained payload memory is admitted separately from bounded disk-copy staging.
    pub fn allocate(c: *Cache, gpa: std.mem.Allocator, bytes: u64) ?[]u8 {
        c.configure();
        if (c.floor_bytes == 0 or !c.room(gpa)) return null;
        const free = c.available() orelse return null;
        if (bytes > free -| c.floor_bytes or bytes > std.math.maxInt(usize)) return null;
        return gpa.alloc(u8, @intCast(bytes)) catch null;
    }

    /// Takes ownership only of a checked payload; pressure or duplicate keys release the admitted copy.
    pub fn rememberOwned(c: *Cache, gpa: std.mem.Allocator, name: chain.Name, kind: file.Kind, payload: []u8) void {
        const key: Key = .{ .name = name, .kind = kind };
        if (!c.room(gpa) or c.entries.contains(key)) {
            gpa.free(payload);
            return;
        }
        c.entries.put(gpa, key, .{ .payload = payload }) catch gpa.free(payload);
        _ = c.room(gpa);
    }

    pub fn invalidate(c: *Cache, gpa: std.mem.Allocator, name: chain.Name, kind: file.Kind) void {
        if (c.entries.fetchRemove(.{ .name = name, .kind = kind })) |old| gpa.free(old.value.payload);
    }

    /// A removed block file can have many full names sharing its stem; remove every one, or all on OOM.
    pub fn invalidateStem(c: *Cache, gpa: std.mem.Allocator, stem: chain.Stem) void {
        var gone: std.ArrayList(Key) = .empty;
        defer gone.deinit(gpa);
        var it = c.entries.keyIterator();
        while (it.next()) |key| if (key.kind == .block and std.mem.eql(u8, key.name[0..16], &stem)) gone.append(gpa, key.*) catch {
            c.clear(gpa);
            return;
        };
        for (gone.items) |key| c.invalidate(gpa, key.name, key.kind);
    }

    /// The floor is checked before each lookup/copy and after each allocation.
    pub fn enforce(c: *Cache, gpa: std.mem.Allocator) void {
        _ = c.room(gpa);
    }

    fn configure(c: *Cache) void {
        if (c.configured) return;
        c.configured = true;
        const mib = sys.environment.read(u64, "TENSORFOLD_ROWS_RAM_CACHE_FLOOR_MIB", 0) catch 0;
        const bytes = @mulWithOverflow(mib, 1024 * 1024);
        c.floor_bytes = if (bytes[1] == 0) bytes[0] else std.math.maxInt(u64);
    }

    fn available(c: *const Cache) ?u64 {
        if (c.test_gauge) |gauge| return gauge();
        return switch (builtin.os.tag) {
            .linux => if (sys.memory_policy.linux_pressure.readAt("/proc")) |reading| reading.available else null,
            .macos => if (@import("paced_read.zig").memory()) |reading| reading.room() else null,
            else => null,
        };
    }

    fn room(c: *Cache, gpa: std.mem.Allocator) bool {
        if (c.floor_bytes == 0) return false;
        const free = c.available() orelse {
            c.clear(gpa);
            return false;
        };
        if (free < c.floor_bytes) {
            c.clear(gpa);
            return false;
        }
        return true;
    }

    pub fn clear(c: *Cache, gpa: std.mem.Allocator) void {
        var values = c.entries.valueIterator();
        while (values.next()) |entry| gpa.free(entry.payload);
        c.entries.deinit(gpa);
        c.entries = .empty;
    }
};

var test_free: u64 = 0;
fn testAvailable() ?u64 {
    return test_free;
}

test "RAM read cache: owned exact bytes, key isolation, and floor eviction" {
    const t = std.testing;
    var c: Cache = .{ .configured = true, .floor_bytes = 64, .test_gauge = testAvailable };
    defer c.deinit(t.allocator);
    test_free = 128;
    const name: chain.Name = @splat(7);
    var original = [_]u8{ 1, 2, 3, 4, 5 };
    c.remember(t.allocator, name, .state, &original);
    c.remember(t.allocator, name, .block, &original);
    try t.expectEqualSlices(u8, &original, c.get(t.allocator, name, .state).?);
    c.invalidateStem(t.allocator, name[0..16].*);
    try t.expectEqual(@as(usize, 1), c.entries.count());
    try t.expect(c.get(t.allocator, name, .block) == null);
    c.remember(t.allocator, name, .block, &original);
    try t.expectEqual(@as(usize, 2), c.entries.count());
    original[0] = 9;
    try t.expectEqualSlices(u8, &.{ 1, 2, 3, 4, 5 }, c.get(t.allocator, name, .state).?);
    test_free = 63;
    try t.expect(c.get(t.allocator, name, .state) == null);
    try t.expectEqual(@as(usize, 0), c.entries.count());
    test_free = 128;
    c.remember(t.allocator, name, .state, &original);
    c.invalidate(t.allocator, name, .state);
    try t.expectEqual(@as(usize, 0), c.entries.count());
}
