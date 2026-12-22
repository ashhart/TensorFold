//! Opt-in RAM copies of checked SSD payloads with lossless compression; low memory or corruption drops copies.
const std = @import("std");
const builtin = @import("builtin");
const sys = @import("sys");
const chain = @import("rows_chain.zig");
const file = @import("rows_file.zig");
const comp = @import("prompt_cache_compress.zig");

pub const Cache = struct {
    const Key = struct { name: chain.Name, kind: file.Kind };
    const Entry = struct { stored: comp.StoredPayload };
    entries: std.AutoHashMapUnmanaged(Key, Entry) = .empty,
    configured: bool = false,
    compress: bool = false,
    floor_bytes: u64 = 0,
    raw_bytes: u64 = 0,
    stored_bytes: u64 = 0,
    corrupt_evictions: u64 = 0,
    test_gauge: ?*const fn () ?u64 = null,

    pub fn deinit(c: *Cache, gpa: std.mem.Allocator) void {
        c.clear(gpa);
        c.entries.deinit(gpa);
        c.entries = .empty;
    }

    pub fn has(c: *Cache, gpa: std.mem.Allocator, name: chain.Name, kind: file.Kind) bool {
        c.configure();
        if (c.floor_bytes == 0 or !c.room(gpa)) return false;
        return c.entries.contains(.{ .name = name, .kind = kind });
    }

    /// Borrowed raw view for uncompressed entries only; fails closed and evicts on CRC-32 corruption.
    pub fn get(c: *Cache, gpa: std.mem.Allocator, name: chain.Name, kind: file.Kind) ?[]const u8 {
        c.configure();
        if (c.floor_bytes == 0 or !c.room(gpa)) return null;
        const entry = c.entries.get(.{ .name = name, .kind = kind }) orelse return null;
        if (entry.stored.compressed) return null;
        if (entry.stored.data.len != entry.stored.raw_len or comp.crc32(entry.stored.data) != entry.stored.raw_crc32) {
            c.corrupt_evictions += 1;
            c.invalidate(gpa, name, kind);
            return null;
        }
        return entry.stored.data;
    }

    /// Restores a verified uncompressed copy of a cached entry; fails closed and evicts on corruption.
    pub fn readAlloc(c: *Cache, gpa: std.mem.Allocator, name: chain.Name, kind: file.Kind) ?[]u8 {
        c.configure();
        if (c.floor_bytes == 0 or !c.room(gpa)) return null;
        const entry = c.entries.get(.{ .name = name, .kind = kind }) orelse return null;
        return entry.stored.restoreAlloc(gpa) catch |err| {
            if (err != error.OutOfMemory) {
                c.corrupt_evictions += 1;
                c.invalidate(gpa, name, kind);
            }
            return null;
        };
    }

    /// Cache failures never fail a correct SSD restore.
    pub fn remember(c: *Cache, gpa: std.mem.Allocator, name: chain.Name, kind: file.Kind, payload: []const u8) void {
        c.configure();
        if (c.floor_bytes == 0 or !c.room(gpa)) return;
        const key: Key = .{ .name = name, .kind = kind };
        if (c.entries.contains(key)) return;
        var stored = comp.StoredPayload.encode(gpa, payload, .auto, c.compress) catch return;
        c.entries.put(gpa, key, .{ .stored = stored }) catch {
            stored.deinit(gpa);
            return;
        };
        c.raw_bytes += stored.raw_len;
        c.stored_bytes += stored.storedBytes();
        _ = c.room(gpa);
    }

    /// Optional retained payload memory is admitted separately from bounded disk-copy staging.
    pub fn allocate(c: *Cache, gpa: std.mem.Allocator, bytes: u64) ?[]u8 {
        c.configure();
        if (c.floor_bytes == 0 or !c.room(gpa)) return null;
        if (bytes > std.math.maxInt(usize)) return null;
        return gpa.alloc(u8, @intCast(bytes)) catch null;
    }

    /// Takes ownership only of a checked payload; pressure or duplicate keys release the admitted copy.
    pub fn rememberOwned(c: *Cache, gpa: std.mem.Allocator, name: chain.Name, kind: file.Kind, payload: []u8) void {
        c.configure();
        const key: Key = .{ .name = name, .kind = kind };
        if (!c.room(gpa) or c.entries.contains(key)) {
            gpa.free(payload);
            return;
        }
        var stored = comp.StoredPayload.encodeOwned(gpa, payload, .auto, c.compress) catch {
            gpa.free(payload);
            return;
        };
        c.entries.put(gpa, key, .{ .stored = stored }) catch {
            stored.deinit(gpa);
            return;
        };
        c.raw_bytes += stored.raw_len;
        c.stored_bytes += stored.storedBytes();
        _ = c.room(gpa);
    }

    pub fn invalidate(c: *Cache, gpa: std.mem.Allocator, name: chain.Name, kind: file.Kind) void {
        if (c.entries.fetchRemove(.{ .name = name, .kind = kind })) |old| {
            var stored = old.value.stored;
            c.raw_bytes -|= stored.raw_len;
            c.stored_bytes -|= stored.storedBytes();
            stored.deinit(gpa);
        }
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
        c.compress = comp.enabledFromEnv(c.compress);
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
        while (values.next()) |entry| entry.stored.deinit(gpa);
        c.entries.deinit(gpa);
        c.entries = .empty;
        c.raw_bytes = 0;
        c.stored_bytes = 0;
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

test "RAM read cache: compression defaults off, env one opts in, and both verify exact bytes" {
    const t = std.testing;
    const env_name = "TF_KV_COMPRESS_LOSSLESS";
    const old = if (sys.getenv(env_name)) |v| try t.allocator.dupeSentinel(u8, v, 0) else null;
    defer if (old) |v| {
        _ = sys.env.setenv(env_name, v, 1);
        t.allocator.free(v);
    } else {
        _ = sys.env.unsetenv(env_name);
    };
    const Case = struct { env: ?[:0]const u8, enabled: bool = false };
    for ([_]Case{ .{ .env = null }, .{ .env = "0" }, .{ .env = "1", .enabled = true } }) |case| {
        try t.expectEqual(@as(c_int, 0), if (case.env) |v| sys.env.setenv(env_name, v, 1) else sys.env.unsetenv(env_name));
        var c: Cache = .{ .test_gauge = testAvailable };
        defer c.deinit(t.allocator);
        c.configure();
        try t.expectEqual(case.enabled, c.compress);
        c.floor_bytes = 64;
        test_free = 1 << 20;
        const name: chain.Name = @splat(9);
        const raw: [4096]u8 = @splat(0);
        c.remember(t.allocator, name, .block, &raw);
        try t.expectEqual(@as(u64, raw.len), c.raw_bytes);
        if (case.enabled) try t.expect(c.stored_bytes < raw.len) else try t.expectEqual(raw.len, c.stored_bytes);
        const restored = c.readAlloc(t.allocator, name, .block) orelse return error.CacheMiss;
        defer t.allocator.free(restored);
        try t.expectEqualSlices(u8, &raw, restored);
        var entries = c.entries.valueIterator();
        entries.next().?.stored.data[0] ^= 1;
        try t.expect(c.readAlloc(t.allocator, name, .block) == null);
        try t.expectEqual(@as(u64, 1), c.corrupt_evictions);
    }
}
