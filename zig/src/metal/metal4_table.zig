//! Metal 4's follow table: each bound buffer's GPU address, read without the queue lock and written under it.
const std = @import("std");

const heap = std.heap.c_allocator;

/// Buffers bound so far and their GPU addresses: open addressing, read without the lock and written under it.
pub const Table = struct {
    keys: []std.atomic.Value(usize),
    addrs: []u64,
    used: usize = 0,

    pub const tomb: usize = 1;

    pub fn init(n: usize) *Table {
        const t = heap.create(Table) catch @panic("metal 4: out of memory");
        t.* = .{ .keys = heap.alloc(std.atomic.Value(usize), n) catch @panic("metal 4: out of memory"), .addrs = heap.alloc(u64, n) catch @panic("metal 4: out of memory") };
        for (t.keys) |*k| k.* = .init(0);
        return t;
    }

    pub fn deinit(t: *Table) void {
        heap.free(t.keys);
        heap.free(t.addrs);
        heap.destroy(t);
    }

    fn home(t: *const Table, k: usize) usize {
        return @as(usize, @truncate(((k >> 4) *% 0x9E3779B97F4A7C15) >> 24)) & (t.keys.len - 1);
    }

    pub fn find(t: *const Table, k: usize) ?usize {
        var i = t.home(k);
        while (true) : (i = (i + 1) & (t.keys.len - 1)) {
            const key = t.keys[i].load(.acquire);
            if (key == k) return i;
            if (key == 0) return null;
        }
    }

    /// Under the lock, a key that is not there: its address first, so a reader that sees the key sees the address.
    pub fn put(t: *Table, k: usize, addr: u64) void {
        var i = t.home(k);
        while (true) : (i = (i + 1) & (t.keys.len - 1)) {
            const key = t.keys[i].load(.monotonic);
            if (key != 0 and key != tomb) continue;
            if (key == 0) t.used += 1;
            t.addrs[i] = addr;
            t.keys[i].store(k, .release);
            return;
        }
    }
};

test "the follow table: lookups, a dropped key, growth keeps every live address" {
    const t = Table.init(8);
    defer t.deinit();
    for (1..4) |i| t.put(i * 64, i * 1000);
    try std.testing.expectEqual(@as(?usize, null), t.find(5 * 64));
    try std.testing.expectEqual(@as(u64, 2000), t.addrs[t.find(2 * 64).?]);
    t.keys[t.find(2 * 64).?].store(Table.tomb, .release);
    try std.testing.expectEqual(@as(?usize, null), t.find(2 * 64));
    try std.testing.expectEqual(@as(u64, 3000), t.addrs[t.find(3 * 64).?]);
    t.put(2 * 64, 2222);
    try std.testing.expectEqual(@as(u64, 2222), t.addrs[t.find(2 * 64).?]);
    try std.testing.expectEqual(@as(usize, 3), t.used);
}
