//! Linear probing for nonnegative Engram row IDs. Adapted from MiaAI Lab's recipe patch 0051.
const std = @import("std");
pub const Entry = union(enum) { ready: u32, pending: u32 };

pub const RecordMap = struct {
    pub const empty_key: u64 = std.math.maxInt(u64);

    keys: []u64 = &.{},
    vals: []Entry = &.{},
    len: u32 = 0,

    pub const empty: RecordMap = .{};

    fn hashKey(x: u64) usize {
        var h = x;
        h ^= h >> 30;
        h *%= 0xbf58476d1ce4e5b9;
        h ^= h >> 27;
        h *%= 0x94d049bb133111eb;
        h ^= h >> 31;
        return @truncate(h);
    }

    pub fn deinit(m: *RecordMap, gpa: std.mem.Allocator) void {
        if (m.keys.len > 0) {
            gpa.free(m.keys);
            gpa.free(m.vals);
        }
        m.* = .empty;
    }

    pub fn count(m: *const RecordMap) u32 {
        return m.len;
    }

    pub fn capacity(m: *const RecordMap) usize {
        return m.keys.len;
    }

    pub fn freeCount(m: *const RecordMap) usize {
        return m.keys.len - m.len;
    }

    pub fn ensureUnusedCapacity(m: *RecordMap, gpa: std.mem.Allocator, extra: u32) !void {
        const needed: u64 = @as(u64, m.len) + @as(u64, extra);
        if (needed == 0) return;
        const cur: u64 = m.keys.len;
        if (cur > 0 and needed * 10 <= cur * 7 and needed < cur) return;
        // Minimum power-of-2 capacity keeping occupancy <= 70% with at least one empty slot.
        const min_slots = try std.math.divCeil(u64, try std.math.mul(u64, needed, 10), 7);
        var new_cap: usize = @max(@as(usize, 16), m.keys.len);
        while (@as(u64, new_cap) < min_slots or @as(u64, new_cap) <= needed) {
            new_cap = try std.math.mul(usize, new_cap, 2);
        }
        if (needed > std.math.maxInt(u32)) return error.Overflow;
        const new_keys = try gpa.alloc(u64, new_cap);
        errdefer gpa.free(new_keys);
        const new_vals = try gpa.alloc(Entry, new_cap);
        @memset(new_keys, empty_key);
        const mask = new_cap - 1;
        for (m.keys, m.vals) |k, v| {
            if (k == empty_key) continue;
            var idx = hashKey(k) & mask;
            while (new_keys[idx] != empty_key) idx = (idx + 1) & mask;
            new_keys[idx] = k;
            new_vals[idx] = v;
        }
        const had_old = m.keys.len > 0;
        if (had_old) {
            gpa.free(m.keys);
            gpa.free(m.vals);
        }
        m.keys = new_keys;
        m.vals = new_vals;
    }

    pub fn get(m: *const RecordMap, key: u64) ?Entry {
        return if (m.find(key)) |i| m.vals[i] else null;
    }

    pub fn getPtr(m: *RecordMap, key: u64) ?*Entry {
        return if (m.find(key)) |i| &m.vals[i] else null;
    }

    fn find(m: *const RecordMap, key: u64) ?usize {
        if (m.keys.len == 0 or key == empty_key) return null;
        const mask = m.keys.len - 1;
        var idx = hashKey(key) & mask;
        while (m.keys[idx] != empty_key) : (idx = (idx + 1) & mask) {
            if (m.keys[idx] == key) return idx;
        }
        return null;
    }

    pub fn contains(m: *const RecordMap, key: u64) bool {
        return m.get(key) != null;
    }

    pub fn putAssumeCapacity(m: *RecordMap, key: u64, val: Entry) void {
        std.debug.assert(key != empty_key);
        std.debug.assert(m.keys.len > 0 and m.len < m.keys.len);
        const mask = m.keys.len - 1;
        var idx = hashKey(key) & mask;
        while (true) {
            const k = m.keys[idx];
            if (k == key) {
                m.vals[idx] = val;
                return;
            }
            if (k == empty_key) {
                m.keys[idx] = key;
                m.vals[idx] = val;
                m.len += 1;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Close a gap only with keys whose original probe would have crossed it, including across index zero.
    pub fn remove(m: *RecordMap, key: u64) bool {
        var hole = m.find(key) orelse return false;
        const mask = m.keys.len - 1;
        m.len -= 1;
        var scan = (hole + 1) & mask;
        while (m.keys[scan] != empty_key) {
            const home = hashKey(m.keys[scan]) & mask;
            if (((hole -% home) & mask) < ((scan -% home) & mask)) {
                m.keys[hole] = m.keys[scan];
                m.vals[hole] = m.vals[scan];
                hole = scan;
            }
            scan = (scan + 1) & mask;
        }
        m.keys[hole] = empty_key;
        return true;
    }
};

test "record map: preserve reachability when the probe chain wraps around index zero" {
    var m: RecordMap = .empty;
    defer m.deinit(std.testing.allocator);
    try m.ensureUnusedCapacity(std.testing.allocator, 4);
    var ids: [4]u64 = undefined;
    var key: u64 = 0;
    for (&ids, 0..) |*id, i| {
        while (RecordMap.hashKey(key) & 15 != 14) key += 1;
        id.* = key;
        m.putAssumeCapacity(key, .{ .pending = @intCast(i) });
        key += 1;
    }
    try std.testing.expect(m.remove(ids[1]));
    try std.testing.expect(m.remove(ids[0]));
    try std.testing.expect(!m.remove(ids[0]));
    try std.testing.expectEqual(2, m.get(ids[2]).?.pending);
    try std.testing.expectEqual(3, m.get(ids[3]).?.pending);
    try std.testing.expectEqual(14, m.freeCount());
}

test "record map: inserts, overwrites, pending completions and evictions agree with a dense oracle" {
    const a = std.testing.allocator;
    var m: RecordMap = .empty;
    defer m.deinit(a);
    var ref: [1024]?Entry = @splat(null);
    var rng = std.Random.DefaultPrng.init(1214);
    var count: u32 = 0;
    for (0..50000) |i| {
        const key = rng.random().uintLessThan(usize, ref.len);
        try std.testing.expectEqualDeep(ref[key], m.get(key));
        switch (rng.random().int(u2)) {
            0, 1 => {
                try std.testing.expectEqual(ref[key] != null, m.remove(key));
                if (ref[key] != null) count -= 1;
                ref[key] = null;
            },
            2 => {
                try m.ensureUnusedCapacity(a, 1);
                if (ref[key] == null) count += 1;
                ref[key] = .{ .pending = @intCast(i) };
                m.putAssumeCapacity(key, ref[key].?);
            },
            3 => if (ref[key] != null) {
                ref[key] = .{ .ready = @intCast(i) };
                m.getPtr(key).?.* = ref[key].?;
            },
        }
        try std.testing.expectEqual(count, m.count());
        if (i % 1000 == 999) {
            for (ref, 0..) |v, k| try std.testing.expectEqualDeep(v, m.get(k));
        }
    }
}

fn failGrowth(a: std.mem.Allocator) !void {
    var m: RecordMap = .empty;
    defer m.deinit(a);
    try m.ensureUnusedCapacity(a, 1);
    m.putAssumeCapacity(42, .{ .ready = 9 });
    defer std.debug.assert(m.get(42).?.ready == 9);
    try m.ensureUnusedCapacity(a, 1024);
}

test "record map: a failed grow preserves the original map" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, failGrowth, .{});
}
