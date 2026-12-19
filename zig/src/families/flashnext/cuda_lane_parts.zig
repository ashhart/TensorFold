//! Lane buffer pool across streams (TF_FLASHNEXT_LANE_PARTS=0: allocated each stream).
const std = @import("std");
const cuda = @import("cuda");

/// Reusable lane buffers across streams with bounded idle KV byte retention.
pub const Parts = struct {
    on: bool = false,
    seqs: std.ArrayList(cuda.DeviceBuffer) = .empty,
    drafts: std.ArrayList(cuda.DeviceBuffer) = .empty,
    kvs: KvPool = .{},

    /// Default cap on total idle KV bytes retained across streams (128 MiB).
    pub const default_max_kv_bytes: usize = 128 << 20;
    const kept_fixed = 4;
    const kept_kv = 64;

    /// Byte- and count-bounded idle pool for variable-sized contiguous KV blocks.
    pub const KvPool = struct {
        list: std.ArrayList(cuda.DeviceBuffer) = .empty,
        bytes: usize = 0,
        max_bytes: usize = default_max_kv_bytes,
    };

    pub fn take(list: *std.ArrayList(cuda.DeviceBuffer), d: *cuda.Driver, len: usize) !cuda.DeviceBuffer {
        while (list.pop()) |b| {
            if (b.len >= len) return b;
            var x = b;
            x.free();
        }
        return cuda.DeviceBuffer.alloc(d, len);
    }

    /// Best-fit reuse of variable-sized KV blocks; a miss first frees idle blocks shorter than `len`.
    pub fn takeKv(pool: *KvPool, d: *cuda.Driver, len: usize) !cuda.DeviceBuffer {
        var best: ?usize = null;
        for (pool.list.items, 0..) |b, i| {
            if (b.len >= len and b.len <= len *| 2) {
                if (best == null or b.len < pool.list.items[best.?].len) best = i;
            }
        }
        if (best) |i| {
            const b = pool.list.swapRemove(i);
            pool.bytes -= b.len;
            return b;
        }
        const shorter = dropShorter(pool, len);
        return cuda.DeviceBuffer.alloc(d, len) catch |err| {
            if (pool.list.items.len == 0 and shorter == 0) return err;
            freeAll(pool);
            return cuda.DeviceBuffer.alloc(d, len);
        };
    }

    /// Frees idle blocks shorter than `len` in order; remaining blocks are longer than twice `len`.
    fn dropShorter(pool: *KvPool, len: usize) usize {
        var n: usize = 0;
        var i: usize = 0;
        while (i < pool.list.items.len) {
            if (pool.list.items[i].len >= len) {
                i += 1;
                continue;
            }
            var x = pool.list.orderedRemove(i);
            pool.bytes -= x.len;
            x.free();
            n += 1;
        }
        return n;
    }

    fn freeAll(pool: *KvPool) void {
        while (pool.list.pop()) |b| {
            var x = b;
            x.free();
        }
        pool.bytes = 0;
    }

    pub fn give(target: anytype, gpa: std.mem.Allocator, b: cuda.DeviceBuffer) void {
        if (@TypeOf(target) == *KvPool) {
            var x = b;
            if (target.max_bytes == 0 or b.len > target.max_bytes) {
                x.free();
                return;
            }
            while (target.list.items.len >= kept_kv or target.bytes +| b.len > target.max_bytes) {
                if (target.list.items.len == 0) break;
                var evicted = target.list.orderedRemove(0);
                target.bytes -= evicted.len;
                evicted.free();
            }
            target.list.append(gpa, b) catch {
                x.free();
                return;
            };
            target.bytes += b.len;
            return;
        }
        var x = b;
        if (target.items.len >= kept_fixed) return x.free();
        target.append(gpa, b) catch x.free();
    }

    pub fn giveOpt(target: anytype, gpa: std.mem.Allocator, slot: *?cuda.DeviceBuffer) void {
        if (slot.*) |b| {
            slot.* = null;
            give(target, gpa, b);
        }
    }

    pub fn deinit(p: *Parts, gpa: std.mem.Allocator) void {
        for (p.seqs.items) |*b| b.free();
        for (p.drafts.items) |*b| b.free();
        for (p.kvs.list.items) |*b| b.free();
        p.seqs.deinit(gpa);
        p.drafts.deinit(gpa);
        p.kvs.list.deinit(gpa);
        p.kvs.bytes = 0;
    }
};
