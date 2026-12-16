//! A contiguous lane's fixed-size buffers reused across streams (TF_FLASHNEXT_LANE_PARTS=0: allocated each stream).
const std = @import("std");
const cuda = @import("cuda");

/// Reusable lane buffers across streams: at most `kept` idle blocks of sequence, KV and draft parts each.
pub const Parts = struct {
    on: bool = false,
    seqs: std.ArrayList(cuda.DeviceBuffer) = .empty,
    drafts: std.ArrayList(cuda.DeviceBuffer) = .empty,
    kvs: std.ArrayList(cuda.DeviceBuffer) = .empty,
    const kept = 64;

    pub fn take(list: *std.ArrayList(cuda.DeviceBuffer), d: *cuda.Driver, len: usize) !cuda.DeviceBuffer {
        while (list.pop()) |b| {
            if (b.len >= len) return b;
            var x = b;
            x.free();
        }
        return cuda.DeviceBuffer.alloc(d, len);
    }

    /// Best-fit reuse of variable-sized KV blocks; a miss first frees the idle blocks shorter than `len`.
    pub fn takeKv(list: *std.ArrayList(cuda.DeviceBuffer), d: *cuda.Driver, len: usize) !cuda.DeviceBuffer {
        var best: ?usize = null;
        for (list.items, 0..) |b, i| {
            if (b.len >= len and b.len <= len *| 2) {
                if (best == null or b.len < list.items[best.?].len) best = i;
            }
        }
        if (best) |i| return list.swapRemove(i);
        const shorter = dropShorter(list, len);
        return cuda.DeviceBuffer.alloc(d, len) catch |err| {
            if (list.items.len == 0 and shorter == 0) return err;
            freeAll(list);
            return cuda.DeviceBuffer.alloc(d, len);
        };
    }

    /// Frees the idle blocks shorter than `len`, in order; every block left is longer than twice `len`.
    fn dropShorter(list: *std.ArrayList(cuda.DeviceBuffer), len: usize) usize {
        var n: usize = 0;
        var i: usize = 0;
        while (i < list.items.len) {
            if (list.items[i].len >= len) {
                i += 1;
                continue;
            }
            var x = list.orderedRemove(i);
            x.free();
            n += 1;
        }
        return n;
    }

    fn freeAll(list: *std.ArrayList(cuda.DeviceBuffer)) void {
        while (list.pop()) |b| {
            var x = b;
            x.free();
        }
    }

    pub fn give(list: *std.ArrayList(cuda.DeviceBuffer), gpa: std.mem.Allocator, b: cuda.DeviceBuffer) void {
        var x = b;
        if (list.items.len >= kept) return x.free();
        list.append(gpa, b) catch x.free();
    }

    pub fn giveOpt(list: *std.ArrayList(cuda.DeviceBuffer), gpa: std.mem.Allocator, slot: *?cuda.DeviceBuffer) void {
        if (slot.*) |b| {
            slot.* = null;
            give(list, gpa, b);
        }
    }

    pub fn deinit(p: *Parts, gpa: std.mem.Allocator) void {
        for (p.seqs.items) |*b| b.free();
        for (p.drafts.items) |*b| b.free();
        for (p.kvs.items) |*b| b.free();
        p.seqs.deinit(gpa);
        p.drafts.deinit(gpa);
        p.kvs.deinit(gpa);
    }
};
