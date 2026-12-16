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

    /// Best-fit reuse for variable-sized contiguous KV blocks (evicts idle blocks once if alloc fails).
    pub fn takeKv(list: *std.ArrayList(cuda.DeviceBuffer), d: *cuda.Driver, len: usize) !cuda.DeviceBuffer {
        var best: ?usize = null;
        for (list.items, 0..) |b, i| {
            if (b.len >= len and b.len <= len *| 2) {
                if (best == null or b.len < list.items[best.?].len) best = i;
            }
        }
        if (best) |i| return list.swapRemove(i);
        return cuda.DeviceBuffer.alloc(d, len) catch |err| {
            if (list.items.len == 0) return err;
            while (list.pop()) |b| {
                var x = b;
                x.free();
            }
            return cuda.DeviceBuffer.alloc(d, len);
        };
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
