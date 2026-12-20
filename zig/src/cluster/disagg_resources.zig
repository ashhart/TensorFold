//! Bounded per-connection workers and allocation-free chunk planning for TCP handover.
const std = @import("std");
const fabric = @import("fabric");

pub const Workers = struct {
    active: std.atomic.Value(u32) = .init(0),
    pub fn acquire(w: *Workers, limit: u32) bool {
        var count = w.active.load(.acquire);
        while (count < limit) {
            if (w.active.cmpxchgWeak(count, count + 1, .acq_rel, .acquire)) |seen| {
                count = seen;
            } else return true;
        }
        return false;
    }
    pub fn release(w: *Workers) void {
        _ = w.active.fetchSub(1, .acq_rel);
    }
};

/// Ordered whole rows or recurrent parts, without an array proportional to transfer size.
pub const Frames = struct {
    layers: []const fabric.manifest.Layer,
    cap: u64,
    position: usize = 0,
    row: u64 = 0,
    pub fn next(it: *Frames) !?fabric.frames.Frame {
        while (it.position < it.layers.len) {
            const layer = it.layers[it.position];
            if (it.row == layer.rows()) {
                it.position += 1;
                it.row = 0;
                continue;
            }
            const count = if (layer.parts.len > 0) blk: {
                if (layer.parts[@intCast(it.row)].bytes() > it.cap) return error.PartTooLarge;
                break :blk @as(u64, 1);
            } else blk: {
                const bytes = layer.rowBytes();
                if (bytes == 0 or it.cap / bytes == 0) return error.RowTooLarge;
                break :blk @min(it.cap / bytes, layer.rows() - it.row);
            };
            const frame: fabric.frames.Frame = .{ .position = @intCast(it.position), .row_start = it.row, .rows = count };
            it.row += count;
            return frame;
        }
        return null;
    }
};

/// Reuses one chunk allocation region on both sender and receiver; previous bytes expire at the next call.
pub const Chunks = struct {
    arena: std.heap.ArenaAllocator,
    pub fn init(a: std.mem.Allocator) Chunks {
        return .{ .arena = .init(a) };
    }
    pub fn deinit(c: *Chunks) void {
        c.arena.deinit();
    }
    pub fn next(c: *Chunks) std.mem.Allocator {
        _ = c.arena.reset(.retain_capacity);
        return c.arena.allocator();
    }
};
