//! Stable CPU-written inputs and retained completions for an ordered queue of prompt chunks.
const std = @import("std");
const commit = @import("commit.zig");
pub const input_fields = .{ "ids", "pos", "seg_of", "segs", "conv_segs", "conv_dyn_segs" };

pub fn needsLogits(last: bool, all: bool, draw: bool) bool {
    return last or all or draw;
}

pub fn needsRead(last: bool, sink: bool, cache_hook: bool) bool {
    return last or sink or cache_hook;
}

pub fn Batch(comptime M: type, comptime Scratch: type) type {
    return struct {
        const Self = @This();
        pub const Entry = struct { scratch: Scratch, pieces: commit.Set(M) = .{}, active: bool = false, index: usize };
        gpa: std.mem.Allocator,
        entries: std.ArrayList(Entry) = .empty,
        last: ?usize = null,
        failed: bool = false,

        fn poll(b: *Self) void {
            for (b.entries.items) |*e| {
                if (!e.active) continue;
                if (e.pieces.len > 0) {
                    const status = e.pieces.buffers[e.pieces.len - 1].status();
                    if (status != .completed and status != .@"error") continue;
                }
                for (e.pieces.buffers[0..e.pieces.len]) |cb| {
                    b.failed = (cb.failure() != null) or b.failed;
                    cb.release();
                }
                e.pieces.len = 0;
                e.active = false;
                if (b.last == e.index) b.last = null;
            }
        }

        /// Only the six host-written fields are private; GPU-only scratch remains in queue order.
        pub fn prepare(b: *Self, device: M.Device, source: *const Scratch) !*Entry {
            b.poll();
            if (b.failed) return error.GpuFailed;
            for (b.entries.items) |*e| if (!e.active) {
                const old = e.scratch;
                e.scratch = source.*;
                inline for (input_fields) |name| @field(e.scratch, name) = @field(old, name);
                inline for (input_fields) |name| {
                    const field = &@field(e.scratch, name);
                    if (field.length() < @field(source, name).length()) {
                        const grown = try device.buffer(@field(source, name).length(), M.ResourceOptions.shared);
                        field.deinit();
                        field.* = grown;
                    }
                }
                return e;
            };
            try b.entries.ensureUnusedCapacity(b.gpa, 1);
            var s = source.*;
            var made: usize = 0;
            errdefer inline for (input_fields, 0..) |name, i| if (i < made) @field(s, name).deinit();
            inline for (input_fields) |name| {
                @field(s, name) = try device.buffer(@field(source, name).length(), M.ResourceOptions.shared);
                made += 1;
            }
            b.entries.appendAssumeCapacity(.{ .scratch = s, .index = b.entries.items.len });
            return &b.entries.items[b.entries.items.len - 1];
        }

        /// The forward already retained cb before its autorelease pool ended.
        pub fn submitted(b: *Self, e: *Entry) void {
            e.active = true;
            b.last = e.index;
        }

        /// Waiting on the tail completes earlier buffers; inspect all of their failures before releasing inputs.
        pub fn drain(b: *Self) !void {
            if (b.last) |i| {
                const p = &b.entries.items[i].pieces;
                if (p.len > 0) p.buffers[p.len - 1].wait();
            }
            for (b.entries.items) |*e| if (e.active) {
                for (e.pieces.buffers[0..e.pieces.len]) |cb| {
                    b.failed = (cb.failure() != null) or b.failed;
                    cb.release();
                }
                e.pieces.len = 0;
                e.active = false;
            };
            b.last = null;
            if (b.failed) return error.GpuFailed;
        }

        pub fn deinit(b: *Self) void {
            b.drain() catch {};
            for (b.entries.items) |e| inline for (input_fields) |name| @field(e.scratch, name).deinit();
            b.entries.deinit(b.gpa);
        }
    };
}
