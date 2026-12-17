//! Transactional device-scratch ownership helpers for diffusion CUDA pipelines.
const std = @import("std");
const cuda = @import("cuda");

/// Valid empty buffer with zero device pointer and default ownership flags.
pub fn empty(d: *const cuda.Driver) cuda.DeviceBuffer {
    return .{ .d = d, .ptr = 0, .len = 0, .owner = null, .borrowed = false };
}

/// Release a buffer while leaving the caller field in a valid empty state.
pub fn freeAndReset(buf: *cuda.DeviceBuffer) void {
    var old = buf.*;
    buf.* = empty(old.d);
    old.free();
}

/// Checked usize multiplication rejecting overflow.
pub fn checkedMul(a: usize, b: usize) error{Overflow}!usize {
    return std.math.mul(usize, a, b);
}

/// Checked usize addition rejecting overflow.
pub fn checkedAdd(a: usize, b: usize) error{Overflow}!usize {
    return std.math.add(usize, a, b);
}

/// Fixed-capacity transactional replacement for up to `max_slots` buffers.
pub fn Tx(comptime Buf: type, comptime max_slots: usize) type {
    return struct {
        const Self = @This();
        const Slot = struct {
            target: *Buf,
            replacement: Buf,
        };

        slots: [max_slots]Slot = undefined,
        count: usize = 0,
        committed: bool = false,

        /// Stage a newly allocated replacement for `target` without mutating `target`.
        pub fn stage(self: *Self, target: *Buf, replacement: Buf) void {
            std.debug.assert(!self.committed);
            std.debug.assert(self.count < max_slots);
            self.slots[self.count] = .{ .target = target, .replacement = replacement };
            self.count += 1;
        }

        /// Swap all staged replacements into place, then release every displaced buffer once.
        pub fn commit(self: *Self, comptime reset_fn: anytype) void {
            std.debug.assert(!self.committed);
            self.committed = true;
            for (self.slots[0..self.count]) |*s| {
                const old = s.target.*;
                s.target.* = s.replacement;
                s.replacement = old;
            }
            for (self.slots[0..self.count]) |*s| reset_fn(&s.replacement);
            self.count = 0;
        }

        /// Release staged replacements on error while leaving every live target untouched.
        pub fn rollback(self: *Self, comptime reset_fn: anytype) void {
            if (self.committed) return;
            var i = self.count;
            while (i > 0) {
                i -= 1;
                reset_fn(&self.slots[i].replacement);
            }
            self.count = 0;
        }
    };
}

/// Stage a CUDA allocation only when the existing target buffer is undersized.
pub fn stageGrow(comptime max_slots: usize, tx: *Tx(cuda.DeviceBuffer, max_slots), d: *const cuda.Driver, target: *cuda.DeviceBuffer, need_bytes: usize) !void {
    if (need_bytes == 0 or target.len >= need_bytes) return;
    tx.stage(target, try cuda.DeviceBuffer.alloc(d, need_bytes));
}
