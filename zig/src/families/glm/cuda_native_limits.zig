//! Link capacity covers every offered image and frame pair.
const std = @import("std");
const fw = @import("cuda_forward.zig");

pub const linkCapacity = @import("cuda_link.zig").linkCapacity;

/// Slots for `context` plus a verify window, a multiple of 64 so the sparse pool keeps the AOT set.
pub fn capacity(context: usize) usize {
    return std.mem.alignForward(usize, context + fw.window_rows, 64);
}

test {
    _ = @import("cuda_link.zig");
}
