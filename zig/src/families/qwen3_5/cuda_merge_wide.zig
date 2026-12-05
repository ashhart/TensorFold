//! TF_QWEN_MERGE_WIDE: the decode attention merge with a thread per head value (tf_q35_attn_merge_wide).
const std = @import("std");

/// Threads a (head, row) block: the warp kernel's, or one for each of the head's values.
pub const warp_threads = 32;
pub const wide_threads = 256;

var state: std.atomic.Value(u8) = .init(0); // 0 unread, 1 off, 2 on

/// Whether the decode merge runs the wide kernel: the switch, read once.
pub fn on() bool {
    var v = state.load(.monotonic);
    if (v == 0) {
        const env = @import("sys").environment;
        v = if (env.value(bool, "TF_QWEN_MERGE_WIDE", @import("profile").lookup("TF_QWEN_MERGE_WIDE"), false) catch false) 2 else 1;
        state.store(v, .monotonic);
    }
    return v == 2;
}

/// The merge kernel for `wide`: the wide one when set, else the warp one.
pub fn kernel(wide: bool, warp: anytype, thread_per_value: @TypeOf(warp)) @TypeOf(warp) {
    return if (wide) thread_per_value else warp;
}

/// The merge's block width for `wide`.
pub fn threads(wide: bool) usize {
    return if (wide) wide_threads else warp_threads;
}

test "Qwen merge wide: a warp a head and row unless set, then a thread a value" {
    try std.testing.expectEqual(@as(u8, 1), kernel(false, @as(u8, 1), 2));
    try std.testing.expectEqual(@as(u8, 2), kernel(true, @as(u8, 1), 2));
    try std.testing.expectEqual(@as(usize, 32), threads(false));
    try std.testing.expectEqual(@as(usize, 256), threads(true));
    try std.testing.expectEqual(@import("cuda_geometry.zig").head_dim, wide_threads);
}
