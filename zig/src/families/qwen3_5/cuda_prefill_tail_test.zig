const std = @import("std");
const prefill = @import("cuda_prefill.zig");

const c_env = struct {
    extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
    extern "c" fn unsetenv(name: [*:0]const u8) c_int;
};

test "qwen3_5 prompt tail: the aligned-tail opt-in gives a delta-rule block back to a short tail (yasakani#119)" {
    const t = std.testing;
    const sw = prefill.align_tail_switch;
    const before = if (std.c.getenv(sw)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        _ = if (before) |v| c_env.setenv(sw, v, 1) else c_env.unsetenv(sw);
        if (before) |v| t.allocator.free(v);
    }
    try t.expectEqual(@as(c_int, 0), c_env.unsetenv(sw));
    try t.expect(!prefill.alignTail());
    try t.expectEqual(@as(usize, 512), prefill.nextCut(513, &.{}, 0, 512));
    try t.expectEqual(@as(c_int, 0), c_env.setenv(sw, "1", 1));
    try t.expect(prefill.alignTail());
    try t.expectEqual(@as(usize, 448), prefill.nextCut(513, &.{}, 0, 512));
    try t.expectEqual(@as(usize, 448), prefill.nextCut(575, &.{}, 0, 512));
    try t.expectEqual(@as(usize, 512), prefill.nextCut(576, &.{}, 0, 512));
    try t.expectEqual(@as(usize, 512), prefill.nextCut(1025, &.{}, 0, 512));
    try t.expectEqual(@as(usize, 4032), prefill.nextCut(4097, &.{}, 0, 0));
    try t.expectEqual(@as(usize, 500), prefill.nextCut(513, &.{}, 0, 500));
    try t.expectEqual(@as(usize, 200), prefill.nextCut(513, &.{200}, 0, 512));
    try t.expect(prefill.coldCut(4097, &.{}, 4032));
    try t.expect(!prefill.coldCut(4097, &.{}, 4096));
}
