//! Decode-launch fusion source inventory; launch and byte checks live beside the kernels.
const std = @import("std");
const sources = @import("inkling2_metal");

test "decode fusion: every visit projection row variant is present once" {
    const src = sources.dense_tiled;
    for ([_]u32{ 1, 2, 4, 8, 16, 32 }) |rows| {
        var name: [64]u8 = undefined;
        const symbol = try std.fmt.bufPrint(&name, "tf_ink2_visit_matvec_{d},", .{rows});
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, symbol));
    }
}

test "decode fusion: the z-gridded role gate is present once beside its separate control" {
    const src = sources.loop;
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, "kernel void tf_inkling2_loop_gates_roles("));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, "kernel void tf_inkling2_loop_gates("));
}
