//! DeepSeek V4.1's one-row EXL3 projection: one 32-lane simdgroup a group of 32 columns, which the source reserves.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

fn launch(comptime function: []const u8) M {
    return .{ .name = "dsv41 exl3 row " ++ function, .threads = 32, .tg_memory = 0, .reserved = 32 };
}

/// The split-K walk over 2 to 16 rows: up to 32 simdgroups a 16-column tile, one row's partials tile reused.
fn walkRows(comptime function: []const u8) M {
    return .{ .name = "dsv41 exl3 row " ++ function, .threads = 1024, .tg_memory = 4096, .reserved = 1024 };
}

pub const records = [_]M{
    launch("tf_exl3_matmul_row"),
    launch("tf_exl3_matmul_row_split"),
    launch("tf_exl3_matmul_row_split_mul1"),
    launch("tf_exl3_matmul_row_reduce"),
    .{ .name = "dsv41 exl3 row tf_exl3_matmul_prefill", .threads = 128, .tg_memory = 3072, .reserved = 128 },
    .{ .name = "dsv41 exl3 row tf_exl3_matmul_row_walk", .threads = 1024, .tg_memory = 4096, .reserved = 1024 },
    .{ .name = "dsv41 exl3 row tf_exl3_matmul_row_walk_mul1", .threads = 1024, .tg_memory = 4096, .reserved = 1024 },
    .{ .name = "dsv41 exl3 row tf_exl3_matmul_row_walk_rot", .threads = 1024, .tg_memory = 16384, .reserved = 1024, .offline = true },
    .{ .name = "dsv41 exl3 row tf_exl3_matmul_row_walk_rot_mul1", .threads = 1024, .tg_memory = 16384, .reserved = 1024, .offline = true },
    walkRows("tf_exl3_matmul_rows_walk2"),
    walkRows("tf_exl3_matmul_rows_walk4"),
    walkRows("tf_exl3_matmul_rows_walk8"),
};

test "the DeepSeek V4.1 one-row and prefill EXL3 launches fit every Apple family" {
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
