//! Actual CUDA source parity at Ultra geometry; large N checks the first, middle and final blocks.
const std = @import("std");
const core = @import("core");
const wo = core.weight_only;
const layout = core.weight_only_cuda_plan;
extern fn tf_projection_cuda_case(wo.Params, c_int, c_int, c_int, c_int, c_int) c_int;
extern fn tf_projection_cuda_name(c_int) [*:0]const u8;
extern fn tf_projection_cuda_counts(*[4]u64) c_int;
extern fn tf_projection_cuda_mutations() c_int;
fn check(p: wo.Params, shift: c_int) !void {
    _ = try wo.validate(p);
    const plan = layout.fastPlan(p, .{ .address = if (shift < 0) 0x1002 else 0x1000, .len = 0 }, .{ .address = @intCast(0x2000 + @max(0, shift)), .len = 0 });
    try std.testing.expectEqual(@as(c_int, 0), tf_projection_cuda_case(p, @intCast(@backingInt(plan.kind)), @intCast(plan.threads), @intCast(plan.grid_x), @intCast(plan.grid_y), shift));
}
const ultra = [_][2]c_int{
    .{ 248320, 2048 }, .{ 8192, 2048 }, .{ 4096, 2048 }, .{ 2048, 4096 },
    .{ 256, 8192 },    .{ 8192, 256 },  .{ 32, 2048 },   .{ 256, 2048 },
    .{ 1, 2048 },      .{ 512, 2048 },  .{ 640, 2048 },  .{ 4, 8192 },
    .{ 2048, 2048 },   .{ 2048, 512 },
};
test "CUDA projection bodies: every Ultra N/K and all 21 format/group/scale variants" {
    // Ultra@76b5c11840f0abd833ff81c7cdd431837a848249, model.zig loader shapes.
    for (ultra) |shape| for (core.weight_only_contract.variants) |variant| {
        try check(.{ .rows = 1, .n = shape[0], .k = shape[1], .format = variant.format, .group = variant.group, .scale_kind = variant.scale_kind, .global_scale = 0.375 }, 0);
    };
}
test "CUDA projection bodies: row tiles, wide-loop remainders, odd K/N and unaligned weights" {
    for ([_]c_int{ 1, 2, 3, 4, 7, 8, 9, 16, 17 }) |rows| {
        for ([_]c_int{ 248, 256, 264, 320, 504, 512, 520, 576, 1016 }) |k| {
            try check(.{ .rows = rows, .n = 9, .k = k, .format = .bf16, .group = 64, .scale_kind = .bf16 }, 0);
        }
        for (core.weight_only_contract.variants) |variant| {
            try check(.{ .rows = rows, .n = 7, .k = 256, .format = variant.format, .group = variant.group, .scale_kind = variant.scale_kind }, 0);
        }
    }
    for ([_]c_int{ 1, 3, 7, 31, 33, 63, 65, 127, 129, 255, 257, 511, 513 }) |k| {
        for ([_]wo.Format{ .bf16, .fp8 }) |format| {
            try check(.{ .rows = 3, .n = 7, .k = k, .format = format, .group = 64, .scale_kind = .bf16 }, 0);
        }
    }
    for ([_]c_int{ 0, 1, 2, 7 }) |shift| for ([_]c_int{ 1, 3, 16 }) |rows| {
        try check(.{ .rows = rows, .n = 521, .k = 512, .format = .bf16, .group = 64, .scale_kind = .bf16 }, shift);
        try check(.{ .rows = rows, .n = 513, .k = 256, .format = .bf16, .group = 64, .scale_kind = .bf16 }, shift);
    };
    for ([_]c_int{ 1, 3, 16 }) |rows| try check(.{ .rows = rows, .n = 521, .k = 512, .format = .bf16, .group = 64, .scale_kind = .bf16 }, -2);
    try check(.{ .rows = 3, .n = 7, .k = 80, .format = .nvfp4, .group = 64, .scale_kind = .bf16 }, 1);
}
test "CUDA projection bodies: reject a reversed lane FMA chain and a changed shuffle tree" {
    try std.testing.expectEqual(@as(c_int, 0), tf_projection_cuda_mutations());
}

test "CUDA projection bodies: plan names resolve to the compiled entry points" {
    for (layout.fast_names, 0..) |name, i| try std.testing.expectEqualStrings(name, std.mem.span(tf_projection_cuda_name(@intCast(i))));
}

test "CUDA projection bodies: same FMA work and fewer shuffles for two K2048 columns" {
    var counts: [4]u64 = undefined;
    try std.testing.expectEqual(@as(c_int, 0), tf_projection_cuda_counts(&counts));
    try std.testing.expectEqualDeep([_]u64{ 128, 320, 128, 184 }, counts);
}
