//! The looped overlay's launches (flashnext_loop.cu): nvcc 13.0's resources on the five recorded SMs.
const registry = @import("registry.zig");
const U = @import("limits.zig").Usage;

fn same(regs: [5]u32, static: u32) [5]U {
    var out: [5]U = undefined;
    for (&out, regs) |*u, r| u.* = .{ .regs = r, .static = static, .bound = 256 };
    return out;
}

pub const records = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "flashnext_loop fn_loop_rms", .symbol = "fn_loop_rms", .image = "flashnext_loop", .threads = 256 }, .usage = same(.{ 28, 28, 28, 30, 30 }, 32) },
    .{ .launch = .{ .name = "flashnext_loop fn_loop_down_bf16", .symbol = "fn_loop_down_bf16", .image = "flashnext_loop", .threads = 256 }, .usage = same(.{ 22, 22, 22, 24, 24 }, 32) },
    .{ .launch = .{ .name = "flashnext_loop fn_loop_down_f32", .symbol = "fn_loop_down_f32", .image = "flashnext_loop", .threads = 256 }, .usage = same(.{ 22, 22, 22, 24, 24 }, 32) },
    .{ .launch = .{ .name = "flashnext_loop fn_loop_up_bf16", .symbol = "fn_loop_up_bf16", .image = "flashnext_loop", .threads = 256 }, .usage = same(.{ 29, 38, 38, 37, 37 }, 0) },
    .{ .launch = .{ .name = "flashnext_loop fn_loop_up_f32", .symbol = "fn_loop_up_f32", .image = "flashnext_loop", .threads = 256 }, .usage = same(.{ 30, 37, 37, 38, 38 }, 0) },
    .{ .launch = .{ .name = "flashnext_loop fn_loop_entry", .symbol = "fn_loop_entry", .image = "flashnext_loop", .threads = 256 }, .usage = same(.{ 19, 20, 20, 24, 24 }, 0) },
    .{ .launch = .{ .name = "flashnext_loop fn_loop_mixer", .symbol = "fn_loop_mixer", .image = "flashnext_loop", .threads = 256 }, .usage = same(.{ 14, 14, 14, 16, 16 }, 0) },
    .{ .launch = .{ .name = "flashnext_loop fn_loop_swiglu", .symbol = "fn_loop_swiglu", .image = "flashnext_loop", .threads = 256 }, .usage = same(.{ 25, 25, 25, 23, 23 }, 0) },
    .{ .launch = .{ .name = "flashnext_loop fn_loop_widen", .symbol = "fn_loop_widen", .image = "flashnext_loop", .threads = 256 }, .usage = same(.{ 10, 10, 10, 10, 10 }, 0) },
    .{ .launch = .{ .name = "flashnext_loop fn_loop_cd", .symbol = "fn_loop_cd", .image = "flashnext_loop", .threads = 256 }, .usage = same(.{ 30, 30, 30, 30, 30 }, 64) },
};

test "Flash Next loop overlay: measured resources satisfy every SM launch limit" {
    const t = @import("std").testing;
    try t.expectEqual(@as(usize, 10), records.len);
    for (records) |r| {
        try t.expectEqual(@as(usize, 0), try registry.checkCuda(t.allocator, &.{r}, true));
        for (r.usage) |u| {
            try t.expect(u.regs > 0);
            try t.expectEqual(r.launch.threads, u.bound);
        }
    }
}

test "Flash Next loop overlay: a launch past the recorded bound is a limit problem" {
    const t = @import("std").testing;
    var past = records[0];
    past.launch.threads = 512;
    try t.expect(try registry.checkCuda(t.allocator, &.{past}, true) > 0);
}
