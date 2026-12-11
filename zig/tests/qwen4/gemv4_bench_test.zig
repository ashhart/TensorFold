//! tests the lane-per-group 4-bit GEMVs against qwen4_mlx4_gemv_tg32 (src/families/qwen4/gemv4_bench.zig).
const std = @import("std");
const mtl = @import("metal");
const bench = @import("../../src/families/qwen4/gemv4_bench.zig");

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

test "Qwen4 Metal 4-bit GEMV: the lane-per-group kernels return qwen4_mlx4_gemv_tg32's bits (and, with TF_QWEN4_GEMV4_BENCH=1, the timings)" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    try bench.all(mtl, std.testing.allocator, device, getenv("TF_QWEN4_GEMV4_BENCH") != null);
}
