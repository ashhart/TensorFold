//! Exact scalar vs vector EXL3 rotation, including misaligned row strides and guard bytes.
const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41_kernels");
const check = @import("../check.zig");

pub fn run(gpu: check.Gpu, k: *const dsv41.Kernels) !void {
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var scalar = k.exl3;
    try scalar.rotation(k.mods[3], false);
    var vector = k.exl3;
    try vector.rotation(k.mods[3], true);
    for (scalar.gm_rot, vector.gm_rot) |a, b| for (a, b) |s, v| {
        if (s.handle == v.handle) return error.SameRotation;
    };

    // Three blocks per pair leave two live warps in the final CTA. Repeat picks across slots.
    const K = 384;
    const slots = 3;
    const picks = [_]i32{ 2, 1, 1, 0, 2, 0 };
    var pick = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.asBytes(&picks));
    defer pick.free();
    var data: [3 * K + 4]u16 = undefined;
    for (&data, 0..) |*v, i| v.* = @intCast(0x3800 + i * 17 % 1024 + (i % 3 / 2) * 0x8000);
    var x = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.asBytes(&data));
    defer x.free();
    std.mem.reverse(u16, &data);
    var scales = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.asBytes(&data));
    defer scales.free();

    const pitch = 2 * (picks.len * K + 8);
    const sentinel: [2 * pitch]u8 = @splat(0xa5);
    var expected: [2 * pitch]u8 = undefined;
    var actual: [2 * pitch]u8 = undefined;
    for ([_]dsv41.exl3.Input{ .bf16, .f16 }) |input| {
        for (1..3) |mats| {
            for (0..4) |offset| {
                for ([_]usize{ K, K + 1 }) |stride| {
                    for ([_]*const dsv41.exl3.Functions{ &scalar, &vector }, 0..) |f, i| {
                        var out = try cuda.DeviceBuffer.fromHost(gpu.d, &sentinel);
                        defer out.free();
                        var o = k.experts(stream);
                        o.f = f;
                        const byte = 2 * offset;
                        try o.gmRot(input, x.ptr + byte, stride, pick.ptr, scales.ptr, scales.ptr + byte, out.ptr + byte, out.ptr + pitch, K, slots, picks.len, mats);
                        try stream.synchronize();
                        try out.download(0, if (i == 0) &expected else &actual);
                    }
                    try check.sameBytes("x3gm rotation with padding", &actual, &expected);
                }
            }
        }
    }
    check.pass("x3gm rotation: 32 scalar/vector pairs, both dtypes and matrix counts", .{});
}
