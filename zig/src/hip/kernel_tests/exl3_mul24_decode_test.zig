//! Concurrent M=17..64 pre-rotated exact FP16 mul24 decode 0-ULP GPU parity tests.
const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const exl3_test = @import("exl3.zig");
const exl3 = @import("../launches/exl3.zig");
const m24 = @import("../launches/exl3_mul24.zig");
const fmt = core.exl3_format;
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

test "exl3 mul24: M=32 & M=48 pre-rotated f16 decode, rotF16Group, and grouped match mm16F16 & rotIn 0-ULP bit-for-bit" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x6424 };
    var dflags = try t.alloc(m24.flags_cap * 4);
    defer dflags.free();
    try dflags.fill8(0);

    const m: usize = 48;
    const k: usize = 512;
    const n0: usize = 256;
    const n1: usize = 128;

    const suh0 = try exl3_test.randomHalves(&rng, k);
    defer gpa.free(suh0);
    const suh1 = try exl3_test.randomHalves(&rng, k);
    defer gpa.free(suh1);
    const svh0 = try exl3_test.randomHalves(&rng, n0);
    defer gpa.free(svh0);
    const svh1 = try exl3_test.randomHalves(&rng, n1);
    defer gpa.free(svh1);
    const x = try gpa.alloc(u16, m * k);
    defer gpa.free(x);
    for (x) |*v| v.* = rig.bf16Bits(@floatCast(rng.normal() * 0.5));

    var dsuh0 = try t.upload(suh0);
    defer dsuh0.free();
    var dsuh1 = try t.upload(suh1);
    defer dsuh1.free();
    var dsvh0 = try t.upload(svh0);
    defer dsvh0.free();
    var dsvh1 = try t.upload(svh1);
    defer dsvh1.free();
    var dx = try t.upload(x);
    defer dx.free();

    var dxh_ref = try t.alloc(m * k * 2);
    defer dxh_ref.free();
    var dxh0 = try t.alloc(m * k * 2);
    defer dxh0.free();
    var dxh1 = try t.alloc(m * k * 2);
    defer dxh1.free();
    var dxh32 = try t.alloc(32 * k * 2);
    defer dxh32.free();
    var dy_ref0 = try t.alloc(m * n0 * 2);
    defer dy_ref0.free();
    var dy_pr0 = try t.alloc(m * n0 * 2);
    defer dy_pr0.free();
    var dy_pr1 = try t.alloc(m * n1 * 2);
    defer dy_pr1.free();
    var dz = try t.alloc(2 * m * (n0 + n1) * 4);
    defer dz.free();

    try exl3.rotIn(&t.on, at(dx), 2, at(dsuh0), at(dxh_ref), m, k, t.stream.handle);
    try m24.rotF16Group(&t.on, .{
        .x = at(dx),
        .suh = .{ at(dsuh0), at(dsuh1), 0, 0 },
        .xh = .{ at(dxh0), at(dxh1), 0, 0 },
        .count = 2,
        .x_kind = 2,
        .m = m,
        .k = k,
    }, t.stream.handle);
    try m24.rotF16Group(&t.on, .{
        .x = at(dx),
        .suh = .{ at(dsuh0), 0, 0, 0 },
        .xh = .{ at(dxh32), 0, 0, 0 },
        .count = 1,
        .x_kind = 2,
        .m = 32,
        .k = k,
    }, t.stream.handle);
    try t.stream.synchronize();

    // Verify rotF16Group [K/128, M, 128] matches main's exl3.rotIn [M, K] 0-ULP bit-for-bit.
    const xh_want = try rig.download(u16, dxh_ref);
    defer gpa.free(xh_want);
    const xh_got = try rig.download(u16, dxh0);
    defer gpa.free(xh_got);
    for (0..k / 128) |kb| for (0..m) |r| {
        try std.testing.expectEqualSlices(
            u16,
            xh_want[r * k + kb * 128 ..][0..128],
            xh_got[(kb * m + r) * 128 ..][0..128],
        );
    };

    for ([_]u8{ 8, 12 }) |halves| {
        const w = fmt.Width{ .halves = halves };
        const w0 = try exl3_test.randomTrellis(&rng, w, k, n0);
        defer gpa.free(w0);
        const w1 = try exl3_test.randomTrellis(&rng, w, k, n1);
        defer gpa.free(w1);
        var dt0 = try t.upload(w0);
        defer dt0.free();
        var dt1 = try t.upload(w1);
        defer dt1.free();
        const st0 = exl3.stored(at(dt0), halves, n0);
        const st1 = exl3.stored(at(dt1), halves, n1);

        try m24.mm16F16(&t.on, halves, .{
            .x = at(dx),
            .suh = at(dsuh0),
            .t = st0.words,
            .stride_k = @intCast(st0.stride_k),
            .stride_nb = @intCast(st0.stride_nb),
            .svh = at(dsvh0),
            .y = at(dy_ref0),
            .z = at(dz),
            .flags = at(dflags),
            .n = n0,
            .x_kind = 2,
            .y_kind = 2,
            .m = 32,
            .k = k,
            .sk = 2,
            .rot = 1,
        }, t.stream.handle);
        try m24.mm16F16Pr(&t.on, halves, .{
            .mat = .{ .xh = at(dxh0), .t = st0.words, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = at(dsvh0), .y = at(dy_pr0), .n = n0, .nb_off = 0, .k2 = halves },
            .z = at(dz),
            .flags = at(dflags),
            .y_kind = 2,
            .m = m,
            .k = k,
            .sk = 2,
        }, t.stream.handle);
        try t.stream.synchronize();
        const f16_ref32 = try rig.download(u16, dy_ref0);
        defer gpa.free(f16_ref32);
        const f16_pr48 = try rig.download(u16, dy_pr0);
        defer gpa.free(f16_pr48);
        try std.testing.expectEqualSlices(u16, f16_ref32[0 .. 32 * n0], f16_pr48[0 .. 32 * n0]);

        try m24.mm16F16Pr(&t.on, halves, .{
            .mat = .{ .xh = at(dxh32), .t = st0.words, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = at(dsvh0), .y = at(dy_ref0), .n = n0, .nb_off = 0, .k2 = halves },
            .z = at(dz),
            .flags = at(dflags),
            .y_kind = 2,
            .m = 32,
            .k = k,
            .sk = 2,
        }, t.stream.handle);
        try t.stream.synchronize();
        const pr32 = try rig.download(u16, dy_ref0);
        defer gpa.free(pr32);
        try std.testing.expectEqualSlices(u16, pr32[0 .. 32 * n0], f16_pr48[0 .. 32 * n0]);

        var fmats: [4]m24.PrF16Mat = @splat(.{});
        fmats[0] = .{ .xh = at(dxh0), .t = st0.words, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = at(dsvh0), .y = at(dy_ref0), .n = n0, .nb_off = 0, .k2 = halves };
        fmats[1] = .{ .xh = at(dxh1), .t = st1.words, .stride_k = @intCast(st1.stride_k), .stride_nb = @intCast(st1.stride_nb), .svh = at(dsvh1), .y = at(dy_pr1), .n = n1, .nb_off = n0 / 128, .k2 = halves };
        try m24.mm16F16PrGroup(&t.on, .{ .mats = fmats, .z = at(dz), .flags = at(dflags), .count = 2, .y_kind = 2, .m = m, .k = k, .sk = 2 }, (n0 + n1) / 128, t.stream.handle);
        try t.stream.synchronize();
        const fgrp0 = try rig.download(u16, dy_ref0);
        defer gpa.free(fgrp0);
        try std.testing.expectEqualSlices(u16, f16_pr48, fgrp0);
    }
}
