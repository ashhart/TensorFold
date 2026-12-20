//! NemoChonk's host expert copy over PCIe: DMA pieces vs a gather kernel from mapped host memory.
const std = @import("std");
const hip = @import("hip");
const rig = @import("gpu_rig_test.zig");

test "NemoChonk host expert copy: DMA vs a gather kernel from mapped host memory (TF_NEMOCHONK_PROFILE)" {
    if (std.c.getenv("TF_NEMOCHONK_PROFILE") == null) return error.SkipZigTest;
    const g = try rig.Gpu.open(64 << 20);
    defer g.close();
    // a decode layer's host share: about 3 experts, w1 and w2 of 1,179,648 bytes each
    const piece: usize = 1179648;
    const pieces = 6;
    var host = try hip.memory.HostBuffer.allocMapped(&g.r, 32 * piece);
    defer host.free();
    @memset(host.bytes, 0x5a);
    const base = try host.device();
    var dst = try hip.memory.DeviceBuffer.alloc(&g.r, 32 * piece);
    defer dst.free();
    var srcs: [pieces]u64 = undefined;
    for (&srcs, 0..) |*a, i| a.* = base + (i * 5 % 32) * piece;
    var dsrcs = try g.upload(&srcs);
    defer dsrcs.free();
    var e0 = try hip.Event.init(&g.r, true);
    defer e0.deinit();
    var e1 = try hip.Event.init(&g.r, true);
    defer e1.deinit();
    const o = g.ops();
    const reps = 20;
    for (0..3) |mode| {
        for (0..2) |pass| {
            try e0.record(g.stream);
            for (0..reps) |_| switch (mode) {
                0 => for (srcs, 0..) |a, i| try dst.copyFromAsync(i * piece, a, piece, g.stream),
                1 => try hip.plan_ops.gather(o, @intFromPtr(dsrcs.ptr), @intFromPtr(dst.ptr), piece / 4, pieces),
                else => try dst.copyFromAsync(0, base, pieces * piece, g.stream),
            };
            try e1.record(g.stream);
            try e1.synchronize();
            if (pass == 0) continue;
            const ms: f64 = try hip.Event.elapsedMs(e0, e1);
            const names = [3][]const u8{ "DMA, 6 pieces", "gather kernel", "DMA, one copy" };
            std.debug.print("  nemochonk host copy {s}: {d:.1} us a layer, {d:.1} GB/s\n", .{ names[mode], ms * 1e3 / reps, @as(f64, pieces * piece * reps) / (ms * 1e-3) / 1e9 });
        }
    }
}
