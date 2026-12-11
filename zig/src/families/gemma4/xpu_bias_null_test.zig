//! Gemma 4's int4 GEMM launches through Runner.gemm, recorded: main's arguments, then a null BiasCorr pointer.
const std = @import("std");
const fake = @import("ze_fake");
const fwd = @import("xpu_forward.zig");
const dev = @import("xpu_dev.zig");
const Proj = @import("xpu_load.zig").Proj;

fn ptr(n: usize) *anyopaque {
    return @ptrFromInt(0x10_0000 + n * 0x1000);
}

test "gemma4 xpu gemm: every int4 GEMM keeps main's twelve arguments (thirteen narrow) and appends a null bias" {
    var d: dev.Dev = .{ .g = fake.gpu(), .list = null };
    defer fake.release(&d.g);
    var r: fwd.Runner = undefined;
    r.d = &d;
    r.k = fake.kernels(fwd.Kernels);
    r.kp = fake.kernels(fwd.Kernels);
    r.a.pscr = ptr(9);
    r.tag = "";
    const h = ptr(1);
    const ahi = ptr(2);
    const alo = ptr(3);
    const out = ptr(4);
    const nil: ?*anyopaque = null;
    for ([_]struct { n: u32, k: u32, wide: bool, m: u32 }{
        .{ .n = 2560, .k = 2560, .wide = true, .m = 1 }, // 64-column groups, scales loaded ahead (G % 8 == 0)
        .{ .n = 2560, .k = 2112, .wide = true, .m = 4 }, // 64-column groups, G = 33
        .{ .n = 262144, .k = 2560, .wide = true, .m = 16 },
        .{ .n = 10240, .k = 2560, .wide = true, .m = 2 },
        .{ .n = 2560, .k = 10240, .wide = false, .m = 1 }, // G % 32 == 0
        .{ .n = 2560, .k = 2112, .wide = false, .m = 8 },
        .{ .n = 10240, .k = 2560, .wide = true, .m = 64 },
        .{ .n = 2560, .k = 10240, .wide = false, .m = 64 },
    }) |c| {
        const w: Proj = .{ .w = ptr(5), .s = ptr(6), .bg = ptr(7), .n = c.n, .k = c.k, .wide = c.wide };
        fake.reset();
        try r.gemm(h, ahi, alo, w, out, c.m);
        try std.testing.expectEqual(@as(usize, 1), fake.count);
        const M: i32 = @intCast(c.m);
        const N: i32 = @intCast(c.n);
        const K: i32 = @intCast(c.k);
        const G: i32 = @intCast(c.k / 64);
        const mp: i32 = @intCast((c.m + 7) / 8 * 8);
        const main = .{ h, w.w, w.s, w.bg, out, M, N, K, ahi, alo, mp, G };
        const kk = if (c.m > fwd.ROWS) r.kp else r.k;
        const z = ((c.m + 63) / 64 + 7) / 8;
        if (c.m > fwd.ROWS and c.wide) {
            try fake.expectLaunch(0, kk.ngen_wide, .{ .x = 8, .y = c.n / 256, .z = z }, main ++ .{nil});
        } else if (c.m > fwd.ROWS) {
            try fake.expectLaunch(0, kk.ngen_narrow, .{ .x = 8, .y = c.n / 256, .z = z }, main ++ .{ r.a.pscr, nil });
        } else if (c.wide and c.n <= 6144) {
            try fake.expectLaunch(0, if (@rem(G, 8) == 0) kk.dec_wide16s else kk.dec_wide16, .{ .x = 1, .y = c.n / 64 }, main ++ .{nil});
        } else if (c.wide and c.n >= 30000) {
            try fake.expectLaunch(0, kk.dec_wide64, .{ .x = 1, .y = c.n / 256 }, main ++ .{nil});
        } else if (c.wide) {
            try fake.expectLaunch(0, kk.dec_wide, .{ .x = 1, .y = c.n / 128 }, main ++ .{nil});
        } else {
            try fake.expectLaunch(0, if (@rem(G, 32) == 0) kk.dec_narrow16s else kk.dec_narrow16, .{ .x = 1, .y = c.n / 16 }, main ++ .{nil});
        }
    }
}
