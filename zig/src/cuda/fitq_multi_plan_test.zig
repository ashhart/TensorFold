//! Actual multi-group planning and segment uploads through an inert, bounded CUDA driver.
const std = @import("std");
const t = std.testing;
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const multi = @import("fitq_multi.zig");
const fitq = @import("fitq.zig");
const host = @import("fitq_plan.zig");
const dense = @import("fitq_dense.zig");
const memory = @import("memory.zig");
const Code = host.Code;
const Seg = host.Seg;
const slots = [_]u8{ 0, 1, 1, 2, 3 };
const signs = [_]u64{ 0x1000, 0x2000, 0x3000, 0x4000 };
const widths = [_]u32{ 128, 256, 384, 512, 640 };
const outputs = [_]u64{ 0x800000, 0x810000, 0x820000, 0x830000, 0x840000 };
const pitches = [_]u32{ 128, 264, 400, 536, 672 };

const Capture = struct {
    const base: u64 = 0x100000;
    const most = 4 << 20;
    const Copy = struct { at: u64, len: usize };
    var bytes: [most + 64]u8 = undefined;
    var copies: [12]Copy = undefined;
    var used: usize = 0;
    var len: usize = 0;
    var live = false;
    var allocations: usize = 0;
    fn reset() void {
        used = 0;
        len = 0;
        live = false;
        allocations = 0;
    }
    fn alloc(ptr: *u64, n: usize) callconv(.c) abi.Result {
        if (live or n > most) return 2;
        len = n;
        live = true;
        allocations += 1;
        @memset(bytes[0 .. n + 64], 0xa5);
        ptr.* = base;
        return abi.success;
    }
    fn free(ptr: u64) callconv(.c) abi.Result {
        if (!live or ptr != base) return 1;
        live = false;
        return abi.success;
    }
    fn fill(ptr: u64, value: u8, n: usize) callconv(.c) abi.Result {
        if (!live or ptr != base or n != len) return 1;
        @memset(bytes[32..][0..n], value);
        return abi.success;
    }
    fn upload(dst: u64, source: ?*const anyopaque, n: usize) callconv(.c) abi.Result {
        if (!live or dst < base or dst - base > len or n > len - (dst - base) or used == copies.len) return 1;
        const at: usize = @intCast(dst - base);
        @memcpy(bytes[32 + at ..][0..n], @as([*]const u8, @ptrCast(source.?))[0..n]);
        copies[used] = .{ .at = dst, .len = n };
        used += 1;
        return abi.success;
    }
    fn sync(_: abi.Stream) callconv(.c) abi.Result {
        return abi.success;
    }
    fn driver() Driver {
        var d: Driver = .{ .lib = undefined, .api = undefined };
        d.api.cuMemAlloc_v2 = alloc;
        d.api.cuMemFree_v2 = free;
        d.api.cuMemsetD8_v2 = fill;
        d.api.cuMemcpyHtoD_v2 = upload;
        d.api.cuStreamSynchronize = sync;
        return d;
    }
    fn guards() !void {
        for (bytes[0..32]) |v| try t.expectEqual(@as(u8, 0xa5), v);
        for (bytes[32 + len ..][0..32]) |v| try t.expectEqual(@as(u8, 0xa5), v);
    }
};

fn matrices(codes: [5]Code) [5]host.Matrix {
    var out: [5]host.Matrix = undefined;
    for (&out, codes, widths, 0..) |*m, code, n, i| m.* = .{
        .code = code,
        .w = 0x300000 + i * 0x10000,
        .n = n,
        .k = 8192,
        .srow = 0x500000 + i * 0x1000,
        .rot_in = 256,
        .unit = 0.5 + @as(f64, @floatFromInt(i)) / 8,
    };
    return out;
}
fn plan(sc: *multi.Scratch, k: *const fitq.Kernels, mats: [5]host.Matrix) !multi.Group {
    return sc.planInkCore(k, signs, mats[0..3].*, outputs[0..3].*, pitches[0..3].*, mats[3..5].*, outputs[3..5].*, pitches[3..5].*);
}
fn checkLaunch(sc: *const multi.Scratch, mats: [5]host.Matrix, l: *const multi.Launch, indices: []const u8, at: u64, copy: usize) !void {
    try t.expectEqual(mats[indices[0]].code, l.code);
    try t.expectEqual(indices.len, l.nseg);
    try t.expectEqual(at, l.segs_dev);
    try t.expectEqual(at, Capture.copies[copy].at);
    try t.expectEqual(indices.len * @sizeOf(Seg), Capture.copies[copy].len);
    const offset: usize = @intCast(at - Capture.base);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(l.segs[0..indices.len]), Capture.bytes[32 + offset ..][0 .. indices.len * @sizeOf(Seg)]);
    var acc = sc.acc0;
    var cnt = sc.cnt0;
    for (indices, l.segs[0..indices.len]) |index, sg| {
        const m = mats[index];
        try t.expectEqual(m.w, sg.w);
        try t.expectEqual(m.srow, sg.srow);
        try t.expectEqual(@as(i32, @intCast(m.n)), sg.n);
        try t.expectEqual(outputs[index], sg.out);
        try t.expectEqual(@as(i32, @intCast(pitches[index])), sg.ldo);
        try t.expectEqual(sc.x[slots[index]].xq, sg.xq);
        try t.expectEqual(sc.x[slots[index]].amax, sg.xamax);
        try t.expectEqual(sc.x[slots[index]].sum, sg.xsum);
        try t.expectEqual(sc.x[slots[index]].ldx, @as(u32, @intCast(sg.ldx)));
        try t.expectEqual(host.scale(m.unit, m.rot_in, m.rot_out), sg.g);
        try t.expectEqual(m.code.centre(), sg.c);
        try t.expectEqual(acc, sg.acc);
        try t.expectEqual(cnt, sg.cnt);
        acc += dense.aligned(host.accBytes(m.n));
        cnt += dense.aligned(host.countBytes(m.n));
    }
}
fn runCase(codes: [5]Code, indices: []const []const u8, plain: bool) !void {
    try t.expect(!Capture.live);
    Capture.reset();
    var d = Capture.driver();
    var kernels: fitq.Kernels = undefined;
    kernels.sms = 74;
    kernels.dec_grid = @splat(@splat(@splat(512)));
    var acc: usize = 0;
    var cnt: usize = 0;
    for (widths) |n| {
        acc += dense.aligned(host.accBytes(n));
        cnt += dense.aligned(host.countBytes(n));
    }
    var sc = try multi.Scratch.init(&d, 16, 8192, acc, cnt, 3);
    defer sc.deinit();
    try t.expectEqual(@as(usize, 1), Capture.allocations);
    const begin = sc.seg_at;
    const end = sc.work.?.ptr + sc.work.?.len;
    try t.expectEqual(@as(u64, 3 * 3 * dense.aligned(host.seg_tab * @sizeOf(Seg))), end - begin);
    const mats = matrices(codes);
    for (0..3) |group| {
        var at = sc.seg_at;
        const g = try plan(&sc, &kernels, mats);
        try t.expectEqual(indices.len, g.n_launches);
        try t.expectEqual(plain, g.has_p4);
        try t.expectEqualDeep(signs, g.rot_base.isign);
        try t.expectEqual(@as(i32, 4), g.rot_base.n);
        try t.expectEqual(@as(i32, 8192), g.rot_base.d);
        try t.expectEqual(@as(i32, 8192), g.rot_base.ldi);
        try t.expectEqual(@as(i32, @intCast(host.rowPitch(8192))), g.rot_base.ldq);
        for (sc.x, 0..) |x, slot| {
            try t.expectEqual(x.xq, g.rot_base.xq[slot]);
            try t.expectEqual(x.amax, g.rot_base.xamax[slot]);
            try t.expectEqual(x.sum, g.rot_base.xsum[slot]);
        }
        for (indices, 0..) |ids, j| {
            try checkLaunch(&sc, mats, &g.launches[j], ids, at, group * indices.len + j);
            at += dense.aligned(ids.len * @sizeOf(Seg));
        }
        try t.expectEqual(at, sc.seg_at);
        try t.expect(sc.seg_at <= end);
        if (plain) {
            var expected: [5]Seg = undefined;
            var a = sc.acc0;
            var c = sc.cnt0;
            for (&expected, mats, slots, outputs, pitches) |*sg, m, slot, out, pitch| {
                sg.* = try host.segment(m, sc.x[slot], .{ .y = out, .ldo = pitch, .acc = a, .cnt = c });
                a += dense.aligned(host.accBytes(m.n));
                c += dense.aligned(host.countBytes(m.n));
            }
            const p = host.plan(&expected, kernels.sms, 0);
            try t.expectEqual(p.blocks, g.p4_launch.blocks);
            try t.expectEqualDeep(expected, g.p4_launch.segs);
            try t.expectEqual(Code.plain8, g.p4_launch.code);
            try t.expectEqual(@as(u8, 5), g.p4_launch.nseg);
            try t.expectEqual(mats[0].k, g.p4_launch.k);
            try t.expectEqual(@as(u64, 0), g.p4_launch.segs_dev);
            try t.expect(!g.p4_launch.has_mid and !g.p4_launch.has_wide16);
            const kt: u32 = @intCast(expected[0].kt);
            const factor = @min((3 * kernels.sms) / p.blocks, kt / 12);
            try t.expectEqual(factor > 1, g.p4_launch.has_wide);
            if (factor > 1) {
                var wide = expected;
                _ = host.plan(&wide, kernels.sms, factor);
                try t.expectEqualDeep(wide, g.p4_launch.wide);
            }
        }
        try Capture.guards();
    }
    const at = sc.seg_at;
    const copies = Capture.used;
    const before = std.hash.Wyhash.hash(0, Capture.bytes[0 .. Capture.len + 64]);
    try t.expectError(error.FitqShape, plan(&sc, &kernels, matrices(.{ .t2, .t3, .t4, .t6, .t2 })));
    try t.expectEqual(at, sc.seg_at);
    try t.expectEqual(copies, Capture.used);
    try t.expectEqual(before, std.hash.Wyhash.hash(0, Capture.bytes[0 .. Capture.len + 64]));
    try t.expectEqual(@as(usize, 1), Capture.allocations);
}

test "fitq_multi: real Inkling plans preserve slots, uploads, bounded cursors and plain8 descriptors" {
    const saved = @import("copy_source.zig").current();
    @import("copy_source.zig").setCurrent(null);
    defer @import("copy_source.zig").setCurrent(saved);
    const hook = memory.currentHook();
    memory.setHook(null);
    defer memory.setHook(hook);
    const before = memory.usage(false);
    try runCase(.{ .t4, .t4, .t4, .t4, .t4 }, &.{&.{ 0, 1, 2, 3, 4 }}, false);
    try runCase(.{ .t4, .t2, .t4, .t2, .t4 }, &.{ &.{ 0, 2, 4 }, &.{ 1, 3 } }, false);
    try runCase(.{ .t4, .t2, .t4, .t6, .t2 }, &.{ &.{ 0, 2 }, &.{ 1, 4 }, &.{3} }, false);
    try runCase(@splat(.plain8), &.{ &.{ 0, 1, 2 }, &.{ 3, 4 } }, true);
    try t.expect(!Capture.live);
    try t.expectEqual(before.device, memory.usage(false).device);
}
