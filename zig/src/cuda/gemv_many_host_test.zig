//! Exercise the real GB10 launch, including PDL and member-local geometry, with no device.
const std = @import("std");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const ql = @import("qlinear.zig");
const A = ql.Affine4Kernels;
const Mock = struct {
    var rows: usize = 0;
    var calls: usize = 0;
    var failure = false;
    var wide = false;
    fn read(comptime T: type, args: ?[*]?*anyopaque, i: usize) T {
        return @as(*const T, @ptrCast(@alignCast(args.?[i].?))).*;
    }
    fn launch(cfg: *const abi.LaunchConfig, _: abi.Function, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        const t = std.testing;
        const narrow = rows <= 16;
        t.expectEqual(@as(u32, if (narrow) 36 else if (wide) 480 else 528), cfg.grid_x) catch unreachable;
        t.expectEqual(@as(u32, 1), cfg.grid_y) catch unreachable;
        t.expectEqual(@as(u32, 1), cfg.grid_z) catch unreachable;
        t.expectEqual(@as(u32, 128), cfg.block_x) catch unreachable;
        t.expectEqual(@as(u32, if (narrow) 35328 else if (rows <= 32) 32640 else if (rows <= 64) 43008 else 57600), cfg.shared_bytes) catch unreachable;
        t.expectEqual(@as(u32, if (narrow) 1 else 2), cfg.num_attrs) catch unreachable;
        t.expectEqual(abi.LaunchAttributeId.programmatic_stream_serialization, cfg.attrs.?[0].id) catch unreachable;
        t.expectEqual(@as(c_int, 1), cfg.attrs.?[0].value.int) catch unreachable;
        if (!narrow) {
            t.expectEqual(abi.LaunchAttributeId.cluster_dimension, cfg.attrs.?[1].id) catch unreachable;
            t.expectEqual(@as(u32, 8), cfg.attrs.?[1].value.cluster_dim.x) catch unreachable;
        }
        t.expectEqual(@as(u64, 10), read(u64, args, 0)) catch unreachable;
        t.expectEqual(@as(u64, 20), read(u64, args, 1)) catch unreachable;
        if (narrow) {
            const p = read(ql.GemvManyParts, args, 2);
            t.expectEqual(@as(c_int, 4), p.count) catch unreachable;
            for (p.p, [_]c_int{ 0, 17, 34, 35 }, [_]c_int{ 17, 17, 1, 1 }, 0..) |m, first, blocks, i| {
                t.expectEqual(first, m.first) catch unreachable;
                t.expectEqual(blocks, m.blocks) catch unreachable;
                t.expectEqual(@as(c_int, if (i < 2) (if (wide) 1 else 2) else 8), m.p.sk) catch unreachable;
                t.expectEqual(@as(u64, 100 + i * 10), m.p.w) catch unreachable;
                t.expectEqual(@as(u64, 200 + i * 10), m.p.out) catch unreachable;
            }
        } else {
            const p = read(ql.Parts, args, 2);
            const firsts = if (wide) [_]c_int{ 0, 34, 58, 59 } else [_]c_int{ 0, 40, 64, 65 };
            t.expectEqual(@as(c_int, 4), p.count) catch unreachable;
            for (p.p, firsts, 0..) |m, first, i| {
                t.expectEqual(first, m.first) catch unreachable;
                t.expectEqual(@as(c_int, if (i < 2) (if (wide) 1 else 2) else 8), m.sk) catch unreachable;
                t.expectEqual(@as(u64, 100 + i * 10), m.w) catch unreachable;
                t.expectEqual(@as(u64, 200 + i * 10), m.out) catch unreachable;
            }
            t.expectEqual(@as(c_int, 8), read(c_int, args, 7)) catch unreachable;
        }
        t.expectEqual(@as(c_int, @intCast(rows)), read(c_int, args, 3)) catch unreachable;
        t.expectEqual(@as(c_int, 5120), read(c_int, args, 4)) catch unreachable;
        calls += 1;
        return if (failure) abi.error_not_ready else 0;
    }
};
test "GB10 grouping: every row count keeps PDL, independent splits and local persistent grids" {
    var d: Driver = undefined;
    d.api.cuLaunchKernelEx = Mock.launch;
    var a: A = undefined;
    a.volta = null;
    a.pdl = true;
    a.gemv_blocks = 17;
    a.many_fn = .{ .d = &d, .handle = @ptrFromInt(1) };
    a.verify_fn = .{ .d = &d, .handle = @ptrFromInt(2) };
    a.verify64_fn = .{ .d = &d, .handle = @ptrFromInt(3) };
    a.verify128_fn = .{ .d = &d, .handle = @ptrFromInt(4) };
    const stream: @import("stream.zig").Stream = .{ .d = &d, .handle = null };
    var outs: [4]A.Out = undefined;
    Mock.calls = 0;
    Mock.failure = false;
    for ([_]bool{ false, true }) |wide| {
        Mock.wide = wide;
        for ([_]usize{ if (wide) 17408 else 10240, if (wide) 12288 else 6144, 48, 48 }, 0..) |n, i| outs[i] = .{ .q = .{ .w = 100 + i * 10, .s = 101 + i * 10, .b = 102 + i * 10, .n = n, .npad = (n + 63) / 64 * 64, .k = 5120 }, .out = 200 + i * 10 };
        for (1..129) |rows| {
            Mock.rows = rows;
            if (rows <= 16) try a.decodeMany(stream, 10, 20, &outs, rows) else try a.verifyMany(stream, 10, 20, &outs, rows);
        }
    }
    try std.testing.expectEqual(@as(usize, 256), Mock.calls);
    try std.testing.expectError(error.WindowTooWide, a.verifyMany(stream, 10, 20, &outs, 129));
    try std.testing.expectError(error.WindowTooWide, a.verifyMany(stream, 10, 20, &outs, 0));
    outs[1].out = outs[0].out;
    try std.testing.expectError(error.InputMismatch, a.verifyMany(stream, 10, 20, &outs, 17));
    outs[1].out = 210;
    outs[1].q.k = 4096;
    try std.testing.expectError(error.InputMismatch, a.verifyMany(stream, 10, 20, &outs, 17));
    outs[1].q.k = 5120;
    Mock.rows = 17;
    Mock.failure = true;
    try std.testing.expectError(error.NotReady, a.verifyMany(stream, 10, 20, &outs, 17));
    Mock.failure = false;
}

test "Affine4Kernels.resolve enables weight-first pdl_split on sm_90+ non-GB10 and fails closed below sm_90" {
    const t = std.testing;
    const ak = @import("affine4_kernels.zig");
    try t.expect(!ak.supportsPdlSplit(false, 70));
    try t.expect(!ak.supportsPdlSplit(false, 80));
    try t.expect(!ak.supportsPdlSplit(false, 89));
    try t.expect(ak.supportsPdlSplit(false, 90));
    try t.expect(ak.supportsPdlSplit(false, 120));
    try t.expect(!ak.supportsPdlSplit(true, 121));

    const Fake = struct {
        var major: c_int = 12;
        var minor: c_int = 0;
        var fail_dev: bool = false;
        var dev_queries: usize = 0;
        var next_ptr: u64 = 0x10000;
        var plain_launches: usize = 0;
        var ex_pdl_launches: usize = 0;

        fn getFunc(out: *abi.Function, _: abi.Module, _: [*:0]const u8) callconv(.c) abi.Result {
            out.* = @ptrFromInt(1);
            return abi.success;
        }
        fn setAttr(_: abi.Function, _: abi.FunctionAttribute, _: c_int) callconv(.c) abi.Result {
            return abi.success;
        }
        fn occ(out: *c_int, _: abi.Function, _: c_int, _: usize) callconv(.c) abi.Result {
            out.* = 2;
            return abi.success;
        }
        fn getDev(dev: *abi.Device) callconv(.c) abi.Result {
            dev_queries += 1;
            if (fail_dev) return abi.error_not_ready;
            dev.* = 0;
            return abi.success;
        }
        fn devAttr(out: *c_int, attr: abi.DeviceAttribute, _: abi.Device) callconv(.c) abi.Result {
            out.* = switch (attr) {
                .compute_capability_major => major,
                .compute_capability_minor => minor,
                else => 0,
            };
            return abi.success;
        }
        fn alloc(p: *abi.DevicePtr, n: usize) callconv(.c) abi.Result {
            p.* = next_ptr;
            next_ptr += @max(n, 4096);
            return abi.success;
        }
        fn free(_: abi.DevicePtr) callconv(.c) abi.Result {
            return abi.success;
        }
        fn zero32(_: abi.DevicePtr, _: c_uint, _: usize) callconv(.c) abi.Result {
            return abi.success;
        }
        fn runPlain(_: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            plain_launches += 1;
            return abi.success;
        }
        fn runEx(c: *const abi.LaunchConfig, _: abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            if (c.attrs) |attrs| for (attrs[0..c.num_attrs]) |at| {
                if (at.id == .programmatic_stream_serialization and at.value.int == 1) ex_pdl_launches += 1;
            };
            return abi.success;
        }
    };

    var d: Driver = .{ .lib = undefined, .api = undefined, .func_name = null };
    d.api.cuModuleGetFunction = Fake.getFunc;
    d.api.cuFuncSetAttribute = Fake.setAttr;
    d.api.cuOccupancyMaxActiveBlocksPerMultiprocessor = Fake.occ;
    d.api.cuCtxGetDevice = Fake.getDev;
    d.api.cuDeviceGetAttribute = Fake.devAttr;
    d.api.cuMemAlloc_v2 = Fake.alloc;
    d.api.cuMemFree_v2 = Fake.free;
    d.api.cuMemsetD32_v2 = Fake.zero32;
    d.api.cuLaunchKernel = Fake.runPlain;
    d.api.cuLaunchKernelEx = Fake.runEx;
    const mod: @import("module.zig").Module = .{ .d = &d, .handle = @ptrFromInt(1) };
    const stream: @import("stream.zig").Stream = .{ .d = &d, .handle = null };
    const w_sk: ql.Affine4 = .{ .w = 0x100, .s = 0x200, .b = 0x300, .n = 4096, .k = 4096, .npad = 4096 };
    const w_one: ql.Affine4 = .{ .w = 0x400, .s = 0x500, .b = 0x600, .n = 16384, .k = 4096, .npad = 16384 };

    // GB10 keeps a.pdl = true, a.pdl_split = false, and does not query cuCtxGetDevice.
    Fake.dev_queries = 0;
    var a_gb10 = try A.resolve(&d, mod, mod, mod, mod, 48, true);
    defer a_gb10.deinit();
    try t.expect(a_gb10.pdl and !a_gb10.pdl_split);
    try t.expectEqual(@as(usize, 0), Fake.dev_queries);

    // sm_120 and sm_90 non-GB10 enable pdl_split and launch gemvSplit, gemvSeg, and cluster with PDL.
    for ([_][2]c_int{ .{ 9, 0 }, .{ 12, 0 } }) |cc| {
        Fake.major = cc[0];
        Fake.minor = cc[1];
        Fake.fail_dev = false;
        Fake.plain_launches = 0;
        Fake.ex_pdl_launches = 0;
        var a_sm = try A.resolve(&d, mod, mod, mod, mod, 170, false);
        defer a_sm.deinit();
        try t.expect(!a_sm.pdl and a_sm.pdl_split);
        try a_sm.decode(stream, 0x1000, 0x2000, w_sk, 0x3000, 1);
        try a_sm.decodeMany(stream, 0x1000, 0x2000, &.{ .{ .q = w_sk, .out = 0x3000 }, .{ .q = w_one, .out = 0x4000 } }, 1);
        try a_sm.decode(stream, 0x1000, 0x2000, w_one, 0x4000, 1);
        try t.expectEqual(@as(usize, 0), Fake.plain_launches);
        try t.expectEqual(@as(usize, 3), Fake.ex_pdl_launches);
    }

    // sm_89 and capability query failure fail closed to pdl_split = false (plain cuLaunchKernel).
    for ([_]bool{ false, true }) |fail_dev| {
        Fake.major = 8;
        Fake.minor = 9;
        Fake.fail_dev = fail_dev;
        Fake.plain_launches = 0;
        Fake.ex_pdl_launches = 0;
        var a_old = try A.resolve(&d, mod, mod, mod, mod, 128, false);
        defer a_old.deinit();
        try t.expect(!a_old.pdl and !a_old.pdl_split);
        try a_old.decode(stream, 0x1000, 0x2000, w_sk, 0x3000, 1);
        try a_old.decode(stream, 0x1000, 0x2000, w_one, 0x4000, 1);
        try t.expectEqual(@as(usize, 2), Fake.plain_launches);
        try t.expectEqual(@as(usize, 0), Fake.ex_pdl_launches);
    }
}
