//! Host tests of the opt-in zero-sync W4A8 prompt matmul: no host wait or readback, its 14-argument ABI, its gates.
const std = @import("std");
const abi = @import("abi.zig");
const driver = @import("driver.zig");
const module = @import("module.zig");
const stream_ = @import("stream.zig");
const w4a8 = @import("w4a8.zig");
const Affine4 = @import("qlinear.zig").Affine4;
const t = std.testing;

const Trace = struct {
    var launches: usize = 0;
    var ex_launches: usize = 0;
    var memsets: usize = 0;
    var downloads: usize = 0;
    var syncs: usize = 0;
    var ids: [4]usize = undefined;
    var pred_x: u64 = 0;
    var pred_flag: u64 = 0;
    var pred_rows: u32 = 0;
    var pred_smem: u32 = 0;
    var pred_grid: u32 = 0;
    var pred_block: u32 = 0;
    var lookups: usize = 0;
    var has_pred: bool = true;
    var attr_ok: bool = true;

    fn reset() void {
        launches = 0;
        ex_launches = 0;
        memsets = 0;
        downloads = 0;
        syncs = 0;
        pred_x = 0;
        pred_flag = 0;
        pred_rows = 0;
        pred_smem = 0;
        pred_grid = 0;
        pred_block = 0;
    }
    fn memset(_: abi.DevicePtr, _: u8, _: usize, _: abi.Stream) callconv(.c) abi.Result {
        memsets += 1;
        return abi.success;
    }
    fn download(_: ?*anyopaque, _: abi.DevicePtr, _: usize, _: abi.Stream) callconv(.c) abi.Result {
        downloads += 1;
        return abi.success;
    }
    fn sync(_: abi.Stream) callconv(.c) abi.Result {
        syncs += 1;
        return abi.success;
    }
    fn launch(f: abi.Function, gx: c_uint, _: c_uint, _: c_uint, bx: c_uint, _: c_uint, _: c_uint, sh: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        ids[launches] = @intFromPtr(f);
        if (@intFromPtr(f) == 3) {
            pred_x = @as(*const u64, @ptrCast(@alignCast(args.?[0].?))).*;
            pred_rows = @as(*const u32, @ptrCast(@alignCast(args.?[8].?))).*;
            pred_flag = @as(*const u64, @ptrCast(@alignCast(args.?[13].?))).*;
            pred_smem = sh;
            pred_grid = gx;
            pred_block = bx;
        }
        launches += 1;
        return abi.success;
    }
    fn launchEx(cfg: *const abi.LaunchConfig, f: abi.Function, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        ex_launches += 1;
        return launch(f, cfg.grid_x, cfg.grid_y, cfg.grid_z, cfg.block_x, cfg.block_y, cfg.block_z, cfg.shared_bytes, cfg.stream, args, null);
    }
    fn getFunc(out: *abi.Function, _: abi.Module, name: [*:0]const u8) callconv(.c) abi.Result {
        lookups += 1;
        if (!has_pred or !std.mem.eql(u8, std.mem.span(name), "tf_w4a8_prefill_pred")) return abi.error_not_found;
        out.* = @ptrFromInt(3);
        return abi.success;
    }
    fn setAttr(_: abi.Function, _: abi.FunctionAttribute, _: c_int) callconv(.c) abi.Result {
        return if (attr_ok) abi.success else abi.error_not_found;
    }
};

fn fakeDriver(d: *driver.Driver) void {
    d.api.cuMemsetD8Async = Trace.memset;
    d.api.cuMemcpyDtoHAsync_v2 = Trace.download;
    d.api.cuStreamSynchronize = Trace.sync;
    d.api.cuLaunchKernel = Trace.launch;
    d.api.cuLaunchKernelEx = Trace.launchEx;
    d.api.cuModuleGetFunction = Trace.getFunc;
    d.api.cuFuncSetAttribute = Trace.setAttr;
}

test "W4A8 zero-sync: no readback or stream wait, the 14-argument predicated ABI, and PDL only when asked" {
    var d: driver.Driver = .{ .lib = undefined, .api = undefined };
    fakeDriver(&d);
    const s: stream_.Stream = .{ .d = &d, .handle = null };
    const q: Affine4 = .{ .w = 0x100, .s = 0x200, .b = 0x300, .n = 129, .k = 256, .npad = 256 };
    var kk: w4a8.Kernels = .{ .quantize = .{ .d = &d, .handle = @ptrFromInt(1) }, .prefill = .{ .d = &d, .handle = @ptrFromInt(2) } };
    try t.expectError(error.MissingSymbol, kk.promptAsync(s, 0x1000, q, 0x2000, 64, 0x3000, 0x4000));
    kk.prefill_pred = .{ .d = &d, .handle = @ptrFromInt(3) };
    Trace.reset();
    try kk.promptAsync(s, 0x1000, q, 0x2000, 64, 0x3000, 0x4000);
    try t.expectEqual(@as(usize, 1), Trace.memsets);
    try t.expectEqual(@as(usize, 0), Trace.downloads);
    try t.expectEqual(@as(usize, 0), Trace.syncs);
    try t.expectEqual(@as(usize, 2), Trace.launches);
    try t.expectEqual(@as(usize, 0), Trace.ex_launches);
    try t.expectEqualSlices(usize, &.{ 1, 3 }, Trace.ids[0..2]);
    try t.expectEqual(@as(u64, 0x1000), Trace.pred_x);
    try t.expectEqual(@as(u32, 64), Trace.pred_rows);
    try t.expectEqual(@as(u64, 0x4000), Trace.pred_flag);
    try t.expectEqual(@as(u32, w4a8.smem), Trace.pred_smem);
    try t.expectEqual(@as(u32, 1 * 2), Trace.pred_grid);
    // a flagged chunk's BF16 tile needs the eight warps of qmm_prefill's 128 x 128 tile
    try t.expectEqual(@as(u32, 256), Trace.pred_block);
    kk.pdl = true;
    Trace.reset();
    try kk.promptAsyncSkip(s, 0x1000, q, 0x2000, 64, 0x3000, 0x4000);
    try t.expectEqual(@as(usize, 1), Trace.ex_launches);
    try t.expectEqual(@as(usize, 0), Trace.downloads);
    try t.expectEqual(@as(usize, 0), Trace.syncs);
    try t.expectEqual(@as(u64, 0), Trace.pred_x);
}

test "W4A8 zero-sync: the default quantize keeps its readback and stream wait" {
    var d: driver.Driver = .{ .lib = undefined, .api = undefined };
    fakeDriver(&d);
    const s: stream_.Stream = .{ .d = &d, .handle = null };
    const kk: w4a8.Kernels = .{ .quantize = .{ .d = &d, .handle = @ptrFromInt(1) }, .prefill = .{ .d = &d, .handle = @ptrFromInt(2) } };
    try t.expect(kk.prefill_pred == null and !kk.pdl);
    Trace.reset();
    var exceptional: u32 = 0;
    try kk.quantizeRows(s, 0x1000, 0x2000, 0x3000, 0x4000, 8, 256, 256, 0x5000, &exceptional);
    try t.expectEqual(@as(usize, 1), Trace.downloads);
    try t.expectEqual(@as(usize, 1), Trace.syncs);
    try t.expectEqual(@as(usize, 1), Trace.launches);
}

test "W4A8 zero-sync: resolveZeroSync finds the kernel, and a missing symbol or shared-memory refusal leaves it null" {
    var d: driver.Driver = .{ .lib = undefined, .api = undefined };
    fakeDriver(&d);
    const m: module.Module = .{ .d = &d, .handle = null };
    var kk: w4a8.Kernels = .{ .quantize = .{ .d = &d, .handle = @ptrFromInt(1) }, .prefill = .{ .d = &d, .handle = @ptrFromInt(2) } };
    Trace.has_pred = false;
    kk.resolveZeroSync(m);
    try t.expect(kk.prefill_pred == null);
    Trace.has_pred = true;
    Trace.attr_ok = false;
    kk.resolveZeroSync(m);
    try t.expect(kk.prefill_pred == null);
    Trace.attr_ok = true;
    kk.resolveZeroSync(m);
    try t.expectEqual(@as(usize, 3), @intFromPtr(kk.prefill_pred.?.handle));
}

test "W4A8 zero-sync: shapes outside whole 64-input groups, the padded width or i32 counts refuse before any work" {
    var d: driver.Driver = .{ .lib = undefined, .api = undefined };
    fakeDriver(&d);
    const s: stream_.Stream = .{ .d = &d, .handle = null };
    var kk: w4a8.Kernels = .{ .quantize = .{ .d = &d, .handle = @ptrFromInt(1) }, .prefill = .{ .d = &d, .handle = @ptrFromInt(2) } };
    kk.prefill_pred = .{ .d = &d, .handle = @ptrFromInt(3) };
    const good: Affine4 = .{ .w = 1, .s = 2, .b = 3, .n = 128, .k = 256, .npad = 128 };
    Trace.reset();
    for ([_]struct { rows: usize, q: Affine4 }{
        .{ .rows = 0, .q = good },
        .{ .rows = 4, .q = .{ .w = 1, .s = 2, .b = 3, .n = 128, .k = 96, .npad = 128 } },
        .{ .rows = 4, .q = .{ .w = 1, .s = 2, .b = 3, .n = 129, .k = 256, .npad = 128 } },
        .{ .rows = 4, .q = .{ .w = 1, .s = 2, .b = 3, .n = 0, .k = 256, .npad = 128 } },
        .{ .rows = @as(usize, std.math.maxInt(c_int)) + 1, .q = good },
    }) |c| try t.expectError(error.UnexpectedTensor, kk.promptAsync(s, 0x1000, c.q, 0x2000, c.rows, 0x3000, 0x4000));
    try t.expectEqual(@as(usize, 0), Trace.memsets);
    try t.expectEqual(@as(usize, 0), Trace.launches);
    try w4a8.zeroSyncShape(4, good);
}
