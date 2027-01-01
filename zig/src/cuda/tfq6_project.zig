//! A TFQ v6 matrix at 6 bits as a projection: any number of bf16 rows in and out, a row's bits its own.
const std = @import("std");
const tfq6 = @import("tfq6.zig");
const f16_ = @import("tfq6_f16.zig");
const Stream = @import("stream.zig").Stream;

/// Rows whose inputs are quantized at once for the prompt tile.
pub const at_once = 512;

/// Room for matrices of up to `inputs` columns and `outputs` rows, padding included.
pub fn reserve(k: *tfq6.Kernels, inputs: usize, outputs: usize) !void {
    return k.reserve(at_once * inputs, tfq6.rows_max * outputs);
}

/// `rows` rows of `x`, `ldx` apart (0: packed), packed at `out`: under A8 up to eight a launch, else the prompt tile.
pub fn project(k: *const tfq6.Kernels, s: Stream, w: tfq6.DenseWeight, x: u64, ldx: usize, out: u64, rows: usize) !void {
    const from = if (ldx == 0) w.effK() else ldx;
    const to = w.effN();
    if (!w.prefersA8()) return f16_.project(k, s, w, x, from, out, to, rows, false, false);
    if (w.rate_x2 != 12) return error.Tfq6NeedsSixBitsA8;
    if (rows <= tfq6.rows_max) return k.projectA8(s, w, x, from, out, to, rows, false, false);
    if (w.k == 0 or from < w.effK()) return error.InvalidTfq6Geometry;
    const xq = k.x_i8 orelse return error.Tfq6ScratchNotReserved;
    const xs = k.x_sc orelse return error.Tfq6ScratchNotReserved;
    const most = @min(at_once, k.x_i8_elems / w.k);
    if (most == 0) return error.Tfq6ScratchNotReserved;
    if (rows > most and (from % 4 != 0 or to % 4 != 0)) return error.Tfq6UnalignedChunkStride; // rows move four values at a time
    var done: usize = 0;
    while (done < rows) : (done += most) {
        const take = @min(rows - done, most);
        try k.launchFwhtA8(s, x + done * from * 2, w.su, xq.ptr, xs.ptr, w.k, w.orig_k, from, take, false);
        try k.prefillA8FromQuant(s, w, xq.ptr, xs.ptr, out + done * to * 2, to, take, false);
    }
}

test "CUDA TFQ v6: a projection's eight rows share one launch of the product, more take the prompt tile in runs of 512, the tail with them" {
    const t = std.testing;
    const driver = @import("driver.zig");
    const abi = @import("abi.zig");
    const Device = struct {
        const Seen = struct { f: usize, x: c_uint, y: c_uint, first: u64 };
        var seen: std.ArrayList(Seen) = .empty;
        fn launch(f: abi.Function, x: c_uint, y: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            const first = std.mem.bytesToValue(u64, @as([*]const u8, @ptrCast(params.?[0].?))[0..8]);
            seen.append(t.allocator, .{ .f = @intFromPtr(f.?), .x = x, .y = y, .first = first }) catch return abi.error_not_ready;
            return abi.success;
        }
    };
    defer Device.seen.deinit(t.allocator);
    var d: driver.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = Device.launch;
    const Module = @import("module.zig");
    const at = struct {
        fn f(drv: *driver.Driver, n: usize) Module.Function {
            return .{ .d = drv, .handle = @ptrFromInt(16 * n) };
        }
    }.f;
    var k: tfq6.Kernels = undefined;
    k.d = &d;
    k.fwht_a8 = at(&d, 1);
    k.reduce_sv = at(&d, 2);
    k.project_a8 = @splat(at(&d, 3));
    k.prefill_a8 = @splat(at(&d, 4));
    const mem = @import("memory.zig").DeviceBuffer;
    k.x_i8 = mem{ .d = &d, .ptr = 0x10000, .len = at_once * 256 };
    k.x_sc = mem{ .d = &d, .ptr = 0x20000, .len = at_once * 8 };
    k.partials = mem{ .d = &d, .ptr = 0x30000, .len = 8 * 384 * 4 };
    k.x_i8_elems = at_once * 256;
    k.partials_floats = 8 * 384;
    const s: Stream = .{ .d = &d, .handle = null };
    const flags = @import("tfq3_format.zig").tfq6.flag_a8_hadamard;
    // 320 outputs in blocks for 384, as a Mamba input projection's 10304 lie in 10368
    const w: tfq6.DenseWeight = .{ .words = 0x100, .scales = 0x200, .su = 0x300, .sv = 0x400, .n = 384, .k = 256, .orig_n = 320, .orig_k = 256, .rate_x2 = 12, .flags = flags };
    try project(&k, s, w, 0x1000, 0, 0x2000, 8);
    try t.expectEqual(@as(usize, 3), Device.seen.items.len);
    for (Device.seen.items, [_]usize{ 1, 3, 2 }) |got, f| try t.expectEqual(16 * f, got.f);
    Device.seen.clearRetainingCapacity();
    try project(&k, s, w, 0x1000, 0, 0x2000, 1025); // 512, 512, 1
    try t.expectEqual(@as(usize, 6), Device.seen.items.len);
    for (0..3) |i| {
        const quantized, const tile = Device.seen.items[2 * i ..][0..2].*;
        try t.expectEqual([2]u64{ 16, 0x1000 + i * 512 * 256 * 2 }, [2]u64{ quantized.f, quantized.first });
        try t.expectEqual([4]u64{ 64, 0x100, 3, if (i < 2) 8 else 1 }, [4]u64{ tile.f, tile.first, tile.x, tile.y });
    }
    var four = w;
    four.rate_x2 = 8;
    try t.expectError(error.Tfq6NeedsSixBitsA8, project(&k, s, four, 0x1000, 0, 0x2000, 1));
    k.x_i8 = null;
    try t.expectError(error.Tfq6ScratchNotReserved, project(&k, s, w, 0x1000, 0, 0x2000, 9));
}
