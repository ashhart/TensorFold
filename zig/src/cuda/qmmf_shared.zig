//! BF16 and FP4 products with one K slice write FP32 rows directly into a caller's row stride.
const q = @import("qmmf.zig");
const launch = @import("launch.zig");
const Stream = @import("stream.zig").Stream;
pub const symbols = [4][:0]const u8{ "tf_qmmf_shared16_half", "tf_qmmf_shared16", "tf_qmmf_shared32", "tf_qmmf_shared64" };
pub const fp4_symbols = [4][:0]const u8{ "tf_qmmf_shared16_fp4_half", "tf_qmmf_shared16_fp4", "tf_qmmf_shared32_fp4", "tf_qmmf_shared64_fp4" };

/// Eligible when BF16 or FP4, one K slice, and aligned strides (`ldx`, `ldy`); else fall back.
pub fn eligible(l: q.Lane, m: usize, w: q.Weight, ldx: usize, ldy: usize) bool {
    if (m == 0 or w.n == 0 or w.k == 0 or w.k % q.group != 0 or w.npad < w.n or w.npad % 128 != 0) return false;
    if (ldy < w.n or ldx < w.k or (m > 1 and ldx % 8 != 0)) return false; // rows of x load as 16-byte copies
    return (w.mode == .bf16 or w.mode == .fp4) and q.planFor(m, w, l.clusters).sk == 1;
}

pub fn matmulF32Strided(l: q.Lane, s: Stream, x: u64, ldx: usize, m: usize, w: q.Weight, y: u64, ldy: usize) !void {
    if (!eligible(l, m, w, ldx, ldy)) return error.StridedLaneNotSupported;
    const bm: usize = q.bucket(m);
    const rows = (m + bm - 1) / bm;
    const half = bm == 16 and rows * ((w.n + 63) / 64) < l.half_below;
    const index: usize = if (half) 0 else if (bm == 16) 1 else if (bm == 32) 2 else 3;
    const cols: usize = if (half) 32 else 64;
    const band = @max(1, @min(rows, (12 << 20) / (bm * w.k * 2)));
    var a: launch.Args = .{};
    a.add(x);
    a.add(w.codes);
    if (w.mode == .fp4) a.add(w.scales);
    a.add(w.scale);
    a.add(y);
    for ([_]usize{ m, w.n, w.k, w.npad, if (m == 1) w.k else ldx, band, ldy }) |v| a.add(@as(i32, @intCast(v)));
    try launch.launch(if (w.mode == .fp4) l.shared_down_fp4[index] else l.shared_down[index], .{
        .grid = .{ .x = @intCast(rows * ((w.n + cols - 1) / cols)) },
        .block = .{ .x = 128 },
        .shared = if (half) q.halfShared(w.mode) else q.sharedBytes(w.mode, @intCast(bm)),
    }, s, &a);
}

test "shared down stride: geometry, output address and stride match the contiguous launcher" {
    const std = @import("std");
    const abi = @import("abi.zig");
    const Mock = struct {
        var id: usize = 0;
        var scales: u64 = 0;
        var scale: f32 = 0;
        var stride: i32 = 0;
        var dest: u64 = 0;
        var smem: u32 = 0;
        fn run(f: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, sm: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            id = @intFromPtr(f.?);
            const fp4 = id >= 201;
            scales = if (fp4) @as(*const u64, @ptrCast(@alignCast(args.?[2].?))).* else 0;
            scale = @as(*const f32, @ptrCast(@alignCast(args.?[if (fp4) @as(usize, 3) else 2].?))).*;
            dest = @as(*const u64, @ptrCast(@alignCast(args.?[if (fp4) @as(usize, 4) else 3].?))).*;
            stride = @as(*const i32, @ptrCast(@alignCast(args.?[if (fp4) @as(usize, 11) else 10].?))).*;
            smem = sm;
            return 0;
        }
    };
    var d: @import("driver.zig").Driver = undefined;
    d.api.cuLaunchKernel = Mock.run;
    var l: q.Lane = undefined;
    l.clusters = true;
    l.pdl = false;
    l.half_below = 96;
    for (&l.shared_down, 0..) |*f, i| f.* = .{ .d = &d, .handle = @ptrFromInt(101 + i) };
    for (&l.shared_down_fp4, 0..) |*f, i| f.* = .{ .d = &d, .handle = @ptrFromInt(201 + i) };
    const s: Stream = .{ .d = &d, .handle = null };
    const w: q.Weight = .{ .mode = .bf16, .codes = 11, .scales = 0, .n = 2560, .k = 640, .npad = 2560 };
    for ([_]usize{ 1, 16, 17, 32, 64, 65, 4218 }, [_]usize{ 0, 0, 2, 2, 3, 3, 3 }) |rows, i| {
        try l.matmulF32Strided(s, 12, 640, rows, w, 1000, 28160);
        try std.testing.expectEqual(101 + i, Mock.id);
        try std.testing.expectEqual(@as(i32, 28160), Mock.stride);
        try std.testing.expectEqual(@as(u64, 1000), Mock.dest);
        try std.testing.expectEqual(if (i == 0) q.halfShared(.bf16) else q.sharedBytes(.bf16, q.bucket(rows)), Mock.smem);
    }
    const w_fp4: q.Weight = .{ .mode = .fp4, .codes = 11, .scales = 777, .scale = 0.25, .n = 2560, .k = 640, .npad = 2560 };
    for ([_]usize{ 1, 16, 17, 32, 64, 65, 4218 }, [_]usize{ 0, 0, 2, 2, 3, 3, 3 }) |rows, i| {
        try l.matmulF32Strided(s, 12, 640, rows, w_fp4, 2000, 28160);
        try std.testing.expectEqual(201 + i, Mock.id);
        try std.testing.expectEqual(@as(u64, 777), Mock.scales);
        try std.testing.expectEqual(@as(f32, 0.25), Mock.scale);
        try std.testing.expectEqual(@as(u64, 2000), Mock.dest);
        try std.testing.expectEqual(@as(i32, 28160), Mock.stride);
        try std.testing.expectEqual(if (i == 0) q.halfShared(.fp4) else q.sharedBytes(.fp4, q.bucket(rows)), Mock.smem);
    }
    // 16-row FP4 grid at or above half_below selects the 64-column variant (index 1)
    l.half_below = 1;
    try l.matmulF32Strided(s, 12, 640, 16, w_fp4, 2000, 28160);
    try std.testing.expectEqual(@as(usize, 202), Mock.id);
    try std.testing.expectEqual(q.sharedBytes(.fp4, 16), Mock.smem);
    l.half_below = 96;
    var other = w;
    other.mode = .mxfp8;
    try std.testing.expectError(error.StridedLaneNotSupported, l.matmulF32Strided(s, 12, 640, 64, other, 1000, 28160));
    other = w;
    other.k = 6144;
    try std.testing.expect(!eligible(l, 64, other, 6144, 28160));
    other = w;
    other.sk = 4;
    try std.testing.expect(!eligible(l, 64, other, 640, 28160));
    try std.testing.expectError(error.StridedLaneNotSupported, l.matmulF32Strided(s, 12, 640, 64, other, 1000, 28160));
    // every shape the launch cannot address is refused by eligible, before any launch
    try std.testing.expect(eligible(l, 64, w, 640, 28160));
    var npad_short = w;
    npad_short.npad = 2432;
    var npad_odd = w;
    npad_odd.npad = 2561;
    var k_odd = w;
    k_odd.k = 641;
    const bad = [_]struct { m: usize, w: q.Weight, ldx: usize, ldy: usize }{
        .{ .m = 0, .w = w, .ldx = 640, .ldy = 28160 },
        .{ .m = 64, .w = npad_short, .ldx = 640, .ldy = 28160 },
        .{ .m = 64, .w = npad_odd, .ldx = 640, .ldy = 28160 },
        .{ .m = 64, .w = k_odd, .ldx = 641, .ldy = 28160 },
        .{ .m = 64, .w = w, .ldx = 639, .ldy = 28160 },
        .{ .m = 64, .w = w, .ldx = 640, .ldy = 2559 },
        .{ .m = 2, .w = w, .ldx = 641, .ldy = 28160 },
    };
    for (bad) |c| {
        Mock.id = 0;
        try std.testing.expect(!eligible(l, c.m, c.w, c.ldx, c.ldy));
        try std.testing.expectError(error.StridedLaneNotSupported, l.matmulF32Strided(s, 12, c.ldx, c.m, c.w, 1000, c.ldy));
        try std.testing.expectEqual(@as(usize, 0), Mock.id);
    }
}
