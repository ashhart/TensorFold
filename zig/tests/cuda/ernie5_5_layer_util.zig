//! What ERNIE 5.5's layer tests share on the device: bf16 weights, strided copies, two-rank sums, split columns, RMS.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;

/// Rows `height` of `width` bytes from src (pitch sp) to dst (pitch dp), on the rig's stream.
pub fn copy2d(r: *rig_.Rig, src: u64, sp: usize, dst: u64, dp: usize, width: usize, height: usize) !void {
    const p: cuda.abi.Memcpy2D = .{ .src = src, .src_pitch = sp, .dst = dst, .dst_pitch = dp, .width = width, .height = height };
    try r.gpu.d.check(r.gpu.d.api.cuMemcpy2DAsync_v2(&p, r.s.handle), "cuMemcpy2DAsync");
}

/// A bf16 weight [n, k] packed for the lane, on the device.
pub fn bf16Weight(r: *rig_.Rig, a: std.mem.Allocator, w: []const u16, n: usize, k: usize) !cuda.qmmf.Weight {
    const packed_ = try a.alloc(u16, cuda.fp8.padded(n) * k);
    cuda.qmmf.packBf16(packed_, w, n, k);
    return .{ .mode = .bf16, .codes = try r.input(std.mem.sliceAsBytes(packed_)), .scales = 0, .n = @intCast(n), .k = @intCast(k), .npad = @intCast(cuda.fp8.padded(n)) };
}

/// out (bf16 [n]) = two fp32 halves [2][n] added in order (the lane's reduce, 2 slices, scale 1).
pub fn addHalves(r: *rig_.Rig, lane: *const cuda.qmmf.Lane, halves: u64, out: u64, n: usize) !void {
    var ra: cuda.Args = .{};
    ra.add(halves);
    ra.add(out);
    ra.add(@as(i64, @intCast(n)));
    ra.add(@as(i32, 2));
    ra.add(@as(f32, 1));
    try cuda.launch.launch(lane.reduce[0], .{ .grid = .{ .x = @intCast((n + 255) / 256) }, .block = .{ .x = 256 } }, r.s, &ra);
}

/// A two-rank all-reduce of n fp32 values, as NCCL sums them: out = a + b, each sum rounded once (on the host).
pub fn allReduce2(r: *rig_.Rig, a: u64, b: u64, out: u64, n: usize) !void {
    const gpa = r.gpu.gpa;
    const av = try gpa.alloc(f32, n);
    defer gpa.free(av);
    const bv = try gpa.alloc(f32, n);
    defer gpa.free(bv);
    @memcpy(std.mem.sliceAsBytes(av), try r.bytes(a, n * 4));
    @memcpy(std.mem.sliceAsBytes(bv), try r.bytes(b, n * 4));
    for (av, bv) |*s, t| s.* += t;
    const buf: cuda.DeviceBuffer = .{ .d = r.gpu.d, .ptr = out, .len = n * 4, .borrowed = true };
    try buf.upload(0, std.mem.sliceAsBytes(av));
}

/// bf16 elements of rank i's [rows][pw] that differ from columns i pw .. of the unsplit [rows][fw].
pub fn diffCols(full: []const u8, part: []const u8, rows: usize, fw: usize, pw: usize, i: usize) usize {
    const f = std.mem.bytesAsSlice(u16, full);
    const p = std.mem.bytesAsSlice(u16, part);
    var n: usize = 0;
    for (0..rows) |t| {
        for (p[t * pw ..][0..pw], f[t * fw + i * pw ..][0..pw]) |a, b| n += @intFromBool(a != b);
    }
    return n;
}

/// The smallest, mean and largest RMS of `width`-wide bf16 rows.
pub fn rowRms(xs: []align(1) const u16, width: usize) [3]f64 {
    var lo = std.math.inf(f64);
    var hi: f64 = 0;
    var tot: f64 = 0;
    const rows = xs.len / width;
    for (0..rows) |i| {
        var s: f64 = 0;
        for (xs[i * width ..][0..width]) |h| s += @as(f64, c.fromBf16(h)) * c.fromBf16(h);
        const v = @sqrt(s / @as(f64, @floatFromInt(width)));
        lo = @min(lo, v);
        hi = @max(hi, v);
        tot += v;
    }
    return .{ lo, tot / @as(f64, @floatFromInt(rows)), hi };
}
