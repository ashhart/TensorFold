//! dense_rows.cu against core/dense_ref.zig's float64 rows, and every row's bits at every row count.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const dump = @import("byte_dump.zig");

const counts = [_]usize{ 1, 3, 17, 40, 300 };
const most = counts[counts.len - 1];

/// The launch tiles and their column-batched variants' column counts.
const rtiles = [_]usize{ 1, 4, 16, 32 };
const rcols = [_]usize{ 4, 4, 4, 2 };
const csyms = [_][:0]const u8{ "tf_dense_rows_c4_1", "tf_dense_rows_c4_4", "tf_dense_rows_c4_16", "tf_dense_rows_c2_32" };
const csyms_s = [_][:0]const u8{ "tf_dense_rows_scaled_c4_1", "tf_dense_rows_scaled_c4_4", "tf_dense_rows_scaled_c4_16", "tf_dense_rows_scaled_c2_32" };

fn bf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

fn case(gpu: check.Gpu, a: std.mem.Allocator, s: cuda.Stream, g: *const cuda.dense_rows.DenseRows, rng: std.Random, n: usize, k: usize, worst: *f64) !void {
    const xs = try a.alloc(u16, most * k);
    const xv = try a.alloc(f64, most * k);
    for (xs, xv, 0..) |*h, *v, i| {
        h.* = bf16(rng.floatNorm(f32) * (if (i % 61 == 0) @as(f32, 12) else 1));
        v.* = @as(f32, @bitCast(@as(u32, h.*) << 16));
    }
    const ws = try a.alloc(u16, n * k);
    const wv = try a.alloc(f64, n * k);
    for (ws, wv) |*h, *v| {
        h.* = bf16(rng.floatNorm(f32) * 0.02);
        v.* = @as(f32, @bitCast(@as(u32, h.*) << 16));
    }
    var bufs: std.ArrayList(cuda.DeviceBuffer) = .empty;
    defer {
        for (bufs.items) |*b| b.free();
        bufs.deinit(gpu.gpa);
    }
    const dx = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(xs));
    try bufs.append(gpu.gpa, dx);
    const dw = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(ws));
    try bufs.append(gpu.gpa, dw);
    const outs = try a.alloc(cuda.DeviceBuffer, counts.len);
    for (counts, outs) |m, *o| {
        o.* = try cuda.DeviceBuffer.alloc(gpu.d, m * n * 4);
        try bufs.append(gpu.gpa, o.*);
        try o.fill8(0xff, s.handle);
        try g.rows(s, dx.ptr, k, dw.ptr, o.ptr, n, m, n, k);
    }
    try s.synchronize();
    const wide = try a.alloc(u8, most * n * 4);
    try outs[counts.len - 1].download(0, wide);
    try dump.output(a, "dense-rows", "product", "rows", &.{ most, n }, .f32, .{ .k = k }, wide);
    const want = try a.alloc(f64, n);
    const tol = try a.alloc(f64, n);
    var q_most: f64 = 0;
    for (0..most) |r| {
        core.dense_ref.row(xv[r * k ..][0..k], wv, k, want, tol);
        for (want, tol, 0..) |w, t, j| {
            const got: f32 = @bitCast(std.mem.readInt(u32, wide[4 * (r * n + j) ..][0..4], .little));
            q_most = @max(q_most, @abs(got - w) / t);
        }
    }
    worst.* = @max(worst.*, q_most);
    try check.expect(q_most <= 1, "dense rows [{d}, {d}]: within float64 tolerance (worst {d:.3})", .{ n, k, q_most });
    for (counts[0 .. counts.len - 1], outs[0 .. counts.len - 1]) |m, o| {
        const got = try a.alloc(u8, m * n * 4);
        try o.download(0, got);
        try dump.output(a, "dense-rows", "product", "rows", &.{ m, n }, .f32, .{ .k = k }, got);
        try check.sameBytes("dense rows: a row count's bits equal the widest call's", got, wide[0 .. m * n * 4]);
    }
}

/// `f`'s launch on `rt` rows and `per_block` columns a block, the wrapper's argument order.
fn colLaunch(s: cuda.Stream, f: cuda.Function, scale: ?u64, x: u64, w: u64, out: u64, m: usize, n: usize, k: usize, rt: usize, per_block: usize) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i64, @intCast(k)));
    a.add(w);
    if (scale) |v| a.add(v);
    a.add(out);
    a.add(@as(i64, @intCast(n)));
    for ([_]usize{ m, n, k }) |v| a.add(@as(i32, @intCast(v)));
    const grid: cuda.Dim3 = .{ .x = @intCast((n + per_block - 1) / per_block), .y = @intCast((m + rt - 1) / rt), .z = 1 };
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = 256 } }, s, &a);
    try s.synchronize();
}

/// The column-batched variants at five columns — below every column tile's width — byte-equal to
/// the per-column kernels they replace, both epilogues at every row tile. The scaled arm's scale
/// buffer is exactly n floats, so a sanitizer run of this case reports an epilogue that reads
/// scale past ncol.
fn colsCase(gpu: check.Gpu, a: std.mem.Allocator, s: cuda.Stream, g: *const cuda.dense_rows.DenseRows, rng: std.Random, n: usize, k: usize) !void {
    const xs = try a.alloc(u16, rtiles[rtiles.len - 1] * k);
    for (xs) |*h| h.* = bf16(rng.floatNorm(f32));
    const ws = try a.alloc(u16, n * k);
    for (ws) |*h| h.* = bf16(rng.floatNorm(f32) * 0.02);
    const sc = try a.alloc(f32, n);
    for (sc) |*v| v.* = 20 + 100 * rng.float(f32);
    var dx = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(xs));
    defer dx.free();
    var dw = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(ws));
    defer dw.free();
    var ds = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(sc));
    defer ds.free();
    var want = try cuda.DeviceBuffer.alloc(gpu.d, rtiles[rtiles.len - 1] * n * 4);
    defer want.free();
    var got = try cuda.DeviceBuffer.alloc(gpu.d, rtiles[rtiles.len - 1] * n * 4);
    defer got.free();
    const wb = try a.alloc(u8, rtiles[rtiles.len - 1] * n * 4);
    const gb = try a.alloc(u8, rtiles[rtiles.len - 1] * n * 4);
    inline for (rtiles, rcols, 0..) |rt, cc, i| {
        const m = rt;
        inline for ([_]bool{ false, true }) |scaled| {
            const scale: ?u64 = if (scaled) ds.ptr else null;
            try want.fill8(0xff, s.handle);
            try got.fill8(0xee, s.handle);
            try colLaunch(s, if (scaled) g.scaled_fns[i] else g.fns[i], scale, dx.ptr, dw.ptr, want.ptr, m, n, k, rt, 8);
            try colLaunch(s, try g.mod.function(if (scaled) csyms_s[i] else csyms[i]), scale, dx.ptr, dw.ptr, got.ptr, m, n, k, rt, 8 * cc);
            try want.download(0, wb);
            try got.download(0, gb);
            try check.sameBytes(std.fmt.comptimePrint("dense rows {s}: five columns' bits equal the per-column kernel's", .{(if (scaled) csyms_s else csyms)[i]}), gb[0 .. m * n * 4], wb[0 .. m * n * 4]);
        }
    }
}

pub fn run(gpu: check.Gpu) !void {
    var arena: std.heap.ArenaAllocator = .init(gpu.gpa);
    defer arena.deinit();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var g = try cuda.dense_rows.DenseRows.load(gpu.d);
    defer g.unload();
    var prng = std.Random.DefaultPrng.init(29);
    var worst: f64 = 0;
    try case(gpu, arena.allocator(), s, &g, prng.random(), 384, 2560, &worst); // Kolibri 1's router
    try case(gpu, arena.allocator(), s, &g, prng.random(), 4103, 2560, &worst); // a head's shape, odd columns
    try case(gpu, arena.allocator(), s, &g, prng.random(), 257, 7168, &worst);
    check.pass("dense rows: within float64 tolerance (worst {d:.3}), every row count's bits equal", .{worst});
    try colsCase(gpu, arena.allocator(), s, &g, prng.random(), 5, 2560);
    check.pass("dense rows: every column-batched variant's five columns byte-equal the per-column kernel's", .{});
}
