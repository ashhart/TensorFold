//! linear.cu, x3seg and dense3 linears against float64: W from unpack, sparse rows (3 nonzeros), H, svh, bias.

const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41_kernels");
const check = @import("../check.zig");

const dense = dsv41.dense;
const Gpu = check.Gpu;

const had: f64 = @as(f32, 0.08838834764831845); // exl3_decode.cuh HAD_SCALE, an fp32 constant
const nnz = 3; // nonzero inputs a row
const rows = [_]usize{ 1, 5, 9, 32 };
const dtypes = [_]dense.DType{ .bf16, .f16, .f32 };

const Rng = struct {
    s: u64,
    fn next(r: *Rng) u64 {
        r.s ^= r.s << 13;
        r.s ^= r.s >> 7;
        r.s ^= r.s << 17;
        return r.s;
    }
    fn unit(r: *Rng) f64 {
        return @as(f64, @floatFromInt(r.next() >> 40)) / @as(f64, 1 << 24);
    }
};

/// One shape's buffers and host copies: xh [32, K] sparse, W [K, N] (unpacked), svh / bias [N].
const Mat = struct {
    K: usize,
    N: usize,
    k2: u32,
    xh: []f16,
    w: []f16,
    svh: []f16,
    bias: []f16,
    d_xh: cuda.DeviceBuffer,
    d_t: cuda.DeviceBuffer,
    d_lanes: cuda.DeviceBuffer,
    d_svh: cuda.DeviceBuffer,
    d_bias: cuda.DeviceBuffer,
    d_y: cuda.DeviceBuffer,
    d_z: cuda.DeviceBuffer,
    d_counters: cuda.DeviceBuffer,

    fn deinit(m: *Mat, gpa: std.mem.Allocator) void {
        inline for (.{ "xh", "w", "svh", "bias" }) |f| gpa.free(@field(m, f));
        inline for (.{ "d_xh", "d_t", "d_lanes", "d_svh", "d_bias", "d_y", "d_z", "d_counters" }) |f| @field(m, f).free();
    }
};

fn upload(d: *const cuda.Driver, xs: []const f16) !cuda.DeviceBuffer {
    return cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(xs));
}

fn zeroed(d: *const cuda.Driver, n: usize) !cuda.DeviceBuffer {
    const b = try cuda.DeviceBuffer.alloc(d, @max(n, 4));
    try b.fill8(0, null);
    return b;
}

fn init(gpu: Gpu, o: dense.Ops, rng: *Rng, K: usize, N: usize, k2: u32) !Mat {
    const gpa = gpu.gpa;
    const d = gpu.d;
    const xh = try gpa.alloc(f16, 32 * K);
    @memset(xh, 0);
    for (0..32) |r| for (0..nnz) |_| {
        const v: f16 = if (rng.next() & 1 == 0) 0.5 else 1.0;
        xh[r * K + @as(usize, @intCast(rng.next() % K))] = if (rng.next() & 1 == 0) v else -v;
    };
    const svh = try gpa.alloc(f16, N);
    for (svh) |*v| v.* = @floatCast(0.01 + 0.02 * rng.unit());
    const bias = try gpa.alloc(f16, N);
    for (bias) |*v| v.* = @floatCast(rng.unit() - 0.5);
    const words = (K / 16) * (N / 16) * 4 * k2;
    const t = try gpa.alloc(u32, words);
    defer gpa.free(t);
    for (t) |*v| v.* = @truncate(rng.next());
    const m: Mat = .{
        .K = K,
        .N = N,
        .k2 = k2,
        .xh = xh,
        .w = try gpa.alloc(f16, K * N),
        .svh = svh,
        .bias = bias,
        .d_xh = try upload(d, xh),
        .d_t = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(t)),
        .d_lanes = try zeroed(d, 4 * words),
        .d_svh = try upload(d, svh),
        .d_bias = try upload(d, bias),
        .d_y = try zeroed(d, 32 * N * 4),
        .d_z = try zeroed(d, 4 * 32 * N * 4),
        .d_counters = try zeroed(d, 8 * (N / 128) * 4),
    };
    // W from linear.cu's unpack (decode_lane alone: none of the parts under test)
    var dw = try zeroed(d, K * N * 2);
    defer dw.free();
    const st = dense.strides(K, k2);
    try o.unpack(m.d_t.ptr, dw.ptr, K, N, st[0], st[1], k2);
    if (std.mem.indexOfScalar(u32, &dense.dense3_k2s, k2) != null) try o.relayout(m.d_t.ptr, m.d_lanes.ptr, words, k2, K, true);
    try o.s.synchronize();
    try dw.download(0, std.mem.sliceAsBytes(m.w));
    return m;
}

/// y's element i as f64 from its output type.
fn outAt(bytes: []const u8, t: dense.DType, i: usize) f64 {
    return switch (t) {
        .f32 => @as(f32, @bitCast(std.mem.readInt(u32, bytes[4 * i ..][0..4], .little))),
        .f16 => @as(f16, @bitCast(std.mem.readInt(u16, bytes[2 * i ..][0..2], .little))),
        .bf16 => @as(f32, @bitCast(@as(u32, std.mem.readInt(u16, bytes[2 * i ..][0..2], .little)) << 16)),
    };
}

/// One output type's rounding at |v| (a whole ulp: room for either rounding direction).
fn ulp(t: dense.DType, v: f64) f64 {
    const a = @abs(v);
    return switch (t) {
        .f32 => a * 0x1p-23,
        .f16 => @max(a * 0x1p-10, 0x1p-24),
        .bf16 => a * 0x1p-7,
    };
}

/// Rows r < M in float64 (s = xh . W, H s / sqrt(128) * svh + bias by 128 columns), within fp32's roundings and y's.
fn compare(m: *const Mat, M: usize, y: []const u8, t: dense.DType, bias: bool, what: []const u8) !void {
    const N = m.N;
    var s: [128]f64 = undefined;
    var mag: [128]f64 = undefined;
    var bad: usize = 0;
    for (0..M) |r| for (0..N / 128) |b| {
        @memset(&s, 0);
        @memset(&mag, 0);
        for (0..m.K) |k| {
            const x: f64 = m.xh[r * m.K + k];
            if (x == 0) continue;
            for (0..128) |c| {
                const p = x * @as(f64, m.w[k * N + b * 128 + c]);
                s[c] += p;
                mag[c] += @abs(p);
            }
        }
        var total: f64 = 0;
        for (mag) |a| total += a;
        var h: usize = 1;
        while (h < 128) : (h *= 2) {
            var i: usize = 0;
            while (i < 128) : (i += 2 * h) for (i..i + h) |j| {
                const a = s[j];
                s[j] = a + s[j + h];
                s[j + h] = a - s[j + h];
            };
        }
        for (0..128) |c| {
            const n = b * 128 + c;
            const sv: f64 = m.svh[n];
            const bv: f64 = if (bias) m.bias[n] else 0;
            const want = s[c] * had * sv + bv;
            const tol = 0x1p-22 * (@as(f64, nnz + 8) * total * had * sv + @abs(want) + @abs(bv)) + ulp(t, want);
            const got = outAt(y, t, r * N + n);
            const err = @abs(got - want);
            if (!(err <= tol)) {
                if (bad < 4) std.debug.print("  row {d} col {d}: {e} for {e} (allowed {e})\n", .{ r, n, got, want, tol });
                bad += 1;
            }
        }
    };
    try check.expect(bad == 0, "{s}: {d} of {d} outputs past the float64 reference", .{ what, bad, M * N });
}

fn download(gpa: std.mem.Allocator, b: cuda.DeviceBuffer, n: usize) ![]u8 {
    const x = try gpa.alloc(u8, n);
    try b.download(0, x);
    return x;
}

/// One launch's y (rows < M) and the k-split counters back at zero.
fn result(gpu: Gpu, o: dense.Ops, m: *const Mat, M: usize, t: dense.DType, bias: bool, what: []const u8) !void {
    try o.s.synchronize();
    const y = try download(gpu.gpa, m.d_y, M * m.N * dense.dtypeSize(t));
    defer gpu.gpa.free(y);
    try compare(m, M, y, t, bias, what);
    const c = try download(gpu.gpa, m.d_counters, m.d_counters.len);
    defer gpu.gpa.free(c);
    for (c) |v| try check.expect(v == 0, "{s}: k-split counters not back at zero", .{what});
}

/// linear.cu's rot_in: fp16((x * suh) H / sqrt(128)) from bf16 rows, against float64 (store4's fp16 path).
fn rotIn(gpu: Gpu, o: dense.Ops, rng: *Rng) !void {
    const gpa = gpu.gpa;
    const K = 512;
    const M = 3;
    const x = try gpa.alloc(u16, M * K);
    defer gpa.free(x);
    for (x) |*v| v.* = @truncate(@as(u32, @bitCast(@as(f32, @floatCast(2 * rng.unit() - 1)))) >> 16);
    const suh = try gpa.alloc(f16, K);
    defer gpa.free(suh);
    for (suh) |*v| v.* = @floatCast(if (rng.next() & 1 == 0) 0.5 + rng.unit() else -0.5 - rng.unit());
    var dx = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(x));
    defer dx.free();
    var ds = try upload(gpu.d, suh);
    defer ds.free();
    var dxh = try zeroed(gpu.d, M * K * 2);
    defer dxh.free();
    try o.rotIn(dx.ptr, .bf16, ds.ptr, dxh.ptr, M, K);
    try o.s.synchronize();
    const got = try download(gpa, dxh, M * K * 2);
    defer gpa.free(got);
    var bad: usize = 0;
    for (0..M) |r| for (0..K / 128) |b| {
        var v: [128]f64 = undefined;
        var total: f64 = 0;
        for (&v, 0..) |*e, c| {
            const i = r * K + b * 128 + c;
            e.* = @as(f64, @as(f32, @bitCast(@as(u32, x[i]) << 16))) * @as(f64, suh[b * 128 + c]);
            total += @abs(e.*);
        }
        var h: usize = 1;
        while (h < 128) : (h *= 2) {
            var i: usize = 0;
            while (i < 128) : (i += 2 * h) for (i..i + h) |j| {
                const a = v[j];
                v[j] = a + v[j + h];
                v[j + h] = a - v[j + h];
            };
        }
        for (0..128) |c| {
            const want = v[c] * had;
            const tol = 0x1p-22 * 10 * total * had + ulp(.f16, want);
            const g = outAt(got, .f16, r * K + b * 128 + c);
            if (!(@abs(g - want) <= tol)) bad += 1;
        }
    };
    try check.expect(bad == 0, "rot_in: {d} of {d} fp16 outputs past the float64 reference", .{ bad, M * K });
    check.pass("linear-ref rot_in: {d} rows of K {d} within fp16 of float64", .{ M, K });
}

pub fn run(gpu: Gpu, k: *const dsv41.Kernels) !void {
    const gpa = gpu.gpa;
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    const o: dense.Ops = .{ .f = &k.dense, .s = stream };
    var rng: Rng = .{ .s = 0x9e3779b97f4a7c15 };
    try rotIn(gpu, o, &rng);
    var name: [160]u8 = undefined;
    var n_lin: usize = 0;
    var n_seg: usize = 0;
    var n_lanes: usize = 0;
    var ti: usize = 0;
    // (K, N, SK): one split and four; N 256 = two column blocks
    for (dense.linear_k2s) |k2| for ([_][3]usize{ .{ 1024, 256, 1 }, .{ 1024, 256, 4 } }) |sh| {
        var m = try init(gpu, o, &rng, sh[0], sh[1], k2);
        defer m.deinit(gpa);
        const st = dense.strides(m.K, k2);
        for (rows) |M| {
            ti += 1;
            const t = dtypes[ti % dtypes.len];
            const bias = ti % 2 == 0;
            for ([_]usize{ 2, 4, 8 }) |wk| {
                if ((m.K / 16) % (sh[2] * wk) != 0) continue;
                const what = try std.fmt.bufPrint(&name, "linear K2 {d} WK {d} SK {d} M {d} {t}{s}", .{ k2, wk, sh[2], M, t, if (bias) " bias" else "" });
                try m.d_y.fill8(0, null);
                try o.linear(m.d_xh.ptr, m.d_t.ptr, st[0], st[1], m.d_svh.ptr, if (bias) m.d_bias.ptr else 0, m.d_y.ptr, t, if (sh[2] > 1) m.d_z.ptr else 0, m.d_counters.ptr, M, m.K, m.N, k2, sh[2], wk, 0);
                try result(gpu, o, &m, M, t, bias, what);
                n_lin += 1;
            }
            // x3seg (the same strips words) and dense3 (lanes words): one segment, no bias
            const segs = [_]dense.Seg{.{ .k = m.K, .n = m.N, .k2 = k2, .sk = sh[2], .wk = 4 }};
            const lay = try dense.layout(&segs, M);
            if (std.mem.indexOfScalar(u32, &dense.x3seg_k2s, k2) != null) for (dense.seg_cfgs) |c| {
                if (c[0] != 4) continue;
                const bufs = [_]dense.SegBufs{.{ .T = m.d_t.ptr, .svh = m.d_svh.ptr, .y = m.d_y.ptr, .ld = m.N }};
                const tab = dense.linTable(lay, lay.launches[0], &segs, &bufs, t, m.d_xh.ptr, m.d_z.ptr, m.d_counters.ptr);
                const what = try std.fmt.bufPrint(&name, "x3seg K2 {d} WK 4 MINB {d} SK {d} M {d} {t}", .{ k2, c[1], sh[2], M, t });
                try m.d_y.fill8(0, null);
                try o.segLinear(tab, t, M, lay.launches[0], c[1], false);
                try result(gpu, o, &m, M, t, false, what);
                n_seg += 1;
            };
            if (std.mem.indexOfScalar(u32, &dense.dense3_k2s, k2) != null) for (dense.lanes_cfgs) |c| {
                if (c[0] != 4) continue;
                const per_warp = m.K / 16 / sh[2] / 4;
                if (per_warp % dense.groupSteps(k2) != 0) continue;
                const bufs = [_]dense.SegBufs{.{ .T = m.d_lanes.ptr, .svh = m.d_svh.ptr, .y = m.d_y.ptr, .ld = m.N }};
                const tab = dense.linTable(lay, lay.launches[0], &segs, &bufs, t, m.d_xh.ptr, m.d_z.ptr, m.d_counters.ptr);
                const what = try std.fmt.bufPrint(&name, "dense3 K2 {d} WK 4 MINB {d} SK {d} M {d} {t}", .{ k2, c[1], sh[2], M, t });
                try m.d_y.fill8(0, null);
                try o.lanesLinear(tab, t, M, lay.launches[0], c[1], false);
                try result(gpu, o, &m, M, t, false, what);
                n_lanes += 1;
            };
        }
    };
    if (k.dense.head_kit) {
        var m = try init(gpu, o, &rng, 5120, 256, 12);
        defer m.deinit(gpa);
        const st = dense.strides(m.K, 12);
        // Exercise signed zeros, infinities and distinct half NaNs alongside the ordinary scales.
        const edge = [_]u16{ 0, 0x8000, 0x7c00, 0xfc00, 0x7e01, 0xfe01, 0x7c01, 0xfc01 };
        try m.d_svh.upload(0, std.mem.sliceAsBytes(&edge));
        for ([_]usize{ 1, 8, 9, 16 }) |M| {
            try o.linear(m.d_xh.ptr, m.d_t.ptr, st[0], st[1], m.d_svh.ptr, 0, m.d_y.ptr, .f32, 0, m.d_counters.ptr, M, m.K, m.N, 12, 1, 8, 0);
            try k.others(stream).kitLogits(m.d_y.ptr, M * m.N);
            try stream.synchronize();
            const expected = try download(gpa, m.d_y, M * m.N * 4);
            defer gpa.free(expected);
            try m.d_y.fill8(0xff, stream.handle);
            try o.linearOutput(m.d_xh.ptr, m.d_t.ptr, st[0], st[1], m.d_svh.ptr, 0, m.d_y.ptr, .f32, 0, m.d_counters.ptr, M, m.K, m.N, 12, 1, 8, 0, true);
            try stream.synchronize();
            const got = try download(gpa, m.d_y, expected.len);
            defer gpa.free(got);
            try check.sameBytes("linear-ref: fused head and kit_logits", expected, got);
        }
        check.pass("linear-ref: six-bit R1 head matches kit_logits at 1, 8, 9 and 16 rows", .{});
    }
    check.pass("linear-ref: linear.cu {d}, x3seg {d}, dense3 {d} launches within float64's bounds", .{ n_lin, n_seg, n_lanes });
}
