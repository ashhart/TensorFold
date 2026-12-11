//! CUDA TFQ5 parity (all 8 rates 1.5..5.0 bpw, Split-K decode, FP16/FP8 MMA prefill, TP=2/4) and GB10 bench.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const fmt = cuda.tfq3_format;
const tf5fmt = fmt.tfq5;
const tp = fmt.tfq_tp;
const tf5 = cuda.tfq5;
const mixed_tests = @import("tfq5_mixed_tests.zig");
const rows_k = @import("contract_tfq5.zig");

fn cosine(a: []const f64, b: []const f64) f64 {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (a, b) |x, y| {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    return if (na == 0 or nb == 0) 0 else dot / (@sqrt(na) * @sqrt(nb));
}

fn fillRandomData(
    a: std.mem.Allocator,
    seed: u64,
    n: u32,
    k: u32,
    rate_x2: u32,
    rows: usize,
) !struct { words: []u32, scales: []u16, su: []u16, sv: []u16, x_f32: []f32, x_bf16: []u16 } {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const nw: usize = @intCast(try tf5fmt.tensorU32Words(n, k, rate_x2));
    const ns: usize = @intCast(tf5fmt.matScales(n, k));
    const words = try a.alloc(u32, nw);
    errdefer a.free(words);
    for (words) |*w| w.* = rng.int(u32);
    const scales = try a.alloc(u16, ns);
    errdefer a.free(scales);
    for (scales) |*s| s.* = @bitCast(@as(f16, @floatCast(0.04 + rng.float(f32) * 0.16)));
    const su = try a.alloc(u16, k);
    errdefer a.free(su);
    for (su) |*s| s.* = @bitCast(@as(f16, @floatCast(0.5 + rng.float(f32) * 1.0)));
    const sv = try a.alloc(u16, n);
    errdefer a.free(sv);
    for (sv) |*s| s.* = @bitCast(@as(f16, @floatCast(0.5 + rng.float(f32) * 1.0)));
    const x_f32 = try a.alloc(f32, rows * @as(usize, k));
    errdefer a.free(x_f32);
    const x_bf16 = try a.alloc(u16, rows * @as(usize, k));
    errdefer a.free(x_bf16);
    for (0..x_f32.len) |i| {
        const v = (rng.float(f32) * 2.0 - 1.0) * 1.25;
        const bits: u32 = @bitCast(v);
        const bf: u16 = @intCast((bits +% 0x7FFF +% ((bits >> 16) & 1)) >> 16);
        x_bf16[i] = bf;
        x_f32[i] = @bitCast(@as(u32, bf) << 16);
    }
    return .{ .words = words, .scales = scales, .su = su, .sv = sv, .x_f32 = x_f32, .x_bf16 = x_bf16 };
}

fn readF32Row(buf: []const u8, row: usize, stride: usize, n: usize, out: []f64) void {
    const base = row * stride * 4;
    for (0..n) |i| {
        const u = std.mem.readInt(u32, buf[base + i * 4 ..][0..4], .little);
        out[i] = @floatCast(@as(f32, @bitCast(u)));
    }
}

fn readBf16Row(buf: []const u8, row: usize, stride: usize, n: usize, out: []f64) void {
    const base = row * stride * 2;
    for (0..n) |i| {
        const b = std.mem.readInt(u16, buf[base + i * 2 ..][0..2], .little);
        out[i] = @floatCast(@as(f32, @bitCast(@as(u32, b) << 16)));
    }
}

fn testRateParity(
    gpu: check.Gpu,
    k5: *tf5.Kernels,
    tables: tf5.UploadedTables,
    stream: cuda.Stream,
    sm: u32,
    rate_x2: u32,
) !void {
    const a = gpu.gpa;
    const n: u32 = 256;
    const k: u32 = 512;
    const rows: usize = 129;
    const ldo: usize = n + 64;
    const d = try fillRandomData(a, 0x54465135 +% rate_x2 * 131, n, k, rate_x2, rows);
    defer {
        a.free(d.words);
        a.free(d.scales);
        a.free(d.su);
        a.free(d.sv);
        a.free(d.x_f32);
        a.free(d.x_bf16);
    }

    var dw = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(d.words));
    defer dw.free();
    var ds = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(d.scales));
    defer ds.free();
    var dsu = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(d.su));
    defer dsu.free();
    var dsv = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(d.sv));
    defer dsv.free();
    var dx_f32 = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(d.x_f32));
    defer dx_f32.free();
    var dx_bf16 = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(d.x_bf16));
    defer dx_bf16.free();
    var dy_f32 = try cuda.DeviceBuffer.alloc(gpu.d, rows * ldo * 4);
    defer dy_f32.free();
    var dy_bf16 = try cuda.DeviceBuffer.alloc(gpu.d, rows * ldo * 2);
    defer dy_bf16.free();

    const w: tf5.DenseWeight = .{
        .words = dw.ptr,
        .scales = ds.ptr,
        .lut_fp16 = tables.lutFp16Ptr(),
        .lut_e4m3 = tables.lutE4m3Ptr(),
        .su = dsu.ptr,
        .sv = dsv.ptr,
        .n = n,
        .k = k,
        .rate_x2 = @intCast(rate_x2),
    };

    try mixed_tests.expectRowsEqualSolo(gpu, k5, stream, w, dx_bf16.ptr, "uniform decode");
    const pw = tf5fmt.buildCanonicalPwV5();
    const check_rows = [_]usize{ 0, 1, 16, 63, 64, 128 };
    var ref_rows: [check_rows.len][256]f64 = undefined;
    for (check_rows, 0..) |r_idx, ci| {
        try tf5fmt.matvecRef(
            d.words,
            d.scales,
            n,
            k,
            rate_x2,
            &pw.lut_fp16,
            d.su,
            d.sv,
            d.x_f32[r_idx * k ..][0..k],
            &ref_rows[ci],
        );
    }

    var got: [256]f64 = undefined;
    try k5.matvecDecode(stream, w, dx_f32.ptr, k, dy_f32.ptr, ldo, 2, 1, true, true);
    try stream.synchronize();
    const dec1_bytes = try a.alloc(u8, 2 * ldo * 4);
    defer a.free(dec1_bytes);
    try dy_f32.download(0, dec1_bytes);
    readF32Row(dec1_bytes, 0, ldo, n, &got);
    const cos_dec1 = cosine(&got, &ref_rows[0]);
    try check.expect(cos_dec1 >= 0.999999, "TFQ5 decode split1 r={d}: cos={d:.7}", .{ rate_x2, cos_dec1 });

    try k5.matvecDecode(stream, w, dx_f32.ptr, k, dy_f32.ptr, ldo, 2, 4, true, true);
    try stream.synchronize();
    try dy_f32.download(0, dec1_bytes);
    readF32Row(dec1_bytes, 1, ldo, n, &got);
    const cos_dec4 = cosine(&got, &ref_rows[1]);
    try check.expect(cos_dec4 >= 0.999999, "TFQ5 decode split4 r={d}: cos={d:.7}", .{ rate_x2, cos_dec4 });

    try k5.matvecDecode(stream, w, dx_bf16.ptr, k, dy_bf16.ptr, ldo, 2, 4, false, false);
    try stream.synchronize();
    const dec_bf = try a.alloc(u8, 2 * ldo * 2);
    defer a.free(dec_bf);
    try dy_bf16.download(0, dec_bf);
    readBf16Row(dec_bf, 0, ldo, n, &got);
    const cos_bf = cosine(&got, &ref_rows[0]);
    try check.expect(cos_bf >= 0.9998, "TFQ5 decode bf16 r={d}: cos={d:.6}", .{ rate_x2, cos_bf });

    try k5.gemmPrefill(stream, w, dx_f32.ptr, k, dy_f32.ptr, ldo, rows, .fp16, true, true);
    try stream.synchronize();
    const pf16_bytes = try check.download(gpu, dy_f32);
    defer a.free(pf16_bytes);
    var min_f16: f64 = 1.0;
    for (check_rows, 0..) |r_idx, ci| {
        readF32Row(pf16_bytes, r_idx, ldo, n, &got);
        min_f16 = @min(min_f16, cosine(&got, &ref_rows[ci]));
    }
    try check.expect(min_f16 >= 0.99999, "TFQ5 prefill fp16 r={d}: min_cos={d:.7}", .{ rate_x2, min_f16 });

    try k5.gemmPrefill(stream, w, dx_f32.ptr, k, dy_f32.ptr, ldo, rows, .fp8, true, true);
    try stream.synchronize();
    const pf8_bytes = try check.download(gpu, dy_f32);
    defer a.free(pf8_bytes);
    var min_f8: f64 = 1.0;
    for (check_rows, 0..) |r_idx, ci| {
        readF32Row(pf8_bytes, r_idx, ldo, n, &got);
        min_f8 = @min(min_f8, cosine(&got, &ref_rows[ci]));
    }
    const req_f8: f64 = if (sm >= 89) 0.994 else 0.99999;
    try check.expect(min_f8 >= req_f8, "TFQ5 prefill fp8 r={d}: min_cos={d:.6}", .{ rate_x2, min_f8 });

    check.pass(
        "TFQ5 r={d} ({d:.1}bpw): dec1={d:.7} dec4={d:.7} bf16={d:.6} pf16={d:.7} pf8={d:.6}",
        .{ rate_x2, @as(f64, @floatFromInt(rate_x2)) * 0.5, cos_dec1, cos_dec4, cos_bf, min_f16, min_f8 },
    );
}

fn testTpGpuParity(gpu: check.Gpu, k5: *tf5.Kernels, tables: tf5.UploadedTables, stream: cuda.Stream) !void {
    const a = gpu.gpa;
    const n: u32 = 512;
    const k: u32 = 512;
    const rate_x2: u32 = 6;
    const d = try fillRandomData(a, 0x54503535, n, k, rate_x2, 1);
    defer {
        a.free(d.words);
        a.free(d.scales);
        a.free(d.su);
        a.free(d.sv);
        a.free(d.x_f32);
        a.free(d.x_bf16);
    }

    const pw = tf5fmt.buildCanonicalPwV5();
    var ref_y: [512]f64 = undefined;
    try tf5fmt.matvecRef(d.words, d.scales, n, k, rate_x2, &pw.lut_fp16, d.su, d.sv, d.x_f32, &ref_y);

    var dw = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(d.words));
    defer dw.free();
    var ds = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(d.scales));
    defer ds.free();
    var dsu = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(d.su));
    defer dsu.free();
    var dsv = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(d.sv));
    defer dsv.free();
    var dx = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(d.x_f32));
    defer dx.free();
    const w_full: tf5.DenseWeight = .{
        .words = dw.ptr,
        .scales = ds.ptr,
        .lut_fp16 = tables.lutFp16Ptr(),
        .lut_e4m3 = tables.lutE4m3Ptr(),
        .su = dsu.ptr,
        .sv = dsv.ptr,
        .n = n,
        .k = k,
        .rate_x2 = rate_x2,
    };

    for ([_]u32{ 2, 4 }) |world| {
        var col_out: [512]f64 = undefined;
        var row_sum: [512]f64 = @splat(0.0);
        for (0..world) |rk| {
            const rr = try tp.computeEvenRange(n, world, @intCast(rk));
            const ws = try w_full.sliceRows(rr.start, rr.count);
            var dy_c = try cuda.DeviceBuffer.alloc(gpu.d, rr.count * 4);
            defer dy_c.free();
            try k5.matvecDecode(stream, ws, dx.ptr, k, dy_c.ptr, rr.count, 1, 2, true, true);
            try stream.synchronize();
            const cbytes = try check.download(gpu, dy_c);
            defer a.free(cbytes);
            readF32Row(cbytes, 0, rr.count, rr.count, col_out[rr.start..][0..rr.count]);

            const cr = try tp.computeEvenRange(k, world, @intCast(rk));
            var rs = try tp.sliceTfq5Row(a, d.words, d.scales, d.su, d.sv, n, k, rate_x2, cr);
            defer rs.deinit(a);
            var rw = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(rs.words));
            defer rw.free();
            var rsc = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(rs.scales));
            defer rsc.free();
            var rsu = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(rs.su.?));
            defer rsu.free();
            var rsv = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(rs.sv.?));
            defer rsv.free();
            var dy_r = try cuda.DeviceBuffer.alloc(gpu.d, n * 4);
            defer dy_r.free();
            const w_row: tf5.DenseWeight = .{
                .words = rw.ptr,
                .scales = rsc.ptr,
                .lut_fp16 = tables.lutFp16Ptr(),
                .lut_e4m3 = tables.lutE4m3Ptr(),
                .su = rsu.ptr,
                .sv = rsv.ptr,
                .n = n,
                .k = cr.count,
                .rate_x2 = rate_x2,
            };
            try k5.matvecDecode(stream, w_row, dx.ptr + @as(u64, cr.start) * 4, cr.count, dy_r.ptr, n, 1, 1, true, true);
            try stream.synchronize();
            const rbytes = try check.download(gpu, dy_r);
            defer a.free(rbytes);
            var tmp: [512]f64 = undefined;
            readF32Row(rbytes, 0, n, n, &tmp);
            for (0..n) |i| row_sum[i] += tmp[i];
        }
        const cos_col = cosine(&col_out, &ref_y);
        const cos_row = cosine(&row_sum, &ref_y);
        try check.expect(cos_col >= 0.999999 and cos_row >= 0.999999, "TFQ5 TP={d}: col={d:.7} row={d:.7}", .{ world, cos_col, cos_row });
        check.pass("TFQ5 GPU TP={d} [512,512]: Col-TP cos={d:.7}, Row-TP cos={d:.7}", .{ world, cos_col, cos_row });
    }
}

pub fn run(gpu: check.Gpu) !void {
    const sm: u32 = @intCast(try gpu.ctx.capability());
    var k5 = try tf5.Kernels.load(gpu.d);
    defer k5.unload();
    try k5.reserve(512 * 512, 8 * 512 * 8);
    var tables = try tf5.uploadCanonicalTables(gpu.d);
    defer tables.deinit();
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();

    for (3..11) |r_usize| {
        try testRateParity(gpu, &k5, tables, stream, sm, @intCast(r_usize));
    }
    try testTpGpuParity(gpu, &k5, tables, stream);
    try mixed_tests.testMixedRowblkParity(gpu, &k5, tables, stream, sm);
    try mixed_tests.testMoeParity(gpu, &k5, tables, stream);
    try @import("tfq5_mma_width_tests.zig").run(gpu, k5.mod, tables, stream);
}

pub fn bench(gpu: check.Gpu) !void {
    const a = gpu.gpa;
    var k5 = try tf5.Kernels.load(gpu.d);
    defer k5.unload();
    const max_k: usize = 14336;
    const max_n: usize = 14336;
    const pf_m: usize = 512;
    try k5.reserve(pf_m * max_k, max_n * 8);
    var tables = try tf5.uploadCanonicalTables(gpu.d);
    defer tables.deinit();
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var ev0 = try cuda.Event.init(gpu.d, true);
    defer ev0.deinit();
    var ev1 = try cuda.Event.init(gpu.d, true);
    defer ev1.deinit();

    const Shape = struct { name: []const u8, n: u32, k: u32 };
    const shapes = [_]Shape{
        .{ .name = "down_4096x14336", .n = 4096, .k = 14336 },
        .{ .name = "gate_14336x4096", .n = 14336, .k = 4096 },
        .{ .name = "sq_4096x4096", .n = 4096, .k = 4096 },
    };
    const rates = [_]u32{ 4, 6, 8 };

    var dx = try cuda.DeviceBuffer.alloc(gpu.d, pf_m * max_k * 2);
    defer dx.free();
    try dx.fill8(0x3c, stream.handle);
    var dy = try cuda.DeviceBuffer.alloc(gpu.d, pf_m * max_n * 2);
    defer dy.free();
    var dsu = try cuda.DeviceBuffer.alloc(gpu.d, max_k * 2);
    defer dsu.free();
    try dsu.fill8(0x3c, stream.handle);
    var dsv = try cuda.DeviceBuffer.alloc(gpu.d, max_n * 2);
    defer dsv.free();
    try dsv.fill8(0x3c, stream.handle);

    for (shapes) |sh| {
        for (rates) |rate_x2| {
            const nw: usize = @intCast(try tf5fmt.tensorU32Words(sh.n, sh.k, rate_x2));
            const ns: usize = @intCast(tf5fmt.matScales(sh.n, sh.k));
            var dw = try cuda.DeviceBuffer.alloc(gpu.d, nw * 4);
            defer dw.free();
            try dw.fill8(0x55, stream.handle);
            var ds = try cuda.DeviceBuffer.alloc(gpu.d, ns * 2);
            defer ds.free();
            try ds.fill8(0x30, stream.handle);

            const w: tf5.DenseWeight = .{
                .words = dw.ptr,
                .scales = ds.ptr,
                .lut_fp16 = tables.lutFp16Ptr(),
                .lut_e4m3 = tables.lutE4m3Ptr(),
                .su = dsu.ptr,
                .sv = dsv.ptr,
                .n = sh.n,
                .k = sh.k,
                .rate_x2 = @intCast(rate_x2),
            };
            const wt_bytes: f64 = @floatFromInt(nw * 4 + ns * 2);
            const split_k = tf5.pickSplitK(sh.n, sh.k);

            for (0..10) |_| try k5.matvecDecode(stream, w, dx.ptr, sh.k, dy.ptr, sh.n, 1, split_k, false, false);
            try stream.synchronize();
            const dec_iters: usize = 100;
            try ev0.record(stream);
            for (0..dec_iters) |_| try k5.matvecDecode(stream, w, dx.ptr, sh.k, dy.ptr, sh.n, 1, split_k, false, false);
            try ev1.record(stream);
            try ev1.synchronize();
            const dec_ms = (try ev0.elapsedMs(ev1)) / @as(f32, @floatFromInt(dec_iters));
            const dec_us = dec_ms * 1000.0;
            const dec_gbs = (wt_bytes / 1e9) / (@as(f64, dec_ms) / 1e3);

            const flops: f64 = 2.0 * @as(f64, pf_m) * @as(f64, sh.n) * @as(f64, sh.k);
            for (0..5) |_| try k5.gemmPrefill(stream, w, dx.ptr, sh.k, dy.ptr, sh.n, pf_m, .fp16, false, false);
            try stream.synchronize();
            const pf_iters: usize = 30;
            try ev0.record(stream);
            for (0..pf_iters) |_| try k5.gemmPrefill(stream, w, dx.ptr, sh.k, dy.ptr, sh.n, pf_m, .fp16, false, false);
            try ev1.record(stream);
            try ev1.synchronize();
            const f16_ms = (try ev0.elapsedMs(ev1)) / @as(f32, @floatFromInt(pf_iters));
            const f16_tflops = (flops / 1e12) / (@as(f64, f16_ms) / 1e3);

            for (0..5) |_| try k5.gemmPrefill(stream, w, dx.ptr, sh.k, dy.ptr, sh.n, pf_m, .fp8, false, false);
            try stream.synchronize();
            try ev0.record(stream);
            for (0..pf_iters) |_| try k5.gemmPrefill(stream, w, dx.ptr, sh.k, dy.ptr, sh.n, pf_m, .fp8, false, false);
            try ev1.record(stream);
            try ev1.synchronize();
            const f8_ms = (try ev0.elapsedMs(ev1)) / @as(f32, @floatFromInt(pf_iters));
            const f8_tflops = (flops / 1e12) / (@as(f64, f8_ms) / 1e3);

            std.debug.print(
                "RESULT TFQ5 {s} K={d:.1}bpw (sk={d}): dec={d:.1}us ({d:.1} GB/s) | pf16(M=512)={d:.3}ms ({d:.1} TF) | pf8(M=512)={d:.3}ms ({d:.1} TF)\n",
                .{ sh.name, @as(f64, @floatFromInt(rate_x2)) * 0.5, split_k, dec_us, dec_gbs, f16_ms, f16_tflops, f8_ms, f8_tflops },
            );
        }
    }
    _ = a;
    try benchRows(gpu, &k5, tables, stream);
}

/// Qwen3.5-0.8B's projections, rate 10, 1-8 rows, cold L2, median of 9: old row split vs the shape split's row blocks.
fn benchRows(gpu: check.Gpu, k5: *tf5.Kernels, tables: tf5.UploadedTables, stream: cuda.Stream) !void {
    const Shape = struct { n: u32, k: u32 };
    const shapes = [_]Shape{ .{ .n = 4096, .k = 1024 }, .{ .n = 512, .k = 1024 }, .{ .n = 1024, .k = 2048 }, .{ .n = 3584, .k = 1024 }, .{ .n = 1024, .k = 3584 }, .{ .n = 6144, .k = 1024 }, .{ .n = 2048, .k = 1024 }, .{ .n = 248320, .k = 1024 } };
    const max_n: usize = 248320;
    const max_rows: usize = 8;
    try k5.reserve(0, 8 * max_n * 8);
    var dx = try cuda.DeviceBuffer.alloc(gpu.d, max_rows * 3584 * 2);
    defer dx.free();
    try dx.fill8(0x3c, stream.handle);
    var dy = try cuda.DeviceBuffer.alloc(gpu.d, max_rows * max_n * 2);
    defer dy.free();
    var dsu = try cuda.DeviceBuffer.alloc(gpu.d, 3584 * 2);
    defer dsu.free();
    try dsu.fill8(0x3c, stream.handle);
    var dsv = try cuda.DeviceBuffer.alloc(gpu.d, max_n * 2);
    defer dsv.free();
    try dsv.fill8(0x3c, stream.handle);
    var ev0 = try cuda.Event.init(gpu.d, true);
    defer ev0.deinit();
    var ev1 = try cuda.Event.init(gpu.d, true);
    defer ev1.deinit();
    const arm_names = [_][]const u8{ "row split", "auto", "1/blk", "2/blk", "4/blk", "8/blk" };
    const arms = arm_names.len;
    for (shapes) |sh| {
        const nw: usize = @intCast(try tf5fmt.tensorU32Words(sh.n, sh.k, 10));
        const ns: usize = @intCast(tf5fmt.matScales(sh.n, sh.k));
        const wbytes: usize = nw * 4 + ns * 2;
        const copies: usize = @min(256, (64 << 20) / wbytes + 1);
        var bufs: [256][2]cuda.DeviceBuffer = undefined;
        for (0..copies) |i| {
            bufs[i][0] = try cuda.DeviceBuffer.alloc(gpu.d, nw * 4);
            try bufs[i][0].fill8(0x55, stream.handle);
            bufs[i][1] = try cuda.DeviceBuffer.alloc(gpu.d, ns * 2);
            try bufs[i][1].fill8(0x30, stream.handle);
        }
        defer for (0..copies) |i| {
            bufs[i][0].free();
            bufs[i][1].free();
        };
        for ([_]usize{ 1, 2, 3, 4, 5, 8 }) |rows| {
            var t: [arms][9]f64 = undefined;
            for (0..10) |round| for (0..arms) |j| {
                const arm = (j + round) % arms;
                const iters: usize = @max(copies, 32);
                k5.rows_per_block = ([_]?u32{ 0, null, 0, 2, 4, 8 })[arm];
                const split = if (arm == 0) rows_k.rowSplit(sh.n, sh.k, rows) else tf5.pickSplitK(sh.n, sh.k);
                try ev0.record(stream);
                for (0..iters) |i| {
                    const w: tf5.DenseWeight = .{ .words = bufs[i % copies][0].ptr, .scales = bufs[i % copies][1].ptr, .lut_fp16 = tables.lutFp16Ptr(), .lut_e4m3 = tables.lutE4m3Ptr(), .su = dsu.ptr, .sv = dsv.ptr, .n = sh.n, .k = sh.k, .rate_x2 = 10 };
                    try k5.matvecDecode(stream, w, dx.ptr, sh.k, dy.ptr, sh.n, rows, split, false, false);
                }
                try ev1.record(stream);
                try ev1.synchronize();
                if (round > 0) t[arm][round - 1] = @as(f64, try ev0.elapsedMs(ev1)) * 1000.0 / @as(f64, @floatFromInt(iters));
            };
            const floor_us = @as(f64, @floatFromInt(wbytes)) / 273e3;
            std.debug.print("RESULT TFQ5 rows n={d} k={d} rows={d} floor {d:.2}us (split row {d} shape {d}, auto {d}/blk):", .{ sh.n, sh.k, rows, floor_us, rows_k.rowSplit(sh.n, sh.k, rows), tf5.pickSplitK(sh.n, sh.k), tf5.rowsPerBlock(sh.n, tf5.pickSplitK(sh.n, sh.k), rows) });
            for (0..arms) |arm| {
                std.mem.sort(f64, &t[arm], {}, std.sort.asc(f64));
                const us = t[arm][4];
                std.debug.print(" | {s} {d:.2}us {d:.0}GB/s", .{ arm_names[arm], us, @as(f64, @floatFromInt(wbytes)) / us / 1e3 });
            }
            std.debug.print("\n", .{});
        }
    }
    k5.rows_per_block = null;
}
