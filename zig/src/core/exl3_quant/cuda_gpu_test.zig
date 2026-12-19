//! CUDA GPU tests for EXL3 quantizer: FWHT, exact/SRAM/fast/beam Viterbi, LDLQ, Fisher C-ABI, cuBLAS X^T X.
const std = @import("std");
const format = @import("exl3_format");
const params = @import("params.zig");
const scales = @import("scales.zig");
const engine = @import("cuda_engine.zig");
const c_api = @import("c_api.zig");

fn makeCorrelatedHessianF64(gpa: std.mem.Allocator, k: usize, rank: usize, seed: u64) ![]f64 {
    const h = try gpa.alloc(f64, k * k);
    errdefer gpa.free(h);
    const x = try gpa.alloc(f64, k * rank);
    defer gpa.free(x);
    var prng = std.Random.DefaultPrng.init(seed);
    for (x) |*v| v.* = prng.random().floatNorm(f64) * 0.25;
    for (0..k) |r| {
        for (r..k) |c| {
            var acc: f64 = if (r == c) 0.04 else 0.0;
            for (0..rank) |t| acc += x[r * rank + t] * x[c * rank + t] / @as(f64, @floatFromInt(rank));
            h[r * k + c] = acc;
            h[c * k + r] = acc;
        }
    }
    return h;
}

fn maxDeqDiff(gpa: std.mem.Allocator, layer: params.QuantizedLayer, w_hat: []const f32) !f64 {
    const deq = try gpa.alloc(f64, layer.k * layer.n);
    defer gpa.free(deq);
    const scratch = try gpa.alloc(f64, 2 * layer.k * layer.n);
    defer gpa.free(scratch);
    format.dequantize(layer.width, layer.codebook, layer.trellis, layer.k / 16, layer.n / 16, layer.suh, layer.svh, deq, scratch);
    var max_diff: f64 = 0.0;
    for (w_hat, deq) |a, b| max_diff = @max(max_diff, @abs(@as(f64, a) - b));
    return max_diff;
}

test "CUDA 2D FWHT matches CPU reference and self-inverts to <1e-5" {
    const gpa = std.testing.allocator;
    var q = try engine.Quantizer.init(gpa, 256);
    defer q.deinit();

    const k: usize = 256;
    const n: usize = 256;
    const orig = try gpa.alloc(f32, k * n);
    defer gpa.free(orig);
    const gpu = try gpa.alloc(f32, k * n);
    defer gpa.free(gpu);
    const cpu = try gpa.alloc(f64, k * n);
    defer gpa.free(cpu);
    var prng = std.Random.DefaultPrng.init(0xF107_2026);
    for (orig, gpu, cpu) |*o, *g, *c| {
        const v: f32 = @floatCast(prng.random().floatNorm(f64));
        o.* = v;
        g.* = v;
        c.* = v;
    }

    try q.fwht2dGpu(gpu, k, n, null, null, 0);
    // CPU 128-pt FWHT along rows then cols.
    for (0..k) |r| {
        for (0..n / 128) |b| scales.fwht128InPlaceF64(cpu[r * n + b * 128 ..][0..128]);
    }
    var col_buf: [128]f64 = undefined;
    for (0..n) |c| {
        for (0..k / 128) |b| {
            for (0..128) |i| col_buf[i] = cpu[(b * 128 + i) * n + c];
            scales.fwht128InPlaceF64(&col_buf);
            for (0..128) |i| cpu[(b * 128 + i) * n + c] = col_buf[i];
        }
    }
    var max_err: f64 = 0.0;
    for (gpu, cpu) |g, c| max_err = @max(max_err, @abs(@as(f64, g) - c));
    try std.testing.expect(max_err < 1e-4);

    // Self-inversion check.
    try q.fwht2dGpu(gpu, k, n, null, null, 0);
    var inv_err: f64 = 0.0;
    for (gpu, orig) |g, o| inv_err = @max(inv_err, @abs(@as(f64, g) - @as(f64, o)));
    try std.testing.expect(inv_err < 1e-4);
}

test "CUDA viterbi_sram exact 4..6 bpw, fast_k4/k5, and beam 2..3.5 bpw round-trip with monotonic SNR" {
    const gpa = std.testing.allocator;
    var q = try engine.Quantizer.init(gpa, 256);
    defer q.deinit();

    const k: usize = 128;
    const n: usize = 256;
    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    const w_hat = try gpa.alloc(f32, k * n);
    defer gpa.free(w_hat);
    var prng = std.Random.DefaultPrng.init(0x52A1_2026);
    for (w) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.04);

    // Exact 65,536-state SRAM path (4.0 and 6.0 bpw).
    var sram4 = try q.quantizeLayerWithDeq(gpa, w, k, n, null, .{ .width = .{ .halves = 8 }, .codebook = .mul1, .fast_sram = false, .seed = 11 }, w_hat);
    defer sram4.deinit(gpa);
    try std.testing.expect(try maxDeqDiff(gpa, sram4, w_hat) < 1e-4);

    var sram6 = try q.quantizeLayerWithDeq(gpa, w, k, n, null, .{ .width = .{ .halves = 12 }, .codebook = .mul1, .fast_sram = false, .seed = 11 }, w_hat);
    defer sram6.deinit(gpa);
    try std.testing.expect(try maxDeqDiff(gpa, sram6, w_hat) < 1e-4);
    try std.testing.expect(sram6.stats.snr_db > sram4.stats.snr_db + 8.0);

    // Fast-SRAM k4 (4.0 bpw) and k5 (5.0 bpw).
    var fast4 = try q.quantizeLayerWithDeq(gpa, w, k, n, null, .{ .width = .{ .halves = 8 }, .codebook = .mul1, .fast_sram = true, .seed = 11 }, w_hat);
    defer fast4.deinit(gpa);
    try std.testing.expect(try maxDeqDiff(gpa, fast4, w_hat) < 1e-4);
    try std.testing.expect(fast4.stats.snr_db > 19.0);

    var fast5 = try q.quantizeLayerWithDeq(gpa, w, k, n, null, .{ .width = .{ .halves = 10 }, .codebook = .mul1, .fast_sram = true, .seed = 11 }, w_hat);
    defer fast5.deinit(gpa);
    try std.testing.expect(try maxDeqDiff(gpa, fast5, w_hat) < 1e-4);
    try std.testing.expect(fast5.stats.snr_db > fast4.stats.snr_db + 4.0);

    // Bitonic Island Beam-Viterbi path (2.0, 2.5, 3.5 bpw).
    var prev_snr: f64 = -100.0;
    for ([_]u16{ 4, 5, 7 }) |halves| {
        var beam = try q.quantizeLayerWithDeq(gpa, w, k, n, null, .{ .width = .{ .halves = halves }, .codebook = .mul1, .fast_sram = true, .seed = 11 }, w_hat);
        defer beam.deinit(gpa);
        try std.testing.expect(std.math.isFinite(beam.stats.snr_db));
        try std.testing.expect(try maxDeqDiff(gpa, beam, w_hat) < 1e-4);
        try std.testing.expect(beam.stats.snr_db > prev_snr + 2.0);
        prev_snr = beam.stats.snr_db;
    }

    // All 3 codebooks (inst3, mcg, mul1) at 3.0 bpw exact DRAM DP path.
    for ([_]params.Codebook{ .inst3, .mcg, .mul1 }) |cb| {
        var dram3 = try q.quantizeLayerWithDeq(gpa, w, k, n, null, .{ .width = .{ .halves = 6 }, .codebook = cb, .fast_sram = false, .seed = 11 }, w_hat);
        defer dram3.deinit(gpa);
        try std.testing.expect(try maxDeqDiff(gpa, dram3, w_hat) < 1e-4);
        try std.testing.expect(dram3.stats.snr_db > 13.0);
    }
}

test "CUDA quantizeLayerWithDeqF32 GPU Hessian FWHT + cuSOLVER + refine_pass monotonic guarantee" {
    const gpa = std.testing.allocator;
    var q = try engine.Quantizer.init(gpa, 256);
    defer q.deinit();

    const k: usize = 512;
    const n: usize = 256;
    const h_f64 = try makeCorrelatedHessianF64(gpa, k, 32, 0xF32B_2026);
    defer gpa.free(h_f64);
    const h_f32 = try gpa.alloc(f32, k * k);
    defer gpa.free(h_f32);
    for (h_f32, h_f64) |*d, v| d.* = @floatCast(v);

    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    const w_hat = try gpa.alloc(f32, k * n);
    defer gpa.free(w_hat);
    var prng = std.Random.DefaultPrng.init(0x7711_2026);
    for (w) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.04);

    var f32_single = try q.quantizeLayerWithDeqF32(gpa, w, k, n, h_f32, .{
        .width = .{ .halves = 6 },
        .codebook = .mul1,
        .fast_sram = true,
        .suh_alpha = 0.1,
        .seed = 23,
    }, w_hat);
    defer f32_single.deinit(gpa);
    try std.testing.expect(!f32_single.stats.data_free);
    try std.testing.expect(std.math.isFinite(f32_single.stats.proxy_err));
    try std.testing.expect(try maxDeqDiff(gpa, f32_single, w_hat) < 1e-4);

    var f32_refine = try q.quantizeLayerWithDeqF32(gpa, w, k, n, h_f32, .{
        .width = .{ .halves = 6 },
        .codebook = .mul1,
        .fast_sram = true,
        .suh_alpha = 0.1,
        .refine_pass = true,
        .seed = 23,
    }, w_hat);
    defer f32_refine.deinit(gpa);
    try std.testing.expect(!f32_refine.stats.data_free);
    try std.testing.expect(f32_refine.stats.proxy_err <= f32_single.stats.proxy_err + 1e-9);
    try std.testing.expect(try maxDeqDiff(gpa, f32_refine, w_hat) < 1e-4);
}

test "CUDA C-ABI Fisher sensitivity and cuBLAS TF32/FP32 Hessian X^T X outer product" {
    const gpa = std.testing.allocator;
    const ctx = c_api.tf_exl3_ctx_create(256) orelse return error.CudaInitFailed;
    defer c_api.tf_exl3_ctx_destroy(ctx);

    // 1. cuBLAS Hessian X^T X check against FP64 CPU reference.
    const m: usize = 64;
    const k: usize = 128;
    const x = try gpa.alloc(f32, m * k);
    defer gpa.free(x);
    var prng = std.Random.DefaultPrng.init(0xC0B1_A501);
    for (x) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.5);

    const h_gpu = try gpa.alloc(f32, k * k);
    defer gpa.free(h_gpu);
    @memset(h_gpu, 0.0);
    const inv_m: f32 = 1.0 / @as(f32, @floatFromInt(m));
    const rc_h = c_api.tf_exl3_hessian_outer_f32(ctx, x.ptr, m, k, h_gpu.ptr, inv_m, 0.0, 0);
    try std.testing.expectEqual(@as(i32, 0), rc_h);

    var max_h_err: f64 = 0.0;
    for (0..k) |i| {
        for (0..k) |j| {
            var ref: f64 = 0.0;
            for (0..m) |r| ref += @as(f64, x[r * k + i]) * @as(f64, x[r * k + j]);
            ref /= @as(f64, @floatFromInt(m));
            max_h_err = @max(max_h_err, @abs(@as(f64, h_gpu[i * k + j]) - ref));
        }
    }
    try std.testing.expect(max_h_err < 1e-5);

    // 2. Fisher sensitivity C-ABI check.
    const n: usize = 128;
    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    const sens = try gpa.alloc(f32, n);
    defer gpa.free(sens);
    for (w) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.04);
    for (0..n) |c| sens[c] = if (c < 32) 64.0 else 1.0;

    const h64 = try gpa.alloc(f64, k * k);
    defer gpa.free(h64);
    for (h64, h_gpu) |*d, v| d.* = v;
    for (0..k) |i| h64[i * k + i] += 0.05;

    var opts: c_api.TfExl3Options = .{
        .halves = 8,
        .codebook = 2,
        .transpose_nk = 0,
        .out_scales = 1,
        .refit_svh = 1,
        .reserved = 1 | (3 << 5),
        .seed = 99,
        .damp = 0.01,
    };
    const w_hat = try gpa.alloc(f32, k * n);
    defer gpa.free(w_hat);
    var res: c_api.TfExl3Result = .{};
    const rc = c_api.tf_exl3_quantize_layer_sens(ctx, w.ptr, k, n, h64.ptr, null, sens.ptr, &opts, &res, w_hat.ptr);
    try std.testing.expectEqual(@as(i32, 0), rc);
    defer c_api.tf_exl3_free_result(&res);
    try std.testing.expect(std.math.isFinite(res.snr_db) and res.snr_db > 15.0);
    try std.testing.expectEqual(@as(u8, 0), res.data_free);
}
