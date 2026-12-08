//! Metal GPU tests for EXL3 quantizer v2 paths: SRAM exact, Beam-Viterbi, FP32 GPU Hessian, refine, Fisher C-ABI.
const std = @import("std");
const format = @import("exl3_format");
const params = @import("params.zig");
const engine = @import("metal_engine.zig");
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

test "viterbi_sram exact 4..6 bpw and viterbi_beam fast_sram 2..3.5 bpw round-trip with monotonic SNR" {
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

    // Exact 65,536-state SRAM path (halves = 8, 12 => 4.0 and 6.0 bpw).
    var sram4 = try q.quantizeLayerWithDeq(gpa, w, k, n, null, .{ .width = .{ .halves = 8 }, .codebook = .mul1, .fast_sram = false, .seed = 11 }, w_hat);
    defer sram4.deinit(gpa);
    try std.testing.expect(try maxDeqDiff(gpa, sram4, w_hat) < 1e-4);

    var sram6 = try q.quantizeLayerWithDeq(gpa, w, k, n, null, .{ .width = .{ .halves = 12 }, .codebook = .mul1, .fast_sram = false, .seed = 11 }, w_hat);
    defer sram6.deinit(gpa);
    try std.testing.expect(try maxDeqDiff(gpa, sram6, w_hat) < 1e-4);
    try std.testing.expect(sram6.stats.snr_db > sram4.stats.snr_db + 8.0);

    // Bitonic Island Beam-Viterbi path (fast_sram = true, halves = 4, 5, 7 => 2.0, 2.5, 3.5 bpw).
    var prev_snr: f64 = -100.0;
    for ([_]u16{ 4, 5, 7 }) |halves| {
        var beam = try q.quantizeLayerWithDeq(gpa, w, k, n, null, .{ .width = .{ .halves = halves }, .codebook = .mul1, .fast_sram = true, .seed = 11 }, w_hat);
        defer beam.deinit(gpa);
        try std.testing.expect(std.math.isFinite(beam.stats.snr_db));
        try std.testing.expect(try maxDeqDiff(gpa, beam, w_hat) < 1e-4);
        try std.testing.expect(beam.stats.snr_db > prev_snr + 2.0);
        prev_snr = beam.stats.snr_db;
    }
}

test "quantizeLayerWithDeqF32 GPU Hessian FWHT path and refine_pass monotonic guarantee" {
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

    // FP32 Hessian triggers the GPU FWHT rotation + direct FP32 block-LDL path (k >= 512).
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

    // Monotonic 2nd refine pass must never worsen proxy_err and must keep w_hat == dequantize(trellis, suh, svh).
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

test "C-ABI tf_exl3_quantize_layer_sens applies svh_gamma Fisher tilt and rejects dual Hessians" {
    const gpa = std.testing.allocator;
    const ctx = c_api.tf_exl3_ctx_create(128) orelse return error.MetalInitFailed;
    defer c_api.tf_exl3_ctx_destroy(ctx);

    const k: usize = 128;
    const n: usize = 128;
    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    const sens = try gpa.alloc(f32, n);
    defer gpa.free(sens);
    var prng = std.Random.DefaultPrng.init(0xF15E_2026);
    for (w) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.04);
    for (0..n) |c| sens[c] = if (c < 32) 64.0 else 1.0;

    // Passing both FP64 and FP32 Hessians must fail with -3.
    const h64 = try gpa.alloc(f64, k * k);
    defer gpa.free(h64);
    const h32 = try gpa.alloc(f32, k * k);
    defer gpa.free(h32);
    @memset(h64, 0.0);
    @memset(h32, 0.0);
    for (0..k) |i| {
        h64[i * k + i] = 1.0;
        h32[i * k + i] = 1.0;
    }
    var opts: c_api.TfExl3Options = .{
        .halves = 8,
        .codebook = 2,
        .transpose_nk = 0,
        .out_scales = 1,
        .refit_svh = 1,
        .reserved = 1 | (3 << 5), // fast_sram + svh_gamma=0.15
        .seed = 99,
        .damp = 0.01,
    };
    var res_err: c_api.TfExl3Result = .{};
    const rc_dual = c_api.tf_exl3_quantize_layer_sens(ctx, w.ptr, k, n, h64.ptr, h32.ptr, sens.ptr, &opts, &res_err, null);
    try std.testing.expectEqual(@as(i32, -3), rc_dual);

    // Valid Fisher sensitivity call succeeds and writes exact dequantizable trellis + w_hat.
    const w_hat = try gpa.alloc(f32, k * n);
    defer gpa.free(w_hat);
    var res_ok: c_api.TfExl3Result = .{};
    const rc_ok = c_api.tf_exl3_quantize_layer_sens(ctx, w.ptr, k, n, h64.ptr, null, sens.ptr, &opts, &res_ok, w_hat.ptr);
    try std.testing.expectEqual(@as(i32, 0), rc_ok);
    defer c_api.tf_exl3_free_result(&res_ok);
    try std.testing.expect(std.math.isFinite(res_ok.snr_db) and res_ok.snr_db > 15.0);
    try std.testing.expectEqual(@as(u8, 0), res_ok.data_free);
}
