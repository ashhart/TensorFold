//! Metal GPU tests for EXL3 quantizer v2 paths: SRAM exact, Beam-Viterbi, FP32 GPU Hessian, refine, Fisher C-ABI.
const std = @import("std");
const format = @import("exl3_format");
const params = @import("params.zig");
const engine = @import("metal_engine.zig");
const metal_prepared = @import("metal_prepared.zig");
const metal_batch = @import("metal_batch.zig");
const c_api = @import("c_api.zig");
const c_api_v3 = @import("c_api_v3.zig");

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

fn makeBlockHeteroHessianF32(gpa: std.mem.Allocator, k: usize, seed: u64) ![]f32 {
    const h64 = try makeCorrelatedHessianF64(gpa, k, 24, seed);
    defer gpa.free(h64);
    const h32 = try gpa.alloc(f32, k * k);
    const scales = [4]f64{ 0.3, 4.0, 0.8, 12.0 };
    for (0..k) |r| {
        const sr = scales[(r / 128) % scales.len];
        for (0..k) |c| {
            const sc = scales[(c / 128) % scales.len];
            h32[r * k + c] = @floatCast(h64[r * k + c] * @sqrt(sr * sc));
        }
    }
    return h32;
}

test "v3 options per_group_g, block_actorder, and intra_tile_weights preserve exact dequant round-trip" {
    const gpa = std.testing.allocator;
    var q = try engine.Quantizer.init(gpa, 256);
    defer q.deinit();

    const k: usize = 512;
    const n: usize = 512;
    const h32 = try makeBlockHeteroHessianF32(gpa, k, 0xAC70_2026);
    defer gpa.free(h32);
    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    const w_hat = try gpa.alloc(f32, k * n);
    defer gpa.free(w_hat);
    var prng = std.Random.DefaultPrng.init(0x9E27_2026);
    for (0..k) |r| {
        for (0..n) |c| {
            var v = prng.random().floatNorm(f64) * 0.04;
            if ((c / 128) == 1) v *= 3.0;
            if ((c / 128) == 3 and (r & 15) == 0) v *= 5.0;
            w[r * n + c] = @floatCast(v);
        }
    }

    const opts_exact: params.Options = .{
        .width = .{ .halves = 6 },
        .codebook = .mul1,
        .fast_sram = false,
        .suh_alpha = 0.1,
        .per_group_g = true,
        .intra_tile_weights = true,
        .block_actorder = true,
        .seed = 41,
    };
    var exact3 = try q.quantizeLayerWithDeqF32(gpa, w, k, n, h32, opts_exact, w_hat);
    defer exact3.deinit(gpa);
    try std.testing.expect(!exact3.stats.data_free);
    try std.testing.expect(exact3.stats.snr_db > 13.0);
    try std.testing.expect(try maxDeqDiff(gpa, exact3, w_hat) < 1e-4);

    var opts_beam = opts_exact;
    opts_beam.width = .{ .halves = 7 };
    opts_beam.fast_sram = true;
    var beam_single = try q.quantizeLayerWithDeqF32(gpa, w, k, n, h32, opts_beam, w_hat);
    defer beam_single.deinit(gpa);
    try std.testing.expect(try maxDeqDiff(gpa, beam_single, w_hat) < 1e-4);

    opts_beam.refine_pass = true;
    var beam_ref = try q.quantizeLayerWithDeqF32(gpa, w, k, n, h32, opts_beam, w_hat);
    defer beam_ref.deinit(gpa);
    try std.testing.expect(beam_ref.stats.proxy_err <= beam_single.stats.proxy_err + 1e-9);
    try std.testing.expect(try maxDeqDiff(gpa, beam_ref, w_hat) < 1e-4);
}

test "PreparedHessian reuse, concurrent MoE batch, and monotonic probeDistortion" {
    const gpa = std.testing.allocator;
    var q = try engine.Quantizer.init(gpa, 256);
    defer q.deinit();

    const k: usize = 512;
    const n1: usize = 256;
    const n2: usize = 512;
    const h32 = try makeBlockHeteroHessianF32(gpa, k, 0x9939_2026);
    defer gpa.free(h32);
    const w1 = try gpa.alloc(f32, k * n1);
    defer gpa.free(w1);
    const w2 = try gpa.alloc(f32, k * n2);
    defer gpa.free(w2);
    const wh1 = try gpa.alloc(f32, k * n1);
    defer gpa.free(wh1);
    const wh2 = try gpa.alloc(f32, k * n2);
    defer gpa.free(wh2);
    var prng = std.Random.DefaultPrng.init(0xBE47_2026);
    for (w1) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.04);
    for (w2) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.04);

    const prep_opts: params.Options = .{
        .width = .{ .halves = 8 },
        .codebook = .mul1,
        .fast_sram = false,
        .suh_alpha = 0.1,
        .block_actorder = true,
        .intra_tile_weights = true,
        .seed = 55,
    };
    var prep = try metal_prepared.prepareHessian(&q, gpa, null, h32, k, w1, n1, prep_opts);
    defer prep.deinit(gpa);
    try std.testing.expect(!prep.data_free);

    var l1 = try metal_prepared.quantizeWithPrepared(&q, gpa, &prep, w1, n1, prep_opts, wh1);
    defer l1.deinit(gpa);
    try std.testing.expect(try maxDeqDiff(gpa, l1, wh1) < 1e-4);
    try std.testing.expect(l1.stats.snr_db > 18.0);

    var opts2 = prep_opts;
    opts2.per_group_g = true;
    opts2.intra_tile_weights = false;
    var l2 = try metal_prepared.quantizeWithPrepared(&q, gpa, &prep, w2, n2, opts2, wh2);
    defer l2.deinit(gpa);
    try std.testing.expect(try maxDeqDiff(gpa, l2, wh2) < 1e-4);
    try std.testing.expect(l2.stats.snr_db > 18.0);

    // Concurrent multi-expert batch across 6 experts with per-expert Hessians.
    const n_exp: usize = 6;
    var ws_arr: [n_exp][]const f32 = undefined;
    var hs_arr: [n_exp][]const f32 = undefined;
    var wh_arr: [n_exp]?[]f32 = undefined;
    var w_bufs: [n_exp][]f32 = undefined;
    var h_bufs: [n_exp][]f32 = undefined;
    var wh_bufs: [n_exp][]f32 = undefined;
    for (0..n_exp) |e| {
        w_bufs[e] = try gpa.alloc(f32, k * n1);
        h_bufs[e] = try makeBlockHeteroHessianF32(gpa, k, 0xB47C_0000 + e);
        wh_bufs[e] = try gpa.alloc(f32, k * n1);
        for (w_bufs[e]) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.04);
        ws_arr[e] = w_bufs[e];
        hs_arr[e] = h_bufs[e];
        wh_arr[e] = wh_bufs[e];
    }
    defer for (0..n_exp) |e| {
        gpa.free(w_bufs[e]);
        gpa.free(h_bufs[e]);
        gpa.free(wh_bufs[e]);
    };

    const batch_opts: params.Options = .{
        .width = .{ .halves = 8 },
        .codebook = .mul1,
        .fast_sram = true,
        .per_group_g = true,
        .intra_tile_weights = true,
        .block_actorder = true,
        .seed = 77,
    };
    const batch = try metal_batch.quantizeBatchWithHessians(&q, gpa, &ws_arr, &hs_arr, k, n1, batch_opts, &wh_arr);
    defer {
        for (batch) |*b| b.deinit(gpa);
        gpa.free(batch);
    }
    for (batch, 0..) |b, e| {
        try std.testing.expect(!b.stats.data_free);
        try std.testing.expect(b.stats.snr_db > 18.0);
        try std.testing.expect(try maxDeqDiff(gpa, b, wh_bufs[e]) < 1e-4);
    }

    // Empirical distortion probe must be strictly monotonic across 2.0..5.0 bpw.
    const widths = [4]u16{ 4, 6, 8, 10 };
    var proxies: [4]f64 = undefined;
    var snrs: [4]f64 = undefined;
    try metal_prepared.probeDistortion(&q, gpa, w1, k, n1, null, h32, &widths, batch_opts, &proxies, &snrs);
    for (0..3) |i| {
        try std.testing.expect(proxies[i + 1] < proxies[i]);
        try std.testing.expect(snrs[i + 1] > snrs[i]);
    }
}

test "C-ABI v3 exports validate struct_size and execute layer, prepared, batch, and probe" {
    const gpa = std.testing.allocator;
    const ctx = c_api.tf_exl3_ctx_create(128) orelse return error.MetalInitFailed;
    defer c_api.tf_exl3_ctx_destroy(ctx);

    const k: usize = 512;
    const n: usize = 256;
    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    const h32 = try makeBlockHeteroHessianF32(gpa, k, 0xC0AB_2026);
    defer gpa.free(h32);
    const w_hat = try gpa.alloc(f32, k * n);
    defer gpa.free(w_hat);
    var prng = std.Random.DefaultPrng.init(0xC3C3_2026);
    for (w) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.04);

    var bad_opts: c_api_v3.TfExl3OptionsV3 = .{ .struct_size = 16 };
    var res: c_api.TfExl3Result = .{};
    try std.testing.expectEqual(@as(i32, -2), c_api_v3.tf_exl3_quantize_layer_v3(ctx, w.ptr, k, n, null, h32.ptr, null, &bad_opts, &res, null));

    var opts: c_api_v3.TfExl3OptionsV3 = .{
        .halves = 8,
        .codebook = 2,
        .transpose_nk = 1,
        .fast_sram = 1,
        .per_group_g = 1,
        .intra_tile_weights = 1,
        .block_actorder = 1,
        .suh_alpha = 0.125,
        .seed = 101,
    };
    try std.testing.expectEqual(@as(i32, 0), c_api_v3.tf_exl3_quantize_layer_v3(ctx, w.ptr, k, n, null, h32.ptr, null, &opts, &res, w_hat.ptr));
    defer c_api.tf_exl3_free_result(&res);
    try std.testing.expect(res.snr_db > 18.0 and res.data_free == 0);

    var prep: ?*c_api_v3.TfExl3Prepared = null;
    try std.testing.expectEqual(@as(i32, 0), c_api_v3.tf_exl3_prepare_hessian(ctx, null, h32.ptr, k, w.ptr, n, &opts, &prep));
    defer c_api_v3.tf_exl3_free_hessian(prep);
    try std.testing.expect(prep != null);

    var res_p: c_api.TfExl3Result = .{};
    try std.testing.expectEqual(@as(i32, 0), c_api_v3.tf_exl3_quantize_prepared_v3(ctx, prep, w.ptr, n, null, &opts, &res_p, null));
    defer c_api.tf_exl3_free_result(&res_p);
    try std.testing.expect(res_p.snr_db > 18.0 and res_p.data_free == 0);

    const w_ptrs = [2][*]const f32{ w.ptr, w.ptr };
    const h_ptrs = [2][*]const f32{ h32.ptr, h32.ptr };
    var res_b = [2]c_api.TfExl3Result{ .{}, .{} };
    try std.testing.expectEqual(@as(i32, 0), c_api_v3.tf_exl3_quantize_batch_v3(ctx, 2, &w_ptrs, &h_ptrs, k, n, &opts, &res_b, null));
    defer for (&res_b) |*r| c_api.tf_exl3_free_result(r);
    try std.testing.expect(res_b[0].snr_db > 18.0 and res_b[1].snr_db > 18.0);

    var res_bp = [2]c_api.TfExl3Result{ .{}, .{} };
    try std.testing.expectEqual(@as(i32, 0), c_api_v3.tf_exl3_quantize_batch_prepared_v3(ctx, prep, 2, &w_ptrs, n, &opts, &res_bp, null));
    defer for (&res_bp) |*r| c_api.tf_exl3_free_result(r);
    try std.testing.expect(res_bp[0].snr_db > 18.0 and res_bp[1].snr_db > 18.0);
    try std.testing.expectEqual(@as(u8, 0), res_bp[0].data_free);

    const widths = [3]u16{ 4, 6, 8 };
    var proxies: [3]f64 = undefined;
    var snrs: [3]f64 = undefined;
    try std.testing.expectEqual(@as(i32, 0), c_api_v3.tf_exl3_probe_distortion(ctx, w.ptr, k, n, null, h32.ptr, &widths, 3, &opts, &proxies, &snrs));
    try std.testing.expect(proxies[2] < proxies[1] and proxies[1] < proxies[0]);
    try std.testing.expect(snrs[2] > snrs[1] and snrs[1] > snrs[0]);
}

test "exact TG-SRAM 2.0/2.5/3.5 bpw, closed-form suh refit, and batched MoE exact + refine_pass" {
    const gpa = std.testing.allocator;
    var q = try engine.Quantizer.init(gpa, 512);
    defer q.deinit();

    const k: usize = 512;
    const n: usize = 256;
    const h32 = try makeBlockHeteroHessianF32(gpa, k, 0xE5A7_2026);
    defer gpa.free(h32);
    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    const w_hat = try gpa.alloc(f32, k * n);
    defer gpa.free(w_hat);
    var prng = std.Random.DefaultPrng.init(0xE5A7_1234);
    for (w) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.04);

    // Exact TG-SRAM 2.0, 2.5, 3.5 bpw (k2/h5 with sg_scratch + h7) with 16-row strip actorder + closed-form suh refit.
    var prev_snr: f64 = -100.0;
    for ([_]u16{ 4, 5, 7 }) |halves| {
        const opts_ex: params.Options = .{
            .width = .{ .halves = halves },
            .codebook = .mul1,
            .fast_sram = false,
            .per_group_g = true,
            .intra_tile_weights = true,
            .block_actorder = true,
            .seed = 31,
        };
        var ex = try q.quantizeLayerWithDeqF32(gpa, w, k, n, h32, opts_ex, w_hat);
        defer ex.deinit(gpa);
        try std.testing.expect(!ex.stats.data_free);
        try std.testing.expect(std.math.isFinite(ex.stats.proxy_err));
        try std.testing.expect(try maxDeqDiff(gpa, ex, w_hat) < 1e-4);
        try std.testing.expect(ex.stats.snr_db > prev_snr + 2.0);
        prev_snr = ex.stats.snr_db;

        // Exact SRAM must beat beam fast_sram at 2.0/2.5/3.5 bpw.
        var opts_bm = opts_ex;
        opts_bm.fast_sram = true;
        var bm = try q.quantizeLayerWithDeqF32(gpa, w, k, n, h32, opts_bm, null);
        defer bm.deinit(gpa);
        try std.testing.expect(ex.stats.snr_db > bm.stats.snr_db);
    }

    // Verify all 3 codebooks on exact SRAM k2 (2.0 bpw).
    for ([_]params.Codebook{ .inst3, .mcg, .mul1 }) |cb| {
        var layer = try q.quantizeLayerWithDeq(gpa, w, k, n, null, .{ .width = .{ .halves = 4 }, .codebook = cb, .fast_sram = false, .seed = 7 }, w_hat);
        defer layer.deinit(gpa);
        try std.testing.expect(try maxDeqDiff(gpa, layer, w_hat) < 1e-4);
        try std.testing.expect(layer.stats.snr_db > 7.5);
    }

    // Concurrent MoE batch on exact 3.5 bpw + batched monotonic refine_pass.
    const n_exp: usize = 3;
    var w_bufs: [n_exp][]f32 = undefined;
    var h_bufs: [n_exp][]f32 = undefined;
    var wh_bufs: [n_exp][]f32 = undefined;
    var ws_arr: [n_exp][]const f32 = undefined;
    var hs_arr: [n_exp][]const f32 = undefined;
    var wh_arr: [n_exp]?[]f32 = undefined;
    for (0..n_exp) |e| {
        w_bufs[e] = try gpa.alloc(f32, k * n);
        h_bufs[e] = try makeBlockHeteroHessianF32(gpa, k, 0xBA7E_0000 + e);
        wh_bufs[e] = try gpa.alloc(f32, k * n);
        for (w_bufs[e]) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.04);
        ws_arr[e] = w_bufs[e];
        hs_arr[e] = h_bufs[e];
        wh_arr[e] = wh_bufs[e];
    }
    defer for (0..n_exp) |e| {
        gpa.free(w_bufs[e]);
        gpa.free(h_bufs[e]);
        gpa.free(wh_bufs[e]);
    };

    const b_opts: params.Options = .{
        .width = .{ .halves = 7 },
        .codebook = .mul1,
        .fast_sram = false,
        .per_group_g = true,
        .intra_tile_weights = true,
        .block_actorder = true,
        .seed = 19,
    };
    const b_single = try metal_batch.quantizeBatchWithHessians(&q, gpa, &ws_arr, &hs_arr, k, n, b_opts, &wh_arr);
    defer {
        for (b_single) |*b| b.deinit(gpa);
        gpa.free(b_single);
    }
    for (b_single, 0..) |b, e| {
        try std.testing.expect(!b.stats.data_free);
        try std.testing.expect(try maxDeqDiff(gpa, b, wh_bufs[e]) < 1e-4);
    }

    var b_ref_opts = b_opts;
    b_ref_opts.refine_pass = true;
    const b_ref = try metal_batch.quantizeBatchWithHessians(&q, gpa, &ws_arr, &hs_arr, k, n, b_ref_opts, &wh_arr);
    defer {
        for (b_ref) |*b| b.deinit(gpa);
        gpa.free(b_ref);
    }
    for (b_ref, b_single, 0..) |br, bs, e| {
        try std.testing.expect(br.stats.proxy_err <= bs.stats.proxy_err + 1e-9);
        try std.testing.expect(try maxDeqDiff(gpa, br, wh_bufs[e]) < 1e-4);
    }

    // PreparedHessian batch preserves identical suh across all siblings.
    var prep = try metal_prepared.prepareHessian(&q, gpa, null, h32, k, w_bufs[0], n, b_opts);
    defer prep.deinit(gpa);
    const b_prep = try metal_batch.quantizeBatchWithPrepared(&q, gpa, &prep, &ws_arr, n, b_opts, &wh_arr);
    defer {
        for (b_prep) |*b| b.deinit(gpa);
        gpa.free(b_prep);
    }
    for (b_prep, 0..) |bp, e| {
        try std.testing.expectEqualSlices(f16, prep.suh, bp.suh);
        try std.testing.expect(try maxDeqDiff(gpa, bp, wh_bufs[e]) < 1e-4);
    }
}
