//! Native CUDA EXL3 quantizer GPU tests: full-SRAM 1.5..8 bpw exact, Beam-Viterbi, v3 LDLQ, batch, and C-ABI.
const std = @import("std");
const format = @import("exl3_format");
const params = @import("params.zig");
const engine = @import("cuda_engine.zig");
const cuda_prepared = @import("cuda_prepared.zig");
const cuda_batch = @import("cuda_batch.zig");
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

fn makeBlockHeteroHessianF32(gpa: std.mem.Allocator, k: usize, seed: u64) ![]f32 {
    const h = try gpa.alloc(f32, k * k);
    errdefer gpa.free(h);
    const rank: usize = 32;
    const x = try gpa.alloc(f64, k * rank);
    defer gpa.free(x);
    var prng = std.Random.DefaultPrng.init(seed);
    for (0..k) |r| {
        const blk_scale: f64 = switch (r / 128) {
            0 => 0.15,
            1 => 2.5,
            2 => 0.4,
            else => 5.0,
        };
        for (0..rank) |t| x[r * rank + t] = prng.random().floatNorm(f64) * 0.25 * blk_scale;
    }
    for (0..k) |r| {
        for (r..k) |c| {
            const blk_scale: f64 = if (r == c) switch (r / 128) {
                0 => 0.02,
                1 => 0.4,
                2 => 0.08,
                else => 1.0,
            } else 0.0;
            var acc = blk_scale;
            for (0..rank) |t| acc += x[r * rank + t] * x[c * rank + t] / @as(f64, @floatFromInt(rank));
            const v: f32 = @floatCast(acc);
            h[r * k + c] = v;
            h[c * k + r] = v;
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

test "CUDA 2D FWHT involution and exact 65536-state full-SRAM Viterbi across 1.5..8.0 bpw" {
    const gpa = std.testing.allocator;
    var q = try engine.Quantizer.init(gpa, 256);
    defer q.deinit();

    const k: usize = 128;
    const n: usize = 256;
    const orig = try gpa.alloc(f32, k * n);
    defer gpa.free(orig);
    const buf = try gpa.alloc(f32, k * n);
    defer gpa.free(buf);
    var prng = std.Random.DefaultPrng.init(0xC0DA_0001);
    for (orig) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.04);
    @memcpy(buf, orig);

    // 2D normalized FWHT applied twice must be the identity.
    try q.fwht2d(buf, k, n, null, null, 0);
    try q.fwht2d(buf, k, n, null, null, 0);
    var max_inv: f32 = 0.0;
    for (orig, buf) |a, b| max_inv = @max(max_inv, @abs(a - b));
    try std.testing.expect(max_inv < 1e-5);

    const w_hat = try gpa.alloc(f32, k * n);
    defer gpa.free(w_hat);

    // Every exact width in 1.5..8.0 bpw runs in opt-in SMEM and must round-trip bit-exactly with monotonic SNR.
    var prev_snr: f64 = -100.0;
    for ([_]u16{ 3, 4, 5, 6, 7, 8, 10, 12, 16 }) |halves| {
        var layer = try q.quantizeLayerWithDeq(gpa, orig, k, n, null, .{
            .width = .{ .halves = halves },
            .codebook = .mul1,
            .fast_sram = false,
            .seed = 17,
        }, w_hat);
        defer layer.deinit(gpa);
        try std.testing.expect(std.math.isFinite(layer.stats.snr_db));
        try std.testing.expect(try maxDeqDiff(gpa, layer, w_hat) < 1e-4);
        try std.testing.expect(layer.stats.snr_db > prev_snr + 1.5);
        prev_snr = layer.stats.snr_db;
    }

    // Verify mcg and inst3 codebooks also round-trip against exl3_format.dequantize.
    for ([_]params.Codebook{ .mcg, .inst3 }) |cb| {
        var layer = try q.quantizeLayerWithDeq(gpa, orig, k, n, null, .{
            .width = .{ .halves = 8 },
            .codebook = cb,
            .fast_sram = false,
            .seed = 19,
        }, w_hat);
        defer layer.deinit(gpa);
        try std.testing.expect(try maxDeqDiff(gpa, layer, w_hat) < 1e-4);
        try std.testing.expect(layer.stats.snr_db > 15.0);
    }
}

test "CUDA Bitonic Island Beam-Viterbi (fast_sram) across 2.0..5.0 bpw round-trip with monotonic SNR" {
    const gpa = std.testing.allocator;
    var q = try engine.Quantizer.init(gpa, 256);
    defer q.deinit();

    const k: usize = 128;
    const n: usize = 256;
    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    const w_hat = try gpa.alloc(f32, k * n);
    defer gpa.free(w_hat);
    var prng = std.Random.DefaultPrng.init(0xBEA1_2026);
    for (w) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.04);

    var prev_snr: f64 = -100.0;
    for ([_]u16{ 4, 5, 6, 7, 8, 10 }) |halves| {
        var beam = try q.quantizeLayerWithDeq(gpa, w, k, n, null, .{
            .width = .{ .halves = halves },
            .codebook = .mul1,
            .fast_sram = true,
            .seed = 23,
        }, w_hat);
        defer beam.deinit(gpa);
        try std.testing.expect(std.math.isFinite(beam.stats.snr_db));
        try std.testing.expect(try maxDeqDiff(gpa, beam, w_hat) < 1e-4);
        try std.testing.expect(beam.stats.snr_db > prev_snr + 1.5);
        prev_snr = beam.stats.snr_db;
    }
}

test "CUDA correlated Hessian LDLQ, v3 per_group_g, block_actorder, intra_tile_weights, and refine_pass" {
    const gpa = std.testing.allocator;
    var q = try engine.Quantizer.init(gpa, 256);
    defer q.deinit();

    const k: usize = 512;
    const n: usize = 256;
    const h_f32 = try makeBlockHeteroHessianF32(gpa, k, 0x7700_2026);
    defer gpa.free(h_f32);
    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    const w_hat = try gpa.alloc(f32, k * n);
    defer gpa.free(w_hat);
    var prng = std.Random.DefaultPrng.init(0x7701_2026);
    for (w) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.04);

    var base = try q.quantizeLayerWithDeqF32(gpa, w, k, n, h_f32, .{
        .width = .{ .halves = 6 },
        .codebook = .mul1,
        .fast_sram = false,
        .seed = 31,
    }, w_hat);
    defer base.deinit(gpa);
    try std.testing.expect(!base.stats.data_free);
    try std.testing.expect(std.math.isFinite(base.stats.proxy_err));
    try std.testing.expect(try maxDeqDiff(gpa, base, w_hat) < 1e-4);

    var v3 = try q.quantizeLayerWithDeqF32(gpa, w, k, n, h_f32, .{
        .width = .{ .halves = 6 },
        .codebook = .mul1,
        .fast_sram = false,
        .per_group_g = true,
        .intra_tile_weights = true,
        .block_actorder = true,
        .refine_pass = true,
        .suh_alpha = 0.1,
        .seed = 31,
    }, w_hat);
    defer v3.deinit(gpa);
    try std.testing.expect(!v3.stats.data_free);
    try std.testing.expect(std.math.isFinite(v3.stats.proxy_err));
    try std.testing.expect(try maxDeqDiff(gpa, v3, w_hat) < 1e-4);
    try std.testing.expect(v3.stats.proxy_err <= base.stats.proxy_err * 1.01);

    // Beam-Viterbi with intra-tile weights and block_actorder must also round-trip cleanly.
    var v3_beam = try q.quantizeLayerWithDeqF32(gpa, w, k, n, h_f32, .{
        .width = .{ .halves = 7 },
        .codebook = .mul1,
        .fast_sram = true,
        .per_group_g = true,
        .intra_tile_weights = true,
        .block_actorder = true,
        .seed = 31,
    }, w_hat);
    defer v3_beam.deinit(gpa);
    try std.testing.expect(try maxDeqDiff(gpa, v3_beam, w_hat) < 1e-4);
}

test "CUDA PreparedHessian reuse, multi-stream batched MoE, and probeDistortion" {
    const gpa = std.testing.allocator;
    var q = try engine.Quantizer.init(gpa, 256);
    defer q.deinit();

    const k: usize = 256;
    const n: usize = 256;
    const h_f64 = try makeCorrelatedHessianF64(gpa, k, 24, 0xA110_2026);
    defer gpa.free(h_f64);
    const h_f32 = try gpa.alloc(f32, k * k);
    defer gpa.free(h_f32);
    for (h_f32, h_f64) |*d, v| d.* = @floatCast(v);

    const w0 = try gpa.alloc(f32, k * n);
    defer gpa.free(w0);
    const w1 = try gpa.alloc(f32, k * n);
    defer gpa.free(w1);
    const w2 = try gpa.alloc(f32, k * n);
    defer gpa.free(w2);
    var prng = std.Random.DefaultPrng.init(0xA111_2026);
    for (w0) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.04);
    for (w1) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.04);
    for (w2) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.04);

    const opts: params.Options = .{
        .width = .{ .halves = 8 },
        .codebook = .mul1,
        .per_group_g = true,
        .intra_tile_weights = true,
        .block_actorder = true,
        .seed = 41,
    };
    var prep = try cuda_prepared.prepareHessian(&q, gpa, null, h_f32, k, w0, n, opts);
    defer prep.deinit(gpa);

    const w_hat = try gpa.alloc(f32, k * n);
    defer gpa.free(w_hat);
    var p0 = try cuda_prepared.quantizeWithPrepared(&q, gpa, &prep, w0, n, opts, w_hat);
    defer p0.deinit(gpa);
    try std.testing.expect(try maxDeqDiff(gpa, p0, w_hat) < 1e-4);

    // Concurrent multi-stream batch sharing one PreparedHessian.
    const ws = [_][]const f32{ w0, w1, w2 };
    const hat0 = try gpa.alloc(f32, k * n);
    defer gpa.free(hat0);
    const hat1 = try gpa.alloc(f32, k * n);
    defer gpa.free(hat1);
    const hat2 = try gpa.alloc(f32, k * n);
    defer gpa.free(hat2);
    const hats = [_]?[]f32{ hat0, hat1, hat2 };
    const batch_prep = try cuda_batch.quantizeBatchWithPrepared(&q, gpa, &prep, &ws, n, opts, &hats);
    defer {
        for (batch_prep) |*l| l.deinit(gpa);
        gpa.free(batch_prep);
    }
    try std.testing.expectEqual(@as(usize, 3), batch_prep.len);
    for (batch_prep, hats) |layer, hat| {
        try std.testing.expect(!layer.stats.data_free);
        try std.testing.expect(try maxDeqDiff(gpa, layer, hat.?) < 1e-4);
    }

    // Concurrent multi-stream batch with independent per-expert FP32 Hessians.
    const hs = [_][]const f32{ h_f32, h_f32, h_f32 };
    const batch_indep = try cuda_batch.quantizeBatchWithHessians(&q, gpa, &ws, &hs, k, n, opts, &hats);
    defer {
        for (batch_indep) |*l| l.deinit(gpa);
        gpa.free(batch_indep);
    }
    for (batch_indep, hats) |layer, hat| {
        try std.testing.expect(!layer.stats.data_free);
        try std.testing.expect(try maxDeqDiff(gpa, layer, hat.?) < 1e-4);
    }

    // Fast empirical distortion prober must report strictly decreasing proxy and increasing SNR.
    const halves = [_]u16{ 4, 6, 8, 10 };
    var proxies: [4]f64 = undefined;
    var snrs: [4]f64 = undefined;
    try cuda_prepared.probeDistortion(&q, gpa, w0, k, n, null, h_f32, &halves, opts, &proxies, &snrs);
    for (1..halves.len) |i| {
        try std.testing.expect(proxies[i] < proxies[i - 1]);
        try std.testing.expect(snrs[i] > snrs[i - 1]);
    }
}

test "CUDA v3 C-ABI exports (layer_v3, prepare_hessian, batch_v3, batch_prepared_v3, probe_distortion)" {
    const ctx = c_api.tf_exl3_ctx_create(256) orelse return error.InitFailed;
    defer c_api.tf_exl3_ctx_destroy(ctx);

    const k: usize = 256;
    const n: usize = 128;
    const gpa = std.testing.allocator;
    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    const h = try makeBlockHeteroHessianF32(gpa, k, 0xCAB1_2026);
    defer gpa.free(h);
    var prng = std.Random.DefaultPrng.init(0xCAB2_2026);
    for (w) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.04);

    const opts = c_api_v3.TfExl3OptionsV3{
        .halves = 8,
        .codebook = 2,
        .transpose_nk = 0,
        .per_group_g = 1,
        .intra_tile_weights = 1,
        .block_actorder = 1,
        .seed = 77,
    };

    var res: c_api.TfExl3Result = .{};
    const w_hat = try gpa.alloc(f32, k * n);
    defer gpa.free(w_hat);
    try std.testing.expectEqual(@as(i32, 0), c_api_v3.tf_exl3_quantize_layer_v3(ctx, w.ptr, k, n, null, h.ptr, null, &opts, &res, w_hat.ptr));
    defer c_api.tf_exl3_free_result(&res);
    try std.testing.expectEqual(@as(u8, 0), res.data_free);
    try std.testing.expect(res.snr_db > 15.0);

    var prep: ?*c_api_v3.TfExl3Prepared = null;
    try std.testing.expectEqual(@as(i32, 0), c_api_v3.tf_exl3_prepare_hessian(ctx, null, h.ptr, k, w.ptr, n, &opts, &prep));
    defer c_api_v3.tf_exl3_free_hessian(prep);

    var res_p: c_api.TfExl3Result = .{};
    try std.testing.expectEqual(@as(i32, 0), c_api_v3.tf_exl3_quantize_prepared_v3(ctx, prep, w.ptr, n, null, &opts, &res_p, null));
    defer c_api.tf_exl3_free_result(&res_p);
    try std.testing.expect(res_p.snr_db > 15.0);

    const w_ptrs = [_][*]const f32{ w.ptr, w.ptr };
    const h_ptrs = [_][*]const f32{ h.ptr, h.ptr };
    var b_res: [2]c_api.TfExl3Result = .{ .{}, .{} };
    try std.testing.expectEqual(@as(i32, 0), c_api_v3.tf_exl3_quantize_batch_v3(ctx, 2, &w_ptrs, &h_ptrs, k, n, &opts, &b_res, null));
    defer for (&b_res) |*r| c_api.tf_exl3_free_result(r);
    try std.testing.expect(b_res[0].snr_db > 15.0 and b_res[1].snr_db > 15.0);

    var bp_res: [2]c_api.TfExl3Result = .{ .{}, .{} };
    try std.testing.expectEqual(@as(i32, 0), c_api_v3.tf_exl3_quantize_batch_prepared_v3(ctx, prep, 2, &w_ptrs, n, &opts, &bp_res, null));
    defer for (&bp_res) |*r| c_api.tf_exl3_free_result(r);
    try std.testing.expect(bp_res[0].snr_db > 15.0 and bp_res[1].snr_db > 15.0);

    const halves = [_]u16{ 4, 6, 8 };
    var proxies: [3]f64 = undefined;
    var snrs: [3]f64 = undefined;
    try std.testing.expectEqual(@as(i32, 0), c_api_v3.tf_exl3_probe_distortion(ctx, w.ptr, k, n, null, h.ptr, &halves, 3, &opts, &proxies, &snrs));
    try std.testing.expect(proxies[2] < proxies[1] and proxies[1] < proxies[0]);
}
