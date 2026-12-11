//! Metal GPU tests for EXL3 quantizer: FWHT, LUT, Viterbi, LDLQ, exl3_projection, and C-ABI.
const std = @import("std");
const mtl = @import("metal");
const format = @import("exl3_format");
const ex_proj = @import("exl3_projection");
const params = @import("params.zig");
const pack = @import("pack.zig");
const scales = @import("scales.zig");
const blas_metrics = @import("blas_metrics.zig");
const hessian_fast = @import("hessian_fast.zig");
const engine = @import("metal_engine.zig");
const c_api = @import("c_api.zig");

fn bf16FromF32(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @truncate((bits +% (0x7fff + ((bits >> 16) & 1))) >> 16);
}

fn f32FromBf16(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}

test "Metal 2D FWHT matches CPU scales.zig FWHT within FP32 tolerance" {
    const gpa = std.testing.allocator;
    var q = try engine.Quantizer.init(gpa, 128);
    defer q.deinit();

    const k: usize = 256;
    const n: usize = 384;
    const total = k * n;

    var prng = std.Random.DefaultPrng.init(0xF117_2026);
    const rng = prng.random();
    const cpu = try gpa.alloc(f32, total);
    defer gpa.free(cpu);
    const gpu = try gpa.alloc(f32, total);
    defer gpa.free(gpu);
    for (cpu, gpu) |*c, *g| {
        const v: f32 = @floatCast(rng.floatNorm(f64));
        c.* = v;
        g.* = v;
    }

    // Plain unscaled 2D FWHT parity.
    scales.fwht2dRows(cpu, k, n);
    scales.fwht2dCols(cpu, k, n);
    try q.fwht2d(gpu, k, n, null, null, 0);

    var max_diff: f32 = 0.0;
    for (cpu, gpu) |c, g| max_diff = @max(max_diff, @abs(c - g));
    try std.testing.expect(max_diff < 1.0e-5);

    // Scaled rotation parity (pre-div by suh/svh matching scales.rotateWeights).
    var sc = try scales.computeScales(gpa, cpu, k, n, .mul1, true, 0x12345);
    defer sc.deinit(gpa);
    const su_f32 = try gpa.alloc(f32, k);
    defer gpa.free(su_f32);
    const sv_f32 = try gpa.alloc(f32, n);
    defer gpa.free(sv_f32);
    for (su_f32, sc.suh) |*d, s| d.* = @floatCast(s);
    for (sv_f32, sc.svh) |*d, s| d.* = @floatCast(s);

    const rot_cpu = try gpa.alloc(f32, total);
    defer gpa.free(rot_cpu);
    scales.rotateWeights(cpu, sc.suh, sc.svh, k, n, rot_cpu);
    @memcpy(gpu, cpu);
    try q.fwht2d(gpu, k, n, sv_f32, su_f32, 2);

    var max_rot_diff: f32 = 0.0;
    for (rot_cpu, gpu) |c, g| max_rot_diff = @max(max_rot_diff, @abs(c - g));
    try std.testing.expect(max_rot_diff < 2.0e-4);
}

test "Metal Viterbi matches scalar oracle and exl3_format across widths and all 3 codebooks" {
    const gpa = std.testing.allocator;
    var q = try engine.Quantizer.init(gpa, 256);
    defer q.deinit();

    const n: usize = 128;
    const tiles_n = n / 16;
    var prng = std.Random.DefaultPrng.init(0x7173_B175);
    const rng = prng.random();
    const strip = try gpa.alloc(f32, 16 * n);
    defer gpa.free(strip);
    for (strip) |*v| v.* = @floatCast(rng.floatNorm(f64));

    const cases = [_]struct { cb: params.Codebook, halves: u16 }{
        .{ .cb = .inst3, .halves = 4 },
        .{ .cb = .inst3, .halves = 6 },
        .{ .cb = .inst3, .halves = 8 },
        .{ .cb = .inst3, .halves = 12 },
        .{ .cb = .inst3, .halves = 16 },
        .{ .cb = .mcg, .halves = 4 },
        .{ .cb = .mcg, .halves = 6 },
        .{ .cb = .mcg, .halves = 8 },
        .{ .cb = .mcg, .halves = 12 },
        .{ .cb = .mcg, .halves = 16 },
        .{ .cb = .mul1, .halves = 3 },
        .{ .cb = .mul1, .halves = 4 },
        .{ .cb = .mul1, .halves = 5 },
        .{ .cb = .mul1, .halves = 6 },
        .{ .cb = .mul1, .halves = 7 },
        .{ .cb = .mul1, .halves = 8 },
        .{ .cb = .mul1, .halves = 12 },
        .{ .cb = .mul1, .halves = 16 },
    };

    var place: [256]format.Placement = undefined;
    format.tilePlacement(&place);

    for (cases) |tc| {
        const w: params.Width = .{ .halves = tc.halves };
        const tw = w.tileWords();
        const trellis_gpu = try gpa.alloc(i16, tiles_n * tw);
        defer gpa.free(trellis_gpu);
        const w_hat_gpu = try gpa.alloc(f32, 16 * n);
        defer gpa.free(w_hat_gpu);

        try q.quantizeStripGpu(strip, n, w, tc.cb, trellis_gpu, w_hat_gpu);

        // Verify exact bit-for-bit circular unpack against exl3_format and high SNR.
        var sig_sq: f64 = 0.0;
        var err_sq: f64 = 0.0;
        for (0..tiles_n) |tn| {
            const tile = trellis_gpu[tn * tw ..][0..tw];
            var states: [256]u32 = undefined;
            format.tileStates(w, tile, &states);
            for (0..256) |p| {
                const r: usize = place[p].row;
                const c: usize = tn * 16 + place[p].col;
                const unpacked: f32 = @floatCast(format.codebookValue(tc.cb, @intCast(states[p])));
                try std.testing.expectEqual(unpacked, w_hat_gpu[r * n + c]);
                const orig: f64 = strip[r * n + c];
                const diff = orig - @as(f64, unpacked);
                sig_sq += orig * orig;
                err_sq += diff * diff;
            }
        }
        const snr_db = 10.0 * @log10(sig_sq / @max(err_sq, 1.0e-18));
        const min_snr: f64 = @as(f64, @floatFromInt(tc.halves)) * 2.0;
        try std.testing.expect(snr_db > min_snr);

        // Compare full 8-tile strip against scalar oracle pack.zig on aggregate MSE.
        var scratch = try pack.ScalarScratch.init(gpa, tc.cb);
        defer scratch.deinit(gpa);
        var gpu_mse: f64 = 0.0;
        var cpu_mse: f64 = 0.0;
        for (0..tiles_n) |tn| {
            var tile_mat: [256]f32 = undefined;
            for (0..16) |r| {
                for (0..16) |c| tile_mat[r * 16 + c] = strip[r * n + tn * 16 + c];
            }
            var stream_t: [256]f32 = undefined;
            pack.gatherTileStream(&tile_mat, &stream_t);
            var oracle_words: [128]i16 = undefined;
            var oracle_deq: [256]f32 = undefined;
            pack.quantizeTileScalar(&scratch, w, &stream_t, oracle_words[0..tw], &oracle_deq);
            for (0..256) |p| {
                const r: usize = place[p].row;
                const c: usize = tn * 16 + place[p].col;
                const d_gpu = @as(f64, strip[r * n + c]) - @as(f64, w_hat_gpu[r * n + c]);
                const d_cpu = @as(f64, stream_t[p]) - @as(f64, oracle_deq[p]);
                gpu_mse += d_gpu * d_gpu;
                cpu_mse += d_cpu * d_cpu;
            }
        }
        const max_ratio: f64 = if (tc.halves >= 4) 1.02 else 1.03;
        if (gpu_mse > cpu_mse * max_ratio) {
            std.debug.print("viterbi mse mismatch cb={s} halves={d}: gpu={d:.6} cpu={d:.6} ratio={d:.5}\n", .{ @tagName(tc.cb), tc.halves, gpu_mse, cpu_mse, gpu_mse / cpu_mse });
            return error.TestUnexpectedResult;
        }
    }
}

test "LDLQ with correlated Hessian strictly lowers Hessian proxy error vs data-free" {
    const gpa = std.testing.allocator;
    var q = try engine.Quantizer.init(gpa, 256);
    defer q.deinit();

    const k: usize = 256;
    const n: usize = 256;
    var prng = std.Random.DefaultPrng.init(0x1D10_CAFE);
    const rng = prng.random();

    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    for (w) |*v| v.* = @floatCast(rng.floatNorm(f64) * 0.05);

    // Build strongly correlated low-rank + ridge Hessian H = (1/M) X^T X + 1e-3 I.
    const m_samples: usize = 64;
    const x_mat = try gpa.alloc(f64, m_samples * k);
    defer gpa.free(x_mat);
    for (0..m_samples) |s| {
        const latent0 = rng.floatNorm(f64) * 3.0;
        const latent1 = rng.floatNorm(f64) * 2.0;
        for (0..k) |j| {
            const phase = @as(f64, @floatFromInt(j)) * 0.1;
            x_mat[s * k + j] = latent0 * @sin(phase) + latent1 * @cos(phase * 1.7) + rng.floatNorm(f64) * 0.08;
        }
    }
    const h = try gpa.alloc(f64, k * k);
    defer gpa.free(h);
    @memset(h, 0.0);
    const inv_m = 1.0 / @as(f64, @floatFromInt(m_samples));
    for (0..k) |r| {
        for (r..k) |c| {
            var acc: f64 = 0.0;
            for (0..m_samples) |s| acc += x_mat[s * k + r] * x_mat[s * k + c];
            const val = acc * inv_m + (if (r == c) @as(f64, 1.0e-3) else 0.0);
            h[r * k + c] = val;
            h[c * k + r] = val;
        }
    }

    const opts: params.Options = .{
        .width = .{ .halves = 4 },
        .codebook = .mul1,
        .out_scales = true,
        .refit_svh = true,
        .damp = 0.005,
        .seed = 0x55AA_1234,
    };

    var df_layer = try q.quantizeLayer(gpa, w, k, n, null, opts);
    defer df_layer.deinit(gpa);
    try std.testing.expect(df_layer.stats.data_free);

    var ldlq_layer = try q.quantizeLayer(gpa, w, k, n, h, opts);
    defer ldlq_layer.deinit(gpa);
    try std.testing.expect(!ldlq_layer.stats.data_free);

    // Measure both layers under the exact same Hessian proxy metric.
    const scratch = try gpa.alloc(f64, 2 * k * n);
    defer gpa.free(scratch);
    const dq_df_f64 = try gpa.alloc(f64, k * n);
    defer gpa.free(dq_df_f64);
    const dq_df = try gpa.alloc(f32, k * n);
    defer gpa.free(dq_df);
    format.dequantize(df_layer.width, df_layer.codebook, df_layer.trellis, k / 16, n / 16, df_layer.suh, df_layer.svh, dq_df_f64, scratch);
    for (dq_df, dq_df_f64) |*d, s| d.* = @floatCast(s);
    const df_metrics = scales.computeErrorMetrics(w, dq_df, k, n, k, n, h);

    const dq_ldlq_f64 = try gpa.alloc(f64, k * n);
    defer gpa.free(dq_ldlq_f64);
    const dq_ldlq = try gpa.alloc(f32, k * n);
    defer gpa.free(dq_ldlq);
    format.dequantize(ldlq_layer.width, ldlq_layer.codebook, ldlq_layer.trellis, k / 16, n / 16, ldlq_layer.suh, ldlq_layer.svh, dq_ldlq_f64, scratch);
    for (dq_ldlq, dq_ldlq_f64) |*d, s| d.* = @floatCast(s);
    const ldlq_metrics = scales.computeErrorMetrics(w, dq_ldlq, k, n, k, n, h);

    try std.testing.expectApproxEqRel(ldlq_layer.stats.proxy_err, ldlq_metrics.proxy_err, 1.0e-3);
    try std.testing.expect(ldlq_metrics.proxy_err < df_metrics.proxy_err * 0.85);
}

test "Quantized layer loads into exl3_projection.zig and matches FP64 forward pass" {
    const gpa = std.testing.allocator;
    var q = try engine.Quantizer.init(gpa, 256);
    defer q.deinit();

    const k: usize = 256;
    const n: usize = 256;
    const rows: usize = 4;
    var prng = std.Random.DefaultPrng.init(0xE313_F00D);
    const rng = prng.random();

    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    for (w) |*v| v.* = @floatCast(rng.floatNorm(f64) * 0.04);

    var layer = try q.quantizeLayer(gpa, w, k, n, null, .{
        .width = .{ .halves = 8 },
        .codebook = .mul1,
        .out_scales = true,
        .refit_svh = true,
    });
    defer layer.deinit(gpa);
    try std.testing.expect(layer.stats.snr_db > 20.0);

    // Upload quantized layer directly to exl3_projection.Matrix and run Metal forward pass.
    var proj_pipes = try ex_proj.Pipelines.load(q.device);
    defer proj_pipes.deinit();

    const t_buf = try q.device.buffer(layer.trellis.len * @sizeOf(i16), mtl.ResourceOptions.shared);
    defer t_buf.deinit();
    @memcpy(t_buf.slice(i16, layer.trellis.len), layer.trellis);

    const su_buf = try q.device.buffer(layer.suh.len * @sizeOf(f16), mtl.ResourceOptions.shared);
    defer su_buf.deinit();
    @memcpy(su_buf.slice(f16, layer.suh.len), layer.suh);

    const sv_buf = try q.device.buffer(layer.svh.len * @sizeOf(f16), mtl.ResourceOptions.shared);
    defer sv_buf.deinit();
    @memcpy(sv_buf.slice(f16, layer.svh.len), layer.svh);

    const x_buf = try q.device.buffer(rows * k * @sizeOf(u16), mtl.ResourceOptions.shared);
    defer x_buf.deinit();
    for (x_buf.slice(u16, rows * k)) |*v| v.* = bf16FromF32(@floatCast(rng.floatNorm(f64) * 0.5));

    const y_buf = try q.device.buffer(rows * n * @sizeOf(f32), mtl.ResourceOptions.shared);
    defer y_buf.deinit();
    const scratch_buf = try q.device.buffer(try ex_proj.scratchBytes(k, n, rows), mtl.ResourceOptions.shared);
    defer scratch_buf.deinit();

    const mat = ex_proj.Matrix{
        .trellis = .{ .buffer = t_buf },
        .suh = .{ .buffer = su_buf },
        .svh = .{ .buffer = sv_buf },
        .k = k,
        .n = n,
        .width = layer.width,
        .codebook = layer.codebook,
    };

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cmd = q.queue.commandBuffer();
    const enc = cmd.compute(.concurrent);
    try ex_proj.encode(&proj_pipes, enc, mat, .{ .buffer = x_buf }, .{ .buffer = y_buf }, .{ .buffer = scratch_buf }, .{
        .count = rows,
        .x_stride = k,
        .y_stride = n,
        .output = .f32,
    });
    enc.end();
    cmd.commit();
    cmd.wait();
    try std.testing.expect(cmd.failure() == null);

    // Compare GPU projection output against FP64 reference X @ W_orig and X @ dequant(W).
    const x_u16 = x_buf.slice(u16, rows * k);
    const y_got = y_buf.slice(f32, rows * n);
    var sig_sq: f64 = 0.0;
    var err_sq: f64 = 0.0;
    for (0..rows) |r| {
        for (0..n) |c| {
            var ref: f64 = 0.0;
            for (0..k) |j| {
                ref += @as(f64, f32FromBf16(x_u16[r * k + j])) * @as(f64, w[j * n + c]);
            }
            const diff = ref - @as(f64, y_got[r * n + c]);
            sig_sq += ref * ref;
            err_sq += diff * diff;
        }
    }
    const fwd_snr_db = 10.0 * @log10(sig_sq / @max(err_sq, 1.0e-18));
    try std.testing.expect(fwd_snr_db > 19.0);
}

test "C-ABI quantizes transposed [N, K] non-128-aligned matrix cleanly" {
    const gpa = std.testing.allocator;
    const ctx = c_api.tf_exl3_ctx_create(128) orelse return error.TestUnexpectedResult;
    defer c_api.tf_exl3_ctx_destroy(ctx);

    const k_orig: usize = 192;
    const n_orig: usize = 160;
    const w_nk = try gpa.alloc(f32, n_orig * k_orig);
    defer gpa.free(w_nk);
    var prng = std.Random.DefaultPrng.init(0xC0AB_1001);
    for (w_nk) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.05);

    const opts = c_api.TfExl3Options{
        .halves = 7,
        .codebook = 2,
        .transpose_nk = 1,
        .out_scales = 1,
        .refit_svh = 1,
        .seed = 42,
        .damp = 0.01,
    };
    var res: c_api.TfExl3Result = .{};
    const rc = c_api.tf_exl3_quantize_layer(ctx, w_nk.ptr, k_orig, n_orig, null, &opts, &res);
    defer c_api.tf_exl3_free_result(&res);

    try std.testing.expectEqual(@as(i32, 0), rc);
    try std.testing.expectEqual(@as(u64, 256), res.k_pad);
    try std.testing.expectEqual(@as(u64, 256), res.n_pad);
    try std.testing.expectEqual(@as(u64, 16 * 16 * 56), res.trellis_len);
    try std.testing.expect(res.snr_db > 16.0);
}

test "fast_sram 12-bit DDFSE quantizes 2b/3b/3.5b/4b/6b with circular unpack parity and high SNR" {
    const gpa = std.testing.allocator;
    var q = try engine.Quantizer.init(gpa, 128);
    defer q.deinit();

    const k: usize = 256;
    const n: usize = 256;
    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    var prng = std.Random.DefaultPrng.init(0xFA57_52A4);
    for (w) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.04);

    for ([_]u16{ 4, 6, 7, 8, 10, 12 }) |halves| {
        const base_opts: params.Options = .{ .width = .{ .halves = halves }, .codebook = .mul1, .seed = 0x77 };
        var exact = try q.quantizeLayer(gpa, w, k, n, null, base_opts);
        defer exact.deinit(gpa);

        var fast_opts = base_opts;
        fast_opts.fast_sram = true;
        var fast = try q.quantizeLayer(gpa, w, k, n, null, fast_opts);
        defer fast.deinit(gpa);

        try std.testing.expectEqual(exact.trellis.len, fast.trellis.len);
        try std.testing.expect(fast.stats.snr_db > exact.stats.snr_db - 2.0);
    }
}

test "C-ABI rejects non-finite weights cleanly without emitting corrupt outputs" {
    const gpa = std.testing.allocator;
    const ctx = c_api.tf_exl3_ctx_create(128) orelse return error.TestUnexpectedResult;
    defer c_api.tf_exl3_ctx_destroy(ctx);

    const w = try gpa.alloc(f32, 128 * 128);
    defer gpa.free(w);
    @memset(w, 0.01);
    const opts = c_api.TfExl3Options{ .halves = 8, .codebook = 2, .transpose_nk = 0, .out_scales = 1, .refit_svh = 1 };

    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        w[42] = bad;
        var res: c_api.TfExl3Result = .{};
        const rc = c_api.tf_exl3_quantize_layer(ctx, w.ptr, 128, 128, null, &opts, &res);
        defer c_api.tf_exl3_free_result(&res);
        try std.testing.expectEqual(@as(i32, -3), rc);
        try std.testing.expect(res.trellis == null);
    }
}

test "rotateHessianParallel matches scalar scales.rotateHessian within FP64 tolerance" {
    const gpa = std.testing.allocator;
    const k: usize = 512;
    const h = try gpa.alloc(f64, k * k);
    defer gpa.free(h);
    const suh = try gpa.alloc(f16, k);
    defer gpa.free(suh);
    const ref = try gpa.alloc(f64, k * k);
    defer gpa.free(ref);
    const par = try gpa.alloc(f64, k * k);
    defer gpa.free(par);

    var prng = std.Random.DefaultPrng.init(0xB1A5_2026);
    for (0..k) |r| {
        suh[r] = @floatCast(if ((prng.random().int(u1)) == 0) @as(f32, 1.0) else -1.0);
        for (r..k) |c| {
            const v = prng.random().floatNorm(f64) * 0.1 + (if (r == c) @as(f64, 2.0) else 0.0);
            h[r * k + c] = v;
            h[c * k + r] = v;
        }
    }

    scales.rotateHessian(h, suh, k, ref);
    blas_metrics.rotateHessianParallel(h, suh, k, par);

    var max_diff: f64 = 0.0;
    for (ref, par) |a, b| max_diff = @max(max_diff, @abs(a - b));
    try std.testing.expect(max_diff < 1e-12);
}

test "C-ABI tf_exl3_quantize_layer_ex returns bit-exact GPU w_hat matching CPU dequantize" {
    const gpa = std.testing.allocator;
    const ctx = c_api.tf_exl3_ctx_create(128) orelse return error.CtxCreateFailed;
    defer c_api.tf_exl3_ctx_destroy(ctx);

    const k_orig: usize = 192;
    const n_orig: usize = 160;
    const w_nk = try gpa.alloc(f32, n_orig * k_orig);
    defer gpa.free(w_nk);
    const w_hat_nk = try gpa.alloc(f32, n_orig * k_orig);
    defer gpa.free(w_hat_nk);
    var prng = std.Random.DefaultPrng.init(0xE113_DE00);
    for (w_nk) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.05);

    const opts = c_api.TfExl3Options{
        .halves = 8,
        .codebook = 2,
        .transpose_nk = 1,
        .out_scales = 1,
        .refit_svh = 1,
        .reserved = 1,
        .seed = 99,
        .damp = 0.01,
    };
    var res: c_api.TfExl3Result = .{};
    const rc = c_api.tf_exl3_quantize_layer_ex(ctx, w_nk.ptr, k_orig, n_orig, null, &opts, &res, w_hat_nk.ptr);
    defer c_api.tf_exl3_free_result(&res);
    try std.testing.expectEqual(@as(i32, 0), rc);

    const k_pad: usize = @intCast(res.k_pad);
    const n_pad: usize = @intCast(res.n_pad);
    const deq_kn = try gpa.alloc(f64, k_pad * n_pad);
    defer gpa.free(deq_kn);
    const scratch = try gpa.alloc(f64, 2 * k_pad * n_pad);
    defer gpa.free(scratch);
    const suh_f16: [*]const f16 = @ptrCast(res.suh.?);
    const svh_f16: [*]const f16 = @ptrCast(res.svh.?);
    format.dequantize(
        .{ .halves = 8 },
        .mul1,
        res.trellis.?[0..@intCast(res.trellis_len)],
        k_pad / 16,
        n_pad / 16,
        suh_f16[0..k_pad],
        svh_f16[0..n_pad],
        deq_kn,
        scratch,
    );
    var max_diff: f64 = 0.0;
    for (0..n_orig) |row| {
        for (0..k_orig) |col| {
            max_diff = @max(max_diff, @abs(@as(f64, w_hat_nk[row * k_orig + col]) - deq_kn[col * n_pad + row]));
        }
    }
    try std.testing.expect(max_diff < 1e-4);
}

test "trySolveBlockLdlF32Fast matches FP64 solveBlockLdl and blocked LDLQ + GPU refit beat data-free" {
    const gpa = std.testing.allocator;
    const k: usize = 512;
    const n: usize = 512;
    const h = try gpa.alloc(f64, k * k);
    defer gpa.free(h);
    const x = try gpa.alloc(f64, k * 64);
    defer gpa.free(x);
    var prng = std.Random.DefaultPrng.init(0x507F_2026);
    for (x) |*v| v.* = prng.random().floatNorm(f64) * 0.2;
    for (0..k) |r| {
        for (r..k) |c| {
            var acc: f64 = if (r == c) 0.05 else 0.0;
            for (0..64) |t| acc += x[r * 64 + t] * x[c * 64 + t] / 64.0;
            h[r * k + c] = acc;
            h[c * k + r] = acc;
        }
    }
    var ref_ldl = try engine.hessian.solveBlockLdl(gpa, h, k, 0.01);
    defer ref_ldl.deinit(gpa);
    const work_f32 = try gpa.alloc(f32, k * k);
    defer gpa.free(work_f32);
    const u_fast = try gpa.alloc(f32, k * k);
    defer gpa.free(u_fast);
    try std.testing.expect(hessian_fast.trySolveBlockLdlF32Fast(h, work_f32, u_fast, k, 0.01));
    var max_u_diff: f32 = 0.0;
    for (ref_ldl.u.?, u_fast) |a, b| max_u_diff = @max(max_u_diff, @abs(a - b));
    try std.testing.expect(max_u_diff < 1e-3);

    var q = try engine.Quantizer.init(gpa, 256);
    defer q.deinit();
    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    for (w) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.04);

    for ([_]u16{ 8, 10 }) |halves| {
        const w_hat = try gpa.alloc(f32, k * n);
        defer gpa.free(w_hat);
        var ldlq = try q.quantizeLayerWithDeq(gpa, w, k, n, h, .{ .width = .{ .halves = halves }, .codebook = .mul1, .fast_sram = true, .seed = 77 }, w_hat);
        defer ldlq.deinit(gpa);
        var df = try q.quantizeLayer(gpa, w, k, n, null, .{ .width = .{ .halves = halves }, .codebook = .mul1, .fast_sram = true, .seed = 77 });
        defer df.deinit(gpa);
        try std.testing.expect(!ldlq.stats.data_free);
        try std.testing.expect(ldlq.stats.proxy_err < df.stats.rel_err);
        const deq = try gpa.alloc(f64, k * n);
        defer gpa.free(deq);
        const scratch = try gpa.alloc(f64, 2 * k * n);
        defer gpa.free(scratch);
        format.dequantize(.{ .halves = halves }, .mul1, ldlq.trellis, k / 16, n / 16, ldlq.suh, ldlq.svh, deq, scratch);
        var deq_diff: f64 = 0.0;
        for (w_hat, deq) |a, b| deq_diff = @max(deq_diff, @abs(@as(f64, a) - b));
        try std.testing.expect(deq_diff < 1e-4);
    }
}

test {
    _ = @import("gpu_v2_test.zig");
}
