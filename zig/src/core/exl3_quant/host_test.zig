//! Host unit tests for EXL3 quantizer math, block-LDL^T LDLQ, and sharded safetensors writer.
const std = @import("std");
const builtin = @import("builtin");
const exl3_format = @import("exl3_format");
const exl3_load = @import("core").exl3_load;

const params = @import("params.zig");
const pack = @import("pack.zig");
const scales = @import("scales.zig");
const hessian = @import("hessian.zig");
const writer = @import("safetensors_writer.zig");

test {
    _ = params;
    _ = pack;
}

test "rademacherSigns is deterministic, balanced, and distinct across streams" {
    var a: [256]f32 = undefined;
    var b: [256]f32 = undefined;
    var c: [256]f32 = undefined;
    scales.rademacherSigns(0x1234_5678, 1, &a);
    scales.rademacherSigns(0x1234_5678, 1, &b);
    scales.rademacherSigns(0x1234_5678, 2, &c);

    try std.testing.expectEqualSlices(f32, &a, &b);
    var pos: usize = 0;
    var diff: usize = 0;
    for (a, c) |va, vc| {
        try std.testing.expect(va == 1.0 or va == -1.0);
        try std.testing.expect(vc == 1.0 or vc == -1.0);
        if (va > 0.0) pos += 1;
        if (va != vc) diff += 1;
    }
    try std.testing.expect(pos > 90 and pos < 166);
    try std.testing.expect(diff > 80);
}

test "CPU 128-pt FWHT matches exl3_format.rotate and is an exact involution" {
    const gpa = std.testing.allocator;
    const rows: usize = 256;
    const cols: usize = 256;
    var prng = std.Random.DefaultPrng.init(0xA11C_E001);
    const rng = prng.random();

    const orig = try gpa.alloc(f64, rows * cols);
    defer gpa.free(orig);
    for (orig) |*v| v.* = rng.floatNorm(f64);

    // Axis 1 (rows) fp64 vs exl3_format.rotate.
    const ref_r = try gpa.dupe(f64, orig);
    defer gpa.free(ref_r);
    const got_r = try gpa.dupe(f64, orig);
    defer gpa.free(got_r);
    exl3_format.rotate(ref_r, rows, cols, 1);
    scales.fwht2dRowsF64(got_r, rows, cols);
    for (ref_r, got_r) |r, g| try std.testing.expectApproxEqAbs(r, g, 1e-12);

    // Axis 0 (cols) fp64 vs exl3_format.rotate.
    const ref_c = try gpa.dupe(f64, orig);
    defer gpa.free(ref_c);
    const got_c = try gpa.dupe(f64, orig);
    defer gpa.free(got_c);
    exl3_format.rotate(ref_c, rows, cols, 0);
    scales.fwht2dColsF64(got_c, rows, cols);
    for (ref_c, got_c) |r, g| try std.testing.expectApproxEqAbs(r, g, 1e-12);

    // FP32 involution and agreement with FP64 reference.
    const f32_buf = try gpa.alloc(f32, rows * cols);
    defer gpa.free(f32_buf);
    for (f32_buf, orig) |*d, s| d.* = @floatCast(s);
    scales.fwht2dRows(f32_buf, rows, cols);
    for (ref_r, f32_buf) |r, g| try std.testing.expectApproxEqAbs(r, @as(f64, g), 1e-5);
    scales.fwht2dRows(f32_buf, rows, cols);
    for (orig, f32_buf) |o, g| try std.testing.expectApproxEqAbs(o, @as(f64, g), 1e-5);

    scales.fwht2dCols(f32_buf, rows, cols);
    for (ref_c, f32_buf) |r, g| try std.testing.expectApproxEqAbs(r, @as(f64, g), 1e-5);
    scales.fwht2dCols(f32_buf, rows, cols);
    for (orig, f32_buf) |o, g| try std.testing.expectApproxEqAbs(o, @as(f64, g), 1e-5);
}

test "computeScales normalizes rotated RMS to codebookRms and round-trips weights" {
    const gpa = std.testing.allocator;
    const k: usize = 128;
    const n: usize = 256;
    var prng = std.Random.DefaultPrng.init(0x5CA1_E501);
    const rng = prng.random();

    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    for (0..k) |r| {
        for (0..n) |c| {
            // Vary column scales by 50x to exercise per-column RMS balancing.
            const col_scale: f64 = if (c % 2 == 0) 0.02 else 1.0;
            w[r * n + c] = @floatCast(rng.floatNorm(f64) * col_scale);
        }
    }

    const w_rot = try gpa.alloc(f32, k * n);
    defer gpa.free(w_rot);
    const w_rec = try gpa.alloc(f32, k * n);
    defer gpa.free(w_rec);
    const target_rms = params.codebookRms(.mul1);

    for ([_]bool{ true, false }) |out_scales| {
        var sc = try scales.computeScales(gpa, w, k, n, .mul1, out_scales, 42);
        defer sc.deinit(gpa);

        scales.rotateWeights(w, sc.suh, sc.svh, k, n, w_rot);
        var sq: f64 = 0.0;
        for (w_rot) |v| sq += @as(f64, v) * @as(f64, v);
        const got_rms = @sqrt(sq / @as(f64, @floatFromInt(k * n)));
        try std.testing.expectApproxEqRel(target_rms, got_rms, 0.02);

        scales.unrotateWeights(w_rot, sc.suh, sc.svh, k, n, w_rec);
        const m = scales.computeErrorMetrics(w, w_rec, k, n, k, n, null);
        try std.testing.expect(m.rel_err < 1e-5);
        try std.testing.expect(m.snr_db > 100.0);
    }

    // Zero matrix must stay finite with no NaN/Inf.
    @memset(w, 0.0);
    var zero_sc = try scales.computeScales(gpa, w, k, n, .mul1, true, 7);
    defer zero_sc.deinit(gpa);
    for (zero_sc.suh) |v| try std.testing.expect(std.math.isFinite(@as(f32, @floatCast(v))));
    for (zero_sc.svh) |v| try std.testing.expect(std.math.isFinite(@as(f32, @floatCast(v))));
}

test "refitSvh reduces both Frobenius and Hessian-weighted proxy error" {
    const gpa = std.testing.allocator;
    const k: usize = 128;
    const n: usize = 128;
    var prng = std.Random.DefaultPrng.init(0xBEF1_7001);
    const rng = prng.random();

    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    const w_hat = try gpa.alloc(f32, k * n);
    defer gpa.free(w_hat);
    const svh = try gpa.alloc(f16, n);
    defer gpa.free(svh);

    for (0..n) |c| svh[c] = if (c % 2 == 0) 1.0 else -1.0;
    for (0..k) |r| {
        for (0..n) |c| {
            const v: f32 = @floatCast(rng.floatNorm(f64));
            w[r * n + c] = v;
            // Introduce a 1.35x column gain bias plus mild additive noise.
            const bias: f32 = if (c % 2 == 0) 1.35 else 0.72;
            w_hat[r * n + c] = v * bias + @as(f32, @floatCast(rng.floatNorm(f64) * 0.05));
        }
    }

    // Identity (H == null) refit.
    const before_id = scales.computeErrorMetrics(w, w_hat, k, n, k, n, null);
    scales.refitSvh(w, w_hat, svh, k, n, null);
    const after_id = scales.computeErrorMetrics(w, w_hat, k, n, k, n, null);
    try std.testing.expect(after_id.rel_err < before_id.rel_err * 0.35);
    try std.testing.expect(after_id.snr_db > before_id.snr_db + 8.0);

    // Correlated SPD Hessian H = B^T B + 0.05 I refit.
    const h = try makeCorrelatedHessian(gpa, k, 16, 0.05, 0x4E55_1A01);
    defer gpa.free(h);
    for (0..k) |r| {
        for (0..n) |c| {
            const bias: f32 = if (c < 64) 1.4 else 0.7;
            w_hat[r * n + c] = w[r * n + c] * bias + @as(f32, @floatCast(rng.floatNorm(f64) * 0.04));
        }
    }
    for (0..n) |c| svh[c] = 1.0;
    const before_h = scales.computeErrorMetrics(w, w_hat, k, n, k, n, h);
    scales.refitSvh(w, w_hat, svh, k, n, h);
    const after_h = scales.computeErrorMetrics(w, w_hat, k, n, k, n, h);
    try std.testing.expect(after_h.proxy_err < before_h.proxy_err * 0.35);
}

fn makeCorrelatedHessian(gpa: std.mem.Allocator, k: usize, rank: usize, diag_eps: f64, seed: u64) ![]f64 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const b = try gpa.alloc(f64, rank * k);
    defer gpa.free(b);
    for (b) |*v| v.* = rng.floatNorm(f64);

    const h = try gpa.alloc(f64, k * k);
    @memset(h, 0.0);
    const inv_r = 1.0 / @as(f64, @floatFromInt(rank));
    for (0..rank) |t| {
        const row = b[t * k ..][0..k];
        for (0..k) |r| {
            const vr = row[r] * inv_r;
            for (r..k) |c| {
                h[r * k + c] += vr * row[c];
            }
        }
    }
    for (0..k) |r| {
        h[r * k + r] += diag_eps;
        for (r + 1..k) |c| h[c * k + r] = h[r * k + c];
    }
    return h;
}

test "Cholesky pure-Zig matches Accelerate on macOS and escalates damping on indefinite H" {
    const gpa = std.testing.allocator;
    const k: usize = 128;
    const h = try makeCorrelatedHessian(gpa, k, 24, 0.1, 0xC401_E501);
    defer gpa.free(h);

    const r_pure = try gpa.dupe(f64, h);
    defer gpa.free(r_pure);
    try std.testing.expect(hessian.choleskyUpperPure(r_pure, k));

    // Verify R^T R == H for pure-Zig Cholesky.
    for (0..k) |r| {
        for (r..k) |c| {
            var sum: f64 = 0.0;
            for (0..r + 1) |p| sum += r_pure[p * k + r] * r_pure[p * k + c];
            try std.testing.expectApproxEqAbs(h[r * k + c], sum, 1e-10);
        }
    }

    if (builtin.os.tag == .macos) {
        const r_acc = try gpa.dupe(f64, h);
        defer gpa.free(r_acc);
        try std.testing.expect(hessian.choleskyUpperAccelerate(r_acc, k));
        for (0..k) |r| {
            for (r..k) |c| {
                try std.testing.expectApproxEqAbs(r_pure[r * k + c], r_acc[r * k + c], 1e-10);
            }
        }
    }

    // Mildly indefinite matrix (one negative eigenvalue) must escalate damping and still succeed.
    const h_indef = try gpa.dupe(f64, h);
    defer gpa.free(h_indef);
    h_indef[0] = -0.05;
    var res_escalated = try hessian.solveBlockLdl(gpa, h_indef, k, 0.01);
    defer res_escalated.deinit(gpa);
    try std.testing.expect(!res_escalated.data_free);
    try std.testing.expect(res_escalated.damp_used > 0.01);
    try std.testing.expect(res_escalated.u != null);

    // Strongly negative diagonal matrix must fall back cleanly to data_free = true.
    const h_bad = try gpa.alloc(f64, k * k);
    defer gpa.free(h_bad);
    @memset(h_bad, 0.0);
    for (0..k) |i| h_bad[i * k + i] = -1.0;
    var res_bad = try hessian.solveBlockLdl(gpa, h_bad, k, 0.01);
    defer res_bad.deinit(gpa);
    try std.testing.expect(res_bad.data_free);
    try std.testing.expect(res_bad.u == null);
}

test "multi-block LDLQ algebraic identity dramatically reduces Hessian proxy error" {
    const gpa = std.testing.allocator;
    const k: usize = 128;
    const n: usize = 128;
    const width: params.Width = .{ .halves = 6 }; // 3.0 bpw
    const cb: params.Codebook = .mul1;
    var prng = std.Random.DefaultPrng.init(0x1D10_BEEF);
    const rng = prng.random();

    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    for (w) |*v| v.* = @floatCast(rng.floatNorm(f64) * 0.2);

    // Low-rank strongly correlated Hessian: rank 8 in R^128 with tiny diagonal ridge.
    const h = try makeCorrelatedHessian(gpa, k, 8, 1.0e-3, 0x1D10_C0DE);
    defer gpa.free(h);

    var sc = try scales.computeScales(gpa, w, k, n, cb, true, 0x9999);
    defer sc.deinit(gpa);

    const w_rot = try gpa.alloc(f32, k * n);
    defer gpa.free(w_rot);
    scales.rotateWeights(w, sc.suh, sc.svh, k, n, w_rot);

    var ldl = try hessian.solveFromRawHessian(gpa, h, k, sc.suh, k, 1.0e-4);
    defer ldl.deinit(gpa);
    try std.testing.expect(!ldl.data_free);
    const u_mat = ldl.u.?;

    // Check U block structure: diagonal 16x16 blocks are I_16, strictly lower blocks are 0.
    for (0..k / 16) |b| {
        for (0..16) |r| {
            for (0..16) |c| {
                const want: f32 = if (r == c) 1.0 else 0.0;
                try std.testing.expectEqual(want, u_mat[(b * 16 + r) * k + b * 16 + c]);
            }
        }
        for (0..b) |j| {
            for (0..16) |r| {
                for (0..16) |c| {
                    try std.testing.expectEqual(@as(f32, 0.0), u_mat[(b * 16 + r) * k + j * 16 + c]);
                }
            }
        }
    }

    var scratch = try pack.ScalarScratch.init(gpa, cb);
    defer scratch.deinit(gpa);

    const wq_df = try gpa.alloc(f32, k * n);
    defer gpa.free(wq_df);
    const wq_ldlq = try gpa.alloc(f32, k * n);
    defer gpa.free(wq_ldlq);
    const t_buf = try gpa.dupe(f32, w_rot);
    defer gpa.free(t_buf);

    const tk = k / 16;
    const tn = n / 16;
    const tw = width.tileWords();
    const trellis_ldlq = try gpa.alloc(i16, tk * tn * tw);
    defer gpa.free(trellis_ldlq);
    const strip_hat = try gpa.alloc(f32, 16 * n);
    defer gpa.free(strip_hat);

    // Path A: data-free quantization directly on W_rot.
    quantizeStripRange(&scratch, width, w_rot, wq_df, null, k, n);

    // Path B: LDLQ from last 16-row strip down to 0, feeding U @ (W_orig - W_hat) into earlier strips.
    var b: usize = tk;
    while (b > 0) {
        b -= 1;
        quantizeOneStrip(&scratch, width, t_buf, strip_hat, trellis_ldlq, b, n);
        @memcpy(wq_ldlq[b * 16 * n ..][0 .. 16 * n], strip_hat);
        if (b > 0) {
            hessian.applyLdlqUpdate(t_buf, u_mat, w_rot, strip_hat, k, n, b);
        }
    }

    const w_hat_df = try gpa.alloc(f32, k * n);
    defer gpa.free(w_hat_df);
    const w_hat_ldlq = try gpa.alloc(f32, k * n);
    defer gpa.free(w_hat_ldlq);
    scales.unrotateWeights(wq_df, sc.suh, sc.svh, k, n, w_hat_df);
    scales.unrotateWeights(wq_ldlq, sc.suh, sc.svh, k, n, w_hat_ldlq);

    // Cross-check unrotateWeights against exl3_format.dequantize on the packed trellis.
    const dq_ref = try gpa.alloc(f64, k * n);
    defer gpa.free(dq_ref);
    const dq_scratch = try gpa.alloc(f64, 2 * k * n);
    defer gpa.free(dq_scratch);
    exl3_format.dequantize(width, cb, trellis_ldlq, tk, tn, sc.suh, sc.svh, dq_ref, dq_scratch);
    for (dq_ref, w_hat_ldlq) |ref, got| {
        try std.testing.expectApproxEqAbs(ref, @as(f64, got), 1e-4);
    }

    const m_df = scales.computeErrorMetrics(w, w_hat_df, k, n, k, n, h);
    const m_ldlq = scales.computeErrorMetrics(w, w_hat_ldlq, k, n, k, n, h);
    // On a rank-8 correlated Hessian, block-LDLQ cuts proxy error substantially vs data-free.
    try std.testing.expect(m_ldlq.proxy_err < m_df.proxy_err * 0.65);
}

fn quantizeOneStrip(
    scratch: *pack.ScalarScratch,
    width: params.Width,
    src_kn: []const f32,
    out_strip: []f32,
    trellis_opt: ?[]i16,
    b: usize,
    n: usize,
) void {
    const tn = n / 16;
    const tw = width.tileWords();
    var tile: [256]f32 = undefined;
    var stream: [256]f32 = undefined;
    var deq_stream: [256]f32 = undefined;
    var deq_tile: [256]f32 = undefined;
    var dummy_words: [128]i16 = undefined;

    for (0..tn) |tj| {
        for (0..16) |r| {
            @memcpy(tile[r * 16 ..][0..16], src_kn[(b * 16 + r) * n + tj * 16 ..][0..16]);
        }
        pack.gatherTileStream(&tile, &stream);
        const words = if (trellis_opt) |tr| tr[(b * tn + tj) * tw ..][0..tw] else dummy_words[0..tw];
        pack.quantizeTileScalar(scratch, width, &stream, words, &deq_stream);
        pack.scatterTileStream(&deq_stream, &deq_tile);
        for (0..16) |r| {
            @memcpy(out_strip[r * n + tj * 16 ..][0..16], deq_tile[r * 16 ..][0..16]);
        }
    }
}

fn quantizeStripRange(
    scratch: *pack.ScalarScratch,
    width: params.Width,
    src_kn: []const f32,
    dst_kn: []f32,
    trellis_opt: ?[]i16,
    k: usize,
    n: usize,
) void {
    for (0..k / 16) |b| {
        quantizeOneStrip(scratch, width, src_kn, dst_kn[b * 16 * n ..][0 .. 16 * n], trellis_opt, b, n);
    }
}

fn makeDummyLayer(gpa: std.mem.Allocator, k: usize, n: usize, halves: u16, cb: params.Codebook) !params.QuantizedLayer {
    const w: params.Width = .{ .halves = halves };
    const trellis = try gpa.alloc(i16, (k / 16) * (n / 16) * w.tileWords());
    errdefer gpa.free(trellis);
    for (trellis, 0..) |*v, i| v.* = @bitCast(@as(u16, @truncate(i *% 37 +% 11)));
    const suh = try gpa.alloc(f16, k);
    errdefer gpa.free(suh);
    for (suh, 0..) |*v, i| v.* = if ((i & 1) == 0) 1.0 else -1.0;
    const svh = try gpa.alloc(f16, n);
    errdefer gpa.free(svh);
    for (svh, 0..) |*v, i| v.* = if ((i & 1) == 0) 0.5 else -0.5;
    return .{
        .trellis = trellis,
        .suh = suh,
        .svh = svh,
        .k = k,
        .n = n,
        .width = w,
        .codebook = cb,
        .stats = .{
            .k_orig = k,
            .n_orig = n,
            .k_pad = k,
            .n_pad = n,
            .rel_err = 0.05,
            .proxy_err = 0.04,
            .snr_db = 26.0,
            .damp_used = 0.01,
            .data_free = false,
        },
    };
}

test "safetensors_writer emits single and multi-shard EXL3 checkpoints admitted cleanly by exl3_load.scan" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base_dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(base_dir);

    var l_mul1 = try makeDummyLayer(gpa, 128, 128, 7, .mul1); // 3.5 bpw
    defer l_mul1.deinit(gpa);
    var l_mcg = try makeDummyLayer(gpa, 128, 128, 8, .mcg); // 4.0 bpw
    defer l_mcg.deinit(gpa);
    var l_inst3 = try makeDummyLayer(gpa, 128, 128, 4, .inst3); // 2.0 bpw
    defer l_inst3.deinit(gpa);

    const bias = try gpa.alloc(f16, 128);
    defer gpa.free(bias);
    for (bias, 0..) |*b, i| b.* = @floatFromInt(i % 7);

    const norm_raw = [_]u8{ 0x00, 0x3F, 0x80, 0x3F, 0x00, 0x40, 0x40, 0x40 };
    const base_cfg = "{\"model_type\":\"llama\",\"hidden_size\":128}";

    // Run both single-shard (large cap) and multi-shard (8 KiB cap forcing >= 3 shards).
    const caps = [_]u64{ writer.default_max_shard_bytes, 8 * 1024 };
    const sub_names = [_][]const u8{ "single_out", "multi_out" };

    for (caps, sub_names, 0..) |cap, sub, idx| {
        const out_dir = try std.fs.path.join(gpa, &.{ base_dir, sub });
        defer gpa.free(out_dir);

        var sw = try writer.ShardWriter.init(gpa, io, out_dir, .{
            .max_shard_bytes = cap,
            .quant_config = .{ .bits = 3.5, .head_bits = 6, .out_scales = true, .codebook = .mul1 },
            .base_config_json = base_cfg,
        });
        defer sw.deinit();

        try sw.addQuantizedLayer("model.layers.0.self_attn.q_proj", &l_mul1, bias);
        try sw.addQuantizedLayer("model.layers.0.mlp.gate_proj", &l_mcg, null);
        try sw.addQuantizedLayer("model.layers.0.mlp.down_proj", &l_inst3, null);
        try sw.addTensor("model.norm.weight", "BF16", &.{4}, &norm_raw);

        const info = try sw.finish();
        if (idx == 0) {
            try std.testing.expectEqual(@as(usize, 1), info.num_shards);
        } else {
            try std.testing.expect(info.num_shards >= 3);
        }

        // Verify exl3_load.scan admits 100% of groups with bad == 0.
        var scan = try exl3_load.scan(gpa, io, out_dir);
        defer scan.deinit();
        try std.testing.expectEqual(@as(usize, 0), scan.bad);
        try std.testing.expectEqual(@as(usize, 3), scan.groups.len);
        try std.testing.expectEqual(@as(usize, 1), scan.summary.mul1);
        try std.testing.expectEqual(@as(usize, 1), scan.summary.mcg);
        try std.testing.expectEqual(@as(usize, 1), scan.summary.inst3);
        try std.testing.expectEqual(@as(usize, 1), scan.summary.bias);
        try std.testing.expectEqual(@as(usize, 3), scan.summary.suh_svh);
        try std.testing.expectEqual(@as(usize, 1), scan.summary.bits[7]);
        try std.testing.expectEqual(@as(usize, 1), scan.summary.bits[8]);
        try std.testing.expectEqual(@as(usize, 1), scan.summary.bits[4]);

        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const q_idx = scan.find("model.layers.0.self_attn.q_proj").?;
        const q_parts = try scan.parts(arena.allocator(), q_idx);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(l_mul1.trellis), q_parts.trellis.bytes);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(l_mul1.suh), q_parts.suh.bytes);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(l_mul1.svh), q_parts.svh.bytes);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(bias), q_parts.bias.?.bytes);

        // Verify non-quantized tensor survived verbatim byte-for-byte.
        const norm_t = try scan.ck.get("model.norm.weight");
        try std.testing.expectEqualSlices(u8, &norm_raw, norm_t.bytes);

        // Verify config.json contains preserved model_type and EXL3 quantization_config.
        const cfg_path = try std.fs.path.join(gpa, &.{ out_dir, "config.json" });
        defer gpa.free(cfg_path);
        const cfg_text = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(64 << 10));
        defer gpa.free(cfg_text);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, cfg_text, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings("llama", parsed.value.object.get("model_type").?.string);
        const qcfg = parsed.value.object.get("quantization_config").?.object;
        try std.testing.expectEqualStrings("exl3", qcfg.get("quant_method").?.string);
        try std.testing.expectApproxEqAbs(@as(f64, 3.5), qcfg.get("bits").?.float, 1e-9);
        try std.testing.expectEqual(@as(i64, 6), qcfg.get("head_bits").?.integer);
        try std.testing.expect(qcfg.get("out_scales").?.bool);
        try std.testing.expectEqualStrings("mul1", qcfg.get("codebook").?.string);

        // Non-empty directory must be refused by a second writer init.
        try std.testing.expectError(error.OutputNotEmpty, writer.ShardWriter.init(gpa, io, out_dir, .{}));
    }

    // Aborted writer (deinit without finish) must not create out_dir.
    const abort_dir = try std.fs.path.join(gpa, &.{ base_dir, "aborted_out" });
    defer gpa.free(abort_dir);
    {
        var sw = try writer.ShardWriter.init(gpa, io, abort_dir, .{});
        defer sw.deinit();
        try sw.addTensor("model.norm.weight", "BF16", &.{4}, &norm_raw);
    }
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, abort_dir, .{}));
}

test "guardRotatedClip leaves well-scaled W_rot intact and scales down heavy-tail outliers" {
    const gpa = std.testing.allocator;
    const k: usize = 256;
    const n: usize = 128;
    const cb_max = params.codebookMax(.mul1);
    try std.testing.expect(cb_max > 3.0 and cb_max < 4.0);

    const w_rot = try gpa.alloc(f32, k * n);
    defer gpa.free(w_rot);
    const svh = try gpa.alloc(f16, n);
    defer gpa.free(svh);

    // Well-scaled matrix within codebook range must remain untouched (guard == 1.0).
    for (w_rot, 0..) |*v, i| v.* = if ((i & 1) == 0) 0.8 else -0.8;
    @memset(svh, @as(f16, 1.0));
    try std.testing.expectEqual(@as(f32, 1.0), scales.guardRotatedClip(w_rot, svh, k, n, .mul1));
    try std.testing.expectEqual(@as(f16, 1.0), svh[0]);

    // Block 0 with 2.4x RMS and 10.0 peak must scale W_rot down and svh up reciprocally.
    for (w_rot[0 .. 128 * n], 0..) |*v, i| v.* = if ((i & 1) == 0) 2.4 else -2.4;
    w_rot[0] = 10.0;
    const g = scales.guardRotatedClip(w_rot, svh, k, n, .mul1);
    try std.testing.expect(g > 2.0);
    try std.testing.expectApproxEqRel(@as(f64, g), @as(f64, @floatCast(svh[0])), 1e-2);
    try std.testing.expect(@abs(w_rot[0]) <= @as(f32, @floatCast(1.55 * cb_max)));
}

test "validateOptions enforces suh_alpha, svh_gamma, and out_sens bounds" {
    try params.validateOptions(.{ .suh_alpha = 0.15, .svh_gamma = 0.25 });
    try std.testing.expectError(error.InvalidDamping, params.validateOptions(.{ .suh_alpha = -0.05 }));
    try std.testing.expectError(error.InvalidDamping, params.validateOptions(.{ .suh_alpha = 0.6 }));
    try std.testing.expectError(error.InvalidDamping, params.validateOptions(.{ .svh_gamma = -0.05 }));
    try std.testing.expectError(error.InvalidDamping, params.validateOptions(.{ .svh_gamma = 0.6 }));
    try std.testing.expectError(error.InvalidDamping, params.validateOptions(.{ .svh_gamma = std.math.nan(f32) }));
    const bad_neg = [_]f32{ 1.0, -0.1, 2.0 };
    const bad_nan = [_]f32{ 1.0, std.math.nan(f32), 2.0 };
    const ok_sens = [_]f32{ 0.0, 1.0, 4.5 };
    try params.validateOptions(.{ .svh_gamma = 0.15, .out_sens = &ok_sens });
    try std.testing.expectError(error.InvalidDamping, params.validateOptions(.{ .svh_gamma = 0.15, .out_sens = &bad_neg }));
    try std.testing.expectError(error.InvalidDamping, params.validateOptions(.{ .svh_gamma = 0.15, .out_sens = &bad_nan }));
}

test {
    _ = @import("scale_opt_test.zig");
    _ = @import("hessian_fast_test.zig");
    _ = @import("layer_queue_test.zig");
    _ = @import("block_order.zig");
}
