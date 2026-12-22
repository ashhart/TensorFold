//! Host unit, FP64 parity, negative control, and fake-GPU E2E tests for Muse-Glimmer CUDA vision.
const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const linear = @import("cuda_linear.zig");
const vk = @import("cuda_vision_kernels.zig");
const vw = @import("cuda_vision_weights.zig");
const vis = @import("cuda_vision.zig");
const vref = @import("cuda_vision_ref.zig");
const FakeVisGpu = @import("cuda_vision_fake_test.zig").FakeVisGpu;

const t = std.testing;
const Dtype = cfg_mod.Dtype;
const VisionConfig = vis.VisionConfig;

fn detF32(seed: u64, idx: usize) f32 {
    var x = seed ^ (@as(u64, idx) *% 0x9E3779B97F4A7C15);
    x ^= x >> 30;
    x *%= 0xBF58476D1CE4E5B9;
    x ^= x >> 27;
    x *%= 0x94D049BB133111EB;
    x ^= x >> 31;
    const u: u32 = @truncate(x >> 40);
    return (@as(f32, @floatFromInt(u)) / 16777216.0) * 2.0 - 1.0;
}

fn fill16(buf: []u16, seed: u64, scale: f32, dt: Dtype) void {
    for (buf, 0..) |*slot, i| slot.* = vref.store16(detF32(seed, i) * scale, dt);
}

test "muse_glimmer cuda vision: kernel contracts and real 50-layer geometry manifest" {
    try t.expectEqual(@as(usize, 13), vk.contracts.len);
    for (vk.contracts) |c| {
        try t.expectEqualStrings("muse_glimmer_vision", c.image);
        try t.expect(std.mem.startsWith(u8, c.symbol, "tf_mg_vis_"));
        try t.expectEqual(@as(u32, 80), c.min_sm);
        try t.expectEqual(@as(u32, 121), c.max_sm);
    }
    const cfg: VisionConfig = .{};
    try t.expectEqual(@as(u32, 96), cfg.headDim());
    try t.expectEqual(@as(u32, 1176), cfg.patchInputDim());
    try t.expectEqual(@as(usize, 809), vw.expectedVisionTensorCount(&cfg));
    const bf16_bytes = try vw.visionWeightBytes(&cfg, .bf16);
    const fp16_bytes = try vw.visionWeightBytes(&cfg, .fp16);
    try t.expectEqual(bf16_bytes, fp16_bytes);
    // ~1.89B vision+adapter+projection parameters => ~3.78 GB in BF16/FP16.
    try t.expect(bf16_bytes > 3_500_000_000 and bf16_bytes < 4_200_000_000);

    const p_spec = vw.expectedVisionTensorShape(&cfg, "model.vision_tower.patch_embedder.patch_embedding.weight").?;
    try t.expectEqual(@as(u8, 2), p_spec.ndim);
    try t.expectEqual([2]usize{ 1536, 1176 }, p_spec.shape);
    const pos_spec = vw.expectedVisionTensorShape(&cfg, "model.vision_tower.patch_embedder.position_embedding_table.weight").?;
    try t.expectEqual([2]usize{ 1024, 1536 }, pos_spec.shape);
    const fc1_spec = vw.expectedVisionTensorShape(&cfg, "model.vision_tower.layers.49.mlp.fc1.weight").?;
    try t.expectEqual([2]usize{ 8960, 1536 }, fc1_spec.shape);
    const proj_spec = vw.expectedVisionTensorShape(&cfg, "model.vision_projection.weight").?;
    try t.expectEqual([2]usize{ 6656, 4096 }, proj_spec.shape);
    try t.expect(vw.expectedVisionTensorShape(&cfg, "model.vision_tower.layers.50.norm1.weight") == null);
    try t.expect(vw.expectedVisionTensorShape(&cfg, "model.language_model.embed_tokens.weight") == null);
}

test "muse_glimmer cuda vision parity: patch embed use_ij, LayerNorm, RMSNorm, GELU vs FP64" {
    for ([_]Dtype{ .bf16, .fp16 }) |dt| {
        const tol: f64 = if (dt == .bf16) 1.6e-2 else 2.5e-3;
        // 1. Patch embed with rectangular grid (gh=4, gw=8): use_ij=true must diverge from use_ij=false.
        const gh: usize = 4;
        const gw: usize = 8;
        const n = gh * gw;
        const k_dim: usize = 12;
        const d_dim: usize = 16;
        const pos_h: usize = 4;
        const pos_w: usize = 4;
        var pixels: [n * k_dim]f32 = undefined;
        for (&pixels, 0..) |*v, i| v.* = detF32(11, i) * 0.5;
        var patch_w: [d_dim * k_dim]u16 = undefined;
        var pos_emb: [pos_h * pos_w * d_dim]u16 = undefined;
        fill16(&patch_w, 22, 0.3, dt);
        fill16(&pos_emb, 33, 1.2, dt);
        var out_ij: [n * d_dim]u16 = undefined;
        var out_no_ij: [n * d_dim]u16 = undefined;
        vref.patchEmbed(&pixels, &patch_w, &pos_emb, &out_ij, n, k_dim, d_dim, gh, gw, pos_h, pos_w, true, dt);
        vref.patchEmbed(&pixels, &patch_w, &pos_emb, &out_no_ij, n, k_dim, d_dim, gh, gw, pos_h, pos_w, false, dt);
        var max_ij_diff: f64 = 0.0;
        for (0..out_ij.len) |i| {
            max_ij_diff = @max(max_ij_diff, @abs(@as(f64, vref.load16(out_ij[i], dt)) - @as(f64, vref.load16(out_no_ij[i], dt))));
        }
        try t.expect(max_ij_diff > 0.25);

        // 2. LayerNorm matches FP64 oracle.
        const ln_d: usize = 64;
        var x: [ln_d]u16 = undefined;
        var w: [ln_d]u16 = undefined;
        var b: [ln_d]u16 = undefined;
        var y: [ln_d]u16 = undefined;
        var ora: [ln_d]f64 = undefined;
        fill16(&x, 44, 1.5, dt);
        fill16(&w, 55, 0.8, dt);
        fill16(&b, 66, 0.4, dt);
        vref.layerNorm(&x, &w, &b, &y, 1, ln_d, 1e-5, dt);
        vref.oracle64LayerNorm(&x, &w, &b, &ora, 1e-5, dt);
        for (0..ln_d) |i| {
            try t.expect(@abs(@as(f64, vref.load16(y[i], dt)) - ora[i]) <= tol * (@abs(ora[i]) + 1.0));
        }

        // 3. GELU erf approximation matches FP64 oracle across [-5, 5].
        var gx: [64]u16 = undefined;
        var gy: [64]u16 = undefined;
        for (0..64) |i| {
            const v: f32 = -5.0 + 10.0 * (@as(f32, @floatFromInt(i)) / 63.0);
            gx[i] = vref.store16(v, dt);
        }
        gy = gx;
        vref.gelu(&gy, dt);
        for (0..64) |i| {
            const want = vref.oracle64GeluErf(@as(f64, vref.load16(gx[i], dt)));
            const got: f64 = vref.load16(gy[i], dt);
            try t.expect(@abs(got - want) <= tol * (@abs(want) + 1.0));
        }

        // 4. Weightless RMSNorm yields unit RMS.
        var rx: [ln_d]u16 = undefined;
        var ry: [ln_d]u16 = undefined;
        fill16(&rx, 77, 2.0, dt);
        vref.rmsNormWeightless(&rx, &ry, 1, ln_d, 1e-5, dt);
        var ssq: f64 = 0.0;
        for (ry) |v| {
            const fv: f64 = vref.load16(v, dt);
            ssq += fv * fv;
        }
        try t.expect(@abs(@sqrt(ssq / @as(f64, @floatFromInt(ln_d))) - 1.0) <= tol);
    }
}

test "muse_glimmer cuda vision parity: 2D RoPE, window vs full attention, video pool, pixel shuffle" {
    const gh: u32 = 4;
    const gw: u32 = 4;
    const n: usize = gh * gw;
    var perm: [n]u32 = undefined;
    var inv_perm: [n]u32 = undefined;
    var bounds: [n][2]u32 = undefined;
    vis.buildWindowPermutation(gh, gw, 2, 2, &perm, &inv_perm, &bounds);
    for (0..n) |i| try t.expectEqual(@as(u32, @intCast(i)), perm[inv_perm[i]]);
    // Four 2x2 windows => segments [0,4), [4,8), [8,12), [12,16).
    try t.expectEqual([2]u32{ 0, 4 }, bounds[0]);
    try t.expectEqual([2]u32{ 4, 8 }, bounds[5]);
    try t.expectEqual([2]u32{ 12, 16 }, bounds[15]);

    const heads: usize = 2;
    const head_dim: usize = 96;
    const half_dim: usize = head_dim / 2;
    var cos_tbl: [n * half_dim]f32 = undefined;
    var sin_tbl: [n * half_dim]f32 = undefined;
    try vis.buildRope2dTables(gw, &perm, head_dim, 10000.0, &cos_tbl, &sin_tbl);

    for ([_]Dtype{ .bf16, .fp16 }) |dt| {
        const total = n * heads * head_dim;
        const q = try t.allocator.alloc(u16, total);
        defer t.allocator.free(q);
        const k = try t.allocator.alloc(u16, total);
        defer t.allocator.free(k);
        const v = try t.allocator.alloc(u16, total);
        defer t.allocator.free(v);
        const out_win = try t.allocator.alloc(u16, total);
        defer t.allocator.free(out_win);
        const out_full = try t.allocator.alloc(u16, total);
        defer t.allocator.free(out_full);
        fill16(q, 101, 0.5, dt);
        fill16(k, 202, 0.5, dt);
        fill16(v, 303, 0.8, dt);

        var norm_before: f64 = 0.0;
        for (q[0..head_dim]) |u| {
            const f: f64 = vref.load16(u, dt);
            norm_before += f * f;
        }
        vref.rope2d(q, k, &cos_tbl, &sin_tbl, n, heads, head_dim, dt);
        var norm_after: f64 = 0.0;
        for (q[0..head_dim]) |u| {
            const f: f64 = vref.load16(u, dt);
            norm_after += f * f;
        }
        try t.expect(@abs(@sqrt(norm_after) - @sqrt(norm_before)) <= 0.05);

        const sm_scale: f32 = @floatCast(1.0 / @sqrt(96.0));
        vref.visAttn(q, k, v, out_win, &bounds, n, heads, head_dim, false, sm_scale, dt);
        vref.visAttn(q, k, v, out_full, &bounds, n, heads, head_dim, true, sm_scale, dt);
        var win_vs_full: f64 = 0.0;
        for (0..total) |i| {
            win_vs_full = @max(win_vs_full, @abs(@as(f64, vref.load16(out_win[i], dt)) - @as(f64, vref.load16(out_full[i], dt))));
        }
        // Negative control: window attention must differ from full attention across 2x2 windows.
        try t.expect(win_vs_full > 0.05);

        // Video 2x2 pool + channel-major pixel shuffle checks.
        const d_small: usize = 4;
        var grid_src: [16 * d_small]u16 = undefined;
        for (0..16) |r| {
            for (0..d_small) |c| {
                grid_src[r * d_small + c] = vref.store16(@as(f32, @floatFromInt(r * 10 + c)), dt);
            }
        }
        var pooled: [4 * d_small]u16 = undefined;
        vref.videoPool(&grid_src, &pooled, 4, 4, d_small, dt);
        // Top-left 2x2 block of 4x4 grid has rows 0,1,4,5 => mean(0,10,40,50) = 25 for c=0.
        try t.expectApproxEqAbs(@as(f32, 25.0), vref.load16(pooled[0], dt), 0.25);

        var shuffled: [1 * (d_small * 4)]u16 = undefined;
        vref.pixelShuffle(&pooled, &shuffled, 2, 2, d_small);
        // Channel-major: channel 0 occupies slots [0..4] (4 spatial neighbors), channel 1 occupies [4..8].
        try t.expectEqual(pooled[0 * d_small + 0], shuffled[0]);
        try t.expectEqual(pooled[1 * d_small + 0], shuffled[1]);
        try t.expectEqual(pooled[2 * d_small + 0], shuffled[2]);
        try t.expectEqual(pooled[3 * d_small + 0], shuffled[3]);
        try t.expectEqual(pooled[0 * d_small + 1], shuffled[4]);
    }
}

fn uploadRand16(w: *vw.VisionWeights, d: *const cuda.Driver, n: usize, seed: u64, scale: f32, dt: Dtype) !u64 {
    const tmp = try w.gpa.alloc(u16, n);
    defer w.gpa.free(tmp);
    fill16(tmp, seed, scale, dt);
    return w.upload(d, std.mem.sliceAsBytes(tmp));
}

test "muse_glimmer cuda vision e2e: fake-GPU image (pool=1), video (pool=2), and embedOverrideF32" {
    const g = try FakeVisGpu.init(t.allocator);
    defer g.deinit();

    const fake_img: [16]u8 align(16) = @splat(0);
    var ops = try vk.VisionOps.loadImage(&g.drv, &fake_img);
    defer ops.unload();
    var s = try cuda.Stream.init(&g.drv, false);
    defer s.deinit();

    var cfg: VisionConfig = .{
        .hidden_size = 96,
        .intermediate_size = 128,
        .num_attention_heads = 1,
        .num_hidden_layers = 2,
        .patch_size = 2,
        .patch_temporal = 2,
        .merge_size = 2,
        .pos_emb_height = 2,
        .pos_emb_width = 2,
        .out_hidden_size = 384,
        .projector_hidden_size = 64,
        .text_hidden_size = 48,
    };
    cfg.is_full_layer[0] = false;
    cfg.is_full_layer[1] = true;

    for ([_]Dtype{ .bf16, .fp16 }) |dt| {
        var weights: vw.VisionWeights = .{ .gpa = t.allocator, .config = cfg, .dtype = dt };
        defer weights.deinit();
        const D: usize = cfg.hidden_size;
        const F: usize = cfg.intermediate_size;
        const K_p: usize = cfg.patchInputDim();
        const P: usize = cfg.projector_hidden_size;
        const H_txt: usize = cfg.text_hidden_size;
        weights.patch_w = try uploadRand16(&weights, &g.drv, D * K_p, 1, 0.1, dt);
        weights.pos_emb = try uploadRand16(&weights, &g.drv, 4 * D, 2, 0.1, dt);
        weights.ln_pre_w = try uploadRand16(&weights, &g.drv, D, 3, 0.5, dt);
        weights.ln_pre_b = try uploadRand16(&weights, &g.drv, D, 4, 0.05, dt);
        weights.ln_post_w = try uploadRand16(&weights, &g.drv, D, 5, 0.5, dt);
        weights.ln_post_b = try uploadRand16(&weights, &g.drv, D, 6, 0.05, dt);
        weights.adapter_fc1_w = try uploadRand16(&weights, &g.drv, P * cfg.out_hidden_size, 7, 0.25, dt);
        weights.adapter_fc2_w = try uploadRand16(&weights, &g.drv, P * P, 8, 0.25, dt);
        weights.proj_w = try uploadRand16(&weights, &g.drv, H_txt * P, 9, 0.25, dt);
        weights.layers = try t.allocator.alloc(vw.VisionLayerWeights, 2);
        for (weights.layers, 0..) |*ly, li| {
            const sb: u64 = 100 + li * 20;
            ly.* = .{
                .norm1_w = try uploadRand16(&weights, &g.drv, D, sb + 1, 0.5, dt),
                .norm1_b = try uploadRand16(&weights, &g.drv, D, sb + 2, 0.05, dt),
                .q_w = try uploadRand16(&weights, &g.drv, D * D, sb + 3, 0.08, dt),
                .q_b = try uploadRand16(&weights, &g.drv, D, sb + 4, 0.02, dt),
                .k_w = try uploadRand16(&weights, &g.drv, D * D, sb + 5, 0.08, dt),
                .k_b = try uploadRand16(&weights, &g.drv, D, sb + 6, 0.02, dt),
                .v_w = try uploadRand16(&weights, &g.drv, D * D, sb + 7, 0.08, dt),
                .v_b = try uploadRand16(&weights, &g.drv, D, sb + 8, 0.02, dt),
                .proj_w = try uploadRand16(&weights, &g.drv, D * D, sb + 9, 0.08, dt),
                .proj_b = try uploadRand16(&weights, &g.drv, D, sb + 10, 0.02, dt),
                .norm2_w = try uploadRand16(&weights, &g.drv, D, sb + 11, 0.5, dt),
                .norm2_b = try uploadRand16(&weights, &g.drv, D, sb + 12, 0.05, dt),
                .fc1_w = try uploadRand16(&weights, &g.drv, F * D, sb + 13, 0.08, dt),
                .fc1_b = try uploadRand16(&weights, &g.drv, F, sb + 14, 0.02, dt),
                .fc2_w = try uploadRand16(&weights, &g.drv, D * F, sb + 15, 0.08, dt),
                .fc2_b = try uploadRand16(&weights, &g.drv, D, sb + 16, 0.02, dt),
            };
        }
        try t.expectEqual(try vw.visionWeightBytes(&cfg, dt), weights.device_bytes);

        var lin = try linear.LinearRunner.initWithLibrary(t.allocator, &g.drv, &g.cublas.lib, dt, 4096);
        defer lin.deinit();
        var tower = try vis.VisionTower.init(t.allocator, &g.drv, s, &ops, &weights, &lin);
        defer tower.deinit();

        const gh: u32 = 4;
        const gw: u32 = 4;
        const pixels = try t.allocator.alloc(f32, gh * gw * K_p);
        defer t.allocator.free(pixels);
        for (pixels, 0..) |*v, i| v.* = detF32(777, i) * 0.5;

        // Image mode (pool=1): 4x4 patches -> 2x2 = 4 visual tokens.
        var dst_img = try cuda.DeviceBuffer.alloc(&g.drv, 4 * H_txt * 2);
        defer dst_img.free();
        const img_toks = try tower.encode(pixels, gh, gw, 1, dst_img.ptr);
        try t.expectEqual(@as(u32, 4), img_toks);

        var img_host: [4 * 48]u16 = undefined;
        try dst_img.download(0, std.mem.sliceAsBytes(&img_host));
        for (0..4) |r| {
            var ssq: f64 = 0.0;
            for (0..H_txt) |c| {
                const fv: f64 = vref.load16(img_host[r * H_txt + c], dt);
                try t.expect(std.math.isFinite(fv));
                ssq += fv * fv;
            }
            // Output of perception_emb_norm must have unit RMS.
            try t.expect(@abs(@sqrt(ssq / @as(f64, @floatFromInt(H_txt))) - 1.0) <= 0.05);
        }

        // Video mode (pool=2): 4x4 patches -> 2x2 pooled -> 1x1 = 1 visual token.
        var dst_vid = try cuda.DeviceBuffer.alloc(&g.drv, 1 * H_txt * 2);
        defer dst_vid.free();
        const vid_toks = try tower.encode(pixels, gh, gw, 2, dst_vid.ptr);
        try t.expectEqual(@as(u32, 1), vid_toks);

        // Inject 2 image tokens at dst_row=1 into a 5-row FP32 text residual buffer.
        var res_dev = try cuda.DeviceBuffer.alloc(&g.drv, 5 * H_txt * @sizeOf(f32));
        defer res_dev.free();
        try tower.embedOverrideF32(dst_img.ptr, res_dev.ptr, 2, 1, 1);
        var res_host: [5 * 48]f32 = undefined;
        try res_dev.download(0, std.mem.sliceAsBytes(&res_host));
        for (0..H_txt) |c| {
            try t.expectEqual(@as(f32, 0.0), res_host[c]);
            try t.expectEqual(vref.load16(img_host[1 * H_txt + c], dt), res_host[1 * H_txt + c]);
            try t.expectEqual(vref.load16(img_host[2 * H_txt + c], dt), res_host[2 * H_txt + c]);
            try t.expectEqual(@as(f32, 0.0), res_host[3 * H_txt + c]);
        }

        // Invalid grid rejected cleanly.
        try t.expectError(error.InvalidVisionGrid, tower.encode(pixels, 3, 4, 1, dst_img.ptr));
        try t.expectError(error.InvalidVisionPixels, tower.encode(pixels[0..10], gh, gw, 1, dst_img.ptr));
    }
    try t.expect(g.launches > 40);
}
