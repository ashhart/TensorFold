//! Live Metal 0-ULP bit-exact tests for fused EXL3 kernels and unaligned odd-offset embeddings.
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");
const metallib_mod = @import("muse_glimmer_metallib");

const proj = mg.exl3_weights.proj;
const nax_mod = mg.exl3_weights.nax;
const f32ToBf16 = mg.exl3_weights.f32ToBf16;

fn makeDummyMat(k: usize, n: usize, suh: mtl.Buffer, svh: mtl.Buffer, signs: bool) proj.Matrix {
    const fmt: proj.ScaleFormat = if (signs) .packed_signs else .f16;
    return .{ .trellis = .{ .buffer = suh, .offset = 0 }, .suh = .{ .buffer = suh, .offset = 0 }, .svh = .{ .buffer = svh, .offset = 0 }, .k = k, .n = n, .width = .{ .halves = 8 }, .codebook = .mul1, .suh_format = fmt, .svh_format = fmt };
}

fn fillBf16(rng: std.Random, buf: mtl.Buffer, count: usize, scale: f32) void {
    for (buf.slice(u16, count)) |*v| v.* = f32ToBf16((rng.float(f32) * 2.0 - 1.0) * scale);
}

fn fillF32(rng: std.Random, buf: mtl.Buffer, count: usize, scale: f32) void {
    for (buf.slice(f32, count)) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * scale;
}

fn fillScales(rng: std.Random, buf: mtl.Buffer, elems: usize, signs: bool) void {
    if (signs) {
        for (buf.slice(u16, elems / 16)) |*v| v.* = rng.int(u16);
    } else {
        for (buf.slice(f16, elems)) |*v| v.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 1.5);
    }
}

test "mg_embed_rms_norm is 0-ULP identical at odd byte offsets" {
    if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const q = dev.queue4() catch try dev.queue();
    defer q.deinit();
    const lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes);
    defer lib.deinit();
    var k = try mg.kernels.Kernels.init(dev, lib);
    defer k.deinit();

    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const vocab: u32 = 16;
    const D: u32 = 256;
    const rows: u32 = 4;
    const table_bytes: usize = @as(usize, vocab) * D * 2;

    var prng = std.Random.DefaultPrng.init(0xE3B0_1234);
    const rng = prng.random();
    const emb_aligned = try dev.buffer(table_bytes, opts);
    defer emb_aligned.deinit();
    fillBf16(rng, emb_aligned, @as(usize, vocab) * D, 1.0);

    const emb_shifted = try dev.buffer(table_bytes + 16, opts);
    defer emb_shifted.deinit();
    const ids_buf = try dev.buffer(rows * 4, opts);
    defer ids_buf.deinit();
    @memcpy(ids_buf.slice(u32, rows), &[_]u32{ 0, 7, 15, 3 });

    const out_ref = try dev.buffer(rows * D * 2, opts);
    defer out_ref.deinit();
    const out_odd = try dev.buffer(rows * D * 2, opts);
    defer out_odd.deinit();

    const c0 = q.commandBuffer();
    const e0 = c0.compute(.concurrent);
    k.embedRmsNorm(e0, .{ .buf = ids_buf }, .{ .buf = emb_aligned }, .{ .buf = out_ref }, .{ .D = D, .rows = rows, .x_stride = D, .y_stride = D, .eps = 1e-6 });
    e0.end();
    c0.commit();
    c0.wait();
    try std.testing.expect(c0.failure() == null);

    for ([_]usize{ 1, 2, 3, 5, 7 }) |odd_off| {
        @memset(emb_shifted.contents()[0 .. table_bytes + 16], 0xAA);
        @memcpy(emb_shifted.contents()[odd_off..][0..table_bytes], emb_aligned.contents()[0..table_bytes]);
        const c1 = q.commandBuffer();
        const e1 = c1.compute(.concurrent);
        k.embedRmsNorm(e1, .{ .buf = ids_buf }, .{ .buf = emb_shifted, .off = odd_off }, .{ .buf = out_odd }, .{ .D = D, .rows = rows, .x_stride = D, .y_stride = D, .eps = 1e-6 });
        e1.end();
        c1.commit();
        c1.wait();
        try std.testing.expect(c1.failure() == null);
        try std.testing.expectEqualSlices(u16, out_ref.slice(u16, rows * D), out_odd.slice(u16, rows * D));
    }
}

test "Muse Glimmer fused EXL3 kernels are 0-ULP bit-identical to unfused path" {
    if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const q = dev.queue4() catch try dev.queue();
    defer q.deinit();
    const lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes);
    defer lib.deinit();
    var k = try mg.kernels.Kernels.init(dev, lib);
    defer k.deinit();
    const fp = if (k.exl3_fuse) |*p| p else return error.MissingFusedPipelines;

    const a = std.testing.allocator;
    var ex = try mg.exl3.Gpu.init(a, dev);
    defer ex.deinit();

    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const rows: u32 = 6;
    const D: u32 = 512;
    const I: u32 = 512;
    var prng = std.Random.DefaultPrng.init(0xF05E_BEEF);
    const rng = prng.random();

    for ([_]bool{ false, true }) |signs| {
        // 1. mg_exl3_rot_out_swiglu_rot_in vs unfused rot_out + swiglu + rot_in
        const g_sums = try dev.buffer(rows * I * 4, opts);
        defer g_sums.deinit();
        const u_sums = try dev.buffer(rows * I * 4, opts);
        defer u_sums.deinit();
        fillF32(rng, g_sums, rows * I, 2.0);
        fillF32(rng, u_sums, rows * I, 2.0);

        const g_sv = try dev.buffer(I * 2, opts);
        defer g_sv.deinit();
        const u_sv = try dev.buffer(I * 2, opts);
        defer u_sv.deinit();
        const d_su = try dev.buffer(I * 2, opts);
        defer d_su.deinit();
        fillScales(rng, g_sv, I, signs);
        fillScales(rng, u_sv, I, signs);
        fillScales(rng, d_su, I, signs);

        const g_mat = makeDummyMat(D, I, d_su, g_sv, signs);
        const u_mat = makeDummyMat(D, I, d_su, u_sv, signs);
        const d_mat = makeDummyMat(I, D, d_su, g_sv, signs);

        const tmp_g = try dev.buffer(rows * I * 2, opts);
        defer tmp_g.deinit();
        const tmp_u = try dev.buffer(rows * I * 2, opts);
        defer tmp_u.deinit();
        const tmp_act = try dev.buffer(rows * I * 2, opts);
        defer tmp_act.deinit();
        const rot_ref = try dev.buffer(rows * I * 2, opts);
        defer rot_ref.deinit();
        const rot_fused = try dev.buffer(rows * I * 2, opts);
        defer rot_fused.deinit();

        const cmd1 = q.commandBuffer();
        const e1 = cmd1.compute(.concurrent);
        const rr = proj.Rows{ .count = rows, .x_stride = I, .y_stride = I, .output = .bf16 };
        try nax_mod.encodeRotateOut(&ex.pipes, e1, g_mat, .{ .buffer = g_sums, .offset = 0 }, .{ .buffer = tmp_g, .offset = 0 }, rr);
        try nax_mod.encodeRotateOut(&ex.pipes, e1, u_mat, .{ .buffer = u_sums, .offset = 0 }, .{ .buffer = tmp_u, .offset = 0 }, rr);
        e1.barrier();
        k.swiglu(e1, .{ .buf = tmp_g }, .{ .buf = tmp_u }, .{ .buf = tmp_act }, rows * I);
        e1.barrier();
        try nax_mod.encodeRotateIn(&ex.pipes, e1, d_mat, .{ .buffer = tmp_act, .offset = 0 }, .{ .buffer = rot_ref, .offset = 0 }, rr);
        e1.barrier();
        fp.rotOutSwigluRotIn(e1, .{ .buffer = g_sums, .offset = 0 }, .{ .buffer = u_sums, .offset = 0 }, g_mat, u_mat, d_mat, .{ .buffer = rot_fused, .offset = 0 }, rows, I);
        e1.end();
        cmd1.commit();
        cmd1.wait();
        try std.testing.expect(cmd1.failure() == null);
        try std.testing.expectEqualSlices(u16, rot_ref.slice(u16, rows * I), rot_fused.slice(u16, rows * I));

        // 2. mg_exl3_rms_rot_in & mg_exl3_rot_out_post_norm_rms_rot_in (add_one=true/false, n_out=0/1/4)
        const h_init = try dev.buffer(rows * D * 2, opts);
        defer h_init.deinit();
        const post_w = try dev.buffer(D * 2, opts);
        defer post_w.deinit();
        const next_w = try dev.buffer(D * 2, opts);
        defer next_w.deinit();
        const prev_sums = try dev.buffer(rows * D * 4, opts);
        defer prev_sums.deinit();
        const prev_sv = try dev.buffer(D * 2, opts);
        defer prev_sv.deinit();
        fillBf16(rng, h_init, rows * D, 1.5);
        fillBf16(rng, post_w, D, 0.4);
        fillBf16(rng, next_w, D, 0.8);
        fillF32(rng, prev_sums, rows * D, 1.8);
        fillScales(rng, prev_sv, D, signs);

        var su_bufs: [4]mtl.Buffer = undefined;
        var ref_rots: [4]mtl.Buffer = undefined;
        var fused_rots: [4]mtl.Buffer = undefined;
        var next_mats: [4]proj.Matrix = undefined;
        var fused_views: [4]proj.View = undefined;
        for (0..4) |i| {
            su_bufs[i] = try dev.buffer(D * 2, opts);
            ref_rots[i] = try dev.buffer(rows * D * 2, opts);
            fused_rots[i] = try dev.buffer(rows * D * 2, opts);
            fillScales(rng, su_bufs[i], D, signs);
            next_mats[i] = makeDummyMat(D, D, su_bufs[i], prev_sv, signs);
            fused_views[i] = .{ .buffer = fused_rots[i], .offset = 0 };
        }
        defer for (0..4) |i| {
            su_bufs[i].deinit();
            ref_rots[i].deinit();
            fused_rots[i].deinit();
        };

        const tmp_o = try dev.buffer(rows * D * 2, opts);
        defer tmp_o.deinit();
        const tmp_x = try dev.buffer(rows * D * 2, opts);
        defer tmp_x.deinit();
        const res_ref = try dev.buffer(rows * D * 2, opts);
        defer res_ref.deinit();
        const res_fused = try dev.buffer(rows * D * 2, opts);
        defer res_fused.deinit();
        const rstd_buf = try dev.buffer(rows * 4, opts);
        defer rstd_buf.deinit();

        const prev_mat = makeDummyMat(D, D, su_bufs[0], prev_sv, signs);
        const rd = proj.Rows{ .count = rows, .x_stride = D, .y_stride = D, .output = .bf16 };

        for ([_]bool{ true, false }) |add_one| {
            for ([_]usize{ 1, 4 }) |n_out| {
                const c2 = q.commandBuffer();
                const e2 = c2.compute(.concurrent);
                if (add_one) {
                    k.rmsNormGemma(e2, .{ .buf = h_init }, .{ .buf = next_w }, .{ .buf = tmp_x }, .{ .D = D, .rows = rows, .x_stride = D, .y_stride = D, .eps = 1e-6 });
                } else {
                    k.rmsNormPlain(e2, .{ .buf = h_init }, .{ .buf = next_w }, .{ .buf = tmp_x }, .{ .D = D, .rows = rows, .x_stride = D, .y_stride = D, .eps = 1e-6 });
                }
                e2.barrier();
                for (0..n_out) |i| {
                    try nax_mod.encodeRotateIn(&ex.pipes, e2, next_mats[i], .{ .buffer = tmp_x, .offset = 0 }, .{ .buffer = ref_rots[i], .offset = 0 }, rd);
                }
                e2.barrier();
                fp.postNormRstd(e2, .{ .buf = h_init }, .{ .buf = tmp_o }, .{ .buf = post_w }, .{ .buf = rstd_buf }, rows, D, false, true, 1e-5, 1e-6);
                e2.barrier();
                fp.normRotInBlk(e2, .{ .buf = h_init }, .{ .buf = next_w }, .{ .buf = rstd_buf }, next_mats[0..n_out], fused_views[0..n_out], rows, D, add_one);
                e2.end();
                c2.commit();
                c2.wait();
                try std.testing.expect(c2.failure() == null);
                for (0..n_out) |i| {
                    try std.testing.expectEqualSlices(u16, ref_rots[i].slice(u16, rows * D), fused_rots[i].slice(u16, rows * D));
                }
            }

            for ([_]usize{ 0, 1, 2, 4 }) |n_out| {
                @memcpy(res_ref.slice(u16, rows * D), h_init.slice(u16, rows * D));
                @memcpy(res_fused.slice(u16, rows * D), h_init.slice(u16, rows * D));
                const c3 = q.commandBuffer();
                const e3 = c3.compute(.concurrent);
                try nax_mod.encodeRotateOut(&ex.pipes, e3, prev_mat, .{ .buffer = prev_sums, .offset = 0 }, .{ .buffer = tmp_o, .offset = 0 }, rd);
                e3.barrier();
                k.postNormAdd(e3, .{ .buf = res_ref }, .{ .buf = tmp_o }, .{ .buf = post_w }, .{ .D = D, .rows = rows, .x_stride = D, .y_stride = D, .eps = 1e-5 });
                e3.barrier();
                if (n_out > 0) {
                    if (add_one) {
                        k.rmsNormGemma(e3, .{ .buf = res_ref }, .{ .buf = next_w }, .{ .buf = tmp_x }, .{ .D = D, .rows = rows, .x_stride = D, .y_stride = D, .eps = 1e-6 });
                    } else {
                        k.rmsNormPlain(e3, .{ .buf = res_ref }, .{ .buf = next_w }, .{ .buf = tmp_x }, .{ .D = D, .rows = rows, .x_stride = D, .y_stride = D, .eps = 1e-6 });
                    }
                    e3.barrier();
                    for (0..n_out) |i| {
                        try nax_mod.encodeRotateIn(&ex.pipes, e3, next_mats[i], .{ .buffer = tmp_x, .offset = 0 }, .{ .buffer = ref_rots[i], .offset = 0 }, rd);
                    }
                    e3.barrier();
                }
                fp.postNormRstd(e3, .{ .buf = res_fused }, .{ .buf = tmp_o }, .{ .buf = post_w }, .{ .buf = rstd_buf }, rows, D, true, n_out > 0, 1e-5, 1e-6);
                if (n_out > 0) {
                    e3.barrier();
                    fp.normRotInBlk(e3, .{ .buf = res_fused }, .{ .buf = next_w }, .{ .buf = rstd_buf }, next_mats[0..n_out], fused_views[0..n_out], rows, D, add_one);
                }
                e3.end();
                c3.commit();
                c3.wait();
                try std.testing.expect(c3.failure() == null);
                try std.testing.expectEqualSlices(u16, res_ref.slice(u16, rows * D), res_fused.slice(u16, rows * D));
                for (0..n_out) |i| {
                    try std.testing.expectEqualSlices(u16, ref_rots[i].slice(u16, rows * D), fused_rots[i].slice(u16, rows * D));
                }

                // 3. Super-fused rot_out_post_norm_rot_in (TG=1024 + inline tap) 0-ULP vs unfused path.
                const ntaps: u32 = 3;
                const tap_idx: u32 = 1;
                const tap_buf = try dev.buffer(rows * ntaps * D * 2, opts);
                defer tap_buf.deinit();
                @memset(tap_buf.slice(u16, rows * ntaps * D), 0);
                @memcpy(res_fused.slice(u16, rows * D), h_init.slice(u16, rows * D));
                const c4 = q.commandBuffer();
                const e4 = c4.compute(.concurrent);
                fp.rotOutPostNormRotIn(e4, .{ .buf = res_fused }, .{ .buffer = prev_sums, .offset = 0 }, prev_mat, .{ .buf = post_w }, .{ .buf = next_w }, .{ .buf = tap_buf }, next_mats[0..n_out], fused_views[0..n_out], rows, D, add_one, ntaps, tap_idx, 1e-5, 1e-6);
                e4.end();
                c4.commit();
                c4.wait();
                try std.testing.expect(c4.failure() == null);
                try std.testing.expectEqualSlices(u16, res_ref.slice(u16, rows * D), res_fused.slice(u16, rows * D));
                for (0..n_out) |i| {
                    try std.testing.expectEqualSlices(u16, ref_rots[i].slice(u16, rows * D), fused_rots[i].slice(u16, rows * D));
                }
                for (0..rows) |r| {
                    const got_tap = tap_buf.slice(u16, rows * ntaps * D)[(r * ntaps + tap_idx) * D ..][0..D];
                    const exp_tap = res_ref.slice(u16, rows * D)[r * D ..][0..D];
                    try std.testing.expectEqualSlices(u16, exp_tap, got_tap);
                }
            }
        }

        // 4. Vectorized mg_exl3_rot_in 0-ULP vs tf_exl3_rotate_in.
        const c5 = q.commandBuffer();
        const e5 = c5.compute(.concurrent);
        try nax_mod.encodeRotateIn(&ex.pipes, e5, next_mats[0], .{ .buffer = h_init, .offset = 0 }, .{ .buffer = ref_rots[0], .offset = 0 }, rd);
        fp.rotIn(e5, .{ .buf = h_init }, next_mats[0], .{ .buffer = fused_rots[0], .offset = 0 }, rows, D);
        e5.end();
        c5.commit();
        c5.wait();
        try std.testing.expect(c5.failure() == null);
        try std.testing.expectEqualSlices(u16, ref_rots[0].slice(u16, rows * D), fused_rots[0].slice(u16, rows * D));
    }
}

fn allocExl3(
    a: std.mem.Allocator,
    dev: mtl.Device,
    owned: *std.ArrayList(mtl.Buffer),
    rng: std.Random,
    k_dim: usize,
    n_dim: usize,
    halves: u16,
    book: mg.exl3_weights.format.Codebook,
    shared_suh: ?mtl.Buffer,
) !mg.exl3_weights.Exl3Mat {
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const fmt = mg.exl3_weights.format;
    const w = fmt.Width{ .halves = halves };
    const t_buf = try dev.buffer((k_dim / 16) * (n_dim / 16) * w.tileWords() * 2, opts);
    try owned.append(a, t_buf);
    for (t_buf.slice(i16, (k_dim / 16) * (n_dim / 16) * w.tileWords())) |*x| x.* = rng.int(i16);

    const suh_buf = if (shared_suh) |s| s else blk: {
        const b = try dev.buffer(k_dim * 2, opts);
        try owned.append(a, b);
        for (b.slice(f16, k_dim)) |*x| x.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.2);
        break :blk b;
    };
    const svh_buf = try dev.buffer(n_dim * 2, opts);
    try owned.append(a, svh_buf);
    for (svh_buf.slice(f16, n_dim)) |*x| x.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.2);

    return .{
        .mat = .{
            .trellis = .{ .buffer = t_buf, .offset = 0 },
            .suh = .{ .buffer = suh_buf, .offset = 0 },
            .svh = .{ .buffer = svh_buf, .offset = 0 },
            .k = k_dim,
            .n = n_dim,
            .width = w,
            .codebook = book,
            .suh_format = .f16,
            .svh_format = .f16,
        },
    };
}

test "Muse Glimmer fused EXL3 multi-layer forward is 0-ULP bit-identical to unfused Layer 2" {
    if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    if (!dev.tensorUnits()) return error.SkipZigTest;
    const q = dev.queue4() catch try dev.queue();
    defer q.deinit();
    const lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes);
    defer lib.deinit();
    var k = try mg.kernels.Kernels.init(dev, lib);
    defer k.deinit();
    var k_unfused = k;
    k_unfused.exl3_fuse = null;

    const a = std.testing.allocator;
    const H: u32 = 256;
    const I: u32 = 512;
    const NH: u32 = 4;
    const NKV: u32 = 2;
    const HD: u32 = 128;
    const Q: u32 = NH * HD;
    const KV: u32 = NKV * HD;
    const V: u32 = 64;
    const V_PAD: u32 = 128;

    var cfg = mg.config.Config{
        .layers = 2,
        .hidden = H,
        .intermediate = I,
        .n_heads = NH,
        .n_kv = NKV,
        .head_dim = HD,
        .vocab = V,
        .max_pos = 32,
        .sliding_window = 8,
        .rms_norm_eps = 1e-6,
        .post_norm_eps = 1e-5,
        .qk_scale_factor = 3.87,
        .output_multiplier = 0.2,
        .final_logit_softcapping = 20.0,
        .full_count = 1,
        .sliding_count = 1,
    };
    cfg.is_full[1] = true;
    cfg.layer_kv_idx[0] = 0;
    cfg.layer_kv_idx[1] = 0;
    cfg.rope_theta[0] = 500000.0;
    cfg.rope_theta[1] = 0.0;

    var owned: std.ArrayList(mtl.Buffer) = .empty;
    defer {
        for (owned.items) |b| b.deinit();
        owned.deinit(a);
    }
    var prng = std.Random.DefaultPrng.init(0xA11_F05E);
    const rng = prng.random();

    const makeBf = struct {
        fn go(alloc: std.mem.Allocator, d: mtl.Device, list: *std.ArrayList(mtl.Buffer), r: std.Random, count: usize, s: f32) !mg.store.Ref {
            const b = try d.buffer(count * 2, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
            try list.append(alloc, b);
            fillBf16(r, b, count, s);
            return .{ .buf = b, .off = 0 };
        }
    }.go;

    const layers = try a.alloc(mg.weights.Layer, 2);
    var model = mg.weights.Model{
        .a = a,
        .c = cfg,
        .embed = try makeBf(a, dev, &owned, rng, V * H, 0.5),
        .final_norm = try makeBf(a, dev, &owned, rng, H, 1.0),
        .lm_head = .{ .exl3 = try allocExl3(a, dev, &owned, rng, H, V_PAD, 12, .mul1, null) },
        .layers = layers,
        .has_exl3 = true,
    };
    defer model.deinit();
    const lm_bf16 = try makeBf(a, dev, &owned, rng, V * H, 0.1);

    for (layers, 0..) |*lay, li| {
        const sh_qkvg = (li == 0);
        const sh_gu = (li == 1);
        const q_em = try allocExl3(a, dev, &owned, rng, H, Q, 8, .mcg, null);
        const q_suh: ?mtl.Buffer = if (sh_qkvg) q_em.mat.suh.buffer else null;
        const g_em = try allocExl3(a, dev, &owned, rng, H, I, 7, .mul1, null);
        const g_suh: ?mtl.Buffer = if (sh_gu) g_em.mat.suh.buffer else null;
        lay.* = .{
            .input_norm = try makeBf(a, dev, &owned, rng, H, 0.2),
            .q_proj = .{ .exl3 = q_em },
            .k_proj = .{ .exl3 = try allocExl3(a, dev, &owned, rng, H, KV, 8, .mcg, q_suh) },
            .v_proj = .{ .exl3 = try allocExl3(a, dev, &owned, rng, H, KV, 8, .mcg, q_suh) },
            .gate_proj = .{ .exl3 = try allocExl3(a, dev, &owned, rng, H, Q, 8, .mcg, q_suh) },
            .o_proj = .{ .exl3 = try allocExl3(a, dev, &owned, rng, Q, H, 8, .mul1, null) },
            .post_attn_norm = try makeBf(a, dev, &owned, rng, H, 0.2),
            .pre_ffn_norm = try makeBf(a, dev, &owned, rng, H, 0.2),
            .mlp_gate = .{ .exl3 = g_em },
            .mlp_up = .{ .exl3 = try allocExl3(a, dev, &owned, rng, H, I, 8, .mul1, g_suh) },
            .mlp_down = .{ .exl3 = try allocExl3(a, dev, &owned, rng, I, H, 8, .mcg, null) },
            .post_ffn_norm = try makeBf(a, dev, &owned, rng, H, 0.2),
            .shared_qkvg_suh = sh_qkvg,
            .shared_gu_suh = sh_gu,
        };
    }

    const mats = try model.collectExl3(a);
    defer a.free(mats);
    var ex = try mg.exl3.Gpu.initForModel(a, dev, q, mats);
    defer ex.deinit();
    try std.testing.expect(mg.exl3_fuse.canUseFused(&model, &ex, 4));

    const lm_exl3 = model.lm_head;
    for ([_]bool{ true, false }) |use_exl3_lmh| {
        model.lm_head = if (use_exl3_lmh) lm_exl3 else .{ .bf16 = lm_bf16 };
        const lstride = model.lmHeadStride();
        for ([_][2]u32{ .{ 1, 1 }, .{ 4, 4 }, .{ 4, 2 } }) |rl| {
            const rows = rl[0];
            const lrows = rl[1];
            var st_a = try mg.state.State.init(a, dev, cfg, .{ .slots = 1, .max_ctx = 16, .ring_size = 16 });
            defer st_a.deinit();
            var st_b = try mg.state.State.init(a, dev, cfg, .{ .slots = 1, .max_ctx = 16, .ring_size = 16 });
            defer st_b.deinit();
            var sc_a = try mg.round.Scratch.initWithStride(dev, &cfg, rows, lstride);
            defer sc_a.deinit();
            var sc_b = try mg.round.Scratch.initWithStride(dev, &cfg, rows, lstride);
            defer sc_b.deinit();
            sc_a.rows = rows;
            sc_b.rows = rows;
            sc_a.single_slot = true;
            sc_b.single_slot = true;
            for (0..rows) |r| {
                const id: u32 = @intCast((r * 13 + 5) % V);
                sc_a.ids.slice(u32, rows)[r] = id;
                sc_b.ids.slice(u32, rows)[r] = id;
                sc_a.mrows.slice(mg.kernels.RowMeta, rows)[r] = .{ .slot = 0, .pos = @intCast(r) };
                sc_b.mrows.slice(mg.kernels.RowMeta, rows)[r] = .{ .slot = 0, .pos = @intCast(r) };
            }

            const c_u = q.commandBuffer();
            const e_u = c_u.compute(.concurrent);
            mg.forward.encode(&model, &k_unfused, &st_a, &sc_a, e_u, .{ .logits_rows = lrows, .exl3_gpu = &ex });
            e_u.end();
            c_u.commit();
            c_u.wait();
            try std.testing.expect(c_u.failure() == null);

            const c_f = q.commandBuffer();
            const e_f = c_f.compute(.concurrent);
            mg.forward.encode(&model, &k, &st_b, &sc_b, e_f, .{ .logits_rows = lrows, .exl3_gpu = &ex });
            e_f.end();
            c_f.commit();
            c_f.wait();
            try std.testing.expect(c_f.failure() == null);

            try std.testing.expectEqualSlices(u16, sc_a.h.slice(u16, rows * H), sc_b.h.slice(u16, rows * H));
            try std.testing.expectEqualSlices(u32, sc_a.tokens.slice(u32, lrows), sc_b.tokens.slice(u32, lrows));
            for (0..lrows) |r| {
                const a_row = sc_a.logits.slice(u32, lrows * lstride)[r * lstride ..][0..V];
                const b_row = sc_b.logits.slice(u32, lrows * lstride)[r * lstride ..][0..V];
                try std.testing.expectEqualSlices(u32, a_row, b_row);
            }
        }
    }
    model.lm_head = lm_exl3;
}

test "Muse Glimmer 1-pass tree attn and fused reduce_rot_in are 0-ULP vs unfused split+reduce+rot_in" {
    if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const q = dev.queue4() catch try dev.queue();
    defer q.deinit();
    const lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes);
    defer lib.deinit();
    var k = try mg.kernels.Kernels.init(dev, lib);
    defer k.deinit();
    const fp = if (k.exl3_fuse) |*p| p else return error.MissingFusedPipelines;
    var ex = try mg.exl3.Gpu.init(std.testing.allocator, dev);
    defer ex.deinit();

    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const rows: u32 = 6;
    const nh: u32 = 4;
    const nkv: u32 = 1;
    const hd: u32 = 128;
    const q_dim: u32 = nh * hd;
    const ring: u32 = 32;
    const base_pos: u32 = 24;
    var prng = std.Random.DefaultPrng.init(0x7EE_A77A);
    const rng = prng.random();
    const sizes = [_]usize{ rows * q_dim * 2, rows * q_dim * 2, ring * nkv * hd * 2, ring * nkv * hd * 2, rows * @sizeOf(mg.dflash2_tree.TreeRowMeta), rows * q_dim * 2, rows * nh * 16 * hd * 4, rows * nh * 16 * 4, rows * nh * 16 * 4, rows * q_dim * 2, rows * q_dim * 2, rows * q_dim * 2, q_dim * 2 };
    var bufs: [sizes.len]mtl.Buffer = undefined;
    var built: usize = 0;
    defer for (0..built) |i| bufs[i].deinit();
    for (sizes, 0..) |sz, i| {
        bufs[i] = try dev.buffer(sz, opts);
        built = i + 1;
    }
    const q_b, const g_b, const kc_b, const vc_b, const tm_b, const attn_o, const part_o, const part_m, const part_l, const rot_ref, const rot_1p, const rot_g4, const su_b = bufs;
    fillBf16(rng, q_b, rows * q_dim, 0.5);
    fillBf16(rng, g_b, rows * q_dim, 0.5);
    fillBf16(rng, kc_b, ring * nkv * hd, 0.5);
    fillBf16(rng, vc_b, ring * nkv * hd, 0.5);
    @memcpy(tm_b.slice(mg.dflash2_tree.TreeRowMeta, rows), &[_]mg.dflash2_tree.TreeRowMeta{
        .{ .slot = 0, .rope_pos = 24, .cache_pos = 24, .anc_mask = 0b000001 }, .{ .slot = 0, .rope_pos = 25, .cache_pos = 25, .anc_mask = 0b000011 },
        .{ .slot = 0, .rope_pos = 25, .cache_pos = 26, .anc_mask = 0b000101 }, .{ .slot = 0, .rope_pos = 26, .cache_pos = 27, .anc_mask = 0b001101 },
        .{ .slot = 0, .rope_pos = 26, .cache_pos = 28, .anc_mask = 0b010101 }, .{ .slot = 0, .rope_pos = 27, .cache_pos = 29, .anc_mask = 0b110101 },
    });

    for ([_]bool{ false, true }) |signs| {
        fillScales(rng, su_b, q_dim, signs);
        const o_mat = makeDummyMat(q_dim, q_dim, su_b, su_b, signs);
        for ([_]bool{ false, true }) |is_full| {
            const splits: u32 = if (is_full) 16 else 4;
            const ta = mg.kernels.TreeAttnArgs{ .rows = rows, .n_heads = nh, .n_kv = nkv, .head_dim = hd, .kv_stride_slot = ring, .ring_mask = if (is_full) 0 else (ring - 1), .window = if (is_full) 0 else 16, .splits = splits, .sm_scale = 1.0 / @sqrt(128.0), .base_pos = base_pos };
            const cmd = q.commandBuffer();
            const e = cmd.compute(.concurrent);
            k.treeAttnDecode(e, .{ .buf = q_b }, .{ .buf = kc_b }, .{ .buf = vc_b }, .{ .buf = tm_b }, .{ .buf = g_b }, .{ .buf = attn_o }, .{ .buf = part_o }, .{ .buf = part_m }, .{ .buf = part_l }, ta);
            e.barrier();
            try nax_mod.encodeRotateIn(&ex.pipes, e, o_mat, .{ .buffer = attn_o, .offset = 0 }, .{ .buffer = rot_ref, .offset = 0 }, .{ .count = rows, .x_stride = q_dim, .y_stride = q_dim, .output = .bf16 });
            e.barrier();
            fp.treeAttn1PassRotIn(e, .{ .buf = q_b }, .{ .buf = kc_b }, .{ .buf = vc_b }, .{ .buf = tm_b }, .{ .buf = g_b }, o_mat, .{ .buffer = rot_1p, .offset = 0 }, ta, is_full, if (is_full) (base_pos + 1) else @min(base_pos + 1, ta.window));
            e.barrier();
            fp.treeAttnSplitGqa4(e, .{ .buf = q_b }, .{ .buf = kc_b }, .{ .buf = vc_b }, .{ .buf = tm_b }, .{ .buf = part_o }, .{ .buf = part_m }, .{ .buf = part_l }, ta);
            e.barrier();
            fp.attnReduceRotIn(e, .{ .buf = part_o }, .{ .buf = part_m }, .{ .buf = part_l }, .{ .buf = g_b }, o_mat, .{ .buffer = rot_g4, .offset = 0 }, rows, nh, splits);
            e.end();
            cmd.commit();
            cmd.wait();
            try std.testing.expect(cmd.failure() == null);
            try std.testing.expectEqualSlices(u16, rot_ref.slice(u16, rows * q_dim), rot_1p.slice(u16, rows * q_dim));
            try std.testing.expectEqualSlices(u16, rot_ref.slice(u16, rows * q_dim), rot_g4.slice(u16, rows * q_dim));
        }
    }
}
