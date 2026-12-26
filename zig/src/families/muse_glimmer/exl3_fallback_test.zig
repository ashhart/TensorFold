//! Live Metal verification of !has_nax fallback and chunked fused EXL3 prefill.
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");
const metallib_mod = @import("muse_glimmer_metallib");

const f32ToBf16 = mg.exl3_weights.f32ToBf16;

fn bf16ToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

fn fillBf16(rng: std.Random, buf: mtl.Buffer, count: usize, scale: f32) void {
    for (buf.slice(u16, count)) |*v| v.* = f32ToBf16((rng.float(f32) * 2.0 - 1.0) * scale);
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
    const t_words = (k_dim / 16) * (n_dim / 16) * w.tileWords();
    const t_buf = try dev.buffer(t_words * 2, opts);
    try owned.append(a, t_buf);
    for (t_buf.slice(i16, t_words)) |*x| x.* = rng.int(i16);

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

fn makeBf(a: std.mem.Allocator, dev: mtl.Device, list: *std.ArrayList(mtl.Buffer), r: std.Random, count: usize, s: f32) !mg.store.Ref {
    const b = try dev.buffer(count * 2, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    try list.append(a, b);
    fillBf16(r, b, count, s);
    return .{ .buf = b, .off = 0 };
}

fn cloneModel(a: std.mem.Allocator, src: *const mg.weights.Model) !mg.weights.Model {
    const layers = try a.alloc(mg.weights.Layer, src.layers.len);
    @memcpy(layers, src.layers);
    var dst = src.*;
    dst.layers = layers;
    return dst;
}

fn makeSynthExl3Model(
    a: std.mem.Allocator,
    dev: mtl.Device,
    owned: *std.ArrayList(mtl.Buffer),
    seed: u64,
) !struct { model: mg.weights.Model, lm_bf16: mg.store.Ref } {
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
        .max_pos = 640,
        .sliding_window = 64,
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

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const layers = try a.alloc(mg.weights.Layer, 2);
    errdefer a.free(layers);
    for (layers, 0..) |*lay, li| {
        const sh_qkvg = (li == 0);
        const sh_gu = (li == 1);
        const q_em = try allocExl3(a, dev, owned, rng, H, Q, 6, .mcg, null);
        const q_suh: ?mtl.Buffer = if (sh_qkvg) q_em.mat.suh.buffer else null;
        const g_em = try allocExl3(a, dev, owned, rng, H, I, 7, .mul1, null);
        const g_suh: ?mtl.Buffer = if (sh_gu) g_em.mat.suh.buffer else null;
        lay.* = .{
            .input_norm = try makeBf(a, dev, owned, rng, H, 0.2),
            .q_proj = .{ .exl3 = q_em },
            .k_proj = .{ .exl3 = try allocExl3(a, dev, owned, rng, H, KV, 8, .mcg, q_suh) },
            .v_proj = .{ .exl3 = try allocExl3(a, dev, owned, rng, H, KV, 10, .mul1, q_suh) },
            .gate_proj = .{ .exl3 = try allocExl3(a, dev, owned, rng, H, Q, 8, .mcg, q_suh) },
            .o_proj = .{ .exl3 = try allocExl3(a, dev, owned, rng, Q, H, 10, .mul1, null) },
            .post_attn_norm = try makeBf(a, dev, owned, rng, H, 0.2),
            .pre_ffn_norm = try makeBf(a, dev, owned, rng, H, 0.2),
            .mlp_gate = .{ .exl3 = g_em },
            .mlp_up = .{ .exl3 = try allocExl3(a, dev, owned, rng, H, I, 8, .mul1, g_suh) },
            .mlp_down = .{ .exl3 = try allocExl3(a, dev, owned, rng, I, H, 12, .mcg, null) },
            .post_ffn_norm = try makeBf(a, dev, owned, rng, H, 0.2),
            .shared_qkvg_suh = sh_qkvg,
            .shared_gu_suh = sh_gu,
        };
    }

    const model = mg.weights.Model{
        .a = a,
        .c = cfg,
        .embed = try makeBf(a, dev, owned, rng, V * H, 0.5),
        .final_norm = try makeBf(a, dev, owned, rng, H, 1.0),
        .lm_head = .{ .exl3 = try allocExl3(a, dev, owned, rng, H, V_PAD, 12, .mul1, null) },
        .layers = layers,
        .has_exl3 = true,
    };
    const lm_bf16 = try makeBf(a, dev, owned, rng, V * H, 0.1);
    return .{ .model = model, .lm_bf16 = lm_bf16 };
}

test "Muse Glimmer !has_nax Metal 3.2 EXL3 fallback matches Metal 4 NAX forward path" {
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

    const a = std.testing.allocator;
    var owned: std.ArrayList(mtl.Buffer) = .empty;
    defer {
        for (owned.items) |b| b.deinit();
        owned.deinit(a);
    }

    const built = try makeSynthExl3Model(a, dev, &owned, 0x32_FA11_BAC4);
    var m_fb = built.model;
    defer m_fb.deinit();
    var m_nax = try cloneModel(a, &m_fb);
    defer m_nax.deinit();

    // Metal 3.2 fallback dispatcher: explicitly disable NAX (ex_fb.nax == null) and leave trellis un-repacked.
    var ex_fb = try mg.exl3.Gpu.init(a, dev);
    defer ex_fb.deinit();
    if (ex_fb.nax) |*np| {
        np.deinit();
        ex_fb.nax = null;
    }
    try std.testing.expect(!mg.exl3_fuse.canUseFused(&m_fb, &ex_fb, 4));

    // Metal 4 NAX reference dispatcher on cloned model.
    const mats = try m_nax.collectExl3(a);
    defer a.free(mats);
    var ex_nax = try mg.exl3.Gpu.initForModel(a, dev, q, mats);
    defer ex_nax.deinit();

    const cfg = m_fb.c;
    const H = cfg.hidden;
    const V = cfg.vocab;
    const lm_fb_exl3 = m_fb.lm_head;
    const lm_nax_exl3 = m_nax.lm_head;

    for ([_]bool{ true, false }) |use_exl3_lmh| {
        m_fb.lm_head = if (use_exl3_lmh) lm_fb_exl3 else .{ .bf16 = built.lm_bf16 };
        m_nax.lm_head = if (use_exl3_lmh) lm_nax_exl3 else .{ .bf16 = built.lm_bf16 };
        const lstride = m_fb.lmHeadStride();

        for ([_][2]u32{ .{ 1, 1 }, .{ 4, 4 }, .{ 4, 2 } }) |rl| {
            const rows = rl[0];
            const lrows = rl[1];
            var st_fb = try mg.state.State.init(a, dev, cfg, .{ .slots = 1, .max_ctx = 16, .ring_size = 16 });
            defer st_fb.deinit();
            var st_nax = try mg.state.State.init(a, dev, cfg, .{ .slots = 1, .max_ctx = 16, .ring_size = 16 });
            defer st_nax.deinit();
            var sc_fb = try mg.round.Scratch.initWithStride(dev, &cfg, rows, lstride);
            defer sc_fb.deinit();
            var sc_nax = try mg.round.Scratch.initWithStride(dev, &cfg, rows, lstride);
            defer sc_nax.deinit();
            sc_fb.rows = rows;
            sc_nax.rows = rows;
            sc_fb.single_slot = true;
            sc_nax.single_slot = true;
            for (0..rows) |r| {
                const id: u32 = @intCast((r * 11 + 3) % V);
                sc_fb.ids.slice(u32, rows)[r] = id;
                sc_nax.ids.slice(u32, rows)[r] = id;
                sc_fb.mrows.slice(mg.kernels.RowMeta, rows)[r] = .{ .slot = 0, .pos = @intCast(r) };
                sc_nax.mrows.slice(mg.kernels.RowMeta, rows)[r] = .{ .slot = 0, .pos = @intCast(r) };
            }

            const c0 = q.commandBuffer();
            const e0 = c0.compute(.concurrent);
            mg.forward.encode(&m_fb, &k, &st_fb, &sc_fb, e0, .{ .logits_rows = lrows, .exl3_gpu = &ex_fb });
            e0.end();
            c0.commit();
            c0.wait();
            try std.testing.expect(c0.failure() == null);

            if (ex_nax.nax == null) continue;
            const c1 = q.commandBuffer();
            const e1 = c1.compute(.concurrent);
            mg.forward.encode(&m_nax, &k, &st_nax, &sc_nax, e1, .{ .logits_rows = lrows, .exl3_gpu = &ex_nax });
            e1.end();
            c1.commit();
            c1.wait();
            try std.testing.expect(c1.failure() == null);

            // Check hidden parity (f64 cosine & max abs diff) and logit / argmax parity.
            const h_fb = sc_fb.h.slice(u16, rows * H);
            const h_nx = sc_nax.h.slice(u16, rows * H);
            var h_max: f64 = 0.0;
            var dot: f64 = 0.0;
            var na: f64 = 0.0;
            var nb: f64 = 0.0;
            for (h_fb, h_nx) |u, v| {
                const fu: f64 = bf16ToF32(u);
                const fv: f64 = bf16ToF32(v);
                h_max = @max(h_max, @abs(fu - fv));
                dot += fu * fv;
                na += fu * fu;
                nb += fv * fv;
            }
            const h_cos = dot / (@sqrt(na) * @sqrt(nb));
            try std.testing.expect(h_cos > 0.9999);
            try std.testing.expect(h_max < 0.08);

            var log_max: f64 = 0.0;
            for (0..lrows) |r| {
                const a_row = sc_fb.logits.slice(f32, lrows * lstride)[r * lstride ..][0..V];
                const b_row = sc_nax.logits.slice(f32, lrows * lstride)[r * lstride ..][0..V];
                for (a_row, b_row) |x, y| {
                    try std.testing.expect(std.math.isFinite(x));
                    log_max = @max(log_max, @abs(@as(f64, x) - @as(f64, y)));
                }
            }
            try std.testing.expect(log_max < 0.05);
            try std.testing.expectEqualSlices(u32, sc_nax.tokens.slice(u32, lrows), sc_fb.tokens.slice(u32, lrows));
        }
    }
    m_fb.lm_head = lm_fb_exl3;
    m_nax.lm_head = lm_nax_exl3;
}

test "Muse Glimmer chunked fused EXL3 prefill is 0-ULP bit-identical to unfused path" {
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
    var owned: std.ArrayList(mtl.Buffer) = .empty;
    defer {
        for (owned.items) |b| b.deinit();
        owned.deinit(a);
    }
    const built = try makeSynthExl3Model(a, dev, &owned, 0xC404_5EED);
    var model = built.model;
    defer model.deinit();

    const mats = try model.collectExl3(a);
    defer a.free(mats);
    var ex = try mg.exl3.Gpu.initForModel(a, dev, q, mats);
    defer ex.deinit();

    // Exercise chunked fused prefill at 128, 160 (128+32), 260 (128+128+4), and 520 (512+8 > base_max).
    const orig_scratch = ex.scratch;
    defer ex.scratch = orig_scratch;
    const lm_exl3 = model.lm_head;
    defer model.lm_head = lm_exl3;
    const cases = [_][3]u32{ .{ 1024 * 1024, 128, 4 }, .{ 1075 * 1024, 160, 4 }, .{ 1075 * 1024, 260, 2 }, .{ 4_400_000, 520, 2 } };
    const pos0: u32 = 37;
    // Strict byte equality on hidden state, KV caches, logits, and tokens for NoPE and RoPE (nonzero theta & pos).
    for ([_]f32{ 0.0, 500000.0 }) |theta0| {
        model.c.rope_theta[0] = theta0;
        const cfg = model.c;
        for ([_]bool{ true, false }) |use_exl3_lmh| {
            model.lm_head = if (use_exl3_lmh) lm_exl3 else .{ .bf16 = built.lm_bf16 };
            const lstride = model.lmHeadStride();
            for (cases) |rl| {
                const sc_buf = try dev.buffer(rl[0], mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
                defer sc_buf.deinit();
                ex.scratch = sc_buf;
                const rows = rl[1];
                const lrows = rl[2];
                try std.testing.expect(mg.exl3_fuse.prefill_fuse.needsChunk(&model, rl[0], rows, mg.exl3_fuse.unchunkedPeakBytes(cfg, rows)));
                try std.testing.expect(mg.exl3_fuse.canUseFused(&model, &ex, rows));

                var st_u = try mg.state.State.init(a, dev, cfg, .{ .slots = 1, .max_ctx = 640, .ring_size = 1024 });
                defer st_u.deinit();
                var st_f = try mg.state.State.init(a, dev, cfg, .{ .slots = 1, .max_ctx = 640, .ring_size = 1024 });
                defer st_f.deinit();
                const full_b = st_u.full_k[0].length();
                const slide_b = st_u.slide_k[0].length();
                for ([_]mtl.Buffer{ st_u.full_k[0], st_u.full_v[0], st_f.full_k[0], st_f.full_v[0] }) |b| @memset(b.contents()[0..full_b], 0);
                for ([_]mtl.Buffer{ st_u.slide_k[0], st_u.slide_v[0], st_f.slide_k[0], st_f.slide_v[0] }) |b| @memset(b.contents()[0..slide_b], 0);
                var sc_u = try mg.round.Scratch.initWithStride(dev, &cfg, rows, lstride);
                defer sc_u.deinit();
                var sc_f = try mg.round.Scratch.initWithStride(dev, &cfg, rows, lstride);
                defer sc_f.deinit();
                sc_u.rows = rows;
                sc_f.rows = rows;
                sc_u.single_slot = true;
                sc_f.single_slot = true;
                for (0..rows) |r| {
                    const id: u32 = @intCast((r * 7 + 1) % cfg.vocab);
                    sc_u.ids.slice(u32, rows)[r] = id;
                    sc_f.ids.slice(u32, rows)[r] = id;
                    sc_u.mrows.slice(mg.kernels.RowMeta, rows)[r] = .{ .slot = 0, .pos = pos0 + @as(u32, @intCast(r)) };
                    sc_f.mrows.slice(mg.kernels.RowMeta, rows)[r] = .{ .slot = 0, .pos = pos0 + @as(u32, @intCast(r)) };
                }

                const c_u = q.commandBuffer();
                const e_u = c_u.compute(.concurrent);
                mg.forward.encode(&model, &k_unfused, &st_u, &sc_u, e_u, .{ .logits_rows = lrows, .exl3_gpu = &ex });
                e_u.end();
                c_u.commit();
                c_u.wait();
                try std.testing.expect(c_u.failure() == null);

                const c_f = q.commandBuffer();
                const e_f = c_f.compute(.concurrent);
                mg.forward.encode(&model, &k, &st_f, &sc_f, e_f, .{ .logits_rows = lrows, .exl3_gpu = &ex });
                e_f.end();
                c_f.commit();
                c_f.wait();
                try std.testing.expect(c_f.failure() == null);

                try std.testing.expectEqualSlices(u32, sc_u.tokens.slice(u32, lrows), sc_f.tokens.slice(u32, lrows));
                try std.testing.expectEqualSlices(u8, sc_u.h.contents()[0 .. rows * cfg.hidden * 2], sc_f.h.contents()[0 .. rows * cfg.hidden * 2]);
                try std.testing.expectEqualSlices(u8, st_u.slide_k[0].contents()[0..slide_b], st_f.slide_k[0].contents()[0..slide_b]);
                try std.testing.expectEqualSlices(u8, st_u.slide_v[0].contents()[0..slide_b], st_f.slide_v[0].contents()[0..slide_b]);
                try std.testing.expectEqualSlices(u8, st_u.full_k[0].contents()[0..full_b], st_f.full_k[0].contents()[0..full_b]);
                try std.testing.expectEqualSlices(u8, st_u.full_v[0].contents()[0..full_b], st_f.full_v[0].contents()[0..full_b]);
                for (0..lrows) |r| {
                    const row_off = r * lstride * 4;
                    try std.testing.expectEqualSlices(u8, sc_u.logits.contents()[row_off..][0 .. cfg.vocab * 4], sc_f.logits.contents()[row_off..][0 .. cfg.vocab * 4]);
                }
            }
        }
    }
}

fn makeSynthBf16Model(a: std.mem.Allocator, dev: mtl.Device, owned: *std.ArrayList(mtl.Buffer), seed: u64, last_sliding: bool) !mg.weights.Model {
    const H: u32 = 256;
    const I: u32 = 512;
    const Q: u32 = 16 * 128;
    const KV: u32 = 128;
    const V: u32 = 64;
    var cfg = mg.config.Config{ .layers = 2, .hidden = H, .intermediate = I, .n_heads = 16, .n_kv = 1, .head_dim = 128, .vocab = V, .max_pos = 640, .sliding_window = 64, .rms_norm_eps = 1e-6, .post_norm_eps = 1e-5, .qk_scale_factor = 3.87, .output_multiplier = 0.2, .final_logit_softcapping = 20.0, .full_count = 1, .sliding_count = 1 };
    cfg.is_full[0] = last_sliding;
    cfg.is_full[1] = !last_sliding;
    cfg.layer_kv_idx[0] = 0;
    cfg.layer_kv_idx[1] = 0;
    cfg.rope_theta[0] = if (last_sliding) 0.0 else 500000.0;
    cfg.rope_theta[1] = if (last_sliding) 500000.0 else 0.0;

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const layers = try a.alloc(mg.weights.Layer, 2);
    errdefer a.free(layers);
    for (layers) |*lay| lay.* = .{
        .input_norm = try makeBf(a, dev, owned, rng, H, 0.2),
        .q_proj = .{ .bf16 = try makeBf(a, dev, owned, rng, Q * H, 0.08) },
        .k_proj = .{ .bf16 = try makeBf(a, dev, owned, rng, KV * H, 0.08) },
        .v_proj = .{ .bf16 = try makeBf(a, dev, owned, rng, KV * H, 0.08) },
        .gate_proj = .{ .bf16 = try makeBf(a, dev, owned, rng, Q * H, 0.08) },
        .o_proj = .{ .bf16 = try makeBf(a, dev, owned, rng, H * Q, 0.08) },
        .post_attn_norm = try makeBf(a, dev, owned, rng, H, 0.2),
        .pre_ffn_norm = try makeBf(a, dev, owned, rng, H, 0.2),
        .mlp_gate = .{ .bf16 = try makeBf(a, dev, owned, rng, I * H, 0.08) },
        .mlp_up = .{ .bf16 = try makeBf(a, dev, owned, rng, I * H, 0.08) },
        .mlp_down = .{ .bf16 = try makeBf(a, dev, owned, rng, H * I, 0.08) },
        .post_ffn_norm = try makeBf(a, dev, owned, rng, H, 0.2),
    };
    return .{ .a = a, .c = cfg, .embed = try makeBf(a, dev, owned, rng, V * H, 0.5), .final_norm = try makeBf(a, dev, owned, rng, H, 1.0), .lm_head = .{ .bf16 = try makeBf(a, dev, owned, rng, V * H, 0.1) }, .layers = layers };
}

fn checkPrefillTailExact(a: std.mem.Allocator, dev: mtl.Device, q: mtl.Queue, model: *const mg.weights.Model, k_ref: *const mg.kernels.Kernels, k_test: *const mg.kernels.Kernels, ex: ?*const mg.exl3.Gpu, steps: []const [3]u32) !void {
    const cfg = model.c;
    const lstride = model.lmHeadStride();
    var st_ref = try mg.state.State.init(a, dev, cfg, .{ .slots = 1, .max_ctx = 640, .ring_size = 512 });
    defer st_ref.deinit();
    var st_t = try mg.state.State.init(a, dev, cfg, .{ .slots = 1, .max_ctx = 640, .ring_size = 512 });
    defer st_t.deinit();
    for ([_]*const mg.state.State{ &st_ref, &st_t }) |st| {
        for ([_][]const mtl.Buffer{ st.full_k, st.full_v, st.slide_k, st.slide_v }) |list| for (list) |b| @memset(b.contents()[0..b.length()], 0);
    }
    var sc_ref = try mg.round.Scratch.initWithStride(dev, &cfg, 128, lstride);
    defer sc_ref.deinit();
    var sc_t = try mg.round.Scratch.initWithStride(dev, &cfg, 128, lstride);
    defer sc_t.deinit();

    for (steps) |step| {
        const p0 = step[0];
        const n = step[1];
        const lr = step[2];
        for ([_]*mg.round.Scratch{ &sc_ref, &sc_t }) |sc| {
            sc.rows = n;
            sc.single_slot = true;
            sc.seg_count = 1;
            sc.segs[0] = .{ .slot = 0, .rows = n };
            for (0..n) |r| {
                sc.ids.slice(u32, n)[r] = @intCast(((@as(usize, p0) + r) * 7 + 1) % cfg.vocab);
                sc.mrows.slice(mg.kernels.RowMeta, n)[r] = .{ .slot = 0, .pos = p0 + @as(u32, @intCast(r)) };
            }
        }
        // Unsliced reference runs full final layer (lrows=n) on every chunk.
        const ref_lr: u32 = n;
        const Run = struct { kr: *const mg.kernels.Kernels, st: *const mg.state.State, sc: *const mg.round.Scratch, lr: u32 };
        for ([_]Run{ .{ .kr = k_ref, .st = &st_ref, .sc = &sc_ref, .lr = ref_lr }, .{ .kr = k_test, .st = &st_t, .sc = &sc_t, .lr = lr } }) |run| {
            const cb = q.commandBuffer();
            const enc = cb.compute(.concurrent);
            mg.forward.encode(model, run.kr, run.st, run.sc, enc, .{ .logits_rows = run.lr, .exl3_gpu = ex });
            enc.end();
            cb.commit();
            cb.wait();
            try std.testing.expect(cb.failure() == null);
        }
        if (lr > 0) {
            try std.testing.expect(std.mem.eql(u8, sc_ref.h.contents()[0 .. @as(usize, n) * cfg.hidden * 2], sc_t.h.contents()[0 .. @as(usize, n) * cfg.hidden * 2]));
            // When ref ran lrows=n > lr, project ref's unsliced tail row with lrows=lr LM head for 0-ULP FP32 logits.
            if (ref_lr != lr) {
                const cb = q.commandBuffer();
                const enc = cb.compute(.concurrent);
                const h_tail = sc_ref.ref("h").at(@as(usize, n - lr) * cfg.hidden * 2);
                k_ref.rmsNormPlain(enc, h_tail, model.final_norm, sc_ref.ref("x"), .{ .D = cfg.hidden, .rows = lr, .x_stride = cfg.hidden, .y_stride = cfg.hidden, .eps = cfg.rms_norm_eps });
                enc.barrier();
                if (ex) |eg| {
                    eg.encodeLinear(k_ref, enc, sc_ref.ref("x"), model.lm_head, sc_ref.ref("logits"), true, .{ .K = cfg.hidden, .N = lstride, .rows = lr, .x_stride = cfg.hidden, .y_stride = lstride });
                } else {
                    k_ref.dense(enc, sc_ref.ref("x"), model.lm_head.bf16, sc_ref.ref("logits"), true, .{ .K = cfg.hidden, .N = lstride, .rows = lr, .x_stride = cfg.hidden, .y_stride = lstride });
                }
                enc.barrier();
                k_ref.softcapArgmax(enc, sc_ref.ref("logits"), sc_ref.ref("tokens"), .{ .vocab = cfg.vocab, .rows = lr, .out_mult = cfg.output_multiplier, .softcap = cfg.final_logit_softcapping });
                enc.end();
                cb.commit();
                cb.wait();
                try std.testing.expect(cb.failure() == null);
            }
            try std.testing.expectEqualSlices(u32, sc_ref.tokens.slice(u32, lr), sc_t.tokens.slice(u32, lr));
            for (0..lr) |r| {
                const off = r * lstride * 4;
                try std.testing.expect(std.mem.eql(u8, sc_ref.logits.contents()[off..][0 .. cfg.vocab * 4], sc_t.logits.contents()[off..][0 .. cfg.vocab * 4]));
            }
        }
    }
    for ([_][2][]const mtl.Buffer{ .{ st_ref.full_k, st_t.full_k }, .{ st_ref.full_v, st_t.full_v }, .{ st_ref.slide_k, st_t.slide_k }, .{ st_ref.slide_v, st_t.slide_v } }) |pair| {
        for (pair[0], pair[1]) |b0, b1| try std.testing.expect(std.mem.eql(u8, b0.contents()[0..b0.length()], b1.contents()[0..b1.length()]));
    }
}

test "Muse Glimmer non-final prefill skip is 0-ULP FP32-logits and KV bit-exact on EXL3, BF16, and sliding tail" {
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
    var owned: std.ArrayList(mtl.Buffer) = .empty;
    defer {
        for (owned.items) |b| b.deinit();
        owned.deinit(a);
    }

    // Test A (EXL3): rows=128 (SK=1 prefill_seq) single-chunk [lrows=1] + multi-chunk 128[0]+128[1]+1[1].
    {
        const built = try makeSynthExl3Model(a, dev, &owned, 0xA118_2001);
        var model = built.model;
        defer model.deinit();
        const mats = try model.collectExl3(a);
        defer a.free(mats);
        var ex = try mg.exl3.Gpu.initForModel(a, dev, q, mats);
        defer ex.deinit();
        const orig_sc = ex.scratch;
        defer ex.scratch = orig_sc;
        const sc_buf = try dev.buffer(1024 * 1024, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        defer sc_buf.deinit();
        ex.scratch = sc_buf;
        try std.testing.expect(mg.exl3_fuse.prefill_fuse.needsChunk(&model, 1024 * 1024, 128, mg.exl3_fuse.unchunkedPeakBytes(model.c, 128)));
        try std.testing.expect(mg.exl3_fuse.canUseFused(&model, &ex, 128));
        for ([_][]const [3]u32{ &.{.{ 0, 128, 1 }}, &.{ .{ 0, 128, 0 }, .{ 128, 128, 1 }, .{ 256, 1, 1 } } }) |steps| {
            try checkPrefillTailExact(a, dev, q, &model, &k_unfused, &k_unfused, &ex, steps);
            try checkPrefillTailExact(a, dev, q, &model, &k_unfused, &k, &ex, steps);
        }
    }

    // Test B (BF16): rows=128 (dynamic-K NAX) single-chunk [lrows=1] + multi-chunk 128[0]+128[1]+1[1].
    {
        var model = try makeSynthBf16Model(a, dev, &owned, 0xB118_2002, false);
        defer model.deinit();
        try checkPrefillTailExact(a, dev, q, &model, &k, &k, null, &.{.{ 0, 128, 1 }});
        try checkPrefillTailExact(a, dev, q, &model, &k, &k, null, &.{ .{ 0, 128, 0 }, .{ 128, 128, 1 }, .{ 256, 1, 1 } });
    }

    // Test C (Sliding final layer past window=64, 16:1 GQA attn_prefill_nax BQ=2): 96[0]+128[1]+1[1] and 128[1].
    {
        var model = try makeSynthBf16Model(a, dev, &owned, 0xC118_2003, true);
        defer model.deinit();
        try checkPrefillTailExact(a, dev, q, &model, &k, &k, null, &.{.{ 0, 128, 1 }});
        try checkPrefillTailExact(a, dev, q, &model, &k, &k, null, &.{ .{ 0, 96, 0 }, .{ 96, 128, 1 }, .{ 224, 1, 1 } });
    }
}

test "skipFinalLayerPostKv gates only non-final untapped single-slot non-tree prefill chunks" {
    try std.testing.expect(mg.forward.skipFinalLayerPostKv(true, false, true, false, 512, 0));
    try std.testing.expect(!mg.forward.skipFinalLayerPostKv(true, false, true, false, 512, 1));
    try std.testing.expect(!mg.forward.skipFinalLayerPostKv(true, false, true, false, 512, 4));
    try std.testing.expect(!mg.forward.skipFinalLayerPostKv(true, false, true, false, 16, 16));
    try std.testing.expect(!mg.forward.skipFinalLayerPostKv(true, false, false, false, 512, 0));
    try std.testing.expect(!mg.forward.skipFinalLayerPostKv(true, false, true, true, 512, 0));
    try std.testing.expect(!mg.forward.skipFinalLayerPostKv(true, true, true, false, 16, 0));
    try std.testing.expect(!mg.forward.skipFinalLayerPostKv(false, false, true, false, 16, 0));
    try std.testing.expect(!mg.forward.skipFinalLayerPostKv(true, false, true, false, 0, 0));
}
