//! Live Metal 4 verification of opt-in NAX INT8 EXL3 prefill gating, decode 0-ULP parity, and prefill accuracy.
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");
const metallib_mod = @import("muse_glimmer_metallib");

const f32ToBf16 = mg.exl3_weights.f32ToBf16;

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

fn makeSynthModel(
    a: std.mem.Allocator,
    dev: mtl.Device,
    owned: *std.ArrayList(mtl.Buffer),
    seed: u64,
) !mg.weights.Model {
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
        .max_pos = 320,
        .sliding_window = 32,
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
    const makeBf = struct {
        fn go(alloc: std.mem.Allocator, d: mtl.Device, list: *std.ArrayList(mtl.Buffer), r: std.Random, count: usize, s: f32) !mg.store.Ref {
            const b = try d.buffer(count * 2, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
            try list.append(alloc, b);
            fillBf16(r, b, count, s);
            return .{ .buf = b, .off = 0 };
        }
    }.go;

    const layers = try a.alloc(mg.weights.Layer, 2);
    errdefer a.free(layers);
    for (layers, 0..) |*lay, li| {
        const sh_qkvg = (li == 0);
        const sh_gu = (li == 1);
        const q_em = try allocExl3(a, dev, owned, rng, H, Q, 8, .mcg, null);
        const q_suh: ?mtl.Buffer = if (sh_qkvg) q_em.mat.suh.buffer else null;
        const g_em = try allocExl3(a, dev, owned, rng, H, I, 10, .mul1, null);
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
            .mlp_up = .{ .exl3 = try allocExl3(a, dev, owned, rng, H, I, 10, .mul1, g_suh) },
            .mlp_down = .{ .exl3 = try allocExl3(a, dev, owned, rng, I, H, 12, .mcg, null) },
            .post_ffn_norm = try makeBf(a, dev, owned, rng, H, 0.2),
            .shared_qkvg_suh = sh_qkvg,
            .shared_gu_suh = sh_gu,
        };
    }

    return .{
        .a = a,
        .c = cfg,
        .embed = try makeBf(a, dev, owned, rng, V * H, 0.5),
        .final_norm = try makeBf(a, dev, owned, rng, H, 1.0),
        .lm_head = .{ .exl3 = try allocExl3(a, dev, owned, rng, H, V_PAD, 12, .mul1, null) },
        .layers = layers,
        .has_exl3 = true,
    };
}

fn runForward(
    q: mtl.Queue,
    m: *const mg.weights.Model,
    k: *const mg.kernels.Kernels,
    ex: *const mg.exl3.Gpu,
    st: *mg.state.State,
    sc: *mg.round.Scratch,
    tokens: []const u32,
) !void {
    st.streams[0].pos = 0;
    try sc.load(st, &.{.{ .slot = 0, .rows = @intCast(tokens.len) }}, tokens);
    const cmd = q.commandBuffer();
    const enc = cmd.compute(.concurrent);
    mg.forward.encode(m, k, st, sc, enc, .{ .logits_rows = 1, .exl3_gpu = ex });
    enc.end();
    cmd.commit();
    cmd.wait();
    if (cmd.failure() != null) return error.MetalForwardFailed;
}

test "Muse Glimmer opt-in NAX INT8 EXL3 prefill stays off by default, bit-exact at decode, accurate at >=256 rows" {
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
    var ex_def = try mg.exl3.Gpu.init(a, dev);
    defer ex_def.deinit();
    try std.testing.expect(ex_def.nax_i8 == null);
    try std.testing.expect(!ex_def.useInt8Prefill(256));
    try std.testing.expect(!ex_def.useInt8Prefill(2048));

    if (!dev.tensorUnits()) return error.SkipZigTest;

    var ex_i8 = try mg.exl3.Gpu.initWithOpts(a, dev, true);
    defer ex_i8.deinit();
    try std.testing.expect(ex_i8.nax_i8 != null);
    try std.testing.expect(!ex_i8.useInt8Prefill(1));
    try std.testing.expect(!ex_i8.useInt8Prefill(128));
    try std.testing.expect(!ex_i8.useInt8Prefill(255));
    try std.testing.expect(ex_i8.useInt8Prefill(256));
    try std.testing.expect(ex_i8.useInt8Prefill(2048));

    var owned: std.ArrayList(mtl.Buffer) = .empty;
    defer {
        for (owned.items) |b| b.deinit();
        owned.deinit(a);
    }
    var m = try makeSynthModel(a, dev, &owned, 0x8B_18_C0DE);
    defer m.deinit();
    const mats = try m.collectExl3(a);
    defer a.free(mats);
    try ex_def.repackMatrices(dev, q, mats);

    const cfg = m.c;
    const ring = mg.state.State.ringSizeFor(cfg, 320);
    var st_def = try mg.state.State.init(a, dev, cfg, .{ .slots = 1, .max_ctx = 320, .ring_size = ring });
    defer st_def.deinit();
    var st_i8 = try mg.state.State.init(a, dev, cfg, .{ .slots = 1, .max_ctx = 320, .ring_size = ring });
    defer st_i8.deinit();
    var sc_def = try mg.round.Scratch.initWithStride(dev, &cfg, 320, m.lmHeadStride());
    defer sc_def.deinit();
    var sc_i8 = try mg.round.Scratch.initWithStride(dev, &cfg, 320, m.lmHeadStride());
    defer sc_i8.deinit();

    // 1. Decode (rows=1 < 256) must remain 0-ULP bit-identical even when opt-in INT8 prefill is loaded.
    const dec_tok = [_]u32{17};
    try runForward(q, &m, &k, &ex_def, &st_def, &sc_def, &dec_tok);
    try runForward(q, &m, &k, &ex_i8, &st_i8, &sc_i8, &dec_tok);
    const l_def_dec = sc_def.logits.slice(u32, cfg.vocab);
    const l_i8_dec = sc_i8.logits.slice(u32, cfg.vocab);
    try std.testing.expectEqualSlices(u32, l_def_dec, l_i8_dec);

    // 2. Prefill (rows=288 >= 256, partial M-tile) must produce finite logits with high cosine agreement vs FP16.
    var pre_toks: [288]u32 = undefined;
    for (&pre_toks, 0..) |*t, i| t.* = @intCast((i * 13 + 5) % cfg.vocab);
    try runForward(q, &m, &k, &ex_def, &st_def, &sc_def, &pre_toks);
    try runForward(q, &m, &k, &ex_i8, &st_i8, &sc_i8, &pre_toks);
    const ref = sc_def.logits.slice(f32, cfg.vocab);
    const got = sc_i8.logits.slice(f32, cfg.vocab);
    var dot: f64 = 0;
    var n_ref: f64 = 0;
    var n_got: f64 = 0;
    for (ref, got) |rv, gv| {
        try std.testing.expect(std.math.isFinite(gv));
        dot += @as(f64, rv) * @as(f64, gv);
        n_ref += @as(f64, rv) * @as(f64, rv);
        n_got += @as(f64, gv) * @as(f64, gv);
    }
    const cos = dot / (@sqrt(n_ref) * @sqrt(n_got));
    try std.testing.expect(cos >= 0.99);
}
