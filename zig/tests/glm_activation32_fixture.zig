//! Deterministic synthetic Metal fixtures for GLM-5.3-Flash opt-in float32 and bf16 baseline verification.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const cfg = tf.glm.config;
const wts = tf.glm.weights;
const st = tf.glm.state;
const kernels = tf.glm.kernels;
const affine = tf.glm.affine;
const Ref = wts.Ref;

const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

pub fn toBf(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

/// Shape-reduced synthetic Config exercising KDA, dense MLP, MLA (dense + sparse), MoE and MTP.
pub fn synthConfig(act: cfg.Activation) cfg.Config {
    var mla = std.StaticBitSet(cfg.max_layers).empty;
    mla.set(1);
    mla.set(2);
    return .{
        .hidden = 256,
        .layers = 2,
        .run = 2,
        .vocab = 256,
        .eps = 1e-5,
        .dense_layers = 1,
        .dense_inter = 512,
        .experts = 16,
        .own = .{ 0, 16 },
        .inter = .{ 0, 128 },
        .topk = 4,
        .moe_inter = 128,
        .shared_inter = 128,
        .routed_scale = 2.5,
        .norm_topk = true,
        .swiglu_limit = 10.0,
        .kda_heads = 4,
        .kda_dim = 64,
        .conv = 4,
        .lower_bound = -5.0,
        .mla_heads = 4,
        .nope = 64,
        .v_dim = 64,
        .q_lora = 128,
        .kv_lora = 128,
        .i_heads = 8,
        .i_dim = 64,
        .i_topk = 16,
        .kpool = 4,
        .hc = 4,
        .hc_eps = 1e-6,
        .sinkhorn = 20,
        .mtp = 1,
        .eos = .{ 254, 254, 254 },
        .eos_n = 1,
        .mla = mla,
        .activation = act,
    };
}

/// Full-width 2-layer bf16 Config (KDA+Dense, MLA+Dense) for real production bf16 baseline byte-exactness.
pub fn baselineBf16Config() cfg.Config {
    var c = cfg.Config{};
    c.layers = 2;
    c.run = 2;
    c.dense_layers = 2;
    c.vocab = 256;
    c.mtp = 0;
    c.eos = .{ 254, 254, 254 };
    c.eos_n = 1;
    c.mla = std.StaticBitSet(cfg.max_layers).empty;
    c.mla.set(1);
    return c;
}

const Builder = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    w: *wts.Weights,
    prng: std.Random.DefaultPrng,

    fn allocBuf(b: *Builder, bytes: usize) !Ref {
        const buf = try b.device.buffer(@max(bytes, 16), opts);
        try b.w.buffers.append(b.a, buf);
        b.w.bytes += @max(bytes, 16);
        return .{ .buf = buf };
    }

    fn bf16Vec(b: *Builder, n: usize, lo: f32, hi: f32) !Ref {
        const r = try b.allocBuf(n * 2);
        const s = @as([*]u16, @ptrCast(@alignCast(r.addr())))[0..n];
        const rnd = b.prng.random();
        for (s) |*v| v.* = toBf(lo + rnd.float(f32) * (hi - lo));
        return r;
    }

    fn f32Vec(b: *Builder, n: usize, lo: f32, hi: f32) !Ref {
        const r = try b.allocBuf(n * 4);
        const s = @as([*]f32, @ptrCast(@alignCast(r.addr())))[0..n];
        const rnd = b.prng.random();
        for (s) |*v| v.* = lo + rnd.float(f32) * (hi - lo);
        return r;
    }

    fn affineMat(b: *Builder, n: usize, k: usize, bits: u8, group: u16, scale_mag: f32) !wts.Affine {
        const words = n * k * bits / 32;
        const tabs = n * (k / group);
        const rw = try b.allocBuf(words * 4);
        const rs = try b.allocBuf(tabs * 2);
        const rb = try b.allocBuf(tabs * 2);
        const rnd = b.prng.random();
        const ws = @as([*]u32, @ptrCast(@alignCast(rw.addr())))[0..words];
        const ss = @as([*]u16, @ptrCast(@alignCast(rs.addr())))[0..tabs];
        const bs = @as([*]u16, @ptrCast(@alignCast(rb.addr())))[0..tabs];
        for (ws) |*v| v.* = rnd.int(u32);
        const half_code: f32 = @floatFromInt((@as(u32, 1) << @intCast(bits)) / 2);
        for (ss, bs) |*sv, *bv| {
            const sc = (0.2 + rnd.float(f32)) * scale_mag;
            sv.* = toBf(sc);
            bv.* = toBf(-sc * half_code + (rnd.float(f32) - 0.5) * scale_mag);
        }
        return .{ .w = rw, .s = rs, .b = rb, .n = @intCast(n), .k = @intCast(k), .bits = bits, .group = group };
    }

    fn stackedTwoRuns(b: *Builder, n0: usize, n1: usize, k: usize, b0: u8, g0: u16, b1: u8, g1: u16, scale_mag: f32) !wts.Affine {
        var m0 = try b.affineMat(n0, k, b0, g0, scale_mag);
        const m1 = try b.affineMat(n1, k, b1, g1, scale_mag);
        m0.n = @intCast(n0 + n1);
        m0.more = 1;
        m0.runs[0] = .{ .w = m1.w, .s = m1.s, .b = m1.b, .row = @intCast(n0), .n = @intCast(n1), .bits = b1, .group = g1 };
        return m0;
    }

    fn hcWeights(b: *Builder, D: usize) !wts.Hc {
        const F = 4 * D;
        const fnp = try b.bf16Vec(24 * F, -0.05, 0.05);
        const base = try b.f32Vec(24, -0.2, 0.2);
        const scale = try b.f32Vec(3, 0.05, 0.15);
        return .{ .fnp = fnp, .base = base, .scale = scale };
    }

    fn kdaWeights(b: *Builder, c: *const cfg.Config, mixed: bool) !wts.Kda {
        const D: usize = c.hidden;
        const W: usize = c.kdaWidth();
        const H: usize = c.kda_heads;
        const dk: usize = c.kda_dim;
        const in_p = if (mixed)
            try b.stackedTwoRuns(3 * W, 2 * dk + H, D, 4, 64, 8, 32, 0.015)
        else
            try b.affineMat(c.kdaProj(), D, 4, 64, 0.015);
        const a_log = try b.f32Vec(H, -0.4, 0.2);
        const a_exp = try b.allocBuf(H * 4);
        const al = @as([*]const f32, @ptrCast(@alignCast(a_log.addr())))[0..H];
        const ae = @as([*]f32, @ptrCast(@alignCast(a_exp.addr())))[0..H];
        for (al, ae) |lv, *ev| ev.* = @exp(lv);
        return .{
            .in_proj = in_p,
            .f_b = try b.affineMat(W, dk, if (mixed) 8 else 4, if (mixed) 32 else 64, 0.02),
            .g_b = try b.affineMat(W, dk, 4, 64, 0.02),
            .o_proj = try b.affineMat(D, W, 4, 64, 0.015),
            .conv_w = try b.f32Vec(c.conv * 3 * W, -0.2, 0.2),
            .a_log = a_log,
            .a = a_exp,
            .dt_bias = try b.f32Vec(W, -0.3, 0.3),
            .o_norm = try b.f32Vec(dk, 0.7, 1.3),
        };
    }

    fn mlaWeights(b: *Builder, c: *const cfg.Config, absorbed: bool, mixed: bool) !wts.Mla {
        const D: usize = c.hidden;
        const H: usize = c.mla_heads;
        const x_p = if (mixed)
            try b.stackedTwoRuns(c.q_lora, c.kv_lora + c.i_dim + c.i_heads, D, 6, 64, 4, 64, 0.015)
        else
            try b.affineMat(c.xProj(), D, 4, 64, 0.015);
        return .{
            .x_proj = x_p,
            .qr_proj = try b.affineMat(c.qrProj(), c.q_lora, 4, 64, 0.015),
            .kv_b = if (absorbed) .{ .w = undefined, .s = undefined, .b = undefined, .n = 0, .k = c.kv_lora, .bits = 0, .group = 0 } else try b.affineMat(H * (c.nope + c.v_dim), c.kv_lora, 4, 64, 0.015),
            .absorbed = if (absorbed) .{
                try b.affineMat(H * c.kv_lora, c.nope, 4, 64, 0.015),
                try b.affineMat(H * c.v_dim, c.kv_lora, 8, 32, 0.015),
            } else null,
            .o_proj = try b.affineMat(D, H * c.v_dim, 4, 64, 0.015),
            .q_norm = try b.bf16Vec(c.q_lora, 0.8, 1.2),
            .kv_norm = try b.bf16Vec(c.kv_lora, 0.8, 1.2),
            .k_norm_w = try b.bf16Vec(c.i_dim, 0.8, 1.2),
            .k_norm_b = try b.bf16Vec(c.i_dim, -0.1, 0.1),
            .ape = try b.bf16Vec(@as(usize, c.kpool) * c.i_dim, -0.15, 0.15),
            .igate = try b.bf16Vec(@as(usize, c.i_dim) * D, -0.04, 0.04),
        };
    }

    fn moeWeights(b: *Builder, c: *const cfg.Config, mixed: bool) !wts.Moe {
        const D: usize = c.hidden;
        const N: usize = c.moe_inter;
        const E: usize = c.experts;
        var gate = try b.affineMat(E * N, D, 4, 64, 0.015);
        var up = try b.affineMat(E * N, D, if (mixed) 6 else 4, 64, 0.015);
        var down = try b.affineMat(E * D, N, 4, 64, 0.015);
        gate.n = c.moe_inter;
        up.n = c.moe_inter;
        down.n = c.hidden;
        return .{
            .router = try b.bf16Vec(E * D, -0.05, 0.05),
            .bias = try b.f32Vec(E, -0.2, 0.2),
            .gate = gate,
            .up = up,
            .down = down,
            .sh_gate_up = try b.affineMat(2 * N, D, 4, 64, 0.015),
            .sh_down = try b.affineMat(D, N, 4, 64, 0.015),
        };
    }
};

pub const SynthModel = struct {
    a: std.mem.Allocator,
    c: cfg.Config,
    w: *wts.Weights,
    arena: st.Arena,
    s: st.State,
    sc: st.Scratch,
    ids: Ref,
    next: Ref,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, c: cfg.Config, cap: u32, seed: u64, absorbed: bool, mixed: bool, eh_bf16: bool, draft_head: bool) !SynthModel {
        const w = try a.create(wts.Weights);
        w.* = .{ .gpa = a };
        errdefer {
            w.deinit();
            a.destroy(w);
        }
        var b = Builder{ .a = a, .device = device, .w = w, .prng = std.Random.DefaultPrng.init(seed) };
        const D: usize = c.hidden;
        w.embed = try b.affineMat(c.vocab, D, if (mixed) 8 else 4, 64, 0.04);
        w.head = try b.affineMat(c.vocab, D, 4, 64, 0.02);
        if (draft_head) w.draft_head = try b.affineMat(c.vocab, D, if (mixed) 6 else 4, 64, 0.02);
        w.norm = try b.bf16Vec(D, 0.8, 1.2);
        for (0..c.run) |li| {
            const is_mla = c.kind(@intCast(li)) == .mla;
            w.layers[li] = .{
                .hc = .{ try b.hcWeights(D), try b.hcWeights(D) },
                .in_norm = try b.bf16Vec(D, 0.8, 1.2),
                .post_norm = try b.bf16Vec(D, 0.8, 1.2),
                .attn = if (is_mla) .{ .mla = try b.mlaWeights(&c, absorbed, mixed) } else .{ .kda = try b.kdaWeights(&c, mixed) },
                .mlp = if (c.isMoe(@intCast(li))) .{ .moe = try b.moeWeights(&c, mixed) } else .{ .dense = .{
                    .gate_up = try b.affineMat(2 * c.dense_inter, D, 4, 64, 0.015),
                    .down = try b.affineMat(D, c.dense_inter, 4, 64, 0.015),
                } },
            };
        }
        if (c.mtp > 0) {
            w.mtp = .{
                .eh_proj = if (eh_bf16) .{ .w = undefined, .s = undefined, .b = undefined, .n = 0, .k = 2 * c.hidden, .bits = 0, .group = 0 } else try b.affineMat(D, 2 * D, 4, 64, 0.015),
                .eh_bf16 = if (eh_bf16) try b.bf16Vec(D * 2 * D, -0.03, 0.03) else null,
                .enorm = try b.bf16Vec(D, 0.8, 1.2),
                .hnorm = try b.bf16Vec(D, 0.8, 1.2),
                .norm = try b.bf16Vec(D, 0.8, 1.2),
            };
            w.layers[c.layers] = .{
                .hc = null,
                .in_norm = try b.bf16Vec(D, 0.8, 1.2),
                .post_norm = try b.bf16Vec(D, 0.8, 1.2),
                .attn = .{ .mla = try b.mlaWeights(&c, absorbed, mixed) },
                .mlp = .{ .moe = try b.moeWeights(&c, mixed) },
            };
        }
        var arena = st.Arena{ .device = device, .gpa = a };
        errdefer arena.deinit();
        const both = try st.init(&arena, &c, cap);
        const ids = try arena.buffer(@as(usize, cap) * 4);
        const next = try arena.buffer(@as(usize, cap) * 4);
        return .{ .a = a, .c = c, .w = w, .arena = arena, .s = both.state, .sc = both.scratch, .ids = ids, .next = next };
    }

    pub fn deinit(m: *SynthModel) void {
        m.arena.deinit();
        m.w.deinit();
        m.a.destroy(m.w);
    }

    pub fn ctx(m: *SynthModel, k: *const kernels.Kernels) tf.glm.forward.Ctx {
        return .{ .k = k, .c = &m.c, .w = m.w, .s = &m.s, .sc = &m.sc, .draft_vocab = m.c.vocab };
    }
};

/// Build a cancelling-sum stress matrix where 1 + 2^-10 vs 1 loses precision in bf16 but stays exact in f32.
pub fn buildCancellingStress(device: mtl.Device, a: std.mem.Allocator) !struct {
    x_f32: mtl.Buffer,
    x_bf16: mtl.Buffer,
    w_bf16: mtl.Buffer,
    out_f32: mtl.Buffer,
    deinit_a: std.mem.Allocator,
} {
    _ = a;
    const K: usize = 256;
    const N: usize = 32;
    const x_f32 = try device.buffer(K * 4, opts);
    const x_bf16 = try device.buffer(K * 2, opts);
    const w_bf16 = try device.buffer(N * K * 2, opts);
    const out_f32 = try device.buffer(N * 4, opts);
    const xf = x_f32.slice(f32, K);
    const xb = x_bf16.slice(u16, K);
    const wb = w_bf16.slice(u16, N * K);
    for (0..K) |k| {
        const val: f32 = if (k % 2 == 0) 1.0 + @as(f32, 0x1p-10) else -1.0;
        xf[k] = val;
        xb[k] = toBf(val);
    }
    for (0..N) |r| for (0..K) |k| {
        const wv: f32 = if (k < 64) 1.0 else if (k % 4 == r % 4) 0.5 else 0.25;
        wb[r * K + k] = toBf(wv);
    };
    return .{ .x_f32 = x_f32, .x_bf16 = x_bf16, .w_bf16 = w_bf16, .out_f32 = out_f32, .deinit_a = std.heap.page_allocator };
}
