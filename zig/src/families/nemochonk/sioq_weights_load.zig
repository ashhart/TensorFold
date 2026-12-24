//! Metal SiOQ v0.9.8 weight binding helpers for NemoChonk (`HI6_LUT64`/`HI6_G128` + stacked MXFP4).
const std = @import("std");
const mtl = @import("metal");
const config = @import("config.zig");
const store = @import("store.zig");
const kernels = @import("kernels.zig");
const sioq_w = @import("sioq_weights.zig");
const shortlist = @import("weights_shortlist.zig");
const weights = @import("weights.zig");

const Config = config.Config;
const DenseWeight = kernels.DenseWeight;

pub const GdpSplit = struct {
    wq: DenseWeight,
    wk: DenseWeight,
    wv: DenseWeight,
    wg: DenseWeight,
    wd: DenseWeight,
    wb: DenseWeight,
};

pub const DsaSplit = struct {
    wq: DenseWeight,
    wk: DenseWeight,
    wv: DenseWeight,
    ix_wk: ?DenseWeight = null,
};

fn fmt(buf: []u8, comptime f: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, f, args);
}

pub fn loadDsa(c: *const Config, prefix: []const u8, has_indexer: bool, src: store.Source, p: anytype, sq: *sioq_w.SioqStore) !weights.Dsa {
    var b: [160]u8 = undefined;
    const H = c.hidden;
    const q_dim = c.attn_heads * c.head_dim;
    const kv_dim = c.kv_heads * c.head_dim;
    const wq = try sq.getLinear(try fmt(&b, "{s}.attention.wq.weight", .{prefix}), q_dim, H);
    const wk = try sq.getLinear(try fmt(&b, "{s}.attention.wk.weight", .{prefix}), kv_dim, H);
    const wv = try sq.getLinear(try fmt(&b, "{s}.attention.wv.weight", .{prefix}), kv_dim, H);
    const wo = try sq.getLinear(try fmt(&b, "{s}.attention.wo.weight", .{prefix}), H, q_dim);
    if (has_indexer) {
        const qin_w = try src.get(try fmt(&b, "{s}.attention.indexer.q_input_norm.weight", .{prefix}), .bf16, &.{H});
        const qin_b = try src.get(try fmt(&b, "{s}.attention.indexer.q_input_norm.bias", .{prefix}), .bf16, &.{H});
        const wqb = try sq.getLinear(try fmt(&b, "{s}.attention.indexer.wq_b.weight", .{prefix}), c.ix_heads * c.ix_dim, H);
        const ix_wk = try sq.getLinear(try fmt(&b, "{s}.attention.indexer.wk.weight", .{prefix}), c.ix_dim, H);
        const kn_w = try src.get(try fmt(&b, "{s}.attention.indexer.k_norm.weight", .{prefix}), .bf16, &.{c.ix_dim});
        const kn_b = try src.get(try fmt(&b, "{s}.attention.indexer.k_norm.bias", .{prefix}), .bf16, &.{c.ix_dim});
        const wp = try src.get(try fmt(&b, "{s}.attention.indexer.weights_proj.weight", .{prefix}), .bf16, &.{ c.ix_heads, H });
        return .{
            .qkv_fused = wq,
            .qkv_sioq = .{ .wq = wq, .wk = wk, .wv = wv, .ix_wk = ix_wk },
            .wo = wo,
            .indexer = .{
                .q_input_norm_w = try p.copyPrivate(qin_w),
                .q_input_norm_b = try p.copyPrivate(qin_b),
                .wq_b = wqb,
                .k_norm_w = try p.copyPrivate(kn_w),
                .k_norm_b = try p.copyPrivate(kn_b),
                .weights_proj = .{ .w = try p.copyPrivate(wp), .N = c.ix_heads, .K = H },
            },
        };
    }
    return .{ .qkv_fused = wq, .qkv_sioq = .{ .wq = wq, .wk = wk, .wv = wv }, .wo = wo };
}

pub fn loadGdp(c: *const Config, ms: u32, src: store.Source, p: anytype, sq: *sioq_w.SioqStore) !weights.Gdp {
    var b: [160]u8 = undefined;
    const H = c.hidden;
    const qd = c.gdpQDim();
    const kd = c.gdpKDim();
    const vd = c.gdpVDim();
    const od = c.gdpOutDim();
    const wq = try sq.getLinear(try fmt(&b, "layers.{d}.attention.wq.weight", .{ms}), qd, H);
    const wk = try sq.getLinear(try fmt(&b, "layers.{d}.attention.wk.weight", .{ms}), kd, H);
    const wv = try sq.getLinear(try fmt(&b, "layers.{d}.attention.wv.weight", .{ms}), vd, H);
    const wg = try sq.getLinear(try fmt(&b, "layers.{d}.attention.wo_gate.weight", .{ms}), od, H);
    const wd = try sq.getLinear(try fmt(&b, "layers.{d}.attention.w_decay.weight", .{ms}), c.gdp_heads, H);
    const wb = try sq.getLinear(try fmt(&b, "layers.{d}.attention.w_beta.weight", .{ms}), c.gdp_heads * c.gdp_householder, H);
    const wo = try sq.getLinear(try fmt(&b, "layers.{d}.attention.wo.weight", .{ms}), H, od);
    return .{
        .qkvg_fused = wq,
        .qkvg_sioq = .{ .wq = wq, .wk = wk, .wv = wv, .wg = wg, .wd = wd, .wb = wb },
        .wo = wo,
        .conv_q = try p.copyPrivate(try src.get(try fmt(&b, "layers.{d}.attention.q_conv1d.weight", .{ms}), .bf16, &.{ qd, c.gdp_conv })),
        .conv_k = try p.copyPrivate(try src.get(try fmt(&b, "layers.{d}.attention.k_conv1d.weight", .{ms}), .bf16, &.{ kd, c.gdp_conv })),
        .conv_v = try p.copyPrivate(try src.get(try fmt(&b, "layers.{d}.attention.v_conv1d.weight", .{ms}), .bf16, &.{ vd, c.gdp_conv })),
        .A_log = try p.copyPrivate(try src.get(try fmt(&b, "layers.{d}.attention.decay.A_log", .{ms}), .bf16, &.{c.gdp_heads})),
        .dt_bias = try p.copyPrivate(try src.get(try fmt(&b, "layers.{d}.attention.decay.dt_bias", .{ms}), .bf16, &.{c.gdp_heads})),
        .o_norm = try p.copyPrivate(try src.get(try fmt(&b, "layers.{d}.attention.o_norm.weight", .{ms}), .bf16, &.{od})),
    };
}

pub fn loadMoeHead(
    c: *const Config,
    prefix: []const u8,
    src: store.Source,
    p: anytype,
    sq: *sioq_w.SioqStore,
) !struct {
    gate: DenseWeight,
    down_proj: DenseWeight,
    up_proj: DenseWeight,
    shared_w1: DenseWeight,
    shared_w2: DenseWeight,
    rows_pair: sioq_w.Mxfp4Pair,
} {
    var b: [160]u8 = undefined;
    const H = c.hidden;
    const L = c.latent;
    const I = c.moe_inter;
    const E = c.experts;
    _ = src;
    _ = p;
    return .{
        .gate = try sq.getLinear(try fmt(&b, "{s}.gate.weight", .{prefix}), E, H),
        .down_proj = try sq.getLinear(try fmt(&b, "{s}.routed_expert_down_proj.weight", .{prefix}), L, H),
        .up_proj = try sq.getLinear(try fmt(&b, "{s}.routed_expert_up_proj.weight", .{prefix}), H, L),
        .shared_w1 = try sq.getLinear(try fmt(&b, "{s}.shared_experts.w1.weight", .{prefix}), I, H),
        .shared_w2 = try sq.getLinear(try fmt(&b, "{s}.shared_experts.w2.weight", .{prefix}), H, I),
        .rows_pair = try sq.getMxfp4ExpertPair(prefix, E, I, L),
    };
}

pub fn fillExpertRows(pair: sioq_w.Mxfp4Pair, rows: []kernels.ExpertPtrs) void {
    const w1p_base = pair.w1_codes.gpuAddress();
    const w1s_base = pair.w1_scales.gpuAddress();
    const w2p_base = pair.w2_codes.gpuAddress();
    const w2s_base = pair.w2_scales.gpuAddress();
    for (rows, 0..) |*row, ei| {
        row.* = .{
            .w1p = w1p_base + ei * pair.w1_bytes_per_e,
            .w1s = w1s_base + ei * pair.w1s_bytes_per_e,
            .w2p = w2p_base + ei * pair.w2_bytes_per_e,
            .w2s = w2s_base + ei * pair.w2s_bytes_per_e,
        };
    }
}

pub fn loadMoeSioq(
    c: *const Config,
    prefix: []const u8,
    sq: *sioq_w.SioqStore,
    srl: ?kernels.Ref,
    srd: [3]f32,
    sn: ?kernels.Ref,
    rb: kernels.Ref,
    en: kernels.Ref,
    sw1: DenseWeight,
    sw2: DenseWeight,
    table: ?mtl.Buffer,
    slab: ?mtl.Buffer,
    slab_w1s_off: usize,
    slab_w2_off: usize,
    slab_w2s_off: usize,
) !weights.Moe {
    var b: [160]u8 = undefined;
    const H = c.hidden;
    return .{
        .shortcut_read_logit = srl,
        .shortcut_rd = srd,
        .shortcut_norm = sn,
        .gate_down_fused = try sq.getLinear(try fmt(&b, "{s}.gate.weight", .{prefix}), c.experts, H),
        .gate = try sq.getLinear(try fmt(&b, "{s}.gate.weight", .{prefix}), c.experts, H),
        .router_biases = rb,
        .down_proj = try sq.getLinear(try fmt(&b, "{s}.routed_expert_down_proj.weight", .{prefix}), c.latent, H),
        .expert_norm = en,
        .up_proj = try sq.getLinear(try fmt(&b, "{s}.routed_expert_up_proj.weight", .{prefix}), H, c.latent),
        .shared_w1 = sw1,
        .shared_w2 = sw2,
        .table = table,
        .slab = slab,
        .slab_w1s_off = slab_w1s_off,
        .slab_w2_off = slab_w2_off,
        .slab_w2s_off = slab_w2s_off,
    };
}

pub fn loadHead(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    c: *const Config,
    src: store.Source,
    packer: anytype,
    opts: weights.LoadOptions,
    tok_emb: kernels.Ref,
    frl: kernels.Ref,
    frd: [3]f32,
    fnorm: kernels.Ref,
) !weights.Head {
    const H = c.hidden;
    if (opts.sioq) |sq| {
        const lm_sioq = try sq.getLinear("output.weight", c.vocab, H);
        return .{ .tok_emb = tok_emb, .read_logit = frl, .read_sc = frd, .norm = fnorm, .lm_head = lm_sioq, .draft_head = lm_sioq, .short_to_vocab = null };
    }
    const lmh = try src.get("output.weight", .bf16, &.{ c.vocab, H });
    const temp_heads = (opts.lbf11_k != null);
    var temp_lm_buf: ?mtl.Buffer = null;
    defer if (temp_lm_buf) |tb| tb.deinit();
    const lm_priv: DenseWeight = if (temp_heads) blk: {
        const bytes = @as(usize, c.vocab) * H * 2;
        const tb = try device.buffer(bytes, mtl.ResourceOptions.private | mtl.ResourceOptions.untracked);
        temp_lm_buf = tb;
        try packer.blits.append(packer.gpa, .{ .src = lmh.ref, .dst = .{ .buf = tb, .off = 0 }, .bytes = bytes });
        break :blk .{ .w = .{ .buf = tb }, .N = c.vocab, .K = H };
    } else try packer.one(lmh);
    const sh = if ((opts.load_mtp and c.mtp != null) or opts.build_shortlist)
        try shortlist.build(gpa, device, opts.io, opts.dir, lmh, lm_priv, packer, temp_heads)
    else
        shortlist.Result{ .head = lm_priv.sliceRows(0, @min(32768, c.vocab)) };
    defer if (sh.temp_buf) |tb| tb.deinit();
    return .{ .tok_emb = tok_emb, .read_logit = frl, .read_sc = frd, .norm = fnorm, .lm_head = lm_priv, .draft_head = sh.head, .short_to_vocab = sh.lut_buf };
}
