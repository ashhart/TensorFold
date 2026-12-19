//! NemoChonk (Mistral 5 Nano) streaming single-shard-at-a-time safetensors loader
const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const nc_cfg = @import("nemochonk_config.zig");
const wio = @import("nemochonk_weights_io.zig");
const tekken_mod = @import("nemochonk_tekken.zig");
pub const SlabArena = wio.SlabArena;
const ShardMeta = wio.ShardMeta;
const StreamPlanner = wio.StreamPlanner;

pub const Config = nc_cfg.Config;
pub const BlockSpec = nc_cfg.BlockSpec;
pub const MixerKind = nc_cfg.MixerKind;
pub const FfnKind = nc_cfg.FfnKind;

const Buffer = gpu.Buffer;
const BufferRef = gpu.BufferRef;

pub const LoadOptions = struct {
    load_mtp: bool = true,
    load_draft_head: bool = true,
};

pub const DenseWeight = wio.DenseWeight;

pub const WideConn = struct {
    read_logit: BufferRef,
    write_logit: BufferRef,
    ret_logit: BufferRef,
    rd: [3]f32 = .{ 0.0, 0.0, 0.0 },
    ww: [3]f32 = .{ 0.0, 0.0, 0.0 },
    rt: [3]f32 = .{ 1.0, 1.0, 1.0 },
};

pub const GdpWeights = struct {
    qkvg_fused: DenseWeight, // [18528, 3072]
    wo: DenseWeight, // [3072, 1536]
    conv_q: BufferRef, // [3072, 4] bf16
    conv_k: BufferRef, // [9216, 4] bf16
    conv_v: BufferRef, // [4608, 4] bf16
    A_log: BufferRef, // [24] bf16
    dt_bias: BufferRef, // [24] bf16
    o_norm: BufferRef, // [1536] bf16
};

pub const IndexerWeights = struct {
    q_input_norm_w: BufferRef, // [3072] bf16
    q_input_norm_b: BufferRef, // [3072] bf16
    wq_b: DenseWeight, // [512, 3072]
    k_norm_w: BufferRef, // [128] bf16
    k_norm_b: BufferRef, // [128] bf16
    weights_proj: DenseWeight, // [4, 3072] bf16
};

pub const DsaWeights = struct {
    qkv_fused: DenseWeight, // [4736, 3072] or [4608, 3072]
    wo: DenseWeight, // [3072, 4096]
    indexer: ?IndexerWeights = null,
};

pub const DenseFfnWeights = struct {
    w1: DenseWeight, // [12288, 3072]
    w2: DenseWeight, // [3072, 12288]
};

pub const MoeWeights = struct {
    shortcut_read_logit: ?BufferRef = null, // [3] bf16 (null for MTP or non-shortcut MoE)
    shortcut_rd: [3]f32 = .{ 0.0, 0.0, 0.0 },
    shortcut_norm: ?BufferRef = null, // [H] bf16 (null for non-shortcut MTP / MoE)
    gate_down_fused: DenseWeight, // [E + L, H] bf16 (gate + down_proj)
    gate: DenseWeight, // [E, H] bf16 view
    router_biases: BufferRef, // [E] f32
    down_proj: DenseWeight, // [L, H] bf16 view
    expert_norm: BufferRef, // [L] bf16
    up_proj: DenseWeight, // [H, L]
    shared_w1: ?DenseWeight = null, // [I, H]
    shared_w2: ?DenseWeight = null, // [H, I]
    w1p: Buffer, // [E, I, L/2] u8
    w1s: Buffer, // [E, I, L/32] u8
    w2p: Buffer, // [E, L, I/2] u8
    w2s: Buffer, // [E, L, I/32] u8

    pub fn deinit(self: *MoeWeights, ctx: *gpu.Context) void {
        ctx.freeBuffer(self.w1p);
        ctx.freeBuffer(self.w1s);
        ctx.freeBuffer(self.w2p);
        ctx.freeBuffer(self.w2s);
    }
};

pub const BlockWeights = struct {
    spec: BlockSpec,
    attn_norm: BufferRef,
    attn_conn: WideConn,
    mixer: union(MixerKind) { gdp: GdpWeights, dsa: DsaWeights },
    ffn_norm: ?BufferRef = null,
    ffn_conn: ?WideConn = null,
    ffn: union(FfnKind) { none: void, dense: DenseFfnWeights, moe: MoeWeights },
};

pub const HeadWeights = struct {
    tok_emb: Buffer, // [262144, 3072] bf16 (1.50 GiB)
    read_logit: BufferRef, // [3] bf16
    read_sc: [3]f32 = .{ 0.0, 0.0, 0.0 },
    norm: BufferRef, // [3072] bf16
    lm_head: DenseWeight, // [262144, 3072] exact BF16 (1.50 GiB)
    lm_head_buf: Buffer,
    draft_lm_head: ?DenseWeight = null, // UTF8_64K [65536, 3072] exact BF16 (384 MiB)
    draft_lm_head_buf: ?Buffer = null,
    draft_to_vocab: ?Buffer = null, // [65536] u32 exact vocab ID map
};

pub const MtpWeights = struct {
    norm_e: BufferRef,
    norm_h: BufferRef,
    linear: DenseWeight, // [3072, 6144]
    attn_norm: BufferRef,
    dsa: DsaWeights,
    ffn_norm: BufferRef,
    moe: MoeWeights,
    final_norm: BufferRef,
};

fn fmtName(buf: []u8, comptime fmt_str: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, fmt_str, args) catch unreachable;
}

fn roundBf16(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = bits +% (0x7FFF +% lsb);
    return @bitCast(rounded & 0xFFFF0000);
}

fn bf16BytesToF32(b: [2]u8) f32 {
    const u: u32 = (@as(u32, b[1]) << 24) | (@as(u32, b[0]) << 16);
    return @bitCast(u);
}

fn sigmoidF32(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn calcReadSc(raw: [6]u8) [3]f32 {
    var out: [3]f32 = undefined;
    for (0..3) |s| out[s] = roundBf16(sigmoidF32(bf16BytesToF32(.{ raw[s * 2], raw[s * 2 + 1] })));
    return out;
}

fn calcWriteSc(raw: [6]u8) [3]f32 {
    var out: [3]f32 = undefined;
    for (0..3) |s| out[s] = roundBf16(2.0 * sigmoidF32(bf16BytesToF32(.{ raw[s * 2], raw[s * 2 + 1] })));
    return out;
}

fn calcRetSc(raw: [6]u8, max_forget: f32) [3]f32 {
    var out: [3]f32 = undefined;
    for (0..3) |s| out[s] = roundBf16(1.0 - max_forget * sigmoidF32(-bf16BytesToF32(.{ raw[s * 2], raw[s * 2 + 1] })));
    return out;
}

const WideLogitCap = struct {
    rl: [6]u8 = @splat(0),
    wl: [6]u8 = @splat(0),
    rt: [6]u8 = @splat(0),
};

fn planWideConn(pl: *StreamPlanner, sub: u32, kind: []const u8, cap: *WideLogitCap) !WideConn {
    var nb: [160]u8 = undefined;
    return .{
        .read_logit = try pl.scheduleRawHost(fmtName(&nb, "layers.{d}.{s}_connection.reader.read_logit", .{ sub, kind }), 6, &cap.rl),
        .write_logit = try pl.scheduleRawHost(fmtName(&nb, "layers.{d}.{s}_connection.writer.write_logit", .{ sub, kind }), 6, &cap.wl),
        .ret_logit = try pl.scheduleRawHost(fmtName(&nb, "layers.{d}.{s}_connection.writer.discount.retention_logit", .{ sub, kind }), 6, &cap.rt),
    };
}

fn planGdp(c: *const Config, sub: u32, pl: *StreamPlanner) !GdpWeights {
    var b0: [128]u8 = undefined;
    var b1: [128]u8 = undefined;
    var b2: [128]u8 = undefined;
    var b3: [128]u8 = undefined;
    var b4: [128]u8 = undefined;
    var b5: [128]u8 = undefined;
    var nb: [160]u8 = undefined;

    const qd = c.gdpQDim();
    const kd = c.gdpKDim();
    const vd = c.gdpVDim();
    const od = c.gdpOutDim();
    const nh = c.gdp_heads;
    const hb = c.gdp_heads * c.gdp_householder;

    const fused = try pl.scheduleFused(&.{
        .{ .name = fmtName(&b0, "layers.{d}.attention.wq.weight", .{sub}), .rows = qd },
        .{ .name = fmtName(&b1, "layers.{d}.attention.wk.weight", .{sub}), .rows = kd },
        .{ .name = fmtName(&b2, "layers.{d}.attention.wv.weight", .{sub}), .rows = vd },
        .{ .name = fmtName(&b3, "layers.{d}.attention.wo_gate.weight", .{sub}), .rows = od },
        .{ .name = fmtName(&b4, "layers.{d}.attention.w_decay.weight", .{sub}), .rows = nh },
        .{ .name = fmtName(&b5, "layers.{d}.attention.w_beta.weight", .{sub}), .rows = hb },
    }, c.hidden);

    return .{
        .qkvg_fused = fused,
        .wo = try pl.scheduleDense(fmtName(&nb, "layers.{d}.attention.wo.weight", .{sub}), c.hidden, od),
        .conv_q = try pl.scheduleRaw(fmtName(&nb, "layers.{d}.attention.q_conv1d.weight", .{sub}), @as(usize, qd) * 4 * 2),
        .conv_k = try pl.scheduleRaw(fmtName(&nb, "layers.{d}.attention.k_conv1d.weight", .{sub}), @as(usize, kd) * 4 * 2),
        .conv_v = try pl.scheduleRaw(fmtName(&nb, "layers.{d}.attention.v_conv1d.weight", .{sub}), @as(usize, vd) * 4 * 2),
        .A_log = try pl.scheduleRaw(fmtName(&nb, "layers.{d}.attention.decay.A_log", .{sub}), @as(usize, nh) * 2),
        .dt_bias = try pl.scheduleRaw(fmtName(&nb, "layers.{d}.attention.decay.dt_bias", .{sub}), @as(usize, nh) * 2),
        .o_norm = try pl.scheduleRaw(fmtName(&nb, "layers.{d}.attention.o_norm.weight", .{sub}), @as(usize, od) * 2),
    };
}

fn planDsa(c: *const Config, prefix: []const u8, has_ix: bool, pl: *StreamPlanner) !DsaWeights {
    var b0: [128]u8 = undefined;
    var b1: [128]u8 = undefined;
    var b2: [128]u8 = undefined;
    var b3: [128]u8 = undefined;
    var nb: [160]u8 = undefined;

    const H: usize = c.hidden;
    const qd = c.dsaOutDim();
    const kvd = c.kv_heads * c.head_dim;

    if (has_ix) {
        const fused = try pl.scheduleFused(&.{
            .{ .name = fmtName(&b0, "{s}.attention.wq.weight", .{prefix}), .rows = qd },
            .{ .name = fmtName(&b1, "{s}.attention.wk.weight", .{prefix}), .rows = kvd },
            .{ .name = fmtName(&b2, "{s}.attention.wv.weight", .{prefix}), .rows = kvd },
            .{ .name = fmtName(&b3, "{s}.attention.indexer.wk.weight", .{prefix}), .rows = c.ix_dim },
        }, c.hidden);
        return .{
            .qkv_fused = fused,
            .wo = try pl.scheduleDense(fmtName(&nb, "{s}.attention.wo.weight", .{prefix}), c.hidden, qd),
            .indexer = .{
                .q_input_norm_w = try pl.scheduleRaw(fmtName(&nb, "{s}.attention.indexer.q_input_norm.weight", .{prefix}), H * 2),
                .q_input_norm_b = try pl.scheduleRaw(fmtName(&nb, "{s}.attention.indexer.q_input_norm.bias", .{prefix}), H * 2),
                .wq_b = try pl.scheduleDense(fmtName(&nb, "{s}.attention.indexer.wq_b.weight", .{prefix}), c.ix_heads * c.ix_dim, c.hidden),
                .k_norm_w = try pl.scheduleRaw(fmtName(&nb, "{s}.attention.indexer.k_norm.weight", .{prefix}), @as(usize, c.ix_dim) * 2),
                .k_norm_b = try pl.scheduleRaw(fmtName(&nb, "{s}.attention.indexer.k_norm.bias", .{prefix}), @as(usize, c.ix_dim) * 2),
                .weights_proj = try pl.scheduleDense(fmtName(&nb, "{s}.attention.indexer.weights_proj.weight", .{prefix}), c.ix_heads, c.hidden),
            },
        };
    } else {
        const fused = try pl.scheduleFused(&.{
            .{ .name = fmtName(&b0, "{s}.attention.wq.weight", .{prefix}), .rows = qd },
            .{ .name = fmtName(&b1, "{s}.attention.wk.weight", .{prefix}), .rows = kvd },
            .{ .name = fmtName(&b2, "{s}.attention.wv.weight", .{prefix}), .rows = kvd },
        }, c.hidden);
        return .{
            .qkv_fused = fused,
            .wo = try pl.scheduleDense(fmtName(&nb, "{s}.attention.wo.weight", .{prefix}), c.hidden, qd),
            .indexer = null,
        };
    }
}

fn planMoe(c: *const Config, prefix: []const u8, has_wide: bool, has_shortcut: bool, srl_cap: ?*[6]u8, ctx: *gpu.Context, pl: *StreamPlanner) !MoeWeights {
    var nb: [160]u8 = undefined;
    const H: usize = c.hidden;
    const L: usize = c.latent;
    const I: usize = c.moe_inter;
    const E: usize = c.experts;

    const w1p_exp = I * (L / 2);
    const w1s_exp = I * (L / 32);
    const w2p_exp = L * (I / 2);
    const w2s_exp = L * (I / 32);

    const w1p = try ctx.allocDeviceBuffer(E * w1p_exp);
    errdefer ctx.freeBuffer(w1p);
    const w1s = try ctx.allocDeviceBuffer(E * w1s_exp);
    errdefer ctx.freeBuffer(w1s);
    const w2p = try ctx.allocDeviceBuffer(E * w2p_exp);
    errdefer ctx.freeBuffer(w2p);
    const w2s = try ctx.allocDeviceBuffer(E * w2s_exp);
    errdefer ctx.freeBuffer(w2s);

    for (0..E) |ei| {
        try pl.scheduleToBuf(fmtName(&nb, "{s}.experts.{d}.w1.weight", .{ prefix, ei }), w1p_exp, w1p, ei * w1p_exp);
        try pl.scheduleToBuf(fmtName(&nb, "{s}.experts.{d}.w1.weight_scale", .{ prefix, ei }), w1s_exp, w1s, ei * w1s_exp);
        try pl.scheduleToBuf(fmtName(&nb, "{s}.experts.{d}.w2.weight", .{ prefix, ei }), w2p_exp, w2p, ei * w2p_exp);
        try pl.scheduleToBuf(fmtName(&nb, "{s}.experts.{d}.w2.weight_scale", .{ prefix, ei }), w2s_exp, w2s, ei * w2s_exp);
    }

    var b_gate: [160]u8 = undefined;
    var b_down: [160]u8 = undefined;
    const gd_fused = try pl.scheduleFused(&.{
        .{ .name = fmtName(&b_gate, "{s}.gate.weight", .{prefix}), .rows = c.experts },
        .{ .name = fmtName(&b_down, "{s}.routed_expert_down_proj.weight", .{prefix}), .rows = c.latent },
    }, c.hidden);
    return .{
        .shortcut_read_logit = if (has_wide and has_shortcut)
            try pl.scheduleRawHost(fmtName(&nb, "{s}.shortcut_moe_reader.read_logit", .{prefix}), 6, if (srl_cap) |sc| sc else null)
        else
            null,
        .shortcut_norm = if (has_shortcut)
            try pl.scheduleRaw(fmtName(&nb, "{s}.shortcut_moe_pre_norm.weight", .{prefix}), H * 2)
        else
            null,
        .gate_down_fused = gd_fused,
        .gate = .{ .ref = gd_fused.ref, .N = c.experts, .K = c.hidden },
        .router_biases = try pl.scheduleRaw(fmtName(&nb, "{s}.router_biases", .{prefix}), E * 4),
        .down_proj = .{ .ref = gd_fused.ref.at(StreamPlanner.denseBytes(c.experts, c.hidden)), .N = c.latent, .K = c.hidden },
        .expert_norm = try pl.scheduleRaw(fmtName(&nb, "{s}.routed_expert_norm.weight", .{prefix}), L * 2),
        .up_proj = try pl.scheduleDense(fmtName(&nb, "{s}.routed_expert_up_proj.weight", .{prefix}), c.hidden, c.latent),
        .shared_w1 = if (c.shared_experts > 0)
            try pl.scheduleDense(fmtName(&nb, "{s}.shared_experts.w1.weight", .{prefix}), c.moe_inter, c.hidden)
        else
            null,
        .shared_w2 = if (c.shared_experts > 0)
            try pl.scheduleDense(fmtName(&nb, "{s}.shared_experts.w2.weight", .{prefix}), c.hidden, c.moe_inter)
        else
            null,
        .w1p = w1p,
        .w1s = w1s,
        .w2p = w2p,
        .w2s = w2s,
    };
}

pub const ModelWeights = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    c: Config,
    arena: SlabArena,
    blocks: []BlockWeights,
    ready_blocks: usize = 0,
    head: HeadWeights = undefined,
    head_ready: bool = false,
    mtp: ?MtpWeights = null,
    total_vram_bytes: u64 = 0,

    pub fn load(
        a: std.mem.Allocator,
        ctx: *gpu.Context,
        model_dir: []const u8,
        opts: LoadOptions,
    ) !ModelWeights {
        const cfg_path = try std.fs.path.join(a, &.{ model_dir, "params.json" });
        defer a.free(cfg_path);
        const cfg_map = try os.mapFile(a, cfg_path);
        defer os.unmapFile(cfg_map);
        const c = try nc_cfg.parse(a, cfg_map);
        if (ctx.caps.device_local_bytes > 0 and try c.estimateWeightBytes(opts.load_mtp) > ctx.caps.device_local_bytes) {
            return error.InsufficientVram;
        }

        var meta = try ShardMeta.open(a, model_dir);
        defer meta.deinit();

        var m = ModelWeights{
            .a = a,
            .ctx = ctx,
            .c = c,
            .arena = SlabArena.init(a, ctx),
            .blocks = try a.alloc(BlockWeights, c.num_blocks),
        };
        errdefer m.deinit();

        var pl = StreamPlanner{ .a = a, .ctx = ctx, .arena = &m.arena, .meta = &meta };
        defer pl.deinit();

        var nb: [160]u8 = undefined;
        const H: usize = c.hidden;
        const attn_caps = try a.alloc(WideLogitCap, c.num_blocks);
        defer a.free(attn_caps);
        const ffn_caps = try a.alloc(WideLogitCap, c.num_blocks);
        defer a.free(ffn_caps);
        const srl_caps = try a.alloc([6]u8, c.num_blocks);
        defer a.free(srl_caps);
        var frl_cap: [6]u8 = @splat(0);

        for (c.blocks(), 0..) |spec, bi| {
            attn_caps[bi] = .{};
            ffn_caps[bi] = .{};
            srl_caps[bi] = @splat(0);
            const sub = spec.mixer_sub;
            const an = try pl.scheduleRaw(fmtName(&nb, "layers.{d}.attention_norm.weight", .{sub}), H * 2);
            const ac = try planWideConn(&pl, sub, "attention", &attn_caps[bi]);

            const mixer: @FieldType(BlockWeights, "mixer") = switch (spec.mixer) {
                .gdp => .{ .gdp = try planGdp(&c, sub, &pl) },
                .dsa => .{ .dsa = try planDsa(&c, fmtName(&nb, "layers.{d}", .{sub}), spec.has_indexer, &pl) },
            };

            var fn_ref: ?BufferRef = null;
            var fc_opt: ?WideConn = null;
            const ffn: @FieldType(BlockWeights, "ffn") = switch (spec.ffn) {
                .none => .{ .none = {} },
                .dense => blk: {
                    const fs = spec.ffn_sub;
                    fn_ref = try pl.scheduleRaw(fmtName(&nb, "layers.{d}.ffn_norm.weight", .{fs}), H * 2);
                    fc_opt = try planWideConn(&pl, fs, "ffn", &ffn_caps[bi]);
                    break :blk .{ .dense = .{
                        .w1 = try pl.scheduleDense(fmtName(&nb, "layers.{d}.ffn.ffn.w1.weight", .{fs}), c.dense_inter, c.hidden),
                        .w2 = try pl.scheduleDense(fmtName(&nb, "layers.{d}.ffn.ffn.w2.weight", .{fs}), c.hidden, c.dense_inter),
                    } };
                },
                .moe => blk: {
                    const fs = spec.ffn_sub;
                    fn_ref = try pl.scheduleRaw(fmtName(&nb, "layers.{d}.ffn_norm.weight", .{fs}), H * 2);
                    fc_opt = try planWideConn(&pl, fs, "ffn", &ffn_caps[bi]);
                    break :blk .{ .moe = try planMoe(&c, fmtName(&nb, "layers.{d}", .{fs}), true, c.shortcut_moe, &srl_caps[bi], ctx, &pl) };
                },
            };

            m.blocks[bi] = .{
                .spec = spec,
                .attn_norm = an,
                .attn_conn = ac,
                .mixer = mixer,
                .ffn_norm = fn_ref,
                .ffn_conn = fc_opt,
                .ffn = ffn,
            };
            m.ready_blocks += 1;
        }

        // Embedding + Final Readout + Target/Draft LM Head
        const tok_emb = try ctx.allocDeviceBuffer(@as(usize, c.vocab) * H * 2);
        errdefer if (!m.head_ready) ctx.freeBuffer(tok_emb);
        try pl.scheduleToBuf("tok_embeddings.weight", @as(usize, c.vocab) * H * 2, tok_emb, 0);

        const frl = try pl.scheduleRawHost("wide_residual_readout.read_logit", 6, &frl_cap);
        const fnorm = try pl.scheduleRaw("norm.weight", H * 2);

        const lmh_bytes = StreamPlanner.denseBytes(c.vocab, c.hidden);
        const lmh_buf = try ctx.allocDeviceBuffer(lmh_bytes);
        errdefer if (!m.head_ready) ctx.freeBuffer(lmh_buf);

        var draft_dw: ?DenseWeight = null;
        var draft_buf: ?Buffer = null;
        var draft_map_buf: ?Buffer = null;
        var vocab_to_slot: ?[]u32 = null;
        defer if (vocab_to_slot) |vs| a.free(vs);
        errdefer if (!m.head_ready) if (draft_buf) |b| ctx.freeBuffer(b);
        errdefer if (!m.head_ready) if (draft_map_buf) |b| ctx.freeBuffer(b);

        var tee_opt: ?wio.ShortlistTee = null;
        if (opts.load_draft_head or (opts.load_mtp and c.mtp != null)) {
            const tk_path = try std.fs.path.join(a, &.{ model_dir, "tekken.json" });
            defer a.free(tk_path);
            const tk_bytes = try os.readFileAlloc(a, tk_path);
            defer a.free(tk_bytes);
            var tk = try tekken_mod.Tekken.parse(a, tk_bytes);
            defer tk.deinit();

            const short_ids = try tk.buildAsciiShortlistAlloc(a, c.vocab, @min(c.vocab, 65536));
            defer a.free(short_ids);
            const vs = try a.alloc(u32, c.vocab);
            @memset(vs, 0xFFFFFFFF);
            for (short_ids, 0..) |vid, slot| vs[vid] = @intCast(slot);
            vocab_to_slot = vs;

            const db = try ctx.allocDeviceBuffer(StreamPlanner.denseBytes(@intCast(short_ids.len), c.hidden));
            draft_buf = db;
            const mb = try ctx.allocDeviceBuffer(short_ids.len * 4);
            draft_map_buf = mb;
            const mb_bytes = std.mem.sliceAsBytes(short_ids);
            if (mb.ptr) |ptr| {
                @memcpy(ptr[0..mb_bytes.len], mb_bytes);
                ctx.flushMapped(mb, 0, mb_bytes.len);
            } else try ctx.upload(mb, 0, mb_bytes);

            draft_dw = .{ .ref = db.view(0), .N = @intCast(short_ids.len), .K = c.hidden };
            tee_opt = .{
                .vocab_to_slot = vs,
                .row_bytes = @as(usize, c.hidden) * 2,
                .dst_buf = db,
            };
        }

        try pl.scheduleToBufWithTee("output.weight", lmh_bytes, lmh_buf, 0, tee_opt);

        m.head = .{
            .tok_emb = tok_emb,
            .read_logit = frl,
            .norm = fnorm,
            .lm_head = .{ .ref = lmh_buf.view(0), .N = c.vocab, .K = c.hidden },
            .lm_head_buf = lmh_buf,
            .draft_lm_head = draft_dw,
            .draft_lm_head_buf = draft_buf,
            .draft_to_vocab = draft_map_buf,
        };
        m.head_ready = true;

        if (opts.load_mtp and c.mtp != null) {
            const mtp_norm_e = try pl.scheduleRaw("mtp_norm_e.weight", H * 2);
            const mtp_norm_h = try pl.scheduleRaw("mtp_norm_h.weight", H * 2);
            const mtp_linear = try pl.scheduleDense("mtp_linear.weight", c.hidden, 2 * c.hidden);
            const mtp_attn_norm = try pl.scheduleRaw("mtp_layers.0.attention_norm.weight", H * 2);
            const mtp_dsa = try planDsa(&c, "mtp_layers.0", true, &pl);
            const mtp_ffn_norm = try pl.scheduleRaw("mtp_layers.0.ffn_norm.weight", H * 2);
            var mtp_moe = try planMoe(&c, "mtp_layers.0", false, c.mtp.?.shortcut_moe, null, ctx, &pl);
            errdefer if (m.mtp == null) mtp_moe.deinit(ctx);
            const mtp_final_norm = try pl.scheduleRaw("mtp_norm.weight", H * 2);
            m.mtp = .{
                .norm_e = mtp_norm_e,
                .norm_h = mtp_norm_h,
                .linear = mtp_linear,
                .attn_norm = mtp_attn_norm,
                .dsa = mtp_dsa,
                .ffn_norm = mtp_ffn_norm,
                .moe = mtp_moe,
                .final_norm = mtp_final_norm,
            };
        }

        // Stream all exact BF16 & native MXFP4 weights in ONE ascending ReadFile pass per shard!
        try pl.executeStreaming();

        for (0..m.ready_blocks) |bi| {
            m.blocks[bi].attn_conn.rd = calcReadSc(attn_caps[bi].rl);
            m.blocks[bi].attn_conn.ww = calcWriteSc(attn_caps[bi].wl);
            m.blocks[bi].attn_conn.rt = calcRetSc(attn_caps[bi].rt, c.max_forget);
            if (m.blocks[bi].ffn_conn) |*fc| {
                fc.rd = calcReadSc(ffn_caps[bi].rl);
                fc.ww = calcWriteSc(ffn_caps[bi].wl);
                fc.rt = calcRetSc(ffn_caps[bi].rt, c.max_forget);
            }
            if (m.blocks[bi].ffn == .moe) {
                m.blocks[bi].ffn.moe.shortcut_rd = calcReadSc(srl_caps[bi]);
            }
        }
        m.head.read_sc = calcReadSc(frl_cap);

        var total: u64 = m.arena.total_bytes + m.head.tok_emb.len + m.head.lm_head_buf.len;
        if (m.head.draft_lm_head_buf) |db| total += db.len;
        if (m.head.draft_to_vocab) |mb| total += mb.len;
        for (m.blocks[0..m.ready_blocks]) |blk| {
            if (blk.ffn == .moe) total += blk.ffn.moe.w1p.len + blk.ffn.moe.w1s.len + blk.ffn.moe.w2p.len + blk.ffn.moe.w2s.len;
        }
        if (m.mtp) |mtp| total += mtp.moe.w1p.len + mtp.moe.w1s.len + mtp.moe.w2p.len + mtp.moe.w2s.len;
        m.total_vram_bytes = total;
        return m;
    }

    pub fn deinit(self: *ModelWeights) void {
        if (self.mtp) |*mtp| mtp.moe.deinit(self.ctx);
        if (self.head_ready) {
            if (self.head.draft_to_vocab) |mb| self.ctx.freeBuffer(mb);
            if (self.head.draft_lm_head_buf) |db| self.ctx.freeBuffer(db);
            self.ctx.freeBuffer(self.head.lm_head_buf);
            self.ctx.freeBuffer(self.head.tok_emb);
        }
        for (self.blocks[0..self.ready_blocks]) |*blk| {
            if (blk.ffn == .moe) blk.ffn.moe.deinit(self.ctx);
        }
        self.arena.deinit();
        self.a.free(self.blocks);
    }
};
