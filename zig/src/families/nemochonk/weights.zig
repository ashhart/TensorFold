//! Resident NemoChonk weights: exact BF16 dense in Private+Untracked buffers + native OCP MXFP4 routed experts.
const std = @import("std");
const mtl = @import("metal");
const config = @import("config.zig");
const store = @import("store.zig");
const kernels = @import("kernels.zig");
const vision = @import("vision.zig");
const moe_compact = @import("weights_moe_compact.zig");
const sioq_w = @import("sioq_weights.zig");
const sioq_load = @import("sioq_weights_load.zig");

const Config = config.Config;
const Ref = kernels.Ref;
const DenseWeight = kernels.DenseWeight;

pub const LoadOptions = struct {
    load_mtp: bool = true,
    build_shortlist: bool = false,
    load_vision: bool = false,
    private_experts: bool = true,
    compact_experts: bool = false,
    dir: []const u8 = "",
    io: ?std.Io = null,
    lbf11_k: ?*const kernels.Kernels = null,
    sioq: ?*sioq_w.SioqStore = null,
};

pub const WideConn = struct {
    read_logit: Ref,
    write_logit: Ref,
    ret_logit: Ref,
    rd: [3]f32 = .{ 0, 0, 0 },
    ww: [3]f32 = .{ 0, 0, 0 },
    rt: [3]f32 = .{ 0, 0, 0 },
};

pub const GdpSplit = sioq_load.GdpSplit;

pub const Gdp = struct {
    qkvg_fused: DenseWeight, // [18528, 3072] exact BF16 (q|k|v|g|decay|beta)
    qkvg_exl3: ?kernels.Exl3DenseWeight = null, // optional 4.0/3.0 bpw EXL3 (q|k|v|g)
    db_bf16: ?DenseWeight = null, // optional verbatim BF16 (decay|beta) when qkvg_exl3 != null
    qkvg_sioq: ?GdpSplit = null,
    wo: DenseWeight, // [3072, 1536] exact BF16 or SiOQ HI6
    wo_exl3: ?kernels.Exl3DenseWeight = null,
    conv_q: Ref, // [3072, 4] BF16
    conv_k: Ref, // [9216, 4] BF16
    conv_v: Ref, // [4608, 4] BF16
    A_log: Ref, // [24] BF16
    dt_bias: Ref, // [24] BF16
    o_norm: Ref, // [1536] BF16
};

pub const Indexer = struct {
    q_input_norm_w: Ref, // [3072] BF16
    q_input_norm_b: Ref, // [3072] BF16
    wq_b: DenseWeight, // [512, 3072] exact BF16
    k_norm_w: Ref, // [128] BF16
    k_norm_b: Ref, // [128] BF16
    weights_proj: DenseWeight, // [4, 3072] exact BF16
};

pub const DsaSplit = sioq_load.DsaSplit;

pub const Dsa = struct {
    qkv_fused: DenseWeight, // [4736, 3072] (with ix_wk) or [4608, 3072] exact BF16
    qkv_exl3: ?kernels.Exl3DenseWeight = null, // optional 4.0/3.0 bpw EXL3 (q|k|v)
    ix_wk_bf16: ?DenseWeight = null, // optional verbatim BF16 indexer wk when qkv_exl3 != null
    qkv_sioq: ?DsaSplit = null,
    wo: DenseWeight, // [3072, 4096] exact BF16 or SiOQ HI6
    wo_exl3: ?kernels.Exl3DenseWeight = null,
    indexer: ?Indexer = null,
};

pub const DenseFfn = struct {
    w1: DenseWeight, // [12288, 3072] exact BF16
    w2: DenseWeight, // [3072, 12288] exact BF16
    w1_exl3: ?kernels.Exl3DenseWeight = null,
    w2_exl3: ?kernels.Exl3DenseWeight = null,
};

pub const Moe = struct {
    shortcut_read_logit: ?Ref = null, // null for MTP single-stream
    shortcut_rd: [3]f32 = .{ 0, 0, 0 },
    shortcut_norm: ?Ref = null, // null for non-shortcut MTP
    gate_down_fused: DenseWeight, // [1280, 3072] exact BF16 (512 gate | 768 down_proj)
    gate: DenseWeight, // zero-copy slice [0..512] of gate_down_fused
    router_biases: Ref, // [512] F32
    down_proj: DenseWeight, // zero-copy slice [512..1280] of gate_down_fused
    expert_norm: Ref, // [768] BF16
    up_proj: DenseWeight, // [3072, 768] exact BF16
    shared_w1: DenseWeight, // [4096, 3072] exact BF16
    shared_w2: DenseWeight, // [3072, 4096] exact BF16
    shared_w1_exl3: ?kernels.Exl3DenseWeight = null,
    shared_w2_exl3: ?kernels.Exl3DenseWeight = null,
    table: ?mtl.Buffer = null, // ExpertPtrs[512] in Private+Untracked GPU memory (MXFP4)
    slab: ?mtl.Buffer = null, // optional contiguous 16B-aligned Private+Untracked MXFP4 slab
    slab_w1s_off: usize = 0,
    slab_w2_off: usize = 0,
    slab_w2s_off: usize = 0,
    comp: ?moe_compact.CompactMoe = null,
    exl3: ?kernels.Exl3MoeWeight = null, // optional dead-neuron-pruned 4.0/3.0 bpw EXL3 routed experts
};

pub const Block = struct {
    spec: config.BlockSpec,
    attn_norm: Ref,
    attn_conn: WideConn,
    mixer: union(config.MixerKind) { gdp: Gdp, dsa: Dsa },
    ffn_norm: ?Ref = null,
    ffn_conn: ?WideConn = null,
    ffn: union(config.FfnKind) { none: void, dense: DenseFfn, moe: Moe },
};

pub const Head = struct {
    tok_emb: Ref, // [vocab, hidden] BF16 (zero-copy shard mmap)
    read_logit: Ref, // [3] BF16
    read_sc: [3]f32 = .{ 0, 0, 0 },
    norm: Ref, // [hidden] BF16
    lm_head: DenseWeight, // [vocab, hidden] exact BF16 in Private+Untracked
    draft_head: DenseWeight, // exact BF16 shortlist for MTP drafting only (zero quant)
    short_to_vocab: ?mtl.Buffer = null, // [draft_head.N] u32 LUT (null => identity)
};

pub const Mtp = struct {
    norm_e: Ref, // [3072] BF16
    norm_h: Ref, // [3072] BF16
    linear: DenseWeight, // [3072, 6144] exact BF16
    attn_norm: Ref, // [3072] BF16
    dsa: Dsa,
    ffn_norm: Ref, // [3072] BF16
    moe: Moe,
    final_norm: Ref, // [3072] BF16
};

const pack = @import("weights_pack.zig");
const lbf11_pack = @import("weights_lbf11.zig");
const exl3_load = @import("weights_exl3.zig");
const dummy_dense = DenseWeight{ .w = .{ .buf = undefined }, .N = 0, .K = 0 };
pub const Owned = pack.Owned;
const Packer = pack.Packer;

fn fmt(buf: []u8, comptime f: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, f, args);
}

fn bf16BitsToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn roundToBf16F32(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7F80_0000) == 0x7F80_0000) return x;
    const lsb = (bits >> 16) & 1;
    return @bitCast((bits +% (0x7FFF + lsb)) & 0xFFFF_0000);
}

fn sigmoidF32(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn readBf16x3(t: store.Tensor) [3]f32 {
    const raw = t.ref.buf.contents();
    var out: [3]f32 = undefined;
    for (0..3) |i| {
        const b = std.mem.readInt(u16, raw[t.ref.off + i * 2 ..][0..2], .little);
        out[i] = bf16BitsToF32(b);
    }
    return out;
}

fn precomputeReadSc(t: store.Tensor) [3]f32 {
    const v = readBf16x3(t);
    return .{ roundToBf16F32(sigmoidF32(v[0])), roundToBf16F32(sigmoidF32(v[1])), roundToBf16F32(sigmoidF32(v[2])) };
}

fn precomputeWriteSc(t: store.Tensor) [3]f32 {
    const v = readBf16x3(t);
    return .{ roundToBf16F32(2.0 * sigmoidF32(v[0])), roundToBf16F32(2.0 * sigmoidF32(v[1])), roundToBf16F32(2.0 * sigmoidF32(v[2])) };
}

fn precomputeRetSc(t: store.Tensor, max_forget: f32) [3]f32 {
    const v = readBf16x3(t);
    return .{
        roundToBf16F32(1.0 - max_forget * sigmoidF32(-v[0])),
        roundToBf16F32(1.0 - max_forget * sigmoidF32(-v[1])),
        roundToBf16F32(1.0 - max_forget * sigmoidF32(-v[2])),
    };
}

fn loadWideConn(src: store.Source, p: *Packer, sub: u32, kind: []const u8, max_forget: f32) !WideConn {
    var b: [128]u8 = undefined;
    const rl = try src.get(try fmt(&b, "layers.{d}.{s}_connection.reader.read_logit", .{ sub, kind }), .bf16, &.{3});
    const wl = try src.get(try fmt(&b, "layers.{d}.{s}_connection.writer.write_logit", .{ sub, kind }), .bf16, &.{3});
    const rt = try src.get(try fmt(&b, "layers.{d}.{s}_connection.writer.discount.retention_logit", .{ sub, kind }), .bf16, &.{3});
    return .{
        .read_logit = try p.copyPrivate(rl),
        .write_logit = try p.copyPrivate(wl),
        .ret_logit = try p.copyPrivate(rt),
        .rd = precomputeReadSc(rl),
        .ww = precomputeWriteSc(wl),
        .rt = precomputeRetSc(rt, max_forget),
    };
}

fn loadDsa(gpa: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, c: *const Config, prefix: []const u8, has_indexer: bool, src: store.Source, p: *Packer, has_exl3: *bool, sioq_opt: ?*sioq_w.SioqStore) !Dsa {
    if (sioq_opt) |sq| return sioq_load.loadDsa(c, prefix, has_indexer, src, p, sq);
    var b: [160]u8 = undefined;
    var bs: [4][160]u8 = undefined;
    const H = c.hidden;
    const q_dim = c.attn_heads * c.head_dim;
    const kv_dim = c.kv_heads * c.head_dim;
    const sq = try fmt(&bs[0], "{s}.attention.wq", .{prefix});
    const sk = try fmt(&bs[1], "{s}.attention.wk", .{prefix});
    const sv = try fmt(&bs[2], "{s}.attention.wv", .{prefix});
    const so = try fmt(&bs[3], "{s}.attention.wo", .{prefix});
    const qkv_exl3 = try exl3_load.tryLoadFusedDense(gpa, device, queue, src, p, &.{ sq, sk, sv }, &.{ q_dim, kv_dim, kv_dim }, H);
    const wo_exl3 = try exl3_load.tryLoadDense(gpa, device, queue, src, p, so, H, q_dim);
    if (qkv_exl3 != null or wo_exl3 != null) has_exl3.* = true;
    const wo_w = if (wo_exl3 == null) try p.one(try src.get(try fmt(&b, "{s}.attention.wo.weight", .{prefix}), .bf16, &.{ H, q_dim })) else dummy_dense;

    if (has_indexer) {
        const qin_w = try src.get(try fmt(&b, "{s}.attention.indexer.q_input_norm.weight", .{prefix}), .bf16, &.{H});
        const qin_b = try src.get(try fmt(&b, "{s}.attention.indexer.q_input_norm.bias", .{prefix}), .bf16, &.{H});
        const wqb = try src.get(try fmt(&b, "{s}.attention.indexer.wq_b.weight", .{prefix}), .bf16, &.{ c.ix_heads * c.ix_dim, H });
        const ix_wk = try src.get(try fmt(&b, "{s}.attention.indexer.wk.weight", .{prefix}), .bf16, &.{ c.ix_dim, H });
        const kn_w = try src.get(try fmt(&b, "{s}.attention.indexer.k_norm.weight", .{prefix}), .bf16, &.{c.ix_dim});
        const kn_b = try src.get(try fmt(&b, "{s}.attention.indexer.k_norm.bias", .{prefix}), .bf16, &.{c.ix_dim});
        const wp = try src.get(try fmt(&b, "{s}.attention.indexer.weights_proj.weight", .{prefix}), .bf16, &.{ c.ix_heads, H });
        const qkv_w = if (qkv_exl3 == null) blk: {
            const wq = try src.get(try fmt(&b, "{s}.attention.wq.weight", .{prefix}), .bf16, &.{ q_dim, H });
            const wk = try src.get(try fmt(&b, "{s}.attention.wk.weight", .{prefix}), .bf16, &.{ kv_dim, H });
            const wv = try src.get(try fmt(&b, "{s}.attention.wv.weight", .{prefix}), .bf16, &.{ kv_dim, H });
            break :blk try p.fused(&.{ wq, wk, wv, ix_wk }, H);
        } else dummy_dense;
        return .{
            .qkv_fused = qkv_w,
            .qkv_exl3 = qkv_exl3,
            .ix_wk_bf16 = if (qkv_exl3 != null) try p.one(ix_wk) else null,
            .wo = wo_w,
            .wo_exl3 = wo_exl3,
            .indexer = .{
                .q_input_norm_w = try p.copyPrivate(qin_w),
                .q_input_norm_b = try p.copyPrivate(qin_b),
                .wq_b = try p.one(wqb),
                .k_norm_w = try p.copyPrivate(kn_w),
                .k_norm_b = try p.copyPrivate(kn_b),
                .weights_proj = .{ .w = try p.copyPrivate(wp), .N = c.ix_heads, .K = H },
            },
        };
    }
    const qkv_w = if (qkv_exl3 == null) blk: {
        const wq = try src.get(try fmt(&b, "{s}.attention.wq.weight", .{prefix}), .bf16, &.{ q_dim, H });
        const wk = try src.get(try fmt(&b, "{s}.attention.wk.weight", .{prefix}), .bf16, &.{ kv_dim, H });
        const wv = try src.get(try fmt(&b, "{s}.attention.wv.weight", .{prefix}), .bf16, &.{ kv_dim, H });
        break :blk try p.fused(&.{ wq, wk, wv }, H);
    } else dummy_dense;
    return .{ .qkv_fused = qkv_w, .qkv_exl3 = qkv_exl3, .wo = wo_w, .wo_exl3 = wo_exl3 };
}

fn loadMoe(gpa: std.mem.Allocator, c: *const Config, prefix: []const u8, has_wide: bool, has_shortcut: bool, src: store.Source, device: mtl.Device, queue: mtl.Queue, p: *Packer, opts: LoadOptions, has_exl3: *bool) !Moe {
    var b: [160]u8 = undefined;
    var bs: [2][160]u8 = undefined;
    const H = c.hidden;
    const L = c.latent;
    const I = c.moe_inter;
    const E = c.experts;

    const srl_t = if (has_wide) try src.get(try fmt(&b, "{s}.shortcut_moe_reader.read_logit", .{prefix}), .bf16, &.{3}) else null;
    const srl: ?Ref = if (srl_t) |t| try p.copyPrivate(t) else null;
    const srd: [3]f32 = if (srl_t) |t| precomputeReadSc(t) else .{ 0, 0, 0 };
    const sn: ?Ref = if (has_shortcut) try p.copyPrivate(try src.get(try fmt(&b, "{s}.shortcut_moe_pre_norm.weight", .{prefix}), .bf16, &.{H})) else null;
    const gate = try src.get(try fmt(&b, "{s}.gate.weight", .{prefix}), .bf16, &.{ E, H });
    const rb = try p.copyPrivate(try src.get(try fmt(&b, "{s}.router_biases", .{prefix}), .f32, &.{E}));
    const dp = try src.get(try fmt(&b, "{s}.routed_expert_down_proj.weight", .{prefix}), .bf16, &.{ L, H });
    const en = try p.copyPrivate(try src.get(try fmt(&b, "{s}.routed_expert_norm.weight", .{prefix}), .bf16, &.{L}));
    const up = try src.get(try fmt(&b, "{s}.routed_expert_up_proj.weight", .{prefix}), .bf16, &.{ H, L });
    const sw1_exl3 = if (opts.sioq == null) try exl3_load.tryLoadDense(gpa, device, queue, src, p, try fmt(&bs[0], "{s}.shared_experts.w1", .{prefix}), I, H) else null;
    const sw2_exl3 = if (opts.sioq == null) try exl3_load.tryLoadDense(gpa, device, queue, src, p, try fmt(&bs[1], "{s}.shared_experts.w2", .{prefix}), H, I) else null;
    try exl3_load.validateFfnPair(sw1_exl3 != null, sw2_exl3 != null);
    const sw1_w: DenseWeight = if (opts.sioq) |sq| try sq.getLinear(try fmt(&b, "{s}.shared_experts.w1.weight", .{prefix}), I, H) else if (sw1_exl3 == null) try p.one(try src.get(try fmt(&b, "{s}.shared_experts.w1.weight", .{prefix}), .bf16, &.{ I, H })) else dummy_dense;
    const sw2_w: DenseWeight = if (opts.sioq) |sq| try sq.getLinear(try fmt(&b, "{s}.shared_experts.w2.weight", .{prefix}), H, I) else if (sw2_exl3 == null) try p.one(try src.get(try fmt(&b, "{s}.shared_experts.w2.weight", .{prefix}), .bf16, &.{ H, I })) else dummy_dense;
    const moe_exl3 = if (opts.sioq == null) try exl3_load.tryLoadMoe(gpa, device, queue, c, prefix, src, p) else null;
    if (sw1_exl3 != null or sw2_exl3 != null or moe_exl3 != null) has_exl3.* = true;

    var table: ?mtl.Buffer = null;
    errdefer if (table) |tb| tb.deinit();
    var slab: ?mtl.Buffer = null;
    var slab_w1s_off: usize = 0;
    var slab_w2_off: usize = 0;
    var slab_w2s_off: usize = 0;
    var comp: ?moe_compact.CompactMoe = null;
    if (moe_exl3 == null) {
        const table_bytes = @as(usize, E) * @sizeOf(kernels.ExpertPtrs);
        const staging = try device.buffer(table_bytes, mtl.ResourceOptions.shared);
        var staging_owned = true;
        errdefer if (staging_owned) staging.deinit();
        const rows = staging.slice(kernels.ExpertPtrs, E);
        if (opts.sioq) |sq| {
            sioq_load.fillExpertRows(try sq.getMxfp4ExpertPair(prefix, E, I, L), rows);
        } else if (opts.private_experts) {
            const w1_e: usize = @as(usize, I) * (L / 2);
            const w1s_e: usize = @as(usize, I) * (L / 32);
            const w2_e: usize = @as(usize, L) * (I / 2);
            const w2s_e: usize = @as(usize, L) * (I / 32);
            slab_w1s_off = @as(usize, E) * w1_e;
            slab_w2_off = slab_w1s_off + @as(usize, E) * w1s_e;
            slab_w2s_off = slab_w2_off + @as(usize, E) * w2_e;
            const sb = try p.owned.allocBuf(device, slab_w2s_off + @as(usize, E) * w2s_e);
            const base_addr = sb.gpuAddress();
            slab = sb;
            for (0..E) |ei| {
                const e: u32 = @intCast(ei);
                const w1p = try src.get(try fmt(&b, "{s}.experts.{d}.w1.weight", .{ prefix, e }), .u8, &.{ I, L / 2 });
                const w1s = try src.get(try fmt(&b, "{s}.experts.{d}.w1.weight_scale", .{ prefix, e }), .u8, &.{ I, L / 32 });
                const w2p = try src.get(try fmt(&b, "{s}.experts.{d}.w2.weight", .{ prefix, e }), .u8, &.{ L, I / 2 });
                const w2s = try src.get(try fmt(&b, "{s}.experts.{d}.w2.weight_scale", .{ prefix, e }), .u8, &.{ L, I / 32 });
                const o1 = ei * w1_e;
                const o1s = slab_w1s_off + ei * w1s_e;
                const o2 = slab_w2_off + ei * w2_e;
                const o2s = slab_w2s_off + ei * w2s_e;
                try p.blits.append(p.gpa, .{ .src = w1p.ref, .dst = .{ .buf = sb, .off = o1 }, .bytes = w1_e });
                try p.blits.append(p.gpa, .{ .src = w1s.ref, .dst = .{ .buf = sb, .off = o1s }, .bytes = w1s_e });
                try p.blits.append(p.gpa, .{ .src = w2p.ref, .dst = .{ .buf = sb, .off = o2 }, .bytes = w2_e });
                try p.blits.append(p.gpa, .{ .src = w2s.ref, .dst = .{ .buf = sb, .off = o2s }, .bytes = w2s_e });
                rows[ei] = .{ .w1p = base_addr + o1, .w1s = base_addr + o1s, .w2p = base_addr + o2, .w2s = base_addr + o2s };
            }
            try p.flushBlits(queue);
            if (opts.compact_experts) if (opts.lbf11_k) |lk| {
                const raw_total = slab_w2s_off + @as(usize, E) * w2s_e;
                if (try moe_compact.maybeCompact(p.gpa, device, queue, lk, p.owned, c, sb, slab_w1s_off, slab_w2_off, slab_w2s_off, raw_total)) |cm| {
                    comp = cm;
                    slab = null;
                    @memset(rows, .{ .w1p = 0, .w1s = 0, .w2p = 0, .w2s = 0 });
                }
            };
        } else {
            for (0..E) |ei| {
                const e: u32 = @intCast(ei);
                const w1p = try src.get(try fmt(&b, "{s}.experts.{d}.w1.weight", .{ prefix, e }), .u8, &.{ I, L / 2 });
                const w1s = try src.get(try fmt(&b, "{s}.experts.{d}.w1.weight_scale", .{ prefix, e }), .u8, &.{ I, L / 32 });
                const w2p = try src.get(try fmt(&b, "{s}.experts.{d}.w2.weight", .{ prefix, e }), .u8, &.{ L, I / 2 });
                const w2s = try src.get(try fmt(&b, "{s}.experts.{d}.w2.weight_scale", .{ prefix, e }), .u8, &.{ L, I / 32 });
                rows[ei] = .{ .w1p = w1p.ref.gpuAddress(), .w1s = w1s.ref.gpuAddress(), .w2p = w2p.ref.gpuAddress(), .w2s = w2s.ref.gpuAddress() };
            }
        }
        table = try p.copyPrivateBuf(staging, table_bytes);
        staging_owned = false;
    }

    if (opts.sioq) |sq| return sioq_load.loadMoeSioq(c, prefix, sq, srl, srd, sn, rb, en, sw1_w, sw2_w, table, slab, slab_w1s_off, slab_w2_off, slab_w2s_off);
    const gd_fused = try p.fused(&.{ gate, dp }, H);
    return .{
        .shortcut_read_logit = srl,
        .shortcut_rd = srd,
        .shortcut_norm = sn,
        .gate_down_fused = gd_fused,
        .gate = gd_fused.sliceRows(0, E),
        .router_biases = rb,
        .down_proj = gd_fused.sliceRows(E, L),
        .expert_norm = en,
        .up_proj = try p.one(up),
        .shared_w1 = sw1_w,
        .shared_w2 = sw2_w,
        .shared_w1_exl3 = sw1_exl3,
        .shared_w2_exl3 = sw2_exl3,
        .table = table,
        .slab = slab,
        .slab_w1s_off = slab_w1s_off,
        .slab_w2_off = slab_w2_off,
        .slab_w2s_off = slab_w2s_off,
        .comp = comp,
        .exl3 = moe_exl3,
    };
}

/// Fast wide-residual kernels hold 4 thread-local uint4 vectors across 256 threads and pack 32-vector waves.
pub const wide_residual_max_hidden: u32 = 4 * 256 * 8;
pub const wide_residual_wave_align: u32 = 256;

/// Reject hidden widths that exceed fast wide-residual storage or leave partial 256-channel waves.
pub fn validateWideResidualWidth(hidden: u32) error{UnsupportedWideResidualWidth}!void {
    if (hidden == 0 or hidden > wide_residual_max_hidden or hidden % wide_residual_wave_align != 0) {
        return error.UnsupportedWideResidualWidth;
    }
}

pub const Model = struct {
    gpa: std.mem.Allocator,
    c: Config,
    blocks: []Block,
    ready: usize = 0,
    head: Head = undefined,
    mtp: ?Mtp = null,
    vision: ?vision.VisionWeights = null,
    owned: Owned,
    owns_all_weights: bool = false,
    has_exl3: bool = false,
    has_sioq: bool = false,
    sioq_max_k: u32 = 0,
    sioq_max_n: u32 = 0,

    pub fn usesShards(m: *const Model) bool {
        return !m.owns_all_weights;
    }

    pub fn load(
        gpa: std.mem.Allocator,
        device: mtl.Device,
        queue: mtl.Queue,
        c: Config,
        src: store.Source,
        opts: LoadOptions,
    ) !Model {
        try validateWideResidualWidth(c.hidden);
        var m = Model{
            .gpa = gpa,
            .c = c,
            .blocks = try gpa.alloc(Block, c.num_blocks),
            .owned = .{ .gpa = gpa },
        };
        errdefer m.deinit();

        var packer = Packer{ .gpa = gpa, .device = device, .owned = &m.owned, .src = src };
        defer packer.deinit();

        var b: [160]u8 = undefined;
        const H = c.hidden;

        for (0..c.num_blocks) |bi| {
            const spec = c.blocks()[bi];
            const ms = spec.mixer_sub;
            const an = try packer.copyPrivate(try src.get(try fmt(&b, "layers.{d}.attention_norm.weight", .{ms}), .bf16, &.{H}));
            const ac = try loadWideConn(src, &packer, ms, "attention", c.max_forget);

            const mixer: @TypeOf(m.blocks[0].mixer) = switch (spec.mixer) {
                .gdp => blk: {
                    if (opts.sioq) |sq| break :blk .{ .gdp = try sioq_load.loadGdp(&c, ms, src, &packer, sq) };
                    const qd = c.gdpQDim();
                    const kd = c.gdpKDim();
                    const vd = c.gdpVDim();
                    const od = c.gdpOutDim();
                    var bs: [5][160]u8 = undefined;
                    const qkvg_exl3 = try exl3_load.tryLoadFusedDense(gpa, device, queue, src, &packer, &.{
                        try fmt(&bs[0], "layers.{d}.attention.wq", .{ms}),
                        try fmt(&bs[1], "layers.{d}.attention.wk", .{ms}),
                        try fmt(&bs[2], "layers.{d}.attention.wv", .{ms}),
                        try fmt(&bs[3], "layers.{d}.attention.wo_gate", .{ms}),
                    }, &.{ qd, kd, vd, od }, H);
                    const wo_exl3 = try exl3_load.tryLoadDense(gpa, device, queue, src, &packer, try fmt(&bs[4], "layers.{d}.attention.wo", .{ms}), H, od);
                    if (qkvg_exl3 != null or wo_exl3 != null) m.has_exl3 = true;
                    const wd = try src.get(try fmt(&b, "layers.{d}.attention.w_decay.weight", .{ms}), .bf16, &.{ c.gdp_heads, H });
                    const wb = try src.get(try fmt(&b, "layers.{d}.attention.w_beta.weight", .{ms}), .bf16, &.{ c.gdp_heads * c.gdp_householder, H });
                    const qkvg_w = if (qkvg_exl3 == null) blk_q: {
                        const wq = try src.get(try fmt(&b, "layers.{d}.attention.wq.weight", .{ms}), .bf16, &.{ qd, H });
                        const wk = try src.get(try fmt(&b, "layers.{d}.attention.wk.weight", .{ms}), .bf16, &.{ kd, H });
                        const wv = try src.get(try fmt(&b, "layers.{d}.attention.wv.weight", .{ms}), .bf16, &.{ vd, H });
                        const wg = try src.get(try fmt(&b, "layers.{d}.attention.wo_gate.weight", .{ms}), .bf16, &.{ od, H });
                        break :blk_q try packer.fused(&.{ wq, wk, wv, wg, wd, wb }, H);
                    } else dummy_dense;
                    const wo_w = if (wo_exl3 == null) try packer.one(try src.get(try fmt(&b, "layers.{d}.attention.wo.weight", .{ms}), .bf16, &.{ H, od })) else dummy_dense;
                    break :blk .{ .gdp = .{
                        .qkvg_fused = qkvg_w,
                        .qkvg_exl3 = qkvg_exl3,
                        .db_bf16 = if (qkvg_exl3 != null) try packer.fused(&.{ wd, wb }, H) else null,
                        .wo = wo_w,
                        .wo_exl3 = wo_exl3,
                        .conv_q = try packer.copyPrivate(try src.get(try fmt(&b, "layers.{d}.attention.q_conv1d.weight", .{ms}), .bf16, &.{ qd, c.gdp_conv })),
                        .conv_k = try packer.copyPrivate(try src.get(try fmt(&b, "layers.{d}.attention.k_conv1d.weight", .{ms}), .bf16, &.{ kd, c.gdp_conv })),
                        .conv_v = try packer.copyPrivate(try src.get(try fmt(&b, "layers.{d}.attention.v_conv1d.weight", .{ms}), .bf16, &.{ vd, c.gdp_conv })),
                        .A_log = try packer.copyPrivate(try src.get(try fmt(&b, "layers.{d}.attention.decay.A_log", .{ms}), .bf16, &.{c.gdp_heads})),
                        .dt_bias = try packer.copyPrivate(try src.get(try fmt(&b, "layers.{d}.attention.decay.dt_bias", .{ms}), .bf16, &.{c.gdp_heads})),
                        .o_norm = try packer.copyPrivate(try src.get(try fmt(&b, "layers.{d}.attention.o_norm.weight", .{ms}), .bf16, &.{od})),
                    } };
                },
                .dsa => .{ .dsa = try loadDsa(gpa, device, queue, &c, try fmt(&b, "layers.{d}", .{ms}), spec.has_indexer, src, &packer, &m.has_exl3, opts.sioq) },
            };

            var fn_ref: ?Ref = null;
            var fc_opt: ?WideConn = null;
            const ffn: @TypeOf(m.blocks[0].ffn) = switch (spec.ffn) {
                .none => .{ .none = {} },
                .dense => blk: {
                    const fs = spec.ffn_sub;
                    fn_ref = try packer.copyPrivate(try src.get(try fmt(&b, "layers.{d}.ffn_norm.weight", .{fs}), .bf16, &.{H}));
                    fc_opt = try loadWideConn(src, &packer, fs, "ffn", c.max_forget);
                    if (opts.sioq) |sq| break :blk .{ .dense = .{ .w1 = try sq.getLinear(try fmt(&b, "layers.{d}.ffn.ffn.w1.weight", .{fs}), c.dense_inter, H), .w2 = try sq.getLinear(try fmt(&b, "layers.{d}.ffn.ffn.w2.weight", .{fs}), H, c.dense_inter) } };
                    var bs: [2][160]u8 = undefined;
                    const w1_exl3 = try exl3_load.tryLoadDense(gpa, device, queue, src, &packer, try fmt(&bs[0], "layers.{d}.ffn.ffn.w1", .{fs}), c.dense_inter, H);
                    const w2_exl3 = try exl3_load.tryLoadDense(gpa, device, queue, src, &packer, try fmt(&bs[1], "layers.{d}.ffn.ffn.w2", .{fs}), H, c.dense_inter);
                    try exl3_load.validateFfnPair(w1_exl3 != null, w2_exl3 != null);
                    if (w1_exl3 != null or w2_exl3 != null) m.has_exl3 = true;
                    const w1_w = if (w1_exl3 == null) try packer.one(try src.get(try fmt(&b, "layers.{d}.ffn.ffn.w1.weight", .{fs}), .bf16, &.{ c.dense_inter, H })) else dummy_dense;
                    const w2_w = if (w2_exl3 == null) try packer.one(try src.get(try fmt(&b, "layers.{d}.ffn.ffn.w2.weight", .{fs}), .bf16, &.{ H, c.dense_inter })) else dummy_dense;
                    break :blk .{ .dense = .{ .w1 = w1_w, .w2 = w2_w, .w1_exl3 = w1_exl3, .w2_exl3 = w2_exl3 } };
                },
                .moe => blk: {
                    const fs = spec.ffn_sub;
                    fn_ref = try packer.copyPrivate(try src.get(try fmt(&b, "layers.{d}.ffn_norm.weight", .{fs}), .bf16, &.{H}));
                    fc_opt = try loadWideConn(src, &packer, fs, "ffn", c.max_forget);
                    break :blk .{ .moe = try loadMoe(gpa, &c, try fmt(&b, "layers.{d}", .{fs}), true, true, src, device, queue, &packer, opts, &m.has_exl3) };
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
            m.ready += 1;
        }

        const emb = try src.get("tok_embeddings.weight", .bf16, &.{ c.vocab, H });
        const tok_emb = if (opts.private_experts and opts.sioq == null) (try packer.one(emb)).w else emb.ref;
        const frl_t = try src.get("wide_residual_readout.read_logit", .bf16, &.{3});
        const frl = try packer.copyPrivate(frl_t);
        const frd = precomputeReadSc(frl_t);
        const fnorm = try packer.copyPrivate(try src.get("norm.weight", .bf16, &.{H}));
        m.head = try sioq_load.loadHead(gpa, device, &c, src, &packer, opts, tok_emb, frl, frd, fnorm);

        if (opts.load_mtp and c.mtp != null) {
            const ne = try packer.copyPrivate(try src.get("mtp_norm_e.weight", .bf16, &.{H}));
            const nh = try packer.copyPrivate(try src.get("mtp_norm_h.weight", .bf16, &.{H}));
            const ml_w: DenseWeight = if (opts.sioq) |sq| try sq.getLinear("mtp_linear.weight", H, 2 * H) else try packer.one(try src.get("mtp_linear.weight", .bf16, &.{ H, 2 * H }));
            const man = try packer.copyPrivate(try src.get("mtp_layers.0.attention_norm.weight", .bf16, &.{H}));
            const mdsa = try loadDsa(gpa, device, queue, &c, "mtp_layers.0", true, src, &packer, &m.has_exl3, opts.sioq);
            const mfn = try packer.copyPrivate(try src.get("mtp_layers.0.ffn_norm.weight", .bf16, &.{H}));
            const mmoe = try loadMoe(gpa, &c, "mtp_layers.0", false, c.mtp.?.shortcut_moe, src, device, queue, &packer, opts, &m.has_exl3);
            var mmoe_table_owned = true;
            errdefer if (mmoe_table_owned) if (mmoe.table) |tb| tb.deinit();
            const mnorm = try packer.copyPrivate(try src.get("mtp_norm.weight", .bf16, &.{H}));
            m.mtp = .{
                .norm_e = ne,
                .norm_h = nh,
                .linear = ml_w,
                .attn_norm = man,
                .dsa = mdsa,
                .ffn_norm = mfn,
                .moe = mmoe,
                .final_norm = mnorm,
            };
            mmoe_table_owned = false;
        }

        if (opts.load_vision) if (c.vision) |*vc| {
            m.vision = try vision.loadWeights(gpa, device, &c, vc, src, &packer);
        };

        try packer.flush(queue);
        src.flushed(true);
        if (opts.sioq) |sq| {
            m.has_sioq = sq.has_quant_linear;
            m.sioq_max_k = sq.max_k;
            m.sioq_max_n = sq.max_n;
        } else if (opts.lbf11_k) |lk| {
            if (m.has_exl3 and !lk.exl3.hasNax()) return error.Exl3RequiresMetal4Nax;
            try lbf11_pack.packModel(gpa, device, queue, lk, &m);
            if (m.head.lm_head.lbf11 == null or m.head.draft_head.lbf11 == null) return error.MissingPackedHead;
            m.head.lm_head.w = m.head.norm;
            m.head.lm_head.raw_freed = true;
            m.head.draft_head.w = m.head.norm;
            m.head.draft_head.raw_freed = true;
        }
        m.owns_all_weights = opts.private_experts and (opts.sioq == null);
        return m;
    }

    pub fn buffers(m: *const Model, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        try out.appendSlice(a, m.owned.bufs.items);
        for (m.blocks[0..m.ready]) |blk| {
            if (blk.ffn == .moe) if (blk.ffn.moe.table) |t| try out.append(a, t);
        }
        if (m.mtp) |mtp| if (mtp.moe.table) |t| try out.append(a, t);
    }

    pub fn deinit(m: *Model) void {
        if (m.vision) |*v| m.gpa.free(v.layers);
        if (m.mtp) |*mtp| if (mtp.moe.table) |t| t.deinit();
        for (m.blocks[0..m.ready]) |*blk| {
            if (blk.ffn == .moe) if (blk.ffn.moe.table) |t| t.deinit();
        }
        if (m.head.short_to_vocab) |b| b.deinit();
        m.owned.deinit();
        m.gpa.free(m.blocks);
    }
};
