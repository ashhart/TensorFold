//! Lossless resident Metal weight graph for Ling-3.1/3.2/3.3 (BF16, native FP8 block-128, and TFQ6 packs).
const std = @import("std");
const mtl = @import("metal");
const config = @import("config.zig");
const kernels = @import("native_kernels.zig");
const rdma_moe = @import("rdma_moe.zig");
const io_mod = @import("native_graph_io.zig");
const tfq6 = @import("native_tfq6.zig");
const tfq6_pack = @import("tfq6_pack.zig");
const tfq6_kernels = @import("native_kernels_tfq6.zig");
const exl3_mod = @import("native_exl3.zig");
const fitq2_mod = @import("native_fitq2.zig");
const llada3_spec = @import("native_llada3_spec.zig");

const Config = config.Config;
const Reader = io_mod.Reader;
pub const Linear = io_mod.Linear;
pub const Bf16Experts = io_mod.Bf16Experts;
pub const Fp8Experts = io_mod.Fp8Experts;

pub const KdaWeights = struct {
    qkv: Linear,
    f: Linear,
    b: Linear,
    g: Linear,
    o: Linear,
    conv_q: mtl.Buffer,
    conv_k: mtl.Buffer,
    conv_v: mtl.Buffer,
    conv_q_r: ?mtl.Buffer = null,
    conv_k_r: ?mtl.Buffer = null,
    conv_v_r: ?mtl.Buffer = null,
    A_log: mtl.Buffer,
    dt_bias: mtl.Buffer,
    o_norm: mtl.Buffer,
    ptrs: kernels.KdaWeights,
    bikda_ptrs: ?kernels.BikdaWeights = null,
};

pub const IndexerWeights = struct {
    wq_b: Linear,
    wk: Linear,
    weights_proj: Linear,
    k_norm_w: mtl.Buffer,
    k_norm_b: mtl.Buffer,
    wk_gate: ?Linear,
    wk_gate_ape: mtl.Buffer,
};

pub const MlaWeights = struct {
    qa: ?Linear,
    qa_norm: ?mtl.Buffer,
    qb: Linear,
    kva: Linear,
    kva_norm: mtl.Buffer,
    kvb: mtl.Buffer,
    g: ?Linear,
    o: Linear,
    indexer: ?IndexerWeights = null,
};

pub const DenseWeights = struct {
    gate: Linear,
    up: Linear,
    down: Linear,
};

pub const BackboneFormat = enum { bf16, fp8 };
pub const RoutedFormat = enum { bf16, fp8, tfq6, exl3, fitq2 };

/// Resolve the backbone precision label from config quant and on-disk FP8 scale probes.
pub fn resolveBackboneFormat(quant: config.Quant, has_fp8_backbone: bool) BackboneFormat {
    return if (quant == .fp8_block128 or has_fp8_backbone) .fp8 else .bf16;
}

/// Default routed expert format when a graph has no MoE layers.
pub fn defaultRoutedFormat(quant: config.Quant) RoutedFormat {
    return switch (quant) {
        .fp8_block128 => .fp8,
        .exl3 => .exl3,
        .fitq2 => .fitq2,
        else => .bf16,
    };
}

/// Select the routed expert format for one MoE layer from backbone quant and on-disk probes.
pub fn selectLayerRoutedFormat(backbone: config.Quant, has_fq2: bool, has_exl3: bool, has_fp8_scale: bool) error{UnsupportedQuant}!RoutedFormat {
    if (has_fq2 and has_exl3) return error.UnsupportedQuant;
    if (has_fq2) return .fitq2;
    if (has_exl3) return .exl3;
    if (backbone == .fp8_block128 and has_fp8_scale) return .fp8;
    return .bf16;
}

/// Merge routed expert formats across MoE layers (quantized overrides lossless; mixed quant refused).
pub fn combineRoutedFormat(cur: ?RoutedFormat, layer: RoutedFormat) error{UnsupportedQuant}!RoutedFormat {
    const prev = cur orelse return layer;
    if (prev == layer) return prev;
    const prev_q = (prev == .tfq6 or prev == .exl3 or prev == .fitq2);
    const layer_q = (layer == .tfq6 or layer == .exl3 or layer == .fitq2);
    if (prev_q and layer_q) return error.UnsupportedQuant;
    return if (@backingInt(layer) > @backingInt(prev)) layer else prev;
}

pub const RoutedExperts = union(RoutedFormat) {
    bf16: Bf16Experts,
    fp8: Fp8Experts,
    tfq6: tfq6.Experts,
    exl3: exl3_mod.Experts,
    fitq2: fitq2_mod.LayerExperts,
};

/// Where a TFQ6 pack's `moe_LNN.tffp6` files are read from, and the list that keeps them for the graph.
const Tfq6Routed = struct { io: std.Io, dir: []const u8, kept: *tfq6.Pack };

pub const MoeWeights = struct {
    router: Linear,
    bias: ?mtl.Buffer,
    shared: ?DenseWeights,
    routed: RoutedExperts,
};

pub const Layer = struct {
    in_norm: mtl.Buffer,
    post_norm: mtl.Buffer,
    attn: union(enum) { kda: KdaWeights, mla: MlaWeights },
    mlp: union(enum) { dense: DenseWeights, moe: MoeWeights },
};

pub const Mtp = struct {
    enorm: mtl.Buffer,
    hnorm: mtl.Buffer,
    eh_proj: Linear,
    final_norm: mtl.Buffer,
    layer: Layer,
};

pub const Graph = struct {
    gpa: std.mem.Allocator,
    c: Config,
    backbone_format: BackboneFormat = .bf16,
    routed_format: RoutedFormat = .bf16,
    row_major_bf16: bool = false,
    embed: mtl.Buffer,
    final_norm: mtl.Buffer,
    lm_head: Linear,
    zero_bias: mtl.Buffer,
    layers: []Layer,
    mtp: ?Mtp = null,
    llada3_corr: ?llada3_spec.CorrWeights = null,
    remote_moe: ?*rdma_moe.Client = null,
    fitq2_store: ?*fitq2_mod.Store = null,
    owned: std.ArrayList(mtl.Buffer) = .empty,
    /// A TFQ6 pack's mapped files and pipelines; empty and null for BF16 and FP8 checkpoints.
    tfq6: tfq6.Pack = .{},
    tfq6_pipes: ?tfq6_kernels.Pipes = null,

    fn loadIndexer(owned: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, k: *const kernels.Kernels, r: *Reader, c: *const Config, li: usize) !IndexerWeights {
        var pbuf: [192]u8 = undefined;
        const idx_q_in: u32 = if (c.q_lora > 0) c.q_lora else c.hidden;
        const wq_b = try io_mod.loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.indexer.wq_b", .{li}), c.index_n_heads * c.index_head_dim, idx_q_in);
        const wk = try io_mod.loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.indexer.wk", .{li}), c.index_head_dim, c.hidden);
        const weights_proj = try io_mod.loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.indexer.weights_proj", .{li}), c.index_n_heads, c.hidden);
        const k_norm_w = try io_mod.loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.indexer.k_norm.weight", .{li}), c.index_head_dim);
        const k_norm_b = if (c.index_k_norm_layernorm)
            try io_mod.loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.indexer.k_norm.bias", .{li}), c.index_head_dim)
        else zero_b: {
            const zb = try io_mod.allocBuf(owned, gpa, device, @as(usize, c.index_head_dim) * 4);
            @memset(zb.slice(f32, c.index_head_dim), 0);
            break :zero_b zb;
        };
        const wk_gate: ?Linear = if (c.index_weighted_pooling)
            try io_mod.loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.indexer.wk_gate", .{li}), c.index_head_dim, c.hidden)
        else
            null;
        const wk_gate_ape = if (c.index_weighted_pooling)
            try io_mod.loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.indexer.wk_gate_ape", .{li}), @as(usize, c.index_compress_ratio) * c.index_head_dim)
        else zero_ape: {
            const za = try io_mod.allocBuf(owned, gpa, device, @as(usize, c.index_compress_ratio) * c.index_head_dim * 4);
            @memset(za.slice(f32, @as(usize, c.index_compress_ratio) * c.index_head_dim), 0);
            break :zero_ape za;
        };
        return .{ .wq_b = wq_b, .wk = wk, .weights_proj = weights_proj, .k_norm_w = k_norm_w, .k_norm_b = k_norm_b, .wk_gate = wk_gate, .wk_gate_ape = wk_gate_ape };
    }

    fn loadLayer(owned: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, k: *const kernels.Kernels, r: *Reader, fq2: ?*fitq2_mod.Store, c: *const Config, li: usize, expert_lo: u32, expert_hi: u32, packed_experts: ?Tfq6Routed) !Layer {
        const W = c.kda_heads * c.kda_dim;
        var pbuf: [192]u8 = undefined;
        const in_norm = try io_mod.loadRawCopy(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.input_layernorm.weight", .{li}), .bf16, @as(usize, c.hidden) * 2);
        const post_norm = try io_mod.loadRawCopy(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.post_attention_layernorm.weight", .{li}), .bf16, @as(usize, c.hidden) * 2);

        const attn: @FieldType(Layer, "attn") = switch (c.kind(@intCast(li))) {
            .kda => blk: {
                const qkv = try io_mod.loadStackedQkv(owned, gpa, device, queue, k, r, li, W, c.hidden);
                const f = try io_mod.loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.f_proj", .{li}), W, c.hidden);
                const b_p = try io_mod.loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.b_proj", .{li}), c.kda_heads, c.hidden);
                const g_p = try io_mod.loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.g_proj", .{li}), W, c.hidden);
                const o = try io_mod.loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.o_proj", .{li}), c.hidden, W);
                const cq = try io_mod.loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_conv1d.weight", .{li}), @as(usize, W) * c.conv);
                const ck = try io_mod.loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.k_conv1d.weight", .{li}), @as(usize, W) * c.conv);
                const cv = try io_mod.loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.v_conv1d.weight", .{li}), @as(usize, W) * c.conv);
                const alog = try io_mod.loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.A_log", .{li}), c.kda_heads);
                const dt = try io_mod.loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.dt_bias", .{li}), W);
                const on = try io_mod.loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.o_norm.weight", .{li}), c.kda_dim);
                const rq_name = try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_conv1d_right.weight", .{li});
                const has_r = c.has_soldiff and r.contains(rq_name);
                const cqr: ?mtl.Buffer = if (has_r) try io_mod.loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_conv1d_right.weight", .{li}), @as(usize, W) * 3) else null;
                const ckr: ?mtl.Buffer = if (has_r) try io_mod.loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.k_conv1d_right.weight", .{li}), @as(usize, W) * 3) else null;
                const cvr: ?mtl.Buffer = if (has_r) try io_mod.loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.v_conv1d_right.weight", .{li}), @as(usize, W) * 3) else null;
                const bikda_ptrs: ?kernels.BikdaWeights = if (has_r) .{
                    .conv_q = cq.gpuAddress(),
                    .conv_k = ck.gpuAddress(),
                    .conv_v = cv.gpuAddress(),
                    .conv_q_r = cqr.?.gpuAddress(),
                    .conv_k_r = ckr.?.gpuAddress(),
                    .conv_v_r = cvr.?.gpuAddress(),
                    .A_log = alog.gpuAddress(),
                    .dt_bias = dt.gpuAddress(),
                    .o_norm = on.gpuAddress(),
                } else null;
                break :blk .{ .kda = .{
                    .qkv = qkv,
                    .f = f,
                    .b = b_p,
                    .g = g_p,
                    .o = o,
                    .conv_q = cq,
                    .conv_k = ck,
                    .conv_v = cv,
                    .conv_q_r = cqr,
                    .conv_k_r = ckr,
                    .conv_v_r = cvr,
                    .A_log = alog,
                    .dt_bias = dt,
                    .o_norm = on,
                    .ptrs = .{ .conv_q = cq.gpuAddress(), .conv_k = ck.gpuAddress(), .conv_v = cv.gpuAddress(), .A_log = alog.gpuAddress(), .dt_bias = dt.gpuAddress(), .o_norm = on.gpuAddress() },
                    .bikda_ptrs = bikda_ptrs,
                } };
            },
            .mla => blk: {
                const qa: ?Linear = if (c.q_lora > 0) try io_mod.loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_a_proj", .{li}), c.q_lora, c.hidden) else null;
                const qa_norm: ?mtl.Buffer = if (c.q_lora > 0) try io_mod.loadRawCopy(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_a_layernorm.weight", .{li}), .bf16, @as(usize, c.q_lora) * 2) else null;
                const qb = if (c.q_lora > 0)
                    try io_mod.loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_b_proj", .{li}), c.mla_heads * c.qkDim(), c.q_lora)
                else
                    try io_mod.loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_proj", .{li}), c.mla_heads * c.qkDim(), c.hidden);
                const kva = try io_mod.loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.kv_a_proj_with_mqa", .{li}), c.kv_lora + c.rope_dim, c.hidden);
                const kva_norm = try io_mod.loadRawCopy(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.kv_a_layernorm.weight", .{li}), .bf16, @as(usize, c.kv_lora) * 2);
                const wkc_probe = try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.w_kc", .{li});
                const kvb = if (r.contains(wkc_probe))
                    try io_mod.loadKvbFromWkcWvc(owned, gpa, device, r, c, li)
                else
                    try io_mod.loadRowMajorLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.kv_b_proj", .{li}), c.mla_heads * (c.nope + c.v_dim), c.kv_lora);
                const g_p: ?Linear = if (c.head_gate) try io_mod.loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.g_proj", .{li}), c.mla_heads, c.hidden) else null;
                const o = try io_mod.loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.dense", .{li}), c.hidden, c.mla_heads * c.v_dim);
                const indexer: ?IndexerWeights = if (c.hasCsaIndexer()) try loadIndexer(owned, gpa, device, queue, k, r, c, li) else null;
                break :blk .{ .mla = .{ .qa = qa, .qa_norm = qa_norm, .qb = qb, .kva = kva, .kva_norm = kva_norm, .kvb = kvb, .g = g_p, .o = o, .indexer = indexer } };
            },
        };

        const mlp: @FieldType(Layer, "mlp") = if (!c.isMoe(@intCast(li))) .{ .dense = .{
            .gate = try io_mod.loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.gate_proj", .{li}), c.dense_inter, c.hidden),
            .up = try io_mod.loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.up_proj", .{li}), c.dense_inter, c.hidden),
            .down = try io_mod.loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.down_proj", .{li}), c.hidden, c.dense_inter),
        } } else blk: {
            try io_mod.plainOnly(r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.gate", .{li}), c.experts, c.hidden);
            const router = try io_mod.loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.gate", .{li}), c.experts, c.hidden);
            const bias: ?mtl.Buffer = if (c.expert_bias) try io_mod.loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.gate.expert_bias", .{li}), c.experts) else null;
            const shared: ?DenseWeights = if (c.shared_inter > 0) .{
                .gate = try io_mod.loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.shared_experts.gate_proj", .{li}), c.shared_inter, c.hidden),
                .up = try io_mod.loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.shared_experts.up_proj", .{li}), c.shared_inter, c.hidden),
                .down = try io_mod.loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.shared_experts.down_proj", .{li}), c.hidden, c.shared_inter),
            } else null;
            var tbuf: [192]u8 = undefined;
            const trellis_probe = try std.fmt.bufPrint(&tbuf, "model.layers.{d}.mlp.experts.0.gate_proj.trellis", .{li});
            const fp8_probe = try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.experts.0.gate_proj.weight_scale_inv", .{li});
            const partial_range = (expert_lo != 0 or expert_hi != c.experts);
            const has_fq2 = fq2 != null and fq2.?.hasRoutedLayer(li);
            const has_exl3 = r.contains(trellis_probe);
            const from_tfq6: ?tfq6.Experts = if (packed_experts) |x| try tfq6.loadExperts(gpa, x.io, device, x.dir, c, li, &r.why) else null;
            if (from_tfq6) |x| {
                errdefer x.deinit();
                try packed_experts.?.kept.experts.append(gpa, x);
            }
            if (from_tfq6 != null and (has_fq2 or has_exl3)) return error.UnsupportedQuant;
            const routed_fmt: RoutedFormat = if (from_tfq6 != null) .tfq6 else try selectLayerRoutedFormat(c.quant, has_fq2, has_exl3, r.contains(fp8_probe));
            if (partial_range and routed_fmt != .fp8) return error.UnsupportedQuant;
            const routed: RoutedExperts = switch (routed_fmt) {
                .tfq6 => .{ .tfq6 = from_tfq6.? },
                .fitq2 => .{ .fitq2 = try fq2.?.loadLayer(owned, gpa, device, c, li) },
                .exl3 => .{ .exl3 = try exl3_mod.loadLayer(owned, gpa, device, r, c, li) },
                .fp8 => .{ .fp8 = try io_mod.loadFp8Layer(owned, gpa, device, r, c, li, expert_lo, expert_hi) },
                .bf16 => .{ .bf16 = try io_mod.loadBf16Layer(owned, gpa, device, queue, k, r, c, li) },
            };
            break :blk .{ .moe = .{ .router = router, .bias = bias, .shared = shared, .routed = routed } };
        };

        return .{ .in_norm = in_norm, .post_norm = post_norm, .attn = attn, .mlp = mlp };
    }

    pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, k: *const kernels.Kernels, dir: []const u8) !Graph {
        return loadWithRange(gpa, io, device, queue, k, dir, 0, 0);
    }

    pub fn loadWithRange(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, k: *const kernels.Kernels, dir: []const u8, req_lo: u32, req_hi: u32) !Graph {
        var why: config.Why = .{};
        return loadExplained(gpa, io, device, queue, k, dir, req_lo, req_hi, &why) catch |e| {
            if (why.text().len > 0) std.log.err("{s}", .{why.text()});
            return e;
        };
    }

    /// `loadWithRange` that leaves a sentence in `explain` when a TFQ6 pack is refused.
    pub fn loadExplained(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, k: *const kernels.Kernels, dir: []const u8, req_lo: u32, req_hi: u32, explain: *config.Why) !Graph {
        const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(cfg_path);
        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(16 << 20));
        defer gpa.free(cfg_bytes);
        var why: config.Why = .{};
        var c = try config.parse(gpa, cfg_bytes, &why);
        if (c.quant != .bf16 and c.quant != .fp8_block128 and c.quant != .exl3 and c.quant != .fitq2) return error.UnsupportedQuant;
        const expert_lo = req_lo;
        const expert_hi = if (req_hi == 0) c.experts else req_hi;
        if (expert_lo != 0 or expert_hi != c.experts) {
            if (c.quant != .fp8_block128) return error.UnsupportedQuant;
            if (expert_lo != 0 or !kernels.validRdmaSplit(true, expert_hi, c.experts)) return error.BadRdmaConfig;
        }

        var r = try Reader.open(gpa, io, dir);
        defer r.deinit();
        errdefer if (r.why.text().len > 0) {
            explain.* = r.why;
        };

        // A TFQ6 pack keeps the original config.json, so its files tell: the manifest, moe_LNN.tffp6 (MTP too).
        var pbuf: [192]u8 = undefined;
        const has_mtp = r.contains(try std.fmt.bufPrint(&pbuf, "model.layers.{d}.enorm.weight", .{c.layers}));
        const found = try tfq6_pack.detect(io, dir, c.dense_layers, c.layers + @intFromBool(has_mtp), &r.why);
        var pack: tfq6.Pack = .{};
        errdefer pack.deinit(gpa);
        var pipes: ?tfq6_kernels.Pipes = null;
        errdefer if (pipes) |*p| p.deinit();
        if (found.any()) {
            if (expert_lo != 0 or expert_hi != c.experts) {
                r.why.set("Ling: a TFQ6 pack runs on one Mac; --speed-up needs FP8 routed experts", .{});
                return error.UnsupportedQuant;
            }
            if (found.dense) {
                pack.dense = try tfq6.Dense.open(gpa, io, device, dir, &r.why);
                r.tfq6 = &pack.dense;
            }
            pipes = try tfq6_kernels.Pipes.load(device);
        }
        const packed_experts: ?Tfq6Routed = if (found.any()) .{ .io = io, .dir = dir, .kept = &pack } else null;

        const fq2_store = try fitq2_mod.Store.openIfPresent(gpa, io, dir);
        errdefer if (fq2_store) |s| s.deinit();
        if (c.quant == .fitq2 and fq2_store == null) return error.BadFitqManifest;
        if (found.any() and (fq2_store != null or c.quant == .exl3 or c.quant == .fitq2)) {
            r.why.set("Ling: cannot mix a TFQ6 pack with EXL3 or FITQ 2.0 weights", .{});
            return error.UnsupportedQuant;
        }

        const has_fp8_backbone = r.contains("model.layers.0.attention.q_proj.weight_scale_inv") or
            r.contains("model.layers.0.attention.q_a_proj.weight_scale_inv") or
            r.contains("model.layers.0.mlp.gate_proj.weight_scale_inv");
        const backbone_format = resolveBackboneFormat(c.quant, has_fp8_backbone);

        var owned: std.ArrayList(mtl.Buffer) = .empty;
        errdefer {
            for (owned.items) |b| b.deinit();
            owned.deinit(gpa);
        }

        const embed = try io_mod.loadRawCopy(&owned, gpa, device, &r, "model.word_embeddings.weight", .bf16, @as(usize, c.vocab) * c.hidden * 2);
        const final_norm = try io_mod.loadRawCopy(&owned, gpa, device, &r, "model.norm.weight", .bf16, @as(usize, c.hidden) * 2);
        const lm_head = try io_mod.loadLinear(&owned, gpa, device, queue, k, &r, "lm_head", c.vocab, c.hidden);
        const zero_bias = try io_mod.allocBuf(&owned, gpa, device, @as(usize, c.experts) * 4);
        @memset(zero_bias.slice(f32, c.experts), 0);

        const layers = try gpa.alloc(Layer, c.layers);
        errdefer gpa.free(layers);
        var routed_seen: ?RoutedFormat = null;
        for (0..c.layers) |li| {
            layers[li] = try loadLayer(&owned, gpa, device, queue, k, &r, fq2_store, &c, li, expert_lo, expert_hi, packed_experts);
            if (layers[li].mlp == .moe) {
                routed_seen = try combineRoutedFormat(routed_seen, std.meta.activeTag(layers[li].mlp.moe.routed));
            }
            if (c.layers >= 32 and (li == 0 or (li + 1) % 8 == 0 or li + 1 == c.layers)) {
                std.log.info("ling: loaded layer {d}/{d}", .{ li + 1, c.layers });
            }
        }

        var mtp: ?Mtp = null;
        if (has_mtp) {
            const mi: usize = c.layers;
            const enorm = try io_mod.loadRawCopy(&owned, gpa, device, &r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.enorm.weight", .{mi}), .bf16, @as(usize, c.hidden) * 2);
            const hnorm = try io_mod.loadRawCopy(&owned, gpa, device, &r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.hnorm.weight", .{mi}), .bf16, @as(usize, c.hidden) * 2);
            const eh_proj = try io_mod.loadLinear(&owned, gpa, device, queue, k, &r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.eh_proj", .{mi}), c.hidden, 2 * c.hidden);
            const mtp_final = try io_mod.loadRawCopy(&owned, gpa, device, &r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.final_layernorm.weight", .{mi}), .bf16, @as(usize, c.hidden) * 2);
            // MTP executes locally without remote_moe, so always load the full [0, c.experts) range.
            const mtp_layer = try loadLayer(&owned, gpa, device, queue, k, &r, fq2_store, &c, mi, 0, c.experts, packed_experts);
            if (mtp_layer.mlp == .moe) {
                routed_seen = try combineRoutedFormat(routed_seen, std.meta.activeTag(mtp_layer.mlp.moe.routed));
            }
            mtp = .{ .enorm = enorm, .hnorm = hnorm, .eh_proj = eh_proj, .final_norm = mtp_final, .layer = mtp_layer };
            if (c.mtp == 0) c.mtp = 1;
            std.log.info("ling: loaded native MTP layer {d}", .{mi});
        }
        const routed_format = routed_seen orelse defaultRoutedFormat(c.quant);
        var llada3_corr = try llada3_spec.loadCorrWeights(&owned, gpa, device, queue, k, &r, &c);
        errdefer if (llada3_corr) |*cw| cw.deinit(gpa);

        return .{
            .gpa = gpa,
            .c = c,
            .backbone_format = backbone_format,
            .routed_format = routed_format,
            .row_major_bf16 = k.bf16_nax != null,
            .embed = embed,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .zero_bias = zero_bias,
            .layers = layers,
            .mtp = mtp,
            .llada3_corr = llada3_corr,
            .fitq2_store = fq2_store,
            .owned = owned,
            .tfq6 = pack,
            .tfq6_pipes = pipes,
        };
    }

    pub fn hasLlada3SelfSpec(g: *const Graph) bool {
        if (!g.c.is_llada3 or !g.c.has_soldiff or g.c.llada3_block_size < 2 or g.c.llada3_mask_token == null) return false;
        for (g.layers) |*w| {
            if (w.attn == .kda and w.attn.kda.bikda_ptrs == null) return false;
        }
        return true;
    }

    pub fn hasTfq6(g: *const Graph) bool {
        return g.tfq6_pipes != null;
    }

    pub const WorkerExperts = struct {
        gpa: std.mem.Allocator,
        c: Config,
        layers: []?Fp8Experts,
        owned: std.ArrayList(mtl.Buffer) = .empty,

        pub fn buffers(w: *const WorkerExperts, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
            try out.appendSlice(gpa, w.owned.items);
        }

        pub fn deinit(w: *WorkerExperts) void {
            for (w.owned.items) |b| b.deinit();
            w.owned.deinit(w.gpa);
            w.gpa.free(w.layers);
        }
    };

    /// Load routed FP8 experts [expert_lo, expert_hi) across MoE layers for Rank-1 TB5 RDMA worker.
    pub fn loadWorkerExperts(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, expert_lo: u32, expert_hi: u32) !WorkerExperts {
        const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(cfg_path);
        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(16 << 20));
        defer gpa.free(cfg_bytes);
        var why: config.Why = .{};
        const c = try config.parse(gpa, cfg_bytes, &why);
        if (c.quant != .fp8_block128) return error.UnsupportedQuant;
        const eff_hi = if (expert_hi == 0) c.experts else expert_hi;
        if (!kernels.validWorkerRange(true, expert_lo, eff_hi, c.experts)) return error.BadRdmaConfig;

        var r = try Reader.open(gpa, io, dir);
        defer r.deinit();

        var owned: std.ArrayList(mtl.Buffer) = .empty;
        errdefer {
            for (owned.items) |b| b.deinit();
            owned.deinit(gpa);
        }
        const layers = try gpa.alloc(?Fp8Experts, c.layers);
        errdefer gpa.free(layers);
        @memset(layers, null);
        for (c.dense_layers..c.layers) |li| {
            layers[li] = try io_mod.loadFp8Layer(&owned, gpa, device, &r, &c, li, expert_lo, eff_hi);
            if (li == c.dense_layers or (li + 1) % 8 == 0 or li + 1 == c.layers) {
                std.log.info("ling-worker: loaded FP8 experts [{d}..{d}) layer {d}/{d}", .{ expert_lo, eff_hi, li + 1, c.layers });
            }
        }
        return .{ .gpa = gpa, .c = c, .layers = layers, .owned = owned };
    }

    pub fn buffers(g: *const Graph, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        try out.appendSlice(gpa, g.owned.items);
        if (g.fitq2_store) |s| try s.buffers(out, gpa);
    }

    pub fn deinit(g: *Graph) void {
        if (g.llada3_corr) |*cw| cw.deinit(g.gpa);
        if (g.remote_moe) |rc| rc.deinit();
        if (g.fitq2_store) |s| s.deinit();
        for (g.owned.items) |b| b.deinit();
        g.owned.deinit(g.gpa);
        g.tfq6.deinit(g.gpa);
        if (g.tfq6_pipes) |*p| p.deinit();
        g.gpa.free(g.layers);
    }
};

test "graph separates routed expert format from FP8 and BF16 backbone quant" {
    const t = std.testing;
    // FP8 backbone with EXL3 or FITQ2 routed experts selects quantized routed format, keeping backbone FP8.
    try t.expectEqual(BackboneFormat.fp8, resolveBackboneFormat(.fp8_block128, false));
    try t.expectEqual(BackboneFormat.fp8, resolveBackboneFormat(.fitq2, true));
    try t.expectEqual(BackboneFormat.fp8, resolveBackboneFormat(.exl3, true));
    try t.expectEqual(BackboneFormat.bf16, resolveBackboneFormat(.bf16, false));
    try t.expectEqual(BackboneFormat.bf16, resolveBackboneFormat(.fitq2, false));

    try t.expectEqual(RoutedFormat.fitq2, try selectLayerRoutedFormat(.fp8_block128, true, false, true));
    try t.expectEqual(RoutedFormat.exl3, try selectLayerRoutedFormat(.fp8_block128, false, true, true));
    try t.expectEqual(RoutedFormat.fp8, try selectLayerRoutedFormat(.fp8_block128, false, false, true));
    try t.expectEqual(RoutedFormat.bf16, try selectLayerRoutedFormat(.fp8_block128, false, false, false));
    try t.expectEqual(RoutedFormat.fitq2, try selectLayerRoutedFormat(.bf16, true, false, false));
    try t.expectEqual(RoutedFormat.exl3, try selectLayerRoutedFormat(.bf16, false, true, false));
    try t.expectEqual(RoutedFormat.bf16, try selectLayerRoutedFormat(.bf16, false, false, true));
    try t.expectError(error.UnsupportedQuant, selectLayerRoutedFormat(.fp8_block128, true, true, false));

    try t.expectEqual(RoutedFormat.exl3, try combineRoutedFormat(.fp8, .exl3));
    try t.expectEqual(RoutedFormat.fitq2, try combineRoutedFormat(.fp8, .fitq2));
    try t.expectEqual(RoutedFormat.fitq2, try combineRoutedFormat(.bf16, .fitq2));
    try t.expectError(error.UnsupportedQuant, combineRoutedFormat(.exl3, .fitq2));
    try t.expectError(error.UnsupportedQuant, combineRoutedFormat(.fitq2, .exl3));
}
