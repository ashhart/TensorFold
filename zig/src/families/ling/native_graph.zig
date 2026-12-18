//! Resident Metal weight graph for Ling-3.1/3.2 (BF16/FP8-block128 backbone + EXL3 NAX or BF16 MoE experts).
const std = @import("std");
const mtl = @import("metal");
const config = @import("config.zig");
const kernels = @import("native_kernels.zig");
const graph_io = @import("native_graph_io.zig");
const graph_experts = @import("native_graph_experts.zig");

const Config = config.Config;
const Reader = graph_io.Reader;
const allocBuf = graph_io.allocBuf;
const loadRawCopy = graph_io.loadRawCopy;
const loadF32Widened = graph_io.loadF32Widened;
const loadLinear = graph_io.loadLinear;
const loadRowMajorLinear = graph_io.loadRowMajorLinear;
const loadStackedQkv = graph_io.loadStackedQkv;
const loadExl3Layer = graph_experts.loadExl3Layer;
const loadBf16Layer = graph_experts.loadBf16Layer;

pub const QuantKind = graph_io.QuantKind;
pub const Linear = graph_io.Linear;
pub const Exl3Experts = graph_experts.Exl3Experts;
pub const Bf16Experts = graph_experts.Bf16Experts;

const BackbonePolicy = struct {
    kda: QuantKind = .q4,
    mla: QuantKind = .q4,
    mlp: QuantKind = .q4,
    lm_head: QuantKind = .q8,
    label: []const u8 = "q4",

    fn fromEnv() BackbonePolicy {
        const raw = @import("sys").environment.rawText("TF_LING_BACKBONE") orelse return .{};
        if (std.mem.trim(u8, raw, " \t\r\n").len == 0) return .{};
        if (std.mem.eql(u8, raw, "bf16") or std.mem.eql(u8, raw, "none")) {
            return .{ .kda = .none, .mla = .none, .mlp = .none, .lm_head = .none, .label = "bf16" };
        }
        if (std.mem.eql(u8, raw, "q8")) {
            return .{ .kda = .q8, .mla = .q8, .mlp = .q8, .lm_head = .q8, .label = "q8" };
        }
        if (std.mem.eql(u8, raw, "q4_kda")) {
            return .{ .kda = .q4, .mla = .q8, .mlp = .q8, .lm_head = .q8, .label = "q4_kda" };
        }
        if (std.mem.eql(u8, raw, "q4")) {
            return .{ .kda = .q4, .mla = .q4, .mlp = .q4, .lm_head = .q8, .label = "q4" };
        }
        if (std.mem.eql(u8, raw, "q4_all")) {
            return .{ .kda = .q4, .mla = .q4, .mlp = .q4, .lm_head = .q4, .label = "q4_all" };
        }
        if (std.mem.eql(u8, raw, "q4_g64")) {
            return .{ .kda = .q4_g64, .mla = .q4_g64, .mlp = .q4_g64, .lm_head = .q8, .label = "q4_g64" };
        }
        if (std.mem.eql(u8, raw, "q4_g64_all")) {
            return .{ .kda = .q4_g64, .mla = .q4_g64, .mlp = .q4_g64, .lm_head = .q4_g64, .label = "q4_g64_all" };
        }
        std.log.warn("ling: unknown TF_LING_BACKBONE='{s}', defaulting to q4", .{raw});
        return .{};
    }
};

pub const KdaWeights = struct {
    qkv: Linear, // stacked [q; k; v] of shape [3*W, H]
    f: Linear,
    b: Linear,
    g: Linear,
    o: Linear,
    conv_q: mtl.Buffer,
    conv_k: mtl.Buffer,
    conv_v: mtl.Buffer,
    A_log: mtl.Buffer,
    dt_bias: mtl.Buffer,
    o_norm: mtl.Buffer,
    ptrs: kernels.KdaWeights,
};

pub const MlaWeights = struct {
    qa: ?Linear,
    qa_norm: ?mtl.Buffer,
    qb: Linear, // q_b_proj if q_lora > 0 else q_proj
    kva: Linear,
    kva_norm: mtl.Buffer,
    kvb: mtl.Buffer, // row-major BF16 [heads * 256, 512] (NOT interleaved)
    g: ?Linear,
    o: Linear,
};

pub const DenseWeights = struct {
    gate: Linear,
    up: Linear,
    down: Linear,
};

pub const RoutedExperts = union(enum) {
    exl3: Exl3Experts,
    bf16: Bf16Experts,
};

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
    row_major_bf16: bool = false,
    backbone_kind: QuantKind = .none,
    embed: mtl.Buffer,
    final_norm: mtl.Buffer,
    lm_head: Linear,
    zero_bias: mtl.Buffer,
    layers: []Layer,
    mtp: ?Mtp = null,
    owned: std.ArrayList(mtl.Buffer) = .empty,

    fn loadLayer(
        owned: *std.ArrayList(mtl.Buffer),
        gpa: std.mem.Allocator,
        device: mtl.Device,
        queue: mtl.Queue,
        k: *const kernels.Kernels,
        r: *Reader,
        c: *const Config,
        policy: BackbonePolicy,
        li: usize,
    ) !Layer {
        const W = c.kda_heads * c.kda_dim;
        var pbuf: [192]u8 = undefined;
        const in_norm = try loadRawCopy(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.input_layernorm.weight", .{li}), .bf16, @as(usize, c.hidden) * 2);
        const post_norm = try loadRawCopy(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.post_attention_layernorm.weight", .{li}), .bf16, @as(usize, c.hidden) * 2);

        const attn: @FieldType(Layer, "attn") = switch (c.kind(@intCast(li))) {
            .kda => blk: {
                const qkv = try loadStackedQkv(owned, gpa, device, queue, k, r, li, W, c.hidden, policy.kda);
                const f = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.f_proj", .{li}), W, c.hidden, policy.kda);
                // Keep tiny scalar gate b_proj (N=64) in verbatim BF16.
                const b_p = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.b_proj", .{li}), c.kda_heads, c.hidden, .none);
                const g_p = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.g_proj", .{li}), W, c.hidden, policy.kda);
                const o = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.o_proj", .{li}), c.hidden, W, policy.kda);
                const cq = try loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_conv1d.weight", .{li}), @as(usize, W) * c.conv);
                const ck = try loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.k_conv1d.weight", .{li}), @as(usize, W) * c.conv);
                const cv = try loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.v_conv1d.weight", .{li}), @as(usize, W) * c.conv);
                const alog = try loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.A_log", .{li}), c.kda_heads);
                const dt = try loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.dt_bias", .{li}), W);
                const on = try loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.o_norm.weight", .{li}), c.kda_dim);
                break :blk .{ .kda = .{
                    .qkv = qkv,
                    .f = f,
                    .b = b_p,
                    .g = g_p,
                    .o = o,
                    .conv_q = cq,
                    .conv_k = ck,
                    .conv_v = cv,
                    .A_log = alog,
                    .dt_bias = dt,
                    .o_norm = on,
                    .ptrs = .{
                        .conv_q = cq.gpuAddress(),
                        .conv_k = ck.gpuAddress(),
                        .conv_v = cv.gpuAddress(),
                        .A_log = alog.gpuAddress(),
                        .dt_bias = dt.gpuAddress(),
                        .o_norm = on.gpuAddress(),
                    },
                } };
            },
            .mla => blk: {
                const qa: ?Linear = if (c.q_lora > 0) try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_a_proj", .{li}), c.q_lora, c.hidden, policy.mla) else null;
                const qa_norm: ?mtl.Buffer = if (c.q_lora > 0) try loadRawCopy(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_a_layernorm.weight", .{li}), .bf16, @as(usize, c.q_lora) * 2) else null;
                const qb = if (c.q_lora > 0)
                    try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_b_proj", .{li}), c.mla_heads * c.qkDim(), c.q_lora, policy.mla)
                else
                    try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_proj", .{li}), c.mla_heads * c.qkDim(), c.hidden, policy.mla);
                const kva = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.kv_a_proj_with_mqa", .{li}), c.kv_lora + c.rope_dim, c.hidden, policy.mla);
                const kva_norm = try loadRawCopy(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.kv_a_layernorm.weight", .{li}), .bf16, @as(usize, c.kv_lora) * 2);
                // kv_b_proj is row-major BF16 (NOT interleaved) for k3_mla_qlat / k3_mla_uv.
                const kvb = try loadRowMajorLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.kv_b_proj", .{li}), c.mla_heads * (c.nope + c.v_dim), c.kv_lora);
                // Keep tiny per-head MLA gate (N=64) in verbatim BF16.
                const g_p: ?Linear = if (c.head_gate) try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.g_proj", .{li}), c.mla_heads, c.hidden, .none) else null;
                const o = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.dense", .{li}), c.hidden, c.mla_heads * c.v_dim, policy.mla);
                break :blk .{ .mla = .{ .qa = qa, .qa_norm = qa_norm, .qb = qb, .kva = kva, .kva_norm = kva_norm, .kvb = kvb, .g = g_p, .o = o } };
            },
        };

        const mlp: @FieldType(Layer, "mlp") = if (!c.isMoe(@intCast(li))) .{ .dense = .{
            .gate = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.gate_proj", .{li}), c.dense_inter, c.hidden, policy.mlp),
            .up = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.up_proj", .{li}), c.dense_inter, c.hidden, policy.mlp),
            .down = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.down_proj", .{li}), c.hidden, c.dense_inter, policy.mlp),
        } } else blk: {
            // Keep MoE router in verbatim BF16 for exact top-k routing parity.
            const router = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.gate", .{li}), c.experts, c.hidden, .none);
            const bias: ?mtl.Buffer = if (c.expert_bias)
                try loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.gate.expert_bias", .{li}), c.experts)
            else
                null;
            const shared: ?DenseWeights = if (c.shared_inter > 0) .{
                .gate = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.shared_experts.gate_proj", .{li}), c.shared_inter, c.hidden, policy.mlp),
                .up = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.shared_experts.up_proj", .{li}), c.shared_inter, c.hidden, policy.mlp),
                .down = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.shared_experts.down_proj", .{li}), c.hidden, c.shared_inter, policy.mlp),
            } else null;
            const trellis_probe = try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.experts.0.gate_proj.trellis", .{li});
            const routed: RoutedExperts = if (r.contains(trellis_probe))
                .{ .exl3 = try loadExl3Layer(owned, gpa, device, r, c, li) }
            else
                .{ .bf16 = try loadBf16Layer(owned, gpa, device, queue, k, r, c, li) };
            break :blk .{ .moe = .{ .router = router, .bias = bias, .shared = shared, .routed = routed } };
        };

        return .{ .in_norm = in_norm, .post_norm = post_norm, .attn = attn, .mlp = mlp };
    }

    pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, k: *const kernels.Kernels, dir: []const u8) !Graph {
        const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(cfg_path);
        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(16 << 20));
        defer gpa.free(cfg_bytes);
        var why: config.Why = .{};
        var c = try config.parse(gpa, cfg_bytes, &why);

        var r = try Reader.open(gpa, io, dir);
        defer r.deinit();

        var owned: std.ArrayList(mtl.Buffer) = .empty;
        errdefer {
            for (owned.items) |b| b.deinit();
            owned.deinit(gpa);
        }

        const policy = BackbonePolicy.fromEnv();
        if (c.layers >= 8) {
            std.log.info("ling: backbone decode quant = {s} (kda={s}, mla={s}, mlp={s}, lm_head={s})", .{
                policy.label, @tagName(policy.kda), @tagName(policy.mla), @tagName(policy.mlp), @tagName(policy.lm_head),
            });
        }

        const embed = try loadRawCopy(&owned, gpa, device, &r, "model.word_embeddings.weight", .bf16, @as(usize, c.vocab) * c.hidden * 2);
        const final_norm = try loadRawCopy(&owned, gpa, device, &r, "model.norm.weight", .bf16, @as(usize, c.hidden) * 2);
        const lm_head = try loadLinear(&owned, gpa, device, queue, k, &r, "lm_head", c.vocab, c.hidden, policy.lm_head);
        const zero_bias = try allocBuf(&owned, gpa, device, @as(usize, c.experts) * 4);
        @memset(zero_bias.slice(f32, c.experts), 0);

        const layers = try gpa.alloc(Layer, c.layers);
        errdefer gpa.free(layers);

        for (0..c.layers) |li| {
            layers[li] = try loadLayer(&owned, gpa, device, queue, k, &r, &c, policy, li);
            if (c.layers >= 32 and (li == 0 or (li + 1) % 8 == 0 or li + 1 == c.layers)) {
                std.log.info("ling: loaded layer {d}/{d}", .{ li + 1, c.layers });
            }
        }

        var mtp: ?Mtp = null;
        {
            var pbuf: [192]u8 = undefined;
            const probe = try std.fmt.bufPrint(&pbuf, "model.layers.{d}.enorm.weight", .{c.layers});
            if (r.contains(probe)) {
                const mi: usize = c.layers;
                const enorm = try loadRawCopy(&owned, gpa, device, &r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.enorm.weight", .{mi}), .bf16, @as(usize, c.hidden) * 2);
                const hnorm = try loadRawCopy(&owned, gpa, device, &r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.hnorm.weight", .{mi}), .bf16, @as(usize, c.hidden) * 2);
                const eh_proj = try loadLinear(&owned, gpa, device, queue, k, &r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.eh_proj", .{mi}), c.hidden, 2 * c.hidden, policy.mla);
                const mtp_final = try loadRawCopy(&owned, gpa, device, &r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.final_layernorm.weight", .{mi}), .bf16, @as(usize, c.hidden) * 2);
                const mtp_layer = try loadLayer(&owned, gpa, device, queue, k, &r, &c, policy, mi);
                mtp = .{
                    .enorm = enorm,
                    .hnorm = hnorm,
                    .eh_proj = eh_proj,
                    .final_norm = mtp_final,
                    .layer = mtp_layer,
                };
                if (c.mtp == 0) c.mtp = 1;
                std.log.info("ling: loaded native MTP layer {d}", .{mi});
            }
        }

        return .{
            .gpa = gpa,
            .c = c,
            .row_major_bf16 = k.bf16_nax != null,
            .backbone_kind = policy.kda,
            .embed = embed,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .zero_bias = zero_bias,
            .layers = layers,
            .mtp = mtp,
            .owned = owned,
        };
    }

    pub fn buffers(g: *const Graph, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        try out.appendSlice(gpa, g.owned.items);
    }

    pub fn deinit(g: *Graph) void {
        for (g.owned.items) |b| b.deinit();
        g.owned.deinit(g.gpa);
        g.gpa.free(g.layers);
    }
};
