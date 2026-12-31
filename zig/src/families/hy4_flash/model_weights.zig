//! Checkpoint-backed weights for the target graph and DFly2. GPU loaders consume one layer at a time.
const std = @import("std");
const core = @import("core");
const config = @import("config.zig");
const weights = @import("weights.zig");
const checkpoint = @import("loader.zig");
const ranks = @import("rank_weights.zig");
const mla = @import("mla_weights.zig");
const ihc = @import("ihc.zig");
const engram = @import("engram.zig");
const engram_rows = @import("engram_rows.zig");
const rope = @import("rope.zig");
const exl3 = @import("exl3_weights.zig");

const Tensor = core.checkpoint_host.Tensor;
const Matrix = ranks.Matrix;
const Allocator = std.mem.Allocator;
const Rank = core.quant.Rank;

/// Prefix-scoped, checked views. The checkpoint owns these bytes.
const Reader = struct {
    model: *checkpoint.Loaded,
    prefix: []const u8,

    fn tensor(self: Reader, field: []const u8, format: core.checkpoint_host.DType, dims: []const usize) !Tensor {
        var scratch: [160]u8 = undefined;
        const key = try std.fmt.bufPrint(&scratch, "{s}{s}", .{ self.prefix, field });
        return self.model.checkpoint.expect(key, format, dims);
    }

    fn matrix(self: Reader, field: []const u8, dims: []const usize) !Matrix {
        var scratch: [128]u8 = undefined;
        const key = try std.fmt.bufPrint(&scratch, "{s}{s}", .{ self.prefix, field });
        return ranks.matrix(self.model, key, dims);
    }

    fn bf16(self: Reader, field: []const u8, dims: []const usize) !Tensor {
        return self.tensor(field, .bf16, dims);
    }
};

pub const Head = struct {
    embedding: Matrix,
    lm_head: Matrix,
    norm: Tensor,
    merge: ihc.Weights,

    pub fn read(model: *checkpoint.Loaded, rows: u32) !Head {
        const t = model.config.value.text_config;
        const r: Reader = .{ .model = model, .prefix = "" };
        return .{
            .embedding = try r.matrix("model.embed_tokens", &.{ t.vocab_size, t.hidden_size }),
            .lm_head = try r.matrix("lm_head", &.{ t.vocab_size, t.hidden_size }),
            .norm = try r.bf16("model.norm.weight", &.{t.hidden_size}),
            .merge = try ihc.Weights.read(model, .head, rows),
        };
    }
};

fn Mlp(comptime Weight: type) type {
    return struct { gate: Weight, up: Weight, down: Weight };
}

fn matrixMlp(r: Reader, h: usize, inner: usize) !Mlp(Matrix) {
    return .{
        .gate = try r.matrix("gate_proj", &.{ inner, h }),
        .up = try r.matrix("up_proj", &.{ inner, h }),
        .down = try r.matrix("down_proj", &.{ h, inner }),
    };
}

fn draftMlp(r: Reader, h: usize, inner: usize) !Mlp(Tensor) {
    return .{
        .gate = try r.bf16("gate_proj.weight", &.{ inner, h }),
        .up = try r.bf16("up_proj.weight", &.{ inner, h }),
        .down = try r.bf16("down_proj.weight", &.{ h, inner }),
    };
}

pub const Index = struct {
    token_keys: Matrix,
    token_norm: Tensor,
    query: Matrix,
    head_weights: Matrix,
    group_values: Tensor,
    group_gates: Tensor,
    group_bias: Tensor,
    group_norm: Tensor,

    fn read(r: Reader, t: config.Text) !Index {
        const width = t.compressed_indexer_head_dim;
        const heads = t.compressed_indexer_num_attention_heads;
        return .{
            .token_keys = try r.matrix("token_key_projection", &.{ width, t.hidden_size }),
            .token_norm = try r.bf16("token_key_norm.weight", &.{width}),
            .query = try r.matrix("query_projection", &.{ @as(usize, heads) * width, t.q_lora_rank }),
            .head_weights = try r.matrix("head_weight_projection", &.{ heads, t.hidden_size }),
            .group_values = try r.tensor("key_value_projection.weight", .f32, &.{ width, width }),
            .group_gates = try r.tensor("key_gate_projection.weight", .f32, &.{ width, width }),
            .group_bias = try r.tensor("intra_group_ape", .f32, &.{ t.compressed_indexer_compress_ratio, width }),
            .group_norm = try r.tensor("key_norm.weight", .f32, &.{width}),
        };
    }
};

/// A layer's routed experts as the checkpoint stores them; the EXL3 list is the reader's, its bytes the checkpoint's.
pub const Experts = union(weights.ExpertFormat) {
    affine: ranks.Experts,
    exl3: []exl3.Expert,
    bf16: struct { gate_up: Tensor, down: Tensor },
    fitq2: void,

    fn read(a: Allocator, model: *checkpoint.Loaded, layer: u32, rank: Rank) !Experts {
        const t = model.config.value.text_config;
        switch (model.experts) {
            .affine => return .{ .affine = try ranks.Experts.load(a, model, layer, rank) },
            .bf16 => {
                if (rank.world != 1) return error.Hy4Bf16NeedsOneRank;
                var name: [108]u8 = undefined;
                const p = "model.layers.{d}.mlp.experts.";
                const gate_up = try model.checkpoint.expect(try std.fmt.bufPrint(&name, p ++ "gate_up_proj", .{layer}), .bf16, &.{
                    t.n_routed_experts, @as(usize, t.moe_intermediate_size) * 2, t.routed_expert_hidden_size,
                });
                const down = try model.checkpoint.expect(try std.fmt.bufPrint(&name, p ++ "down_proj", .{layer}), .bf16, &.{
                    t.n_routed_experts, t.routed_expert_hidden_size, t.moe_intermediate_size,
                });
                return .{ .bf16 = .{ .gate_up = gate_up, .down = down } };
            },
            .exl3 => {
                if (rank.world != 1) return error.Hy4Exl3NeedsOneRank;
                const list = try a.alloc(exl3.Expert, t.n_routed_experts);
                errdefer a.free(list);
                for (list, 0..) |*e, i| e.* = try exl3.readExpert(&model.checkpoint, layer, i, t.routed_expert_hidden_size, t.moe_intermediate_size);
                return .{ .exl3 = list };
            },
            .fitq2 => {
                if (rank.world != 1) return error.Hy4Fitq2NeedsOneRank;
                return .{ .fitq2 = {} };
            },
        }
    }
};

pub const Routed = struct {
    router: Tensor,
    correction: Tensor,
    down: Matrix,
    up: Matrix,
    experts: Experts,
    shared: Mlp(Matrix),
    norm: Tensor,
};

pub const Feed = union(enum) {
    dense: struct { projections: Mlp(Matrix), norm: Tensor },
    routed: Routed,

    fn read(a: Allocator, model: *checkpoint.Loaded, layer: u32, rank: Rank) !Feed {
        const t = model.config.value.text_config;
        var buf: [80]u8 = undefined;
        const prefix = try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.", .{layer});
        const r: Reader = .{ .model = model, .prefix = prefix };
        const h = t.hidden_size;
        if (t.mlp_layer_types[layer] == .dense) {
            return .{ .dense = .{
                .projections = try matrixMlp(r, h, t.intermediate_size),
                .norm = try r.bf16("post_fc2_norm.weight", &.{h}),
            } };
        }
        var shared_buf: [96]u8 = undefined;
        const shared: Reader = .{
            .model = model,
            .prefix = try std.fmt.bufPrint(&shared_buf, "{s}shared_experts.", .{prefix}),
        };
        const latent = t.routed_expert_hidden_size;
        return .{ .routed = .{
            .router = try r.bf16("gate.weight", &.{ t.n_routed_experts, h }),
            .correction = try r.tensor("gate.e_score_correction_bias", .f32, &.{t.n_routed_experts}),
            .down = try r.matrix("routed_expert_down_proj", &.{ latent, h }),
            .up = try r.matrix("routed_expert_up_proj", &.{ h, latent }),
            .experts = try Experts.read(a, model, layer, rank),
            .shared = try matrixMlp(shared, h, @as(usize, t.moe_intermediate_size) * t.n_shared_experts),
            .norm = try r.bf16("combine_output_norm.weight", &.{h}),
        } };
    }
};

pub const Engram = struct {
    const Stream = struct { key: Matrix, bias: Tensor, key_norm: Tensor, query_norm: Tensor, residual_scale: Tensor };

    table: engram_rows.Table,
    key: [ihc.streams]Stream,
    lookup_norm: [engram.columns]Tensor,
    value: Matrix,
    value_bias: Tensor,
    pre_gamma: Tensor,

    fn read(model: *checkpoint.Loaded, layer: u32) !Engram {
        const t = model.config.value.text_config;
        if (t.hc_mult != ihc.streams) return error.BadHy4IhcShape;
        var prefix_buf: [76]u8 = undefined;
        const r: Reader = .{
            .model = model,
            .prefix = try std.fmt.bufPrint(&prefix_buf, "model.layers.{d}.engram_layer.", .{layer}),
        };
        const table = try engram_rows.Table.open(model, layer + 1);
        const h = t.hidden_size;
        const input = table.elementsPerToken();
        var out: Engram = .{
            .table = table,
            .key = undefined,
            .lookup_norm = undefined,
            .value = try r.matrix("value_proj", &.{ h, input }),
            .value_bias = try r.bf16("value_proj.bias", &.{h}),
            .pre_gamma = try r.bf16("unified_pre_gamma", &.{h}),
        };
        var name: [72]u8 = undefined;
        for (&out.lookup_norm, 0..) |*weight, i| {
            weight.* = try r.bf16(try std.fmt.bufPrint(&name, "lookup_per_head_norms.{d}.weight", .{i}), &.{table.width});
        }
        for (&out.key, 0..) |*weight, i| {
            weight.* = .{
                .key = try r.matrix(try std.fmt.bufPrint(&name, "key_projs.{d}", .{i}), &.{ h, input }),
                .bias = try r.bf16(try std.fmt.bufPrint(&name, "key_projs.{d}.bias", .{i}), &.{h}),
                .key_norm = try r.bf16(try std.fmt.bufPrint(&name, "norm_key.{d}.weight", .{i}), &.{h}),
                .query_norm = try r.bf16(try std.fmt.bufPrint(&name, "norm_query.{d}.weight", .{i}), &.{h}),
                .residual_scale = try r.bf16(try std.fmt.bufPrint(&name, "unified_per_hc_scales.{d}", .{i}), &.{h}),
            };
        }
        return out;
    }
};

pub const TargetLayer = struct {
    project_query: Matrix,
    project_kv: Matrix,
    norm_query: Tensor,
    norm_kv: Tensor,
    attention: ranks.Attention,
    absorbed: mla.Weights,
    sinks: [64]f32,
    position: rope.Parameters,
    index: ?Index,
    memory: ?Engram,
    attention_hc: ihc.Weights,
    attention_norm: Tensor,
    attention_output_norm: Tensor,
    mlp_hc: ihc.Weights,
    mlp_norm: Tensor,
    feed: Feed,

    pub fn read(a: Allocator, model: *checkpoint.Loaded, layer: u32, rank: Rank, rows: u32) !TargetLayer {
        _ = try model.attentionTargetLayer(.target, layer);
        const t = model.config.value.text_config;
        const h = t.hidden_size;
        var path: [92]u8 = undefined;
        const r: Reader = .{ .model = model, .prefix = try std.fmt.bufPrint(&path, "model.layers.{d}.", .{layer}) };
        var ix_path: [96]u8 = undefined;
        const ix: Reader = .{
            .model = model,
            .prefix = try std.fmt.bufPrint(&ix_path, "{s}self_attn.compressed_indexer.", .{r.prefix}),
        };
        const shape = t.headShape(layer);
        var attention = try ranks.Attention.load(a, model, layer, rank);
        errdefer attention.deinit(a);
        var absorbed = try mla.read(a, model, .target, layer, attention.heads);
        errdefer absorbed.deinit(a);
        var all_sinks: [64]f32 = undefined;
        const sink = try model.attentionSink(.target, layer, &all_sinks);
        var packed_sinks: [64]f32 = @splat(0);
        const first = attention.heads.first;
        const count = attention.heads.count;
        @memcpy(packed_sinks[0..count], sink[first..][0..count]);
        const kind = t.layer_types[layer];
        return .{
            .project_query = try r.matrix("self_attn.q_a_proj", &.{ t.q_lora_rank, h }),
            .project_kv = try r.matrix("self_attn.kv_a_proj_with_mqa", &.{ @as(usize, t.kv_lora_rank) + shape.rotary, h }),
            .norm_query = try r.bf16("self_attn.q_a_layernorm.weight", &.{t.q_lora_rank}),
            .norm_kv = try r.bf16("self_attn.kv_a_layernorm.weight", &.{t.kv_lora_rank}),
            .attention = attention,
            .absorbed = absorbed,
            .sinks = packed_sinks,
            .position = try t.rotary(kind),
            .index = if (kind == .deepseek_sparse_attention) try Index.read(ix, t) else null,
            .memory = if (std.mem.indexOfScalar(u32, t.engram_layer_ids, layer + 1) != null) try Engram.read(model, layer) else null,
            .attention_hc = try ihc.Weights.read(model, .{ .attention = layer }, rows),
            .attention_norm = try r.bf16("input_layernorm.weight", &.{h}),
            .attention_output_norm = try r.bf16("self_attn.post_proj_norm.weight", &.{h}),
            .mlp_hc = try ihc.Weights.read(model, .{ .feed_forward = layer }, rows),
            .mlp_norm = try r.bf16("post_attention_layernorm.weight", &.{h}),
            .feed = try Feed.read(a, model, layer, rank),
        };
    }

    pub fn deinit(self: *TargetLayer, a: Allocator) void {
        if (self.feed == .routed and self.feed.routed.experts == .exl3) a.free(self.feed.routed.experts.exl3);
        self.absorbed.deinit(a);
        self.attention.deinit(a);
        self.* = undefined;
    }
};

pub const DraftHead = struct {
    anchor_norm: Tensor,
    hidden_norm: Tensor,
    fusion: Tensor,
    /// The block slots the anchor's fusion reaches: slot 0, and in DFly2.1 slots 1 and 2.
    fusion_gates: [3]?Tensor,
    norm: Tensor,
    correction_hidden_norm: Tensor,
    correction_embedding_norm: Tensor,
    correction: Mlp(Tensor),
    /// DFly2.1's correction: rank to vocabulary, and a scale a drafted token.
    logits: ?struct { out: Tensor, scale: Tensor },

    pub fn read(model: *checkpoint.Loaded) !DraftHead {
        const h = model.config.value.text_config.hidden_size;
        const r: Reader = .{ .model = model, .prefix = "model.dfly_layers." };
        const m = model.config.value;
        const next = try m.drafter() == .dfly21;
        const correction: Reader = .{ .model = model, .prefix = if (next) "model.dfly_layers.logit_correction." else "model.dfly_layers.hidden_correction." };
        const wide = if (next) m.dfly_logit_correction_intermediate_size orelse h else h;
        const rank = if (next) m.dfly_logit_correction_rank.? else h;
        return .{
            .anchor_norm = try r.bf16("mtp_fusion.enorm.weight", &.{h}),
            .hidden_norm = try r.bf16("mtp_fusion.hnorm.weight", &.{h}),
            .fusion = try r.bf16("mtp_fusion.eh_proj.weight", &.{ h, @as(usize, h) * 2 }),
            .fusion_gates = .{
                try r.bf16("mtp_fusion.gate", &.{h}),
                if (next) try r.bf16("mtp_fusion.gate1", &.{h}) else null,
                if (next) try r.bf16("mtp_fusion.gate2", &.{h}) else null,
            },
            .norm = try r.bf16("final_norm.weight", &.{h}),
            .correction_hidden_norm = try correction.bf16("hidden_norm.weight", &.{h}),
            .correction_embedding_norm = try correction.bf16("embed_norm.weight", &.{h}),
            .correction = .{
                .gate = try correction.bf16("gate_proj.weight", &.{ wide, @as(usize, h) * 2 }),
                .up = try correction.bf16("up_proj.weight", &.{ wide, @as(usize, h) * 2 }),
                .down = try correction.bf16("down_proj.weight", &.{ rank, wide }),
            },
            .logits = if (next) .{
                .out = try correction.bf16("out_proj.weight", &.{ m.text_config.vocab_size, rank }),
                .scale = try correction.bf16("slot_scale", &.{m.dfly_logit_correction_num_slots.?}),
            } else null,
        };
    }
};

pub const DraftLayer = struct {
    target_kv: u32,
    target_index: u32,
    heads: mla.HeadRange,
    input_norm: Tensor,
    query_low: Tensor,
    query_norm: Tensor,
    query_high: Tensor,
    kv_low: Tensor,
    kv_norm: Tensor,
    absorbed: mla.Weights,
    gate: Tensor,
    output: Tensor,
    owns_output: bool,
    output_norm: Tensor,
    sinks: [64]f32,
    mlp_norm: Tensor,
    mlp: Mlp(Tensor),

    pub fn read(a: Allocator, model: *checkpoint.Loaded, layer: u32, rank: Rank) !DraftLayer {
        const target = try model.attentionTargetLayer(.draft, layer);
        const t = model.config.value.text_config;
        const s = t.headShape(target);
        const range = try ranks.Range.init(s.heads, rank, "Hy4-flash DFly2 attention heads");
        const heads: mla.HeadRange = .{ .first = @intCast(range.first), .count = @intCast(range.count) };
        const values = @as(usize, s.heads) * s.value;
        const query = @as(usize, s.non_rotary) + s.rotary;
        const value_start = range.first * s.value;
        const value_end = value_start + range.count * s.value;
        const h = t.hidden_size;
        var path: [80]u8 = undefined;
        const r: Reader = .{
            .model = model,
            .prefix = try std.fmt.bufPrint(&path, "model.dfly_layers.{d}.", .{layer}),
        };
        var mlp_path: [88]u8 = undefined;
        const ffn: Reader = .{ .model = model, .prefix = try std.fmt.bufPrint(&mlp_path, "{s}mlp.", .{r.prefix}) };
        const inner = model.config.value.dfly_intermediate_size orelse try std.math.mul(u32, h, 3);
        const o = try r.bf16("self_attn.o_proj.weight", &.{ h, values });
        const output = if (rank.world == 1) o else try core.quant.slice.takeCols(a, o, value_start, value_end);
        errdefer if (rank.world != 1) a.free(output.bytes);
        var absorbed = try mla.read(a, model, .draft, layer, heads);
        errdefer absorbed.deinit(a);
        var all_sinks: [64]f32 = undefined;
        const sink = try model.attentionSink(.draft, layer, &all_sinks);
        var packed_sinks: [64]f32 = @splat(0);
        @memcpy(packed_sinks[0..heads.count], sink[heads.first..][0..heads.count]);
        const q = try r.bf16("self_attn.q_b_proj.weight", &.{ s.queryRows(), t.q_lora_rank });
        const gate = try r.bf16("self_attn.linear_gate.weight", &.{ values, h });
        return .{
            .target_kv = target,
            .target_index = model.config.value.dfly_target_index_layer[layer],
            .heads = heads,
            .input_norm = try r.bf16("input_layernorm.weight", &.{h}),
            .query_low = try r.bf16("self_attn.q_a_proj.weight", &.{ t.q_lora_rank, h }),
            .query_norm = try r.bf16("self_attn.q_a_layernorm.weight", &.{t.q_lora_rank}),
            .query_high = try core.quant.slice.takeRows(a, q, &.{.{ .from = range.first * query, .to = (range.first + range.count) * query }}),
            .kv_low = try r.bf16("self_attn.kv_a_proj_with_mqa.weight", &.{ @as(usize, t.kv_lora_rank) + s.rotary, h }),
            .kv_norm = try r.bf16("self_attn.kv_a_layernorm.weight", &.{t.kv_lora_rank}),
            .absorbed = absorbed,
            .gate = try core.quant.slice.takeRows(a, gate, &.{.{ .from = value_start, .to = value_end }}),
            .output = output,
            .owns_output = rank.world != 1,
            .output_norm = try r.bf16("self_attn.post_proj_norm.weight", &.{h}),
            .sinks = packed_sinks,
            .mlp_norm = try r.bf16("post_attention_layernorm.weight", &.{h}),
            .mlp = try draftMlp(ffn, h, inner),
        };
    }

    pub fn deinit(self: *DraftLayer, a: Allocator) void {
        self.absorbed.deinit(a);
        if (self.owns_output) a.free(self.output.bytes);
        self.* = undefined;
    }
};
