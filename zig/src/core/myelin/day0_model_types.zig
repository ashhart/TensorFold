//! Core Day-0 checkpoint weight references, layer structs, and runtime config conversion.
const mtl = @import("metal");
const st = @import("../safetensors.zig");
const admit = @import("day0_admit.zig");
const weight_codec = @import("weight_codec.zig");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };

pub const NormLayout = enum(u8) {
    pre_norm = 0,
    sandwich = 1,
    post_only = 2,
};

pub const QuantWeight = struct {
    w: Ref,
    scales: Ref,
    biases: Ref,
    bits: u8,
    group: u16,
    codec: weight_codec.CodecKind = .mlx_affine,

    pub fn dispatchMeta(self: QuantWeight) weight_codec.TileDispatchMeta {
        return (weight_codec.Spec{ .kind = self.codec, .bits = self.bits, .group_size = self.group }).dispatchMeta();
    }
};

pub const LinearWeight = union(enum) {
    bf16: Ref,
    quant: QuantWeight,

    pub fn dispatchMeta(self: LinearWeight) weight_codec.TileDispatchMeta {
        return switch (self) {
            .bf16 => weight_codec.Spec.bf16.dispatchMeta(),
            .quant => |q| q.dispatchMeta(),
        };
    }
};

pub const MoeBank = struct {
    gate: LinearWeight,
    up: LinearWeight,
    down: LinearWeight,
    gate_w_stride: u64,
    gate_sb_stride: u64,
    down_w_stride: u64,
    down_sb_stride: u64,
};

pub const LinearAttnWeights = struct {
    in_proj_qkv: LinearWeight,
    in_proj_z: LinearWeight,
    in_proj_a: LinearWeight,
    in_proj_b: LinearWeight,
    out_proj: LinearWeight,
    conv_w: Ref,
    conv_b: ?Ref = null,
    a_log: Ref,
    dt_bias: Ref,
    norm_w: Ref,
};

pub const LayerWeights = struct {
    kind: admit.LayerKind = .full_attention,
    kv_slot: u32 = 0,
    linear_slot: u32 = 0,
    no_rope: bool = false,
    in_norm: ?Ref = null,
    in_norm_b: ?Ref = null,
    post_norm: Ref,
    post_norm_b: ?Ref = null,
    pre_ffn_norm: ?Ref = null,
    pre_ffn_norm_b: ?Ref = null,
    post_ffn_norm: ?Ref = null,
    post_ffn_norm_b: ?Ref = null,
    q_norm: ?Ref = null,
    k_norm: ?Ref = null,
    q_w: ?LinearWeight = null,
    k_w: ?LinearWeight = null,
    v_w: ?LinearWeight = null,
    o_w: ?LinearWeight = null,
    q_b: ?Ref = null,
    k_b: ?Ref = null,
    v_b: ?Ref = null,
    o_b: ?Ref = null,
    linear_attn: ?LinearAttnWeights = null,
    gate_w: ?LinearWeight = null,
    up_w: ?LinearWeight = null,
    down_w: ?LinearWeight = null,
    gate_b: ?Ref = null,
    up_b: ?Ref = null,
    down_b: ?Ref = null,
    moe_router: ?LinearWeight = null,
    moe_router_b: ?Ref = null,
    moe: ?MoeBank = null,
    shared_gate_w: ?LinearWeight = null,
    shared_up_w: ?LinearWeight = null,
    shared_down_w: ?LinearWeight = null,
    shared_expert_gate: ?Ref = null,
};

pub const Day0Config = struct {
    hidden: u32,
    intermediate: u32,
    moe_intermediate: u32 = 0,
    shared_intermediate: u32 = 0,
    layers: u32,
    attn_layers: u32 = 0,
    linear_layers: u32 = 0,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    rot_dim: u32 = 0,
    vocab: u32,
    max_pos: u32,
    eps: f32,
    act: admit.Act = .silu,
    rope_theta: f32,
    rope_mscale: f32 = 1.0,
    has_local_rope: bool = false,
    tie_embeddings: bool,
    has_qkv_bias: bool = false,
    has_qk_norm: bool = false,
    q_norm_full: bool = false,
    norm_layout: NormLayout = .pre_norm,
    norm_add_one: bool = false,
    is_layernorm: bool = false,
    scale_embeddings: f32 = 1.0,
    residual_scale: f32 = 1.0,
    attn_scale: f32 = 0.0,
    attn_logit_softcapping: f32 = 0.0,
    final_logit_softcapping: f32 = 0.0,
    logits_scaling: f32 = 1.0,
    sliding_window: u32 = 0,
    attn_output_gate: bool = false,
    experts: u32 = 0,
    active_experts: u32 = 0,
    norm_topk_prob: bool = true,
    sigmoid_router: bool = false,
    routed_scaling_factor: f32 = 1.0,
    linear_attn: ?admit.LinearAttn = null,
    quant_codec: weight_codec.CodecKind = .bf16,
    quant_bits: u8 = 16,
    quant_group: u16 = 64,

    pub fn effectiveAttnScale(c: Day0Config) f32 {
        return if (c.attn_scale > 0.0) c.attn_scale else (1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim))));
    }

    pub fn normFlags(c: Day0Config) u32 {
        return (@as(u32, @intFromBool(c.norm_add_one))) | (@as(u32, @intFromBool(c.is_layernorm)) << 1);
    }

    pub fn usePlainNorm(c: Day0Config) bool {
        return !c.norm_add_one and !c.is_layernorm and c.residual_scale == 1.0;
    }
};

pub const TensorInfo = struct {
    ref: Ref,
    dtype: st.DType,
    rank: u8,
    shape: [st.max_rank]usize,
    bytes: usize,
};

pub const ExpertKind = enum(u2) { gate = 0, up = 1, down = 2 };
pub const ExpertPart = enum(u2) { weight = 0, scales = 1, biases = 2 };

pub const PerExpertKey = struct {
    layer: usize,
    expert: usize,
    kind: ExpertKind,
    part: ExpertPart,
};

pub const ExpertSlotPack = struct {
    w_buf: ?mtl.Buffer = null,
    s_buf: ?mtl.Buffer = null,
    b_buf: ?mtl.Buffer = null,
    w_step: usize = 0,
    sb_step: usize = 0,
    is_quant: bool = false,
    bits: u8 = 16,
    group: u16 = 64,
    seen_w: u32 = 0,
};

pub const LayerExpertPack = struct {
    slots: [3]ExpertSlotPack = @splat(.{}),
};

pub fn config(c: admit.Config) Day0Config {
    var attn_layers: u32 = 0;
    var linear_layers: u32 = 0;
    for (0..c.layers) |i| {
        if (c.layerKind(i) == .linear_attention) linear_layers += 1 else attn_layers += 1;
    }
    return .{
        .hidden = c.hidden,
        .intermediate = c.intermediate,
        .moe_intermediate = if (c.moe) |e| e.width else 0,
        .shared_intermediate = if (c.moe) |e| e.shared_width else 0,
        .layers = c.layers,
        .attn_layers = attn_layers,
        .linear_layers = linear_layers,
        .heads = c.heads,
        .kv_heads = c.kv_heads,
        .head_dim = c.head_dim,
        .rot_dim = c.rotDim(),
        .vocab = c.vocab,
        .max_pos = @min(c.max_pos, 32768),
        .eps = c.eps,
        .act = c.act,
        .rope_theta = c.rope_theta,
        .tie_embeddings = c.tie_embeddings,
        .norm_add_one = c.norm_add_one,
        .is_layernorm = c.is_layernorm,
        .scale_embeddings = c.scale_embeddings,
        .residual_scale = c.residual_scale,
        .attn_scale = c.attn_scale,
        .attn_logit_softcapping = c.attn_logit_softcapping,
        .final_logit_softcapping = c.final_logit_softcapping,
        .logits_scaling = c.logits_scaling,
        .sliding_window = c.sliding_window,
        .attn_output_gate = c.attn_output_gate,
        .experts = if (c.moe) |e| e.experts else 0,
        .active_experts = if (c.moe) |e| e.top_k else 0,
        .norm_topk_prob = if (c.moe) |e| e.norm_topk else false,
        .sigmoid_router = if (c.moe) |e| e.sigmoid_router else false,
        .routed_scaling_factor = if (c.moe) |e| e.routed_scaling_factor else 1.0,
        .linear_attn = c.linear_attn,
        .quant_codec = if (c.quant) |q| q.codec else .bf16,
        .quant_bits = if (c.quant) |q| q.bits else 16,
        .quant_group = if (c.quant) |q| q.group else 64,
    };
}
