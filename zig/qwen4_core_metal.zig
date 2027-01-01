//! The Metal family's imports alias the enclosing engine's single physical core owner.
pub const replay_glue = @import("owner").flashnext_replay.glue_source;
const owner = @import("owner");
pub const api = @import("engine_api");
pub const kv_pool = owner.kv_pool;
pub const checkpoint = owner.checkpoint_host;
pub const bf16_round = owner.bf16_round;
pub const Checkpoint = checkpoint.Checkpoint;
pub const safetensors = owner.safetensors;
pub const joint_schema = owner.joint_schema;
pub const quant = owner.quant;
pub const exl3_format = owner.exl3_format;
pub const exl3_load = owner.exl3_load;
pub const exl3_ngram = owner.exl3_ngram;
pub const json_typed = owner.json_typed;
pub const exl3_projection = owner.exl3_projection;
pub const weight_only = owner.weight_only;
pub const weight_only_metal_adapter = owner.weight_only_metal_adapter;
pub const weight_only_wide = owner.weight_only_wide;
pub const hc_activation = owner.hc_activation;
pub const hc_activation_metal_adapter = owner.hc_activation_metal_adapter;
pub const hc_pointwise = owner.hc_pointwise;
pub const hc_pointwise_metal_adapter = owner.hc_pointwise_metal_adapter;

pub const contract = @import("contract");
pub const attention_ref = owner.attention_ref;
pub const rope_freq = owner.rope_freq;
pub const tfq5_metal = owner.tfq5_metal;
pub const tfq5_store = owner.tfq5_metal_store;

pub const tfq6_format = owner.tfq6_format;
pub const tfq6_moe_layout = owner.tfq6_moe_layout;

pub const exlr8 = owner.exlr8;
pub const bf16_topk = owner.bf16_topk;
pub const draft_metadata = owner.draft_metadata;
pub const utq = owner.utq;
pub const utq_metal = owner.utq_metal;
pub const utq_metal_layout = owner.utq_metal_layout;
pub const fsr = owner.fsr;
pub const digest_cache = owner.digest_cache;
