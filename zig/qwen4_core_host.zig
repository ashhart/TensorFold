//! Minimal shader-free public core surface for the Qwen4 host fixtures.
pub const safetensors = @import("src/core/safetensors.zig");
pub const joint_schema = @import("src/core/joint_schema/joint_schema.zig");
pub const checkpoint = @import("src/core/checkpoint.zig");
pub const Checkpoint = checkpoint.Checkpoint;
pub const checkpoint_host = checkpoint; // the DFlash2 drafter binding reads it under the engine module's name
pub const rope_yarn = @import("src/core/rope_yarn.zig");
pub const bf16_topk = @import("src/core/bf16_topk.zig"); // the DFlash2 host kernels' top-k order
pub const quant = @import("src/core/quant/quant.zig");
pub const exl3_format = @import("src/core/exl3_format.zig");
pub const exl3_load = @import("src/core/exl3_load.zig");
pub const exl3_ngram = @import("src/core/exl3_ngram.zig");
pub const json_typed = @import("src/core/json_typed.zig");
pub const replay_glue = @import("src/families/flashnext/replay_glue_source.zig").text;
pub const flashnext_replay = struct {
    pub const glue_source = replay_glue;
};
/// The bounded expert cache's host parts (families/qwen4/expert_source.zig).
pub const fsr = struct {
    pub const file = @import("src/core/fsr/file.zig");
    pub const reader = @import("src/core/fsr/reader.zig");
    pub const arena = @import("src/core/fsr/arena.zig");
    pub const io_macos = @import("src/core/fsr/io_macos.zig");
};
pub const api = @import("engine_api");
pub const lanes = @import("lanes");
pub const lanes_sampling = lanes.sampling;
pub const lanes_gpu_rule = lanes.gpu_rule;
pub const weight_only = @import("src/core/weight_only.zig");
pub const contract = @import("src/core/contract.zig");
pub const weight_only_contract = @import("src/core/contract/weight_only.zig");
pub const weight_only_cuda_adapter = @import("src/core/weight_only_cuda_impl.zig").Adapter;
pub const weight_only_metal_adapter = @import("src/core/weight_only_metal_impl.zig").Adapter;
pub const weight_only_wide = @import("src/core/weight_only_wide_metal_impl.zig");
pub const hc_activation = @import("src/core/hc_activation.zig");
pub const hc_activation_contract = @import("src/core/contract/hc_activation.zig");
pub const hc_activation_cuda_adapter = @import("src/core/hc_activation_cuda_impl.zig").Adapter;
pub const hc_activation_metal_adapter = @import("src/core/hc_activation_metal_impl.zig").Adapter;
pub const hc_pointwise = @import("src/core/hc_pointwise.zig");
pub const hc_pointwise_cuda_adapter = @import("src/core/hc_pointwise_cuda_impl.zig").Adapter;
pub const hc_pointwise_metal_adapter = @import("src/core/hc_pointwise_metal_impl.zig").Adapter;
pub const hc_pointwise_contract = @import("src/core/contract/hc_pointwise.zig");

pub const attention_ref = @import("src/core/attention_ref.zig");
pub const rope_freq = @import("rope_freq");

pub const tfq6_format = @import("tfq3_format").tfq6;
pub const tfq6_moe_layout = @import("tfq3_format").tfq6_moe_layout;

pub const exlr8 = @import("src/core/exlr8.zig");
// Shader-free compilation of the native Metal drafter uses the real primitive wrappers.
pub const draft_ops = @import("draft_ops");
pub const bf16_topk_gpu = @import("bf16_topk_gpu");
pub const dflash_checkpoint = @import("src/core/dflash_checkpoint.zig");
pub const bf16_round = @import("bf16_round");
pub const kv_pool = @import("src/core/kv_pool.zig"); // the opt-in paged KV runs claim from the real pool
pub const draft_metadata = @import("src/core/draft_metadata.zig");
pub const utq = @import("src/core/utq/utq.zig");
pub const utq_metal_layout = @import("src/metal/utq/layout.zig");
