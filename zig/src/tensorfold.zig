//! The native engine: model loading, families and the lane core, over our Metal runtime.
const std = @import("std");
pub const boot_progress = @import("core/boot_progress/root.zig");
pub const graph_tp = @import("core/graph_tp/root.zig");
pub const gumbel_verify = @import("core/gumbel_verify/root.zig");

pub const zero_trust = @import("core/zero_trust/root.zig");

pub const startup_receipt = @import("profile").startup_receipt;
pub const bf16_round = @import("bf16_round");
pub const tokenizer = struct {
    pub const eos = @import("checkpoint_eos");
};
pub const unserved = @import("core/unserved.zig");
pub const benchmark_group = @import("core/benchmark_group.zig");
pub const mode_sampling = @import("core/mode_sampling/root.zig");
pub const ue8m0_codec = @import("core/ue8m0_codec/root.zig");
pub const chunked_write = @import("core/chunked_write.zig");
pub const safetensors = @import("core/safetensors.zig");
pub const joint_schema = @import("core/joint_schema/joint_schema.zig");
/// torch.save archives and WAV files: Drama 3's codec and clips, through its `core` shim.
pub const torch_pth = @import("core/torch_pth.zig");
pub const wav = @import("core/wav.zig");
pub const y4m = @import("core/y4m.zig");
pub const gguf = @import("core/gguf.zig");
pub const gguf_forward = @import("core/gguf_forward.zig");
pub const agent_hibernate = @import("core/agent_hibernate/root.zig");
pub const fitq = @import("core/fitq.zig");
pub const utq = @import("core/utq/utq.zig");
pub const Checkpoint = checkpoint_host.Checkpoint;
pub const checkpoint_host = @import("core/checkpoint.zig");
pub const checkpoint_file_cache = @import("core/checkpoint_file_cache.zig");
pub const digest_cache = @import("core/digest_cache.zig");
pub const disk_checkpoint_identity = @import("core/disk_checkpoint_identity.zig");
pub const checkpoint_identity = @import("core/checkpoint_identity.zig");
/// Pinned artifact tuples and drafter release manifests for the CLI's atomic publication, as core's root exports them.
pub const artifact_resolution = @import("core/artifact_resolution.zig");
pub const drafter_release = @import("core/drafter_release.zig");
/// The non-loading fit contract `tensorfold fit` and `serve --auto-fit` share, as core's root exports it.
pub const low_memory_plan = @import("core/low_memory_plan.zig");
pub const fit_request = @import("core/fit_request.zig");
pub const parallel = @import("core/parallel.zig");
pub const fit_domains = @import("core/fit_domains.zig");
pub const fit_receipt = @import("core/fit_receipt.zig");
pub const fit_contract = @import("core/fit_contract.zig");
pub const fit_checkpoint = @import("core/fit_checkpoint.zig");
pub const tier_residency = @import("core/tier_residency/root.zig");
pub const checkpoint_metal = checkpoint;
pub const qwen27 = @import("families/qwen27/qwen27.zig");
pub const fabric = @import("fabric"); // #1594 step 2b: the hand-off for native families
/// Qwen-VL image input: backend-neutral parts, and the tower on Metal.
pub const qwen_vl = @import("core/qwen_vl/qwen_vl.zig");
pub const image_rows = @import("core/image_rows.zig");
pub const qwen_vl_tower = @import("core/qwen_vl/metal.zig");
/// Qwen-Image-2.1's transformer on Metal: a denoiser driven by tf-qwen-image, outside the lane engine.
pub const qwen_image = @import("families/qwen_image/qwen_image.zig");
/// MOSS-Image's transformer on Metal: a denoiser driven by tf-moss-image, outside the lane engine.
pub const moss_image = @import("families/moss_image/moss_image.zig");
/// Idol's denoiser on Metal: driven by tf-idol, outside the lane engine.
pub const idol = @import("families/idol/idol.zig");
/// Unlimited-OCR-2 on Metal: document pages to text (its image encoder and decoder).
pub const uocr = @import("families/uocr/uocr.zig");
pub const checkpoint = @import("core/checkpoint_metal.zig");
pub const dflash_checkpoint = @import("core/dflash_checkpoint.zig");
pub const draft_metadata = @import("core/draft_metadata.zig");
pub const dflash_affine = @import("core/dflash_affine.zig");
pub const dflash_projection = @import("core/dflash_projection.zig");
pub const dflash_metrics = @import("metal").pass_metrics;
pub const shard_edit = @import("core/shard_edit.zig");
pub const lora_merge = @import("core/lora_merge_dir.zig");
pub const tune_profile = @import("core/tune_profile.zig");
pub const tune_select = @import("core/tune_select.zig");
pub const tune_runner = @import("core/tune_runner.zig");
pub const npy = @import("core/npy.zig");
pub const picture = @import("core/picture/picture.zig");
/// Diffusion host primitives: the shared seeded latents, FP32 FlowMatch/UniPC schedules and CFG.
pub const diffusion = @import("core/diffusion/root.zig");
pub const audio = @import("core/audio.zig");
pub const mel = @import("core/mel.zig");
pub const ids_json = @import("core/ids_json.zig");
pub const json_typed = @import("core/json_typed.zig");
pub const oom_score = @import("core/oom_score.zig");
pub const resource_limits = @import("resource_limits");
pub const lanes = @import("lanes");
pub const explain = @import("core/explain.zig");
pub const pipeline_registry = @import("core/pipeline_registry.zig");
pub const inkling2_native = @import("inkling2_native.zig");
pub const inkling2_small_native = @import("inkling2_small_native.zig");
pub const inkling2_forced_path = @import("families/inkling2/metal/forced_path_device.zig");
pub const qwen27_forced_path = @import("families/qwen27/forced_path_device.zig");
pub const inkling2_metal_host = @import("families/inkling2/metal/metal.zig");
pub const inkling2_draft_head_q4 = @import("families/inkling2/metal/draft_head_q4.zig");
pub const inkling2_dspark_host = @import("families/inkling2/metal/dspark_kernels.zig");
pub const inkling2_dflash2_host = @import("families/inkling2/metal/dflash2_kernels.zig");
pub const inkling2_dflash2_bf16 = @import("families/inkling2/metal/dflash2_bf16.zig");
pub const inkling2_semiar_host = struct {
    pub const kernels = @import("families/inkling2/metal/semiar_kernels.zig");
    pub const abi = @import("families/inkling2/metal/semiar_abi.zig");
    pub const policy = @import("families/inkling2/metal/semiar_policy.zig");
    pub const storage = @import("families/inkling2/metal/semiar_storage.zig");
    pub const config = @import("families/inkling2/semiar_config.zig");
};
pub const inkling2_small_dspark_host = @import("families/inkling2/metal/small_dspark_kernels.zig");
pub const segments = @import("core/segments.zig");
pub const prompt_tail = @import("core/prompt_tail.zig");
pub const row_projection = @import("core/row_projection.zig");
pub const gguf_row_projection = @import("core/gguf_row_projection.zig");
pub const frags = @import("core/frags.zig");
pub const rope_yarn = @import("core/rope_yarn.zig");
pub const affine_mm = @import("core/affine_mm.zig");
pub const moe_route = @import("core/moe_route.zig");
/// The checkpoint formats (MLX affine and its fp64 reader for the device checks, exact widen).
pub const quant = @import("core/quant/quant.zig");
pub const exl3_format = @import("core/exl3_format.zig");
pub const exl3_ngram = @import("core/exl3_ngram.zig");
pub const exl3_load = @import("core/exl3_load.zig");
pub const exl3_layout = @import("core/exl3_layout.zig");
pub const exl3_fast_dispatch = @import("core/exl3_fast_dispatch.zig");
pub const exl3_projection = @import("core/exl3_projection.zig");
pub const exl3_projection_wave = @import("core/exl3_projection_wave.zig");
pub const exl3_fast = @import("core/exl3_fast.zig");
/// The Metal `utq.v1` launchers and shard store Qwen4's UTQ checkpoints serve from.
pub const utq_metal = @import("metal/utq/utq.zig");
pub const utq_metal_layout = @import("metal/utq/layout.zig");
pub const fitq2_metal = @import("metal/fitq2_metal.zig");
pub const fitq2_moe_metal = @import("metal/fitq2_moe_metal.zig");
pub const exl3_fast_decode = @import("core/exl3_fast_decode.zig");
pub const exl3_nax = @import("core/exl3_nax.zig");
pub const exl3_nax_int8 = @import("core/exl3_nax_int8.zig");
pub const exl3_dequant = @import("core/exl3_dequant.zig");
pub const exl3_ozaki = @import("core/exl3_ozaki.zig");
pub const exl3_ozaki_small = @import("core/exl3_ozaki_small.zig");
pub const exl3_ozaki_moe = @import("core/exl3_ozaki_moe.zig");
pub const exl3_ozaki_moe_small = @import("core/exl3_ozaki_moe_small.zig");
pub const exl3_tensorops = @import("core/exl3_tensorops.zig");
pub const exl3_tensorops_moe = @import("core/exl3_tensorops_moe.zig");
pub const metal_mv = @import("core/metal_mv.zig");
pub const metal_mv_mma = @import("core/metal_mv_mma.zig");
pub const exl3_quant = @import("exl3_quant");
pub const exl3_projection_row_ref = exl3_projection.row_ref;
pub const exl3_projection_decode = exl3_projection.decoder;
pub const exlr8 = @import("core/exlr8.zig");
pub const exlr8_projection = @import("core/exlr8_projection.zig");
pub const exlr8_dense_gpu = @import("core/exlr8_dense_gpu.zig");
pub const exlr8_prompt = @import("core/exlr8_prompt.zig");
/// The two-Mac pair seam's row split: the transport, its layout and the one-Mac Loopback the stage-2 checks use.
pub const pair_rows = @import("core/pair_rows.zig");
/// Bounded expert residency on uncached files (core/fsr), for the families built outside this module.
pub const fsr = @import("core/fsr/fsr.zig");
pub const pair_rows_layout = @import("core/pair_rows_layout.zig");
pub const glm_dsa = @import("families/glm_dsa/glm_dsa.zig");
/// DeepSeek-V4.1's Metal family in one export: tf.dsv41_metal.NAME (families/deepseek_v41/metal/contract_exports.zig).
pub const dsv41_metal = @import("families/deepseek_v41/metal/contract_exports.zig");
pub const nemotron = @import("families/nemotron/nemotron.zig");
pub const flashnext_vision_contract = @import("families/flashnext/vision_contract.zig");
pub const flashnext_fsr_fixture = @import("families/flashnext/fsr_gpu_fixture.zig");
pub const flashnext_fsr_contract = @import("families/flashnext/fsr_contract_source.zig");
pub const flashnext_scale_index_fixture = @import("families/flashnext/scale_index_fixture.zig");
pub const flashnext_grouped_fixture = @import("families/flashnext/grouped_fixture.zig");
pub const flashnext_prompt_index_fixture = @import("families/flashnext/prompt_index_fixture.zig");
pub const flashnext_ane_contract = @import("families/flashnext/ane_contract.zig");
pub const flashnext_replay = @import("families/flashnext/replay.zig");
pub const flashnext_shape = @import("flashnext_memory").shape;
pub const flashnext_shape_sources = @import("families/flashnext/shape_sources.zig");
pub const flashnext_shape_roles = @import("families/flashnext/shape_roles.zig");
pub const flashnext_roles = @import("families/flashnext/roles_gen.zig");
pub const flashnext_rows = @import("families/flashnext/rows_load.zig");
pub const flashnext_sample = @import("families/flashnext/host_sample.zig");
pub const flashnext_batch_sample = @import("families/flashnext/batch_sample.zig");
pub const flashnext_engine = @import("families/flashnext/engine.zig");
pub const flashnext_config = @import("families/flashnext/config.zig");
pub const flashnext_snapshot = @import("families/flashnext/snapshot.zig");
pub const flashnext_precog_splice = @import("families/flashnext/precog_splice.zig");
pub const flashnext_session = @import("families/flashnext/session.zig");
pub const flashnext_horizon = @import("families/flashnext/horizon.zig");
pub const flashnext_batch_forward = @import("families/flashnext/batch_forward.zig");
pub const flashnext_backend = @import("families/flashnext/backend.zig");
pub const flashnext_slots = @import("families/flashnext/slots.zig");
pub const flashnext_batch_meta = @import("families/flashnext/batch_meta.zig");
pub const flashnext_learned = @import("families/flashnext/learned.zig");
pub const flashnext_think_check = @import("families/flashnext/think_check.zig");
pub const glm = @import("families/glm/glm.zig");
pub const tfq3_check = glm.tfq3.check;
pub const qwen35 = @import("families/qwen3_5/qwen3_5.zig");
pub const qwen35_stages = @import("families/qwen3_5/stages.zig");
pub const gemma4 = @import("families/gemma4/gemma4.zig");
pub const step5 = @import("families/step5/step5.zig");
pub const spark25_metal = @import("families/spark25/metal.zig");
pub const dory_metal = @import("families/dory/metal.zig");
pub const minimax_m3 = @import("families/minimax_m3/minimax_m3.zig");
pub const hy4_flash = @import("families/hy4_flash/serve_metal.zig");
pub const mistral_contrastive = @import("families/mistral_contrastive/mistral_contrastive.zig");
pub const hy4_contract = @import("families/hy4_flash/contract_exports.zig");
pub const qwen3_metal = @import("families/qwen3/metal/metal.zig");
pub const llama = @import("families/llama/llama.zig");
pub const flint = @import("families/flint/flint.zig");
pub const ricursive = @import("families/ricursive/ricursive.zig");
pub const lfm2_moe = @import("families/lfm2_moe/lfm2_moe.zig");
pub const flashnext_pack = @import("families/flashnext/pack.zig");
pub const lfm3 = @import("families/lfm3/lfm3.zig");
pub const sensenova_loop = @import("families/sensenova_loop/sensenova_loop.zig");

test {
    std.testing.refAllDecls(@This());
    _ = @import("families/uocr/uocr.zig");
    _ = lora_merge;
    _ = @import("families/lfm3/backend.zig");
    _ = @import("families/lfm3/model.zig");
    _ = @import("families/lfm3/state.zig");
    _ = @import("families/lfm3/qk_segments_test.zig"); // a shared round's qk in one dispatch (Metal)
    _ = @import("families/lfm3/argmax_test.zig"); // the greedy pick on the GPU against greedy.select (Metal)
    _ = @import("families/lfm3/snapshot.zig");
    _ = @import("families/lfm3/image.zig");
    _ = @import("families/nemotron/prefill_kernels.zig"); // Compile the prompt-chunk sources in tests.
    _ = @import("families/nemotron/simd_attention.zig"); // The pre-M5 attention rewrite finds its lines.
    _ = @import("families/nemotron/weights.zig");
    _ = @import("families/nemotron/zero_budget_test.zig");
    _ = @import("families/nemotron/kernels.zig");
    _ = @import("families/nemotron/living_test.zig"); // saved lessons and their routers, beside the shards
    _ = @import("families/nemotron/pocket_shards_test.zig"); // learned neurons in the shards themselves
    _ = @import("core/tp_settings.zig"); // speed-up settings read without a typed JSON parse
    _ = @import("families/flashnext/follow.zig"); // rank 1's reply hash
    _ = @import("families/flashnext/dense.zig"); // The core projection adapter keeps format, cuts and tiles.
    _ = @import("families/flashnext/marks.zig"); // a call's marks
    _ = @import("families/flashnext/think.zig"); // a thinking budget's close on the host
    _ = @import("families/flashnext/tree.zig"); // a tree feed's guesses, which become window ids
    _ = @import("families/flashnext/backend.zig"); // shared-session family tests
    _ = @import("families/flashnext/lone_stream.zig"); // the first commit can relocate the prompt
    _ = @import("families/flashnext/slots.zig"); // sized shared sessions: the list, a stream's session, when it grows
    _ = @import("families/flashnext/batch_costs.zig"); // the shared rounds' timing needs a session that holds it
    _ = @import("families/flashnext/think_check.zig"); // and in the verdict kernels (Metal)
    _ = @import("families/flashnext/sample.zig"); // a sampled window's draws on the GPU (Metal)
    _ = @import("families/glm/glm.zig");
    _ = @import("families/qwen3_5/config.zig");
    _ = @import("families/gemma4/gemma4.zig");
    _ = @import("families/qwen3_5/backend.zig");
    _ = @import("families/step5/step5.zig");
    _ = @import("families/spark25/metal.zig");
    _ = @import("families/dory/metal.zig");
    _ = @import("families/minimax_m3/minimax_m3.zig");
    _ = @import("families/llama/llama.zig");
    _ = qwen3_metal;
    _ = @import("families/flint/flint.zig");
    _ = @import("families/ricursive/ricursive.zig");
    _ = @import("families/lfm2_moe/config.zig");
    _ = @import("families/lfm2_moe/backend.zig");
    _ = @import("families/lfm2_moe/state.zig");
    _ = @import("families/lfm2_moe/dspark_test.zig");
    _ = @import("families/deepseek_v41/metal/glue.zig"); // the launch wrappers' shape refusals, reached by no other test root
    _ = @import("families/deepseek_v41/metal/vision.zig"); // its config refusals; no other test root reaches it
    _ = @import("families/inkling2/metal/small_forward_test.zig");
    _ = @import("families/inkling2/metal/small_oracle_test.zig");
    _ = @import("families/inkling2/metal/small_backend_test.zig");
    _ = @import("families/inkling2/metal/small_dspark_test.zig");
    _ = @import("families/inkling2/metal/small_dspark_weights.zig");
    _ = @import("families/inkling2/metal/small_dspark_state.zig");
    _ = @import("families/inkling2/metal/small_dspark.zig");
    _ = @import("native/inkling2_small.zig");
    _ = @import("native/inkling2_exl3_test.zig");
}

pub const lane_projection = @import("core/lane_projection.zig");
pub const lane_compile = @import("core/lane_compile.zig");
pub const stream_tool = @import("core/stream_tool/root.zig");

pub const recurrent_forks = @import("core/recurrent_forks.zig");

pub const shared_kv = @import("core/shared_kv.zig");

pub const kv_pool = @import("core/kv_pool.zig");
pub const kv_prompts = @import("core/kv_prompts.zig");
pub const loopback = @import("core/loopback.zig");

pub const rope_freq = @import("rope_freq");
/// GEGLU through the exact erf GELU in fp32 steps, and the hidden_act map families admit it by.
pub const geglu_erf = @import("core/geglu_erf.zig");

/// Entropy-coded MXFP4 and FP8 weights: the host coder, and the Metal kernels that decode them in registers.
pub const entropy_weight = @import("core/entropy_weight.zig");
pub const entropy_weight_metal = @import("core/entropy_weight_metal.zig");
pub const entropy_weight_load = @import("core/entropy_weight_load.zig");

pub const shared_attention = @import("core/shared_attention.zig");
/// Runtime-shaped Metal blocks (core/metal_blocks.zig): block products, the sigmoid MoE layer, row glue, NVFP4.
pub const block_rows = @import("core/block_rows.zig");
pub const moe_sigmoid = @import("core/moe_sigmoid.zig");
pub const row_glue = @import("core/row_glue.zig");
pub const nvfp4_round_metal = @import("core/nvfp4_round_metal.zig");
pub const sparse_rows_metal = @import("core/sparse_rows_metal.zig");

pub const tile_qmm = @import("core/tile_qmm.zig");

pub const gpu_profile = @import("core/gpu_profile.zig");
/// The core KV pool on Metal: one arena of pages and each stream's table (qwen27's TF_QWEN27_METAL_KV_PAGES).
pub const metal_kv_pages = @import("core/metal_kv_pages.zig");

pub const draft_ops = @import("draft_ops");
/// DSpine's config contract and exact-sender table walk (the CUDA and Metal drafters share it).
pub const dspine = @import("core/dspine.zig");

pub const affine4 = @import("core/affine4.zig");
pub const affine4_lane = @import("core/affine4_lane.zig");

pub const tree_round = @import("tree_round");
pub const tree_round_gpu = @import("tree_round_gpu");

pub const bf16_topk = @import("bf16_topk");
pub const bf16_topk_gpu = @import("bf16_topk_gpu");

pub const tree_commit_gpu = @import("tree_commit_gpu");

pub const tree_slots = @import("core/tree_slots.zig");
pub const recurrent_workspace = @import("core/recurrent_workspace.zig");

pub const weight_only = @import("core/weight_only.zig");
pub const weight_only_contract = @import("core/contract/weight_only.zig");
pub const weight_only_cuda_adapter = @import("core/weight_only_cuda_impl.zig").Adapter;
pub const weight_only_metal_adapter = @import("core/weight_only_metal_impl.zig").Adapter;
pub const weight_only_wide = @import("core/weight_only_wide_metal_impl.zig");
pub const hc_activation = @import("core/hc_activation.zig");
pub const hc_activation_contract = @import("core/contract/hc_activation.zig");
pub const hc_activation_cuda_adapter = @import("core/hc_activation_cuda_impl.zig").Adapter;
pub const hc_activation_metal_adapter = @import("core/hc_activation_metal_impl.zig").Adapter;
pub const hc_pointwise = @import("core/hc_pointwise.zig");
pub const hc_pointwise_cuda_adapter = @import("core/hc_pointwise_cuda_impl.zig").Adapter;
pub const hc_pointwise_metal_adapter = @import("core/hc_pointwise_metal_impl.zig").Adapter;
pub const hc_pointwise_contract = @import("core/contract/hc_pointwise.zig");

pub const attention_ref = @import("core/attention_ref.zig");

pub const metal_penalties = @import("families/flashnext/penalties.zig");

pub const tfq5_metal = @import("core/tfq5_metal.zig");
pub const tfq5_metal_store = @import("core/tfq5_metal_store.zig");
pub const workspace_manifest = @import("core/workspace_manifest.zig");

pub const tfq6_format = @import("tfq3_format").tfq6;
pub const tfq6_moe_layout = @import("tfq3_format").tfq6_moe_layout;
pub const solospec = @import("core/solospec/root.zig");
