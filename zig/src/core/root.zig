//! Backend-neutral engine parts: checkpoint files, the CUDA draft-depth rule, the copy index, the tokenizer.
pub const boot_progress = @import("boot_progress/root.zig");
pub const graph_tp = @import("graph_tp/root.zig");
pub const draft_tree_budget = @import("draft_tree_budget/root.zig");
pub const spec_tree_universal = @import("spec_tree_universal/root.zig");
pub const moe_hetero = @import("moe_hetero/root.zig");
pub const mode_sampling = @import("mode_sampling/root.zig");
pub const model_check = @import("model_check/root.zig");
pub const myelin_day0_admit = if (@import("myelin_build_options").enabled) @import("tf_myelin_day0_admit") else struct {
    pub fn config(_: @import("std").mem.Allocator, _: []const u8, _: *[]const u8) !?void {
        return null;
    }
};

pub const startup_receipt = @import("profile").startup_receipt;
pub const benchmark_group = @import("benchmark_group.zig");
pub const ue8m0_codec = @import("ue8m0_codec/root.zig");
pub const tier_hud = @import("tier_hud/root.zig");
pub const espa_expert_stream = @import("espa_expert_stream/root.zig");
pub const kv_compress_lossless = @import("kv_compress_lossless");
pub const prop = @import("prop/root.zig");
pub const stream_load = @import("stream_load/root.zig");
pub const stream_load_files = @import("stream_load_files.zig");
pub const boot_card = @import("fluid/boot_card.zig");
pub const chunked_write = @import("chunked_write.zig");
pub const weight_only = @import("weight_only.zig");
pub const profile = @import("profile");
pub const unserved = @import("unserved.zig");
pub const safetensors = @import("safetensors.zig");
pub const jacobian_lens = @import("jacobian_lens.zig");
pub const gguf = @import("gguf.zig");
pub const gguf_forward = @import("gguf_forward.zig");
pub const agent_hibernate = @import("agent_hibernate/root.zig");
pub const fitq = @import("fitq.zig");
pub const utq = @import("utq/utq.zig");
pub const npy = @import("npy.zig");
pub const exl3_format = @import("exl3_format.zig");
pub const exl3_ngram = @import("exl3_ngram.zig");
pub const exlr8 = @import("exlr8.zig");
pub const digest_cache = @import("digest_cache.zig");
/// Opt-in host-RAM LRU of merged vision embeddings, content-keyed: see vision_embed_cache.zig.
pub const vision_embed_cache = @import("vision_embed_cache.zig");
pub const checkpoint_identity = @import("checkpoint_identity.zig");
pub const disk_checkpoint_identity = @import("disk_checkpoint_identity.zig");
pub const artifact_resolution = @import("artifact_resolution.zig");
pub const tier_residency = @import("tier_residency/root.zig");
pub const low_memory_plan = @import("low_memory_plan.zig");
pub const fit_request = @import("fit_request.zig");
pub const parallel = @import("parallel.zig");
pub const fit_domains = @import("fit_domains.zig");
pub const fit_receipt = @import("fit_receipt.zig");
pub const fit_contract = @import("fit_contract.zig");
pub const fit_checkpoint = @import("fit_checkpoint.zig");
pub const workspace_manifest = @import("workspace_manifest.zig");
pub const checkpoint_read_ahead = @import("checkpoint_read_ahead.zig");
pub const checkpoint = @import("checkpoint.zig"); // this host's free-memory room, as the loaders pace on it
pub const checkpoint_file_cache = @import("checkpoint_file_cache.zig");
pub const dfloat11_config = @import("dfloat11_config.zig");
pub const checkpoint_fixture = @import("checkpoint_fixture.zig");
pub const dfloat11_fixtures = @import("dfloat11_fixtures.zig");
pub const exl3_load = @import("exl3_load.zig");
pub const direct_io = @import("direct_io.zig");
pub const direct_gather = @import("direct_gather.zig");
pub const Checkpoint = checkpoint.Checkpoint;
pub const checkpoint_host = checkpoint; // the name the engine module (tensorfold.zig) also gives it
pub const draft_depth = @import("draft_depth.zig");
pub const prompt_tail = @import("prompt_tail.zig");
pub const CopyIndex = @import("copy_index.zig").CopyIndex;
pub const recurrent_workspace = @import("recurrent_workspace.zig");
pub const phase_arena = @import("phase_arena.zig"); // phase-disjoint device buffers sharing one allocation
pub const tokenizer = @import("tokenizer"); // a module of its own, so the native server shares it
pub const proposal_rows = @import("proposal_rows.zig");
// torch.save archives read without Python: Drama 3's codec and ZONOS3's checkpoints
pub const torch_pth = @import("torch_pth.zig");
pub const wav = @import("wav.zig"); // reference clips in, speech out
pub const y4m = @import("y4m.zig"); // BT.709 YUV4MPEG2 out, beside the decoders that read clips in
pub const proposal_vocab = @import("proposal_vocab.zig");
pub const ids_json = @import("ids_json.zig");
pub const json_typed = @import("json_typed.zig");
pub const affine4_host = @import("affine4_host.zig");
pub const affine4_fold = @import("affine4_fold.zig");
pub const shard_edit = @import("shard_edit.zig");
pub const lora_merge = @import("lora_merge_dir.zig");
pub const runtime_lora = @import("runtime_lora.zig"); // exact PEFT overlays, never merged; MOSS-Image serves them
pub const quant = @import("quant/quant.zig");
/// Diffusion host primitives every image and video family shares: seeded latents, FP32 schedulers and CFG.
pub const diffusion = @import("diffusion/root.zig");
// dflash_* contracts sit beside this file, deliberately unexported here; bound core roots re-export them.
pub const nvfp4_rows = @import("nvfp4_rows.zig");
pub const route_ref = @import("route_ref.zig");
pub const nvfp4_csf = @import("nvfp4_csf.zig");
pub const nvfp4_slice = @import("nvfp4_slice.zig");
pub const registry = @import("registry.zig");
pub const tuning = @import("tuning.zig");
pub const tune_profile = @import("tune_profile.zig");
pub const tune_select = @import("tune_select.zig");
pub const tune_runner = @import("tune_runner.zig");
pub const norms_ref = @import("norms_ref.zig");
pub const l2_ref = @import("l2_ref.zig");
pub const act_ref = @import("act_ref.zig");
/// GEGLU through the exact erf GELU in fp32 steps, with an fp32 erf rounded once.
pub const geglu_erf = @import("geglu_erf.zig");
/// Byte-split-proof streaming parser for thinking, prose and tool calls: see stream_tool/root.zig.
pub const stream_tool = @import("stream_tool/root.zig");
pub const bf16_round = @import("bf16_round");
pub const joint_schema = @import("joint_schema/joint_schema.zig");
pub const rope_yarn = @import("rope_yarn.zig");
/// transformers' default and proportional RoPE inverse frequencies in fp32, word for word.
pub const rope_freq = @import("rope_freq");
pub const embed_ref = @import("embed_ref.zig");
/// The kernel contract every GPU kernel's test registers with (zig/tests/contract, tf-cuda-test kernel-contract).
pub const contract = @import("contract.zig");
pub const nvfp4 = @import("nvfp4.zig");
/// A sparse-attention indexer's selection in float64 (any model's policy) and NVFP4 row storage on the host.
pub const sparse_index = @import("sparse_index.zig");
pub const sparse_topology = @import("sparse_topology.zig");
pub const nvfp4_store = @import("nvfp4_store.zig");
pub const nvfp4_round = @import("nvfp4_round.zig");
/// The NVFP4 W4A16 gate/up prefill contract: exact decode, packed tiles and K16 step sums on the host.
pub const w4a16_gate_up = @import("w4a16_gate_up.zig");
pub const index_rows = @import("index_rows.zig");
/// Lossless entropy coding of MXFP4 and FP8 weights: 32 lanes a stream, decoded in the registers that multiply.
pub const entropy_weight = @import("entropy_weight.zig");
pub const entropy_weight_load = @import("entropy_weight_load.zig");
pub const nvfp4_csf32 = @import("nvfp4_csf32.zig");
pub const modelopt = @import("modelopt.zig");
/// Pictures as 0.6.6 loaded them: PNG, pinned libjpeg-turbo JPEG, orientation and shared bicubic resizes.
pub const picture = @import("picture/picture.zig");
/// Shared Qwen3.5-VL image input: settings, geometry, M-RoPE positions and the tower tables.
pub const qwen_vl = @import("qwen_vl/qwen_vl.zig");
/// Image placeholder spans of a prompt and the part of each a prompt pass takes, for every vision family.
pub const image_rows = @import("image_rows.zig");
pub const drafter_release = @import("drafter_release.zig");
pub const drafter_layout = @import("drafter_layout.zig");
pub const drafter_published = @import("drafter_published.zig");
pub const dspine = @import("dspine.zig");
pub const tree_round = @import("tree_round.zig");
pub const attention_ref = @import("attention_ref.zig");
pub const attention_range = @import("attention_range.zig");
pub const gdn_prep_ref = @import("gdn_prep_ref.zig");
pub const qk_ref = @import("qk_ref.zig");
pub const moe_ref = @import("moe_ref.zig");
pub const dense_ref = @import("dense_ref.zig");
pub const explain = @import("explain.zig");
pub const pipeline_registry = @import("pipeline_registry.zig");

pub const checkpoint_weights = @import("checkpoint_weights.zig");
pub const tfq6_format = @import("tfq3_format").tfq6;
pub const tfq6_moe_layout = @import("tfq3_format").tfq6_moe_layout;
pub const audio = @import("audio.zig");
pub const mel = @import("mel.zig");
pub const kv_pool = @import("kv_pool.zig");
pub const loop_order = @import("loop_order.zig");
pub const loopback = @import("loopback.zig");
pub const nanbeige43 = @import("nanbeige43.zig");
pub const draft_metadata = @import("draft_metadata.zig");
pub const rope_words = @import("rope_words.zig");
pub const kv_prompts = @import("kv_prompts.zig");
pub const state_walk = @import("state_walk.zig");
pub const resource_limits = @import("resource_limits");
/// Serving startup's OOM score selection, shared by the checkpoint CLI and the server flags.
pub const oom_score = @import("oom_score.zig");
pub const scale_pairs = @import("scale_pairs.zig");
pub const cuda_vmm_sleep = @import("cuda_vmm_sleep.zig");
pub const cuda_vmm_sleep_cuda = @import("cuda_vmm_sleep_cuda.zig");

test {
    _ = stream_load_files;
    _ = boot_card;
    _ = ue8m0_codec;
    _ = espa_expert_stream;
    _ = rope_words;
    _ = nanbeige43;
    _ = weight_only.split;
    _ = sparse_index;
    _ = phase_arena;
    _ = scale_pairs;
    _ = sparse_topology;
    _ = nvfp4_store;
    _ = nvfp4_round;
    _ = w4a16_gate_up;
    _ = index_rows;
    _ = entropy_weight;
    _ = torch_pth;
    _ = wav;
    _ = y4m;
    _ = startup_receipt;
    _ = benchmark_group;
    _ = dspine;
    _ = profile;
    _ = checkpoint_weights;
    _ = audio;
    _ = mel;
    _ = safetensors;
    _ = jacobian_lens;
    _ = gguf;
    _ = fitq;
    _ = affine4_host;
    _ = rope_yarn;
    _ = rope_freq;
    _ = affine4_fold;
    _ = shard_edit;
    _ = lora_merge;
    _ = quant;
    _ = diffusion;
    _ = runtime_lora;
    _ = quant.gptq;
    _ = quant.pack_quantized;
    _ = nvfp4_rows;
    _ = route_ref;
    _ = nvfp4_csf;
    _ = nvfp4_slice;
    _ = registry;
    _ = tuning;
    _ = norms_ref;
    _ = l2_ref;
    _ = act_ref;
    _ = geglu_erf;
    _ = bf16_round;
    _ = joint_schema;
    _ = embed_ref;
    _ = contract;
    _ = tree_round;
    _ = attention_ref;
    _ = attention_range;
    _ = gdn_prep_ref;
    _ = qk_ref;
    _ = moe_ref;
    _ = dense_ref;
    _ = exl3_format;
    _ = exlr8;
    _ = exl3_load;
    _ = @import("exl3_rect_test.zig");
    _ = checkpoint;
    _ = @import("checkpoint_prefetch.zig");
    _ = @import("checkpoint_direct.zig");
    _ = @import("checkpoint_stream_test.zig");
    _ = @import("checkpoint_pread_test.zig");
    _ = @import("dfloat11.zig");
    _ = dfloat11_config;
    _ = @import("checkpoint_coded_test.zig");
    _ = @import("checkpoint_entropy_test.zig");
    _ = @import("checkpoint_plan_test.zig");
    _ = @import("checkpoint_open_shards_test.zig");
    _ = @import("checkpoint_fitq.zig");
    _ = checkpoint_identity;
    _ = artifact_resolution;
    _ = tier_residency;
    _ = low_memory_plan;
    _ = parallel;
    _ = fit_contract;
    _ = @import("workspace_manifest_test.zig");
    _ = direct_io;
    _ = direct_gather;
    _ = frame_rounds;
    _ = draft_depth;
    _ = prompt_tail;
    _ = @import("copy_index.zig");
    _ = ids_json;
    _ = json_typed;
    _ = pipeline_registry;
    _ = proposal_vocab;
    _ = proposal_rows;
    _ = nvfp4;
    _ = nvfp4_csf32;
    _ = modelopt;
    _ = picture;
    _ = qwen_vl;
    _ = image_rows;
    _ = stream_tool;
    _ = @import("nvfp4_fixture_test.zig");
    _ = @import("quant_decoders_test.zig");
    _ = @import("drafter_release_test.zig");
    _ = @import("drafter_published.zig");
    _ = unserved;
    _ = kv_pool;
    _ = kv_prompts;
    _ = state_walk;
    _ = vision_embed_cache;
    _ = kv_compress_lossless;
}

pub const frame_rounds = @import("frame_rounds.zig");
pub const tree_slots = @import("tree_slots.zig");

pub const exl3_layout = @import("exl3_layout.zig");

pub const exl3_prepare = @import("exl3_prepare.zig");
pub const exl3_fast_dispatch = @import("exl3_fast_dispatch.zig");

pub const weight_only_contract = @import("contract/weight_only.zig");
pub const weight_only_cuda_adapter = @import("weight_only_cuda_impl.zig").Adapter;
pub const weight_only_metal_adapter = @import("weight_only_metal_impl.zig").Adapter;
pub const weight_only_wide = @import("weight_only_wide_metal_impl.zig");
pub const hc_activation = @import("hc_activation.zig");
pub const hc_activation_contract = @import("contract/hc_activation.zig");
pub const hc_activation_cuda_adapter = @import("hc_activation_cuda_impl.zig").Adapter;
pub const hc_activation_metal_adapter = @import("hc_activation_metal_impl.zig").Adapter;
pub const hc_pointwise = @import("hc_pointwise.zig");
pub const hc_pointwise_cuda_adapter = @import("hc_pointwise_cuda_impl.zig").Adapter;
pub const hc_pointwise_metal_adapter = @import("hc_pointwise_metal_impl.zig").Adapter;
pub const hc_pointwise_contract = @import("contract/hc_pointwise.zig");
pub const dflash_checkpoint = @import("dflash_checkpoint.zig");
pub const fsr_trace = @import("fsr/trace.zig");

pub const solospec = @import("solospec/root.zig");
pub const gumbel_verify = @import("gumbel_verify/root.zig");
pub const env_seam = @import("env_seam/root.zig");
