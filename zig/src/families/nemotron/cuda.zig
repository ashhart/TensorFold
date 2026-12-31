//! Nemotron-H on CUDA in Zig: the Python 0.6.5 engine's layouts, its glue captured (GB10) or ours (every other chip).

pub const Config = @import("config.zig").Config;
pub const Kind = @import("config.zig").Kind;
pub const Precision = @import("config.zig").Precision;
pub const weights = @import("cuda_weights.zig");
pub const kernels = @import("cuda_kernels.zig");
pub const state = @import("cuda_state.zig");
pub const wide = @import("cuda_wide.zig");
pub const Forward = @import("cuda_forward.zig").Forward;
pub const Seg = @import("cuda_forward.zig").Seg;
pub const Walk = @import("cuda_forward.zig").Walk;
pub const Marks = @import("cuda_forward.zig").Marks;
pub const Class = @import("cuda_forward.zig").Class;
pub const Dump = @import("cuda_dump.zig").Dump;
pub const engine = @import("cuda_engine.zig");
pub const Engine = engine.Engine;
pub const decode = @import("cuda_decode.zig");
pub const Drafter = @import("cuda_drafts.zig").Drafter;
pub const Head = @import("cuda_mtp.zig").Head;
pub const Lanes = @import("cuda_lanes.zig").Cuda;
pub const mtp_policy = @import("cuda_mtp_policy.zig");
pub const native = @import("cuda_native.zig");
pub const train = @import("cuda_train.zig");
/// Bolt's image tower (C-RADIO) and projector: one image's patches to the rows its `<image>` placeholders take.
pub const vision = @import("cuda_vision.zig");
pub const audio = @import("cuda_audio.zig");
pub const sites = @import("cuda_sites.zig");
pub const train_ops = @import("cuda_train_ops.zig");
pub const glue = @import("cuda_glue.zig");
pub const torch_ops = @import("cuda_torch_ops.zig");
pub const sampler = @import("cuda_sampler.zig");
pub const glue_ref = @import("glue_ref.zig");
pub const glue_math = @import("glue_math.zig");
pub const latent = @import("cuda_latent.zig");
pub const reuse = @import("cuda_reuse.zig");
pub const pages = @import("cuda_pages.zig");
pub const slide = @import("cuda_slide.zig");
pub const worker = @import("cuda_worker.zig");
pub const omni = @import("cuda_native_omni.zig");
pub const transcribe = @import("cuda_native_transcribe.zig");
pub const identity = @import("core").checkpoint_identity;

test {
    _ = omni;
    _ = @import("cuda_wide.zig");
    _ = @import("cuda_wide_walk_test.zig");
    _ = @import("cuda_attn_segs_test.zig");
    _ = @import("cuda_bolt_lanes_test.zig");
    _ = @import("cuda_mtp_autodetect_test.zig");
    _ = @import("cuda_shared_draw.zig");
    _ = @import("cuda_lanes.zig");
    _ = @import("cuda_shared_grants_test.zig");
    _ = vision;
    _ = audio;
    _ = @import("cuda_modelopt.zig");
    _ = @import("cuda_salm.zig");
    _ = @import("cuda_salm_env_test.zig");
    _ = @import("cuda_shared_bf16_test.zig");
    _ = @import("cuda_sm89_test.zig");
    _ = @import("config.zig");
    _ = @import("cuda_draft_config.zig");
    _ = @import("cuda_draft_config_test.zig");
    _ = @import("cuda_tfq6.zig");
    _ = @import("cuda_taps.zig");
    _ = @import("cuda_dflash2.zig");
    _ = @import("cuda_dflash2_config.zig");
    _ = @import("cuda_lilicorr_nvfp4.zig");
    _ = @import("cuda_lilicorr_head.zig");
    _ = @import("cuda_lilicorr_walk.zig");
    _ = @import("cuda_lilicorr_test.zig");
    _ = @import("cuda_lilicorr_guard_test.zig");
    _ = @import("cuda_state_span_test.zig");
    _ = @import("cuda_chunk_taps_test.zig");
    _ = @import("cuda_hold_profile_test.zig");
    _ = @import("cuda_ownership_test.zig");
    _ = @import("cuda_open_handover_test.zig");
    _ = @import("cuda_lilicorr.zig");
    _ = @import("cuda_lilicorr_weights.zig");
    _ = @import("draft_ids.zig");
    _ = kernels;
    _ = @import("cuda_triton.zig");
    _ = @import("cuda_sampler.zig");
    _ = @import("cuda_torch_ops.zig");
    _ = decode;
    _ = glue;
    _ = glue_ref;
    _ = glue_math;
    _ = @import("cuda_prompt_cuts.zig");
    _ = @import("cuda_profile_window.zig");
    _ = reuse;
    _ = slide;
    _ = @import("cuda_train_back.zig");
    _ = @import("cuda_latent.zig");
    _ = @import("cuda_latent_ck.zig");
    _ = worker;
}

test {
    _ = @import("cuda_vision_test.zig");
    _ = @import("cuda_vision_lanes_test.zig");
    _ = @import("cuda_lanes_fill_test.zig");
    _ = @import("cuda_source_ring_test.zig");
}

test {
    _ = @import("cuda_pages_safety_test.zig");
}

test {
    _ = @import("cuda_subset_host_test.zig");
    _ = @import("cuda_source_test.zig");
}

test {
    _ = @import("cuda_train_locate.zig");
}

test {
    _ = @import("cuda_usage_test.zig");
}

test {
    _ = @import("lora_zero_skip_test.zig");
}
