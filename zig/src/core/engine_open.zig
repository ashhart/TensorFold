//! Startup family declaration and engine open options, split from engine_api.zig.
const glp = @import("glp.zig");
const prompt_cache = @import("prompt_cache.zig");
const speech_guard = @import("speech_guard.zig");
const VisionOpen = @import("engine_vision.zig").VisionOpen;

/// A native family's model type, weight formats and explicit raw-text capability.
pub const Family = struct {
    model_type: []const u8,
    formats: []const []const u8,
    raw_text: bool = true,
    /// Formats it serves only for decisions (a readout head beside the checkpoint), not for chat.
    decision_formats: []const []const u8 = &.{},
};

/// The math an NVFP4 checkpoint runs: its own (FP4 rows into NVFP4 layers, FP8 into FP8 ones), or bf16 rows throughout.
pub const Precision = enum { checkpoint, full };

/// Where a supported CUDA family's input embedding rows live while serving.
pub const EmbeddingResidency = enum { auto, device, host };

/// Which of --tp and --rank the command line named (a CUDA family's rank aliases fill the rest).
pub const Given = struct { tp: bool = false, rank: bool = false };

/// What a server asks of the engine it opens: the checkpoint, and the serve flags an engine reads.
pub const Open = struct {
    pub const slideRefusal = @import("engine_slide.zig").refusal;
    pub const fsrRefusal = @import("engine_fsr.zig").refusal;
    pub const hcCascadeRefusal = @import("engine_hc_cascade.zig").refusal;
    dir: []const u8,
    model_type: []const u8,
    context: ?i64 = null,
    max_frames: ?u32 = null,
    /// ZONOS3's audio decoders served (--decoders), comma-separated ids; null: every one the release holds.
    decoders: ?[]const u8 = null,
    silence: speech_guard.Config = .{},
    /// Allocate an independent backbone state per speech lane; Metal Drama only.
    cfg_enabled: bool = false,
    /// Submit the two independent CFG sequences in one Metal command buffer, not vectorized GEMM.
    cfg_batched: bool = false,
    lanes: u32 = 8,
    /// --parallel named a number: an engine whose memory fits fewer streams refuses instead of serving fewer.
    lanes_fixed: bool = false,
    drafts: bool = true,
    /// --drafter: a draft model's directory (Qwen3.8-27B's DFlash2; null: none), and --drafter-bits: 4, or 0 for bf16.
    drafter: ?[]const u8 = null,
    drafter_name: ?[]const u8 = null, // the supplied --drafter name, before resolving its directory
    drafter_bits: u8 = 4,
    rope_yarn: ?f64 = null, // --rope-yarn: YaRN over the checkpoint's trained window; families without it refuse
    /// --record: each stream's committed rows and tapped features written under this folder, for drafter training.
    record: ?[]const u8 = null,
    /// --record-lens: Jacobian lens safetensors file selecting the tapped layers for --record.
    record_lens: ?[]const u8 = null,
    /// --glp: the control vector the engine applies to the residual stream (null: none).
    glp: ?glp.Glp = null,
    speed_up: ?[]const u8 = null,
    prompt_cache_gib: ?f64 = null,
    prompt_cache_over_cap: bool = false,
    cache_salt_per_key: bool = false, // --cache-salt-per-key requires a store that keys by salt
    confidential: bool = false, // --confidential: an engine with its own default world serves one rank instead
    confidential_keep_seconds: u32 = 0, // --confidential-keep-seconds: the most a request's keep_seconds may ask
    ssd_experts_gib: ?f64 = null,
    /// --moe-top-k: served routed experts a token (Eq.4; null: the checkpoint's num_experts_per_tok).
    moe_top_k: ?i64 = null,
    ple_on_ssd: bool = false,
    /// --horizon-kv: the folder attention keys and values past the newest --horizon-window tokens are kept in.
    horizon_kv: ?[]const u8 = null,
    horizon_window: ?u32 = null,
    precog: bool = false, // --precog-dir: requests may splice and capture rows in the session's own buffers
    fsr_trace: ?[]const u8 = null,
    remote_prefill: @import("lane_remote.zig").Flags = .{}, // --prefill-from and --mcdma-link (#1594 step 2b)
    /// --learn: where shared prompt states are kept on disk for later sessions and servers (null: off).
    learn: ?[]const u8 = null,
    /// --learn-min-free-gib: filesystem space kept free before any learned-state write.
    learn_min_free_gib: f64 = 4,
    /// --learn-gib: what learned states may take on disk, every model and build together.
    learn_gib: f64 = 32,
    /// --learn-conversations: every kept state written behind to disk too, not only shared cuts (under `learn`).
    learn_conversations: bool = false,
    /// --learn-daily-gib: what learned states may write a day under the root, every model together.
    learn_daily_gib: f64 = 32,
    learn_reclaim_others: bool = false, // --learn-reclaim-others: sibling identities count against learn_gib, oldest first gone
    /// --spill-max-age: seconds a conversation state stays on disk, and an unopened older build's set (0: no limit).
    learn_max_age_s: u64 = 0,
    /// --spill-gib: states evicted from RAM go to the store `learn_conversations` opens (off: written behind).
    spill: prompt_cache.rows.Spill = .off,
    automatic_spill: bool = false, // #3619 selected the disk tier during serve startup
    /// --slide: Sliding Weights learns into the served weights, live (off: learn requests are refused).
    slide: bool = false,
    slide_forget: bool = false,
    /// --recall: the server attaches Recall's record once the engine loads; an engine that reads none refuses first.
    recall: bool = false,
    variant: ?[]const u8 = null, // --variant: a named EXLR8 manifest; null keeps the checkpoint default.
    kv8: bool = false, // --kv-cache fp8: e4m3 attention caches, an fp32 scale a row (families whose Options take kv8)
    prompt_int8: bool = false, // --prompt-precision int8: prompt matmuls on int8 activations (Options taking prompt_int8)
    /// --device and --segments (CUDA); null: the backend's environment fallback, then its default.
    device: ?u32 = null,
    segments: ?u32 = null,
    /// --precision (CUDA): an NVFP4 checkpoint's math, NVIDIA's own or full precision; null: the family's default.
    precision: ?Precision = null,
    /// --embedding-residency: where supported CUDA families keep input embedding rows.
    embedding_residency: ?EmbeddingResidency = null,
    /// --mtp-drafts and --mtp-confidence; null: the engine's defaults.
    mtp_drafts: ?u32 = null,
    mtp_confidence: ?f64 = null,
    /// --decode-share: the reply's share of a fill step's wall time beside live decoders; null: the engine's default.
    decode_share: ?f64 = null,
    /// --decode-gap in milliseconds: a long prompt's chunks yield to decoders within it (0: off).
    decode_gap_ms: u32 = 0,
    /// Kept prompt entries (--checkpoint-slots); null: the engine's plan.
    keep: ?i64 = null,
    /// Tensor parallelism: `rank` of `tp` (named on the command line when `given` says so); rank 0 listens on `master`.
    tp: u32 = 1,
    execution_witness: bool = false, // --execution-witness: an engine on a supported path attests it (Info.witness)
    rank: u32 = 0,
    given: Given = .{},
    /// The build's release (rank aliases retire by it) and where `tp` came from, for the start-up line.
    release: []const u8 = "",
    launch_from: []const u8 = "",
    master: []const u8 = "",
    master_port: u16 = 29551,
    /// --encrypt-link: the ranks' tensor traffic crosses sealed, or the start fails.
    encrypt_link: bool = false,
    /// --policy: the engine's policy as `key=value,...`; empty: its defaults.
    policy: []const u8 = "",
    /// --vision: load the checkpoint's image tower (null: text only; an engine without one refuses).
    vision: ?VisionOpen = null,
    /// --loops: passes over a looped model's recurrent block (Dory's; null: the checkpoint's own count).
    loops: ?u32 = null,
    /// --loop-adapter: a Looped Qwen3.8-Flash-Next overlay (Flash Next on CUDA); --loop-passes its passes (null: 2).
    loop_adapter: ?[]const u8 = null,
    /// --lora: a PEFT LoRA adapter folder (adapter_config.json + adapter_model.safetensors) for dense Qwen3.5.
    lora: ?[]const u8 = null,
    loop_passes: ?u32 = null,
    /// --myelin: live self-evolving Metal 4 kernel synthesis, 0-ULP verification, and hot-swap runtime.
    myelin: bool = false,
    myelin_cache_dir: ?[]const u8 = null,
    myelin_no_cache: bool = false,
    /// --myelin-day0: force Day-0 Universal Block Graph engine even when a handwritten family claims model_type.
    myelin_day0: bool = false,
    /// --loop-cd-omega: the overlay's LoopCD-Hidden weight after its last pass (null: the sidecar's loop_cd_omega).
    loop_cd_omega: ?f32 = null,
    /// --loop-cd-ref: true "first" (m_0), false "prev" (m_{T-2}); null: the sidecar's loop_cd_ref.
    loop_cd_ref_first: ?bool = null,
    /// --hc-cascade: standalone HC-Cascade v4.0 adapter file/dir, "off"/"none", or null for auto-detection.
    hc_cascade: ?[]const u8 = null,
    hc_cascade_phase_gated: ?bool = null,
};
