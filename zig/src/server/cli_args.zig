//! Parsed ``tensorfold serve`` arguments, kept beside flag parsing and validation.
const std = @import("std");
const api = @import("engine_api");

pub const Args = struct {
    early_health: bool = false,
    oom_score_adj: ?i16 = null,
    remote_prefill: api.LaneHost.Remote.Flags = .{}, // --prefill-from and --mcdma-link
    admission: @import("request_admission.zig").Limits = .{},
    connections: @import("connection_cli.zig").Args = .{},
    model: []const u8 = "",
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    unix_socket: ?[]const u8 = null,
    check_request: ?[]const u8 = null, // --check-request FILE: report its verdict and exit (request_check.zig)
    listen_fd: ?i64 = null, // --listen-fd: an inherited listening Unix socket, the only way in
    name: []const u8 = "",
    chat_template: ?[]const u8 = null,
    voices: ?[]const u8 = null,
    default_voice: []const u8 = "default",
    zonos: @import("zonos_steer.zig").Paths = .{},
    alias: []const []const u8 = &.{},
    name_priority: []const []const u8 = &.{},
    api_key: []const []const u8 = &.{},
    allowed_host: []const []const u8 = &.{},
    allowed_origin: []const []const u8 = &.{},
    cors_origin: []const []const u8 = &.{},
    allowed_controls: ?@import("drama_allow.zig").Policy = null,
    api_key_file: ?[]const u8 = null,
    require_api_key: bool = false,
    metrics_open: bool = false,
    dashboard: bool = false,
    log_json: bool = false, // --log-json: access, ended and refused lines as one JSON object each
    trace_boot: bool = false, // --trace-boot: a line of startup phase times once serving (boot_trace.zig)
    stall_ns: u64 = 0,
    stall_exit: bool = false,
    context: ?i64 = null,
    profile: api.profile.Profile = .stable,
    max_frames: ?u32 = null,
    silence: api.speech_guard.Config = .{},
    cfg: @import("drama_cfg.zig").Flags = .{},
    voice: @import("voice_cli.zig").Flags = .{},
    speech: @import("speech_cli.zig").Flags = .{},
    redraw: @import("speech_redraw.zig").Policy = .{},
    // speed-up mode: this Mac's settings for the two-Mac link (Flash Next and the GLMs)
    speed_up: ?[]const u8 = null,
    // Kept prompt states' budget: 0 disables them; null uses RAM left after loading.
    prompt_cache_gib: ?f64 = null,
    ssd_experts_gib: ?f64 = null,
    moe_top_k: ?i64 = null,
    ple_on_ssd: bool = false,
    horizon_kv: ?[]const u8 = null, // attention keys and values past --horizon-window tokens go to files here
    horizon_window: ?u32 = null,
    fsr_trace: ?[]const u8 = null,
    // Reply share x: prompt owes 1 - x; null uses environment time share only.
    decode_share: ?f64 = null,
    decode_gap_ms: u32 = 0, // --decode-gap: a long prompt's chunks yield to decoders within this (0: off)
    queue_depth: ?u32 = null, // --queue-depth: requests waiting past the lanes before 429 (null: unbounded)
    max_inflight_set: bool = false, // --max-inflight was given, 0 (no cap) included: --queue-depth leaves it alone
    prompt_cache_over_cap: bool = false, // a --prompt-cache-gib past that is kept, not refused
    learn: bool = false, // keep shared prompt states on disk (--learn-dir: where; it implies --learn)
    learn_dir: ?[]const u8 = null,
    learn_min_free_gib: f64 = 4,
    learn_gib: f64 = 32, // disk for learned states under this build's identity directory
    // sibling identities under the root count against --learn-gib and go, oldest first
    learn_reclaim_others: bool = false,
    learn_conversations: bool = false, // every kept state on disk, not only shared cuts (implies --learn)
    handover: bool = false, // --handover: the four routes; needs --prompt-cache-disk
    learn_daily_gib: f64 = 32, // what learned states may write a day, every model together
    spill_max_age_days: f64 = 7, // --spill-max-age: days a conversation state stays on disk (0: no limit)
    recall: bool = false, // draft copies from Recall's record of earlier requests (its other flags imply it)
    recall_dir: ?[]const u8 = null, // its directory (null: the tokenizer's own under ~/.cache/tensorfold/recall)
    recall_gib: f64 = 1.0 / 16.0, // the record's disk; its RAM is about twice as much once full
    recall_read_only: bool = false, // read the record, add nothing: what gates and benchmarks run with
    max_tokens: i64 = 4096,
    clamp_max_tokens: bool = false, // cap explicit max_tokens to remaining context room when a reply fits
    temperature: ?f64 = null,
    prompt_seed: bool = false,
    cache_salt_per_key: bool = false,
    top_p: ?f64 = null,
    top_k: ?i64 = null,
    min_p: ?f64 = null,
    variant: ?[]const u8 = null,
    instruct_sampling: ?[]const u8 = null, // none, card or name=value pairs: thinking-off sampled chats' set
    thinking: bool = true,
    reasoning_effort: ?[]const u8 = null,
    thinking_budget: i64 = 0,
    thinking_reserve: i64 = 0,
    loop_guard: bool = false,
    loop_guard_stop: bool = false, // the reply ends where the loop guard fires (implies --loop-guard)
    tool_think_close: bool = false,
    responses_strict: bool = false, // a required or named tool call closes thinking in time for the call
    usage_spec: bool = false, // usage.spec: a drafted reply's draft counters inside its OpenAI usage
    no_drafts: bool = false,
    no_pull: bool = false, // --no-pull: refuse uncached Hugging Face repo ids instead of pulling automatically
    auto_fit: bool = false, // --auto-fit: the `tensorfold fit` contract before the load (cli.zig's fit, opt-in)
    keep_warm: i64 = 900, // seconds the idle keepalive runs after the last request ends (0: off)
    // Seconds idle past the last request before closing (0: never; next request reloads).
    idle_unload: i64 = 0,
    /// --allow-switch NAME_OR_DIR, repeatable: the targets a switch may go to (the startup model is always one).
    allow_switch: []const []const u8 = &.{},
    /// Opt-in Mindfall MongrelKV external memory page loading (all disabled by default).
    mongrel_kv_dirs: []const []const u8 = &.{},
    mongrel_kv_hmac_key_file: ?[]const u8 = null,
    mongrel_kv_base_fingerprint: ?[]const u8 = null,
    mongrel_kv_system_prompt_sha256: ?[]const u8 = null,
    mongrel_kv_require_base_fingerprint: bool = false,
    mongrel_kv_require_system_prompt_sha256: bool = false,
    mongrel_kv_allow_inline: bool = false,
    mongrel_kv_immutable_page_cache: bool = false,
    compact_auto: bool = false,
    compact_fraction: ?f64 = null,
    compact_keep: ?u32 = null,
    compact_memory: ?[]const u8 = null,
    media_jobs_dir: ?[]const u8 = null,
    session_dir: ?[]const u8 = null, // --session-dir: session snapshots, receipts and key live here; off without it
    precog_dir: ?[]const u8 = null, // --precog-dir: directory for request-local PCKV splice/capture
    workspace: ?[]const u8 = null,
    workspace_state: ?[]const u8 = null,
    drafter: ?[]const u8 = null,
    drafter_name: ?[]const u8 = null, // retained before hub resolution for the engine's serving line
    drafter_bits: u8 = 4,
    rope_yarn: ?f64 = null, // YaRN with this factor over the checkpoint's trained window (Qwen3.5/3.6 on CUDA)
    record: ?[]const u8 = null, // drafter training rows written under this folder
    record_lens: ?[]const u8 = null, // Jacobian lens safetensors selecting --record tap layers
    kv_cache: []const u8 = "bf16", // fp8: e4m3 attention caches with a scale a row, about twice the context
    prompt_precision: []const u8 = "bf16", // int8: prompt matmuls quantize their inputs to int8 a 64-input group
    slide_forget: bool = false,
    slide: bool = false, // Sliding Weights learns what /v1/slide/learn is told into the served weights, live
    slide_drift_gate: bool = false,
    slide_graph: ?[]const u8 = null, // the Sliding Weights fact graph's file (null: memory only)
    parallel: []const u8 = "auto",
    // --parallel was on the command line: TENSORFOLD_PARALLEL then stays out of the way
    parallel_named: bool = false,
    backend: []const u8 = "auto",
    device: ?u32 = null,
    segments: ?u32 = null,
    loops: ?u32 = null, // passes over a looped model's recurrent block (null: the checkpoint's own)
    // a Looped overlay's ckpt .safetensors: Flash Next's with --loop-passes, Qwen3.8-27B's with --loops
    loop_adapter: ?[]const u8 = null,
    loop_passes: ?u32 = null, // its passes over the core layers (null: 2 with an adapter)
    // its LoopCD reference: true first (m_0), false prev (m_{T-2}); null: the sidecar's loop_cd_ref
    loop_cd_ref_first: ?bool = null,
    loop_cd_omega: ?f32 = null, // its LoopCD-Hidden weight (null: the sidecar's loop_cd_omega, 0 without one)
    hc_cascade: ?[]const u8 = null, // standalone HC-Cascade v4.0 adapter file/dir, or "off"/"none"
    hc_cascade_phase_gated: ?bool = null, // true: phase-gated inside <think> (default), false: uniform cascade
    // an NVFP4 checkpoint's math on CUDA: NVIDIA's own (checkpoint) or full precision
    precision: ?api.Precision = null,
    embedding_residency: ?api.EmbeddingResidency = null,
    mtp_drafts: ?u32 = null,
    mtp_confidence: ?f64 = null,
    checkpoint_slots: ?i64 = null,
    spill_gib: ?f64 = null, // disk for states evicted from the prompt cache, every model together (null or 0: off)
    tp: u32 = 1,
    rank: u32 = 0,
    tp_given: bool = false, // --tp named on the command line (a family's rank aliases fill it otherwise)
    rank_given: bool = false,
    master: []const u8 = "",
    master_port: u16 = 29551,
    encrypt_link: bool = false, // seal the ranks' tensor traffic (fabric/tp/link_seal.zig)
    rank_secret: bool = false, // --rank-secret named a key file
    policy: []const u8 = "", // every --policy joined by commas
    // DeepSeek-V4.1's start-up inputs (cli_dsv41.zig): each also sets the setting its engine reads
    dsv41_assets: ?[]const u8 = null,
    dsv41_engram_dir: ?[]const u8 = null,
    experimental: ?[]const u8 = null,
    execution_witness: bool = false, // a read-scoped snapshot of the engine, binary, text and settings that serve
    confidential: bool = false, // refuse every setting that keeps or exposes request content (confidential.zig)
    confidential_keep_seconds: i64 = 0, // with --confidential: the most a request's keep_seconds may ask
    // Cortheon's program, pre-build research, and server-run cortheon_search/cortheon_fetch.
    cortheon: bool = false,
    vision: bool = false, // image input (GLM-5.3-Flash): data-URL image_url parts in user messages
    vision_urls: bool = false, // with --vision, public HTTPS image URLs too (media_fetch.zig)
    vision_pdf: bool = false, // with --vision, inline PDF document parts too (pdf.zig)
    vision_max_images: u32 = 4,
    vision_max_videos: u32 = 2,
    vision_image_tokens: u32 = 4096,
    vision_image_tokens_set: bool = false, // --vision-image-tokens given: a family's own default no longer applies
    // --vision-image-share: the request's own count, or the fixed share
    vision_image_share: api.ImageShare = .request,
    // the visual tokens a request's videos share (the processor's max_image_tokens)
    vision_video_tokens: u32 = 16384,
    // --vision-video-tokens given: a missing video library no longer lowers it
    vision_video_tokens_set: bool = false,
    vision_image_cache_mib: u32 = 0, // MiB of prepared images kept across requests; 0: off
    vision_limits: @import("vision_limits_cli.zig").Limits = .{},
    video_store_mib: u64 = 512, // retained finished clips' bytes
    video_ttl_seconds: u64 = 3600, // how long a finished clip stays readable
    video_max_jobs: u32 = 32, // finished jobs retained beside the store budget
    video_queue_depth: u32 = 4, // queued plus running video jobs; one runs at a time
    glp: ?@import("glp_startup.zig").Vec = null, // --glp: the control vector file and the strength in force
    myelin: bool = false, // --myelin: live self-evolving Metal 4 kernel synthesis and hot-swap runtime
    myelin_cache_dir: ?[]const u8 = null, // --myelin-cache-dir: persisted evolved schedule directory
    myelin_no_cache: bool = false, // --myelin-no-cache: start cold without reading or writing disk cache
    myelin_day0: bool = false, // --myelin-day0: Day-0 for a model type no Metal engine claims (off: main's refusal)
    allow_myelin_install: bool = false, // --allow-myelin-install: opt in to POST /v1/myelin/install (off by default)
    auto_serve_tuner: api.AutoServeMode = .off, // --auto-serve-tuner: off|shadow|canary (opt-in closed-loop tuner)
    image_pubkey: ?[]const u8 = null, // --image-pubkey: trusted Ed25519 key (64 hex or file) for .tfimage models

    /// `--allow-switch` presence publishes `POST /v1/switch`; its values name the allowed destinations.
    pub fn switching(a: Args) bool {
        return a.allow_switch.len > 0;
    }
};
