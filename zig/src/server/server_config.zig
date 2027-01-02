//! The native server's configuration, kept beside the HTTP connection loop.
const std = @import("std");
const Value = @import("json").Value;
const http_conn = @import("http_conn.zig");
const request_guard = @import("request_guard.zig");
const Identity = @import("identity.zig").Identity;

/// auto compacts near the window. fraction compacts past that share of it.
pub const CompactAt = union(enum) { auto, fraction: f64 };

pub const Config = struct {
    browser: request_guard.Policy = .{},
    allowed_controls: ?@import("drama_allow.zig").Policy = null,
    redraw: @import("speech_redraw.zig").Policy = .{},
    sse_keepalive_s: f64 = 15,
    sse_keepalive_delta: bool = false, // TF_SSE_KEEPALIVE_DELTA=1: a chat stream's keepalive is an empty content delta
    served_name: []const u8,
    model_dir: []const u8 = "",
    /// Verified release tokenizer bytes, owned by the text arena for this serve.
    release_tokenizer_json: ?[]const u8 = null,
    /// --voices, --default-voice, --request-voices and --manage-voices; the last two off keep the startup catalog.
    voice: @import("voice_cli.zig").Config = .{},
    zonos: @import("zonos_steer.zig").Paths = .{}, // --steer-bundle and the other ZONOS3 Mini files
    /// The served name first, then aliases, without repeats.
    model_ids: []const []const u8,
    /// Ids a request may name for background priority by default (--name-priority); each is in model_ids.
    background_ids: []const []const u8 = &.{},
    default_max_tokens: i64 = 4096,
    /// --clamp-max-tokens: cap explicit max_tokens to remaining context room when at least one reply token fits.
    clamp_max_tokens: bool = false,
    enable_thinking: bool = true,
    reasoning_effort: ?[]const u8 = null,
    thinking_budget: i64 = 0,
    /// With thinking on, reply tokens the reasoning may use beyond the request's max_tokens (0: none).
    thinking_reserve: i64 = 0,
    loop_guard: bool = false,
    /// --loop-guard-stop: a guarded reply ends where the guard fires, with a loop error and no answer or calls.
    loop_stop: bool = false,
    tool_think_close: bool = false,
    usage_spec: bool = false, // --usage-spec: usage.spec counters when a reply drafted
    responses_strict: bool = false, // --responses-strict: a required or named call closes thinking in time
    keep_warm_s: i64 = 900, // seconds the idle keepalive runs after the last request ends (0: off)
    /// Seconds of idle past the last request before the engine closes; the next request reloads it (0: never).
    idle_unload_s: i64 = 0,
    dashboard: bool = false,
    /// Sampling when a request names none (generation_config.json and the serve flags), or null for greedy.
    default_sampling: ?Value = null,
    /// --instruct-sampling's set, for a sampled chat request with thinking off (family_sampling.resolveInstruct).
    instruct_sampling: ?Value = null,
    use_drafts: bool = true,
    /// --vision-urls: image parts may name public HTTPS URLs, fetched before admission (media_fetch.zig).
    vision_urls: bool = false,
    /// --vision-pdf: file/input_file and data:application/pdf parts are rendered via PDFium (pdf.zig).
    vision_pdf: bool = false,
    /// --vision-image-cache-mib: MiB of prepared images kept across requests (image_cache.zig); 0: off.
    vision_image_cache_mib: u32 = 0,
    /// --vision-max-side, --vision-max-pixels and --vision-max-image-bytes (vision_limits_cli.zig).
    vision_limits: @import("vision_limits_cli.zig").Limits = .{},
    seed_salt: i64 = 0,
    silence_mid: bool = false,
    silence_guard: bool = false,
    speech: @import("speech_cli.zig").Flags = .{},
    cfg: ?@import("drama_cfg.zig").Options = null,
    /// The flock a voice holds while it synthesizes, so batch work on this GPU gives way (gpu_turn.zig).
    speech_lock: []const u8 = @import("gpu_turn.zig").path,
    prompt_seed: bool = false, // --prompt-seed: historical prompt-keyed sampling when a request omits its seed
    cache_salt_per_key: bool = false, // --cache-salt-per-key: the matched API key salts each request's prompt cache
    /// Opt-in Mindfall MongrelKV external memory page policy (disabled by default; zero overhead when off).
    mongrel_kv: @import("mongrelkv").Config = .{},
    /// TENSORFOLD_REQUEST_LOG: where chat and completion bodies are appended; null: nowhere.
    request_log: ?[]const u8 = null,
    /// TENSORFOLD_REQUEST_LOG_REPLIES=1: each finished reply is appended beside its request; default 0.
    request_log_replies: bool = false,
    journal: ?*@import("request_journal.zig").Journal = null, // serve owns TENSORFOLD_REQUEST_JOURNAL
    /// TENSORFOLD_PHASE_METRICS=1: /metrics adds the queue phase's histogram; unset, its families are as before.
    phase_metrics: bool = false,
    cache_why: bool = false, // TF_CACHE_WHY=1: each reply's tensorfold block says why its prompt resumed no further
    /// TF_PASS_UNOFFERED_TOOLS=1: well-formed unoffered tool envelopes pass through as tool_calls; default 0.
    pass_unoffered_tools: bool = false,
    /// TF_SESSION_AUTO_PARK_MS: idle agent sessions park at a turn boundary after this long (0: off, the default).
    session_auto_park_ms: u32 = 0,
    /// The Spark server's keys in each reply's ``tensorfold`` block (spark_wire.zig): DeepSeek-V4, or TENSORFOLD_WIRE.
    spark_stats: bool = false,
    /// Null keeps every reply identical to a server that has no compaction.
    compact_at: ?CompactAt = null,
    /// Tokens of the recent tail kept whole. Null uses min(20000, a quarter of the window).
    compact_keep: ?u32 = null,
    /// Directory of the stored note, or null when notes are not stored.
    compact_memory: ?[]const u8 = null,
    /// --precog-dir: allowed directory for request-local PCKV splice/capture files (null: off).
    precog_dir: ?[]const u8 = null,
    /// --slide-graph: the file holding the Sliding Weights fact graph; null keeps the graph in memory.
    slide_graph: ?[]const u8 = null,
    slide_forget: bool = false,
    slide_drift_gate: bool = false,
    slide_take_out_check: bool = false, // TF_SLIDE_TAKE_OUT_CHECK=1 with --slide, read once at start
    slide_forget_fail: u32 = 0, // a fact a delete fails to check, to test its put-back (0: none; test-hook builds)
    /// --cortheon: Cortheon's program and server-run web research for chat requests; off changes no reply.
    cortheon: bool = false,
    /// --allow-myelin-install: opt in to POST /v1/myelin/install (disabled by default even with --myelin).
    allow_myelin_install: bool = false,
    session_dir: ?[]const u8 = null, // --session-dir: the /v1/sessions routes answer only with it, never under --confidential
    /// BRAVE_SEARCH_API_KEY: Cortheon searches through Brave instead of DuckDuckGo.
    cortheon_search_key: ?[]const u8 = null,
    /// --learn-conversations: /v1/imprint answers; without it each of its routes refuses and names the flag.
    saved_conversations: bool = false,
    /// --handover (#2349): the four handover routes exist; refused at startup without the disk cache.
    handover: bool = false,
    confidential: bool = false, // --confidential: Responses are stateless, nothing kept for a later read
    /// --confidential-keep-seconds: the most a request's ``keep_seconds`` may ask (0: the field is refused).
    confidential_keep_seconds: u32 = 0,
    /// --dsv41-assets, --dsv41-engram-dir and --experimental (cli_dsv41.zig): the engine's start-up inputs as flags
    dsv41_assets: ?[]const u8 = null,
    dsv41_engram_dir: ?[]const u8 = null,
    experimental: ?[]const u8 = null,
    timeouts: http_conn.Timeouts = .{},
    max_connections: u32 = @import("http_admission.zig").default_limit,
    /// --max-connections-per-address, --trusted-proxy: one address's share from three quarters full.
    peering: @import("http_admission.zig").Peering = .{},
    /// --max-inflight, --max-inflight-per-key, --requests-per-second, --request-burst; all zero: no admission.
    admission: @import("request_admission.zig").Limits = .{},
    queue_depth: ?u32 = null, // --queue-depth: requests past the lanes before 429, in force as max_inflight
    /// The open /health names these after its other keys; empty fields are left out.
    identity: Identity = .{},
    /// The process environment GET /v1/benchmark/manifest reads (revision and the hardware probe); null: none.
    environ: ?*const std.process.Environ.Map = null,
    /// TENSORFOLD_TOOL_ID_KEY_FILE's key (tool_id_key.zig), which `Server.init` takes and zeroes; null: a random key.
    tool_id_key: ?*@import("ids.zig").Key = null,
    /// The bounded async video store: retained artifact bytes, finished-job TTL and queue depth.
    video_store_mib: u64 = 512,
    video_ttl_seconds: u64 = 3600,
    video_max_jobs: u32 = 32,
    video_queue_depth: u32 = 4,
};
