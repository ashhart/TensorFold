//! ``tensorfold serve`` flags: one table for parsing them and for ``capabilities --json``.
const std = @import("std");
const builtin = @import("builtin");
const api = @import("engine_api");
const glp_startup = @import("glp_startup.zig");
const Allocator = std.mem.Allocator;
/// The serve flag table and its sub-tables (glp_startup.zig) concatenate, so there is one shape only.
const cli_flag = @import("cli_flag.zig");
pub const Kind = cli_flag.Kind;
pub const Flag = cli_flag.Flag;
const backend_values: []const []const u8 = if (served("--backend=cpu")) &.{ "auto", "cpu" } else if (builtin.os.tag == .macos) &.{ "auto", "mlx" } else if (served("--backend=vulkan")) &.{ "auto", "vulkan" } else if (served("--backend=rocm")) &.{ "auto", "rocm" } else &.{ "auto", "cuda" };
/// The flags past the common ones the binary's backend serves, from its root's `serves` (test roots: none).
const native_serves: []const []const u8 = if (@hasDecl(@import("root"), "serves")) @import("root").serves else &.{};

pub fn served(comptime name: []const u8) bool {
    return servedBy(native_serves, name);
}
fn servedBy(list: []const []const u8, name: []const u8) bool {
    for (list) |x| if (std.mem.eql(u8, x, name)) return true;
    return false;
}

/// The CUDA build's own flags and variables (the Metal build refuses them).
const cuda_build = builtin.os.tag == .linux;

/// Python serve flags plus this binary's native-only flags; supported flags are marked native.
pub const flags = [_]Flag{
    .{ .name = "--host", .native = true },
    .{ .name = "--allowed-host", .kind = .append, .native = true },
    .{ .name = "--allowed-origin", .kind = .append, .native = true },
    .{ .name = "--cors-origin", .kind = .append, .native = true },
    .{ .name = "--stall-seconds", .native = true },
    .{ .name = "--stall-exit", .kind = .store_true, .native = true },
    .{ .name = "--allowed-controls", .native = true },
    .{ .name = "--port", .native = true },
    .{ .name = "--config", .native = true }, // a TOML file of these flags, read first (cli_config.zig)
    .{ .name = "--unix-socket", .path = true, .native = true },
    .{ .name = "--check-request", .path = true, .native = true },
    .{ .name = "--listen-fd", .native = true },
    .{ .name = "--name", .native = true },
    .{ .name = "--chat-template", .path = true, .native = true },
    .{ .name = "--voices", .path = true, .native = true },
    .{ .name = "--default-voice", .native = true },
} ++ @import("zonos_steer.zig").flags ++ @import("drama_cfg.zig").flags ++ @import("admission_cli.zig").flags ++ @import("auto_fit_cli.zig").flags ++ @import("connection_cli.zig").flags ++ @import("voice_cli.zig").flags ++ @import("speech_cli.zig").flags ++ @import("hc_cascade_cli.zig").flags ++ @import("vision_limits_cli.zig").flags ++ glp_startup.flags ++ [_]Flag{
    .{ .name = "--alias", .kind = .append, .native = true },
    .{ .name = "--name-priority", .kind = .append, .native = true },
    .{ .name = "--api-key", .kind = .append, .native = true },
    .{ .name = "--api-key-file", .path = true, .native = true },
    .{ .name = "--require-api-key", .kind = .store_true, .native = true },
    .{ .name = "--metrics-open", .kind = .store_true, .native = true },
    .{ .name = "--dashboard", .kind = .store_true, .native = true },
    .{ .name = "--log-json", .kind = .store_true, .native = true },
    .{ .name = "--vision", .kind = .store_true, .native = true },
    .{ .name = "--vision-urls", .kind = .store_true, .native = true },
    .{ .name = "--vision-pdf", .kind = .store_true, .native = true },
    .{ .name = "--vision-offload", .kind = .store_true },
    .{ .name = "--vision-max-images", .native = true },
    .{ .name = "--vision-max-videos", .native = true },
    .{ .name = "--vision-image-tokens", .native = true },
    .{ .name = "--vision-image-share", .choices = &.{ "request", "fixed" }, .native = true },
    .{ .name = "--vision-video-tokens", .native = true },
    .{ .name = "--vision-image-cache-mib", .native = true },
    .{ .name = "--video-store-mib", .native = true },
    .{ .name = "--video-ttl-seconds", .native = true },
    .{ .name = "--video-max-jobs", .native = true },
    .{ .name = "--video-queue-depth", .native = true },
    .{ .name = "--context", .native = true },
    .{ .name = "--variant", .native = true },
    .{ .name = "--profile", .choices = &.{"stable"}, .native = true },
    .{ .name = "--max-frames", .native = true },
    .{ .name = "--speed-up", .path = true, .native = !cuda_build },
    .{ .name = "--max-tokens", .native = true },
    .{ .name = "--clamp-max-tokens", .kind = .store_true, .native = true },
    .{ .name = "--temperature", .native = true },
    .{ .name = "--prompt-seed", .kind = .store_true, .native = true },
    .{ .name = "--cache-salt-per-key", .kind = .store_true, .native = true },
    .{ .name = "--top-p", .native = true },
    .{ .name = "--top-k", .native = true },
    .{ .name = "--min-p", .native = true },
    .{ .name = "--instruct-sampling", .native = true },
    .{ .name = "--thinking", .kind = .store_true, .native = true },
    .{ .name = "--no-thinking", .kind = .store_true, .native = true },
    .{ .name = "--reasoning-effort", .choices = @import("fields.zig").efforts[1..], .native = true },
    .{ .name = "--thinking-budget", .native = true },
    .{ .name = "--thinking-reserve", .native = true },
    .{ .name = "--loop-guard", .kind = .store_true, .native = true },
    .{ .name = "--loop-guard-stop", .kind = .store_true, .native = true },
    .{ .name = "--tool-think-close", .kind = .store_true, .native = true },
    .{ .name = "--responses-strict", .kind = .store_true, .native = true },
    .{ .name = "--no-drafts", .kind = .store_true, .native = true },
    .{ .name = "--keep-warm", .native = true },
    .{ .name = "--silence-floor-dbfs", .native = true },
    .{ .name = "--silence-seconds", .native = true },
    .{ .name = "--silence-onset-s", .native = true },
    .{ .name = "--silence-onset-voiced-s", .native = true },
    .{ .name = "--silence-mid-s", .native = true },
    .{ .name = "--silence-mid-min-voiced-s", .native = true },
    .{ .name = "--silence-redraws", .native = true },
    .{ .name = "--silence-redraw-budget-s", .native = true },
    .{ .name = "--silence-redraw-controls", .native = true },
    .{ .name = "--short-reply-ratio", .native = true },
    .{ .name = "--short-reply-chars-per-s", .native = true },
    .{ .name = "--register-redraw-st", .native = true },
    .{ .name = "--register-redraw-high", .native = true },
    .{ .name = "--register-high-hz", .native = true },
    .{ .name = "--idle-unload", .native = true },
    // the switch gate: repeatable, one allowed target per flag, and any flag at all publishes POST /v1/switch
    .{ .name = "--allow-switch", .kind = .append, .native = true },
    .{ .name = "--compact-at", .native = true },
    .{ .name = "--compact-keep", .native = true },
    .{ .name = "--compact-memory", .path = true, .native = true },
    .{ .name = "--media-jobs-dir", .path = true, .native = true },
    .{ .name = "--workspace", .path = true, .native = true },
    .{ .name = "--workspace-state", .path = true, .native = true },
    .{ .name = "--slide", .kind = .store_true, .native = true },
    .{ .name = "--slide-drift-gate", .kind = .store_true, .native = true },
    .{ .name = "--slide-graph", .path = true, .native = true },
    .{ .name = "--slide-forget", .kind = .store_true, .native = true },
    .{ .name = "--drafter", .native = true },
    .{ .name = "--drafter-bits", .choices = &.{ "0", "4" }, .native = true },
    .{ .name = "--rope-yarn", .native = cuda_build },
    .{ .name = "--record", .path = true, .native = true },
    .{ .name = "--record-lens", .path = true, .native = true },
    .{ .name = "--kv-cache", .choices = &.{ "bf16", "fp8" }, .native = true },
    .{ .name = "--prompt-precision", .choices = &.{ "bf16", "int8" }, .native = true },
    .{ .name = "--mtp-drafts", .native = served("--mtp-drafts") },
    .{ .name = "--mtp-confidence", .native = served("--mtp-confidence") },
    .{ .name = "--lane-kernels", .choices = &.{ "auto", "on", "off" } },
    .{ .name = "--prompt-cache-gib", .native = true },
    .{ .name = "--prompt-cache-disk", .path = true, .native = true },
    .{ .name = "--prompt-cache-over-cap", .kind = .store_true, .native = true },
    .{ .name = "--checkpoint-slots", .native = served("--checkpoint-slots") },
    .{ .name = "--spill-gib", .native = served("--spill-gib") },
    .{ .name = "--snapshot-dir", .native = true, .native_values = &.{"none"} },
    .{ .name = "--max-snapshots", .native = true, .native_values = &.{"0"} },
    .{ .name = "--parallel", .native = true },
    .{ .name = "--decode-share", .native = true },
    .{ .name = "--prefill-pass" },
    .{ .name = "--pass-cache-gib" },
    .{ .name = "--mlx-cache-gib" },
    .{ .name = "--ssd-experts", .native = builtin.os.tag == .macos },
    .{ .name = "--ple-on-ssd", .kind = .store_true, .native = builtin.os.tag == .macos },
    .{ .name = "--fsr-route-trace", .path = true, .native = builtin.os.tag == .macos or builtin.os.tag == .linux },
    .{ .name = "--no-update-check", .kind = .store_true, .native = true },
    .{ .name = "--backend", .choices = &.{ "auto", "mlx", "cuda", "rocm", "vulkan", "cpu" }, .native = true, .native_values = backend_values },
    .{ .name = "--tp", .native = served("--tp") }, // 1 to 64; each family admits its own worlds
    .{ .name = "--pp", .native = served("--tp") }, // 1 until pipeline stages serve (#2005)
    .{ .name = "--rank", .native = served("--tp") },
    .{ .name = "--master", .native = served("--tp") },
    .{ .name = "--master-port", .native = served("--tp") },
    // the GPU engine's policy switches as key=value pairs, repeatable
    .{ .name = "--policy", .kind = .append, .native = served("--policy") },
    .{ .name = "--kv-dtype", .choices = &.{ "bf16", "int8", "int4" } },
    .{ .name = "--prefill-fp8", .kind = .store_true },
    .{ .name = "--no-prefill-fp8", .kind = .store_true },
    .{ .name = "--precision", .choices = &.{ "checkpoint", "full" }, .native = cuda_build },
    .{ .name = "--embedding-residency", .choices = &.{ "auto", "device", "host" }, .native = served("--embedding-residency") },
    // the CUDA CLI's own: the GPU ordinal, and whole prompt chunks a call runs as staggered segments
    .{ .name = "--device", .native = cuda_build },
    .{ .name = "--segments", .native = cuda_build },
    .{ .name = "--loops", .native = cuda_build or builtin.os.tag == .macos }, // a looped model's recurrent passes (1 to 4)
    .{ .name = "--loop-adapter", .path = true, .native = cuda_build }, // a Looped overlay (ckpt .safetensors): Flash Next's, or Qwen3.8-27B's with --loops
    .{ .name = "--loop-passes", .native = cuda_build }, // its passes over the core (default 2; 1: the stock model)
    .{ .name = "--loop-cd-ref", .native = cuda_build }, // its LoopCD reference: prev (m_{T-2}, default) or first (m_0)
    .{ .name = "--loop-cd-omega", .native = cuda_build }, // its LoopCD-Hidden weight after the last pass (default: the sidecar's)
    // the native server's own: shared prompt states (a harness) kept on disk for later sessions and servers
    .{ .name = "--learn", .kind = .store_true, .native = true },
    .{ .name = "--learn-dir", .path = true, .native = true },
    .{ .name = "--learn-gib", .native = true },
    .{ .name = "--learn-min-free-gib", .native = true },
    .{ .name = "--learn-conversations", .kind = .store_true, .native = true },
    .{ .name = "--handover", .kind = .store_true, .native = true },
    .{ .name = "--learn-daily-gib", .native = true },
    .{ .name = "--learn-reclaim-others", .kind = .store_true, .native = true },
    .{ .name = "--spill-max-age", .native = true },
    // the native server's own: drafts copied from a record of the token ids earlier requests read and wrote
    .{ .name = "--recall", .kind = .store_true, .native = true },
    .{ .name = "--recall-dir", .path = true, .native = true },
    .{ .name = "--recall-gib", .native = true },
    .{ .name = "--recall-read-only", .kind = .store_true, .native = true },
    // the native server's own: Cortheon's reasoning program and server-run web research for every chat request
    .{ .name = "--cortheon", .kind = .store_true, .native = true },
    .{ .name = "--execution-witness", .kind = .store_true, .native = true }, // GET /v1/execution/witness (witness.zig)
    // keeps and exposes no request content (confidential.zig)
    .{ .name = "--confidential", .kind = .store_true, .native = true },
    // per-request memory-only prompt keeps, bounded by seconds and wiped on every drop (#6460)
    .{ .name = "--confidential-keep-seconds", .native = true },
    .{ .name = "--myelin", .kind = .store_true, .native = builtin.os.tag == .macos },
    .{ .name = "--myelin-cache-dir", .path = true, .native = builtin.os.tag == .macos },
    .{ .name = "--myelin-no-cache", .kind = .store_true, .native = builtin.os.tag == .macos },
    .{ .name = "--myelin-day0", .kind = .store_true, .native = builtin.os.tag == .macos },
    .{ .name = "--forge-execute", .kind = .store_true, .native = true },
    .{ .name = "--forge-cpu-reference", .kind = .store_true, .native = true },
    .{ .name = "--swarm-stage", .native = true },
    .{ .name = "--swarm-final-stage", .kind = .store_true, .native = true },
    .{ .name = "--swarm-layer-start", .native = true },
    .{ .name = "--swarm-layer-end", .native = true },
    .{ .name = "--swarm-circuit-ttl-ms", .native = true },
} ++ @import("cli_gpu_flags.zig").flags ++ @import("cli_remote.zig").flags(Flag, served("--mcdma-produce"));

/// The variables this binary honours as the Python engine does, then the CUDA build's or the Metal build's.
pub const env = [_][]const u8{ "TENSORFOLD_API_KEY", "TENSORFOLD_NO_LIVE", "TENSORFOLD_SEED_SALT", "TENSORFOLD_REQUEST_LOG", "TENSORFOLD_REQUEST_LOG_REPLIES", "TENSORFOLD_REQUEST_JOURNAL", "TENSORFOLD_TOOL_ID_KEY_FILE", "TENSORFOLD_PHASE_METRICS", "TENSORFOLD_LIBPDFIUM", "TENSORFOLD_MAX_PDF_PAGES", "TENSORFOLD_DEVICE_CHECK", @import("resource_limits").switch_name, "HF_HOME", "HF_HUB_CACHE", "BRAVE_SEARCH_API_KEY", "TENSORFOLD_PARALLEL", "TENSORFOLD_VIDEO_TOKENS", "TF_QWEN_MLP_SEG", "TF_QWEN_PROMPT_SPLITK", "TF_QWEN_MERGE_WIDE", "TF_QWEN_PROMPT_SPLITK_VERIFY", "TF_QWEN_PROMPT_COOP", "TF_QWEN_INT8_TILES", "TF_QWEN_LAZY_SAVE", "TF_QWEN_LAZY_SAVE_VERIFY", "TF_QWEN_STARTS_MERGE", "TF_LOAD_PREFETCH", "TENSORFOLD_PREFILL_SHARE", "TENSORFOLD_PREFILL_BUDGET", "TENSORFOLD_PREFILL_BETWEEN", "TENSORFOLD_PREFILL_POLICY", "TENSORFOLD_PREFILL_TOKENS", "TENSORFOLD_PREFIX_WAIT_MS", "TENSORFOLD_PRIORITY_AGE_MS", "TENSORFOLD_PRESSURE_CACHE_PERCENT", "TENSORFOLD_RESTORE_PREFETCH", "TENSORFOLD_RESTORE_PREFETCH_GIB", "TENSORFOLD_RESTORE_PREFETCH_MS", "TENSORFOLD_PULL_CONNECT_SECONDS", "TENSORFOLD_PULL_STALL_SECONDS", "TENSORFOLD_ROWS_SECOND_SIGHT", "TENSORFOLD_LEARN_RECLAIM_OTHERS", "TENSORFOLD_ROWS_RAM_CACHE_FLOOR_MIB", "TF_IMPRINT_MIN_TOKENS", "TF_IMPRINT_MIN_NEW_TOKENS", "TF_IMPRINT_MIN_TURNS", "TF_CACHE_EVICT", "TF_PROMPT_MESSAGE_STARTS_HEAD", "TF_CACHE_WHY", "TF_CONTEXT_LENGTH_HTTP", "TF_SHARED_PRICE_LOG", "TF_STARTUP_RECEIPT", "TF_QWEN_PDL", "TF_QWEN_DECODE_W2", "TENSORFOLD_LOG_TIME", "TENSORFOLD_TOOL_GRAMMAR", "TF_DSV41_TOOL_GRAMMAR", "TF_GLM_WORLD", "TF_GLM_CLEAR_THINKING", "TF_DSV41_SCHEMA_PROMPT", "TF_SLIDE_TAKE_OUT_CHECK", "TF_RANK_SECRET_FILE", "TF_LOOP_ADAPTER", "TF_HC_CASCADE_ADAPTER", "TF_HC_CASCADE_PHASE_GATED", "TF_EXPLAIN", "TF_CANONICAL_ROPE", "TF_EDIT_CACHE", "TF_SUFFIX_VOTE", "TF_INDEXED_SUFFIX", "TF_ADAPTIVE_DEPTH", "TF_X3_COPY_CAP", "TENSORFOLD_SWITCH_DRAIN_TIMEOUT_S", "TF_VULKAN_BF16_ADD_FIX", "TF_VULKAN_FINITE_LOGITS_SG", "TF_VULKAN_GDN_SPLIT_SG", "TF_VULKAN_NORM_SUBGROUP", "TF_VULKAN_PLE_SHUFFLE", "TF_QWEN4_DFLASH_SHARED_2", "TF_QWEN4_PREFILL_INVARIANT", "TF_QWEN4_SSD_SPARSE_STATE", "TF_QWEN4_FAST_PROJ", "TF_QWEN4_FUSED_ARGMAX", "TF_QWEN4_LAZY_MAPS", "TF_RECALL_MIN_MATCH", "TF_RECALL_SHORT_MAX", "TF_Q4_ROWPAR_QKN", "TF_VULKAN_ARGREDUCE_SG", "TF_GLM_MIXED_NAX", "TF_VERIFY_SINK_AUDIT" } ++
    (if (cuda_build) [_][]const u8{ "TF_FLASHNEXT_MESSAGE_STARTS", "TF_CUDA_DEVICE", "TF_CUDA_SEGMENTS", "TENSORFOLD_CUDA_KERNELS", "TENSORFOLD_MEMORY_RESERVE_GIB", "TENSORFOLD_CUDA_MEMORY_LIMIT_GB", "TENSORFOLD_P2P_DIAGNOSTICS", "TENSORFOLD_P2P_PROBE", "TF_QWEN4_PROFILE", "TF_X_DECODE_FEEDBACK" } else [_][]const u8{}) ++
    (if (builtin.os.tag == .macos) [_][]const u8{ "TF_Q27_PROFILE", "TF_QWEN4_PROFILE", "TF_QWEN4_METAL_PROJECTION" } else [_][]const u8{});
pub const Args = @import("cli_args.zig").Args;

/// A usage error's message (argparse's ``error:`` line); the caller exits 2.
pub const Usage = struct { message: []const u8 = "" };
pub fn find(name: []const u8) ?Flag {
    for (flags) |f| if (std.mem.eql(u8, f.name, name)) return f;
    return null;
}

pub fn fail(u: *Usage, a: Allocator, comptime fmt: []const u8, args: anytype) error{ Usage, OutOfMemory } {
    u.message = try std.fmt.allocPrint(a, fmt, args);
    return error.Usage;
}

/// ``serve`` arguments as the switch passes them: the model and full flag names.
pub fn parse(a: Allocator, argv: []const []const u8, u: *Usage) error{ Usage, OutOfMemory }!Args {
    var out: Args = .{};
    var repeated: Repeated = .{};
    var disk_named = false;
    var disk_legacy: ?[]const u8 = null;
    var model: ?[]const u8 = null;
    var tcp_flag: ?[]const u8 = null;
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const token = argv[i];
        if (!std.mem.startsWith(u8, token, "--")) {
            if (model != null) return fail(u, a, "unrecognized arguments: {s}", .{token});
            model = token;
            continue;
        }
        const eq = std.mem.indexOfScalar(u8, token, '=');
        const name = token[0 .. eq orelse token.len];
        const flag = find(name) orelse return fail(u, a, "unrecognized arguments: {s}", .{token});
        var value: ?[]const u8 = null;
        if (flag.kind != .store_true) {
            if (eq) |e| value = token[e + 1 ..] else {
                i += 1;
                if (i >= argv.len) return fail(u, a, "argument {s}: expected one argument", .{name});
                // a directory and a switch target never take a flag standing in for them: it is a missing value
                const guarded = std.mem.eql(u8, name, "--prompt-cache-disk") or std.mem.eql(u8, name, "--allow-switch");
                if (guarded and std.mem.startsWith(u8, argv[i], "--"))
                    return fail(u, a, "argument {s}: expected one argument", .{name});
                value = argv[i];
            }
        } else if (eq != null) return fail(u, a, "argument {s}: ignored explicit argument '{s}'", .{ name, token[eq.? + 1 ..] });
        if (std.mem.eql(u8, name, "--config")) return fail(u, a, "argument --config: serve reads it before its other flags; it cannot appear here", .{});
        if (std.mem.eql(u8, name, "--prompt-cache-disk")) {
            if (disk_legacy) |old| return fail(u, a, "argument {s}: not allowed with {s}", .{ name, old });
            disk_named = true;
        } else if (std.mem.eql(u8, name, "--learn-dir") or std.mem.eql(u8, name, "--learn-conversations")) {
            if (disk_named) return fail(u, a, "argument {s}: not allowed with --prompt-cache-disk", .{name});
            disk_legacy = name;
        }
        if (std.mem.eql(u8, name, "--host") or std.mem.eql(u8, name, "--port")) tcp_flag = name;
        try one(a, &out, &repeated, flag, value, u);
    }
    if (out.unix_socket != null) if (builtin.os.tag == .windows) return fail(u, a, "argument --unix-socket: not served on Windows", .{}) else if (tcp_flag) |t| return fail(u, a, "argument --unix-socket: not allowed with {s}", .{t});
    try @import("listen_fd.zig").check(u, a, out, &repeated, tcp_flag);
    if (out.confidential and builtin.os.tag == .windows) return fail(u, a, "argument --confidential: not served on Windows", .{});
    if (out.confidential_keep_seconds < 0 or out.confidential_keep_seconds > std.math.maxInt(u32))
        return fail(u, a, "argument --confidential-keep-seconds: a whole count of seconds from 0 to {d}", .{std.math.maxInt(u32)});
    if (out.confidential_keep_seconds > 0 and !out.confidential) return fail(u, a, "argument --confidential-keep-seconds: only with --confidential", .{});
    out.model = model orelse return fail(u, a, "the following arguments are required: model", .{});
    if ((out.cfg.batched or out.cfg.force_guided) and out.cfg.options() == null) return fail(u, a, "--cfg-batched and --cfg-force-guided need --cfg-gamma or --cfg-allow-request-gamma", .{});
    try ranks(u, a, out);
    out.silence.validate() catch |err| return fail(u, a, "invalid silence guard configuration: {s}", .{@errorName(err)});
    out.redraw.validate(out.silence) catch |err| return fail(u, a, "invalid redraw configuration: {s}", .{@errorName(err)});
    if (out.vision_urls and !out.vision) return fail(u, a, "--vision-urls needs --vision", .{});
    if (out.vision_pdf and !out.vision) return fail(u, a, "--vision-pdf needs --vision", .{});
    if (out.vision_image_share != .request and !out.vision) return fail(u, a, "--vision-image-share needs --vision", .{});
    if (out.handover and out.remote_prefill.url != null) return fail(u, a, "--handover with --prefill-from is not supported yet", .{});
    if (out.vision_image_cache_mib > 0 and !out.vision) return fail(u, a, "--vision-image-cache-mib needs --vision", .{});
    try @import("vision_limits_cli.zig").requireVision(u, a, out);
    if (out.handover and !out.learn_conversations) return fail(u, a, "--handover needs --prompt-cache-disk DIR (or --learn-conversations)", .{});
    try @import("cli_late.zig").check(a, out, &repeated, u);
    if (out.stall_exit and out.stall_ns == 0) return fail(u, a, "--stall-exit needs --stall-seconds greater than 0", .{});
    out.alias = repeated.alias.items;
    out.name_priority = repeated.priorities.items;
    out.api_key = repeated.keys.items;
    out.allowed_host = repeated.hosts.items;
    out.allowed_origin = repeated.origins.items;
    out.cors_origin = repeated.cors.items;
    out.allow_switch = repeated.switches.items;
    if (out.slide_drift_gate and !out.slide) return fail(u, a, "--slide-drift-gate needs --slide", .{});
    if (out.forge_cpu_reference and !out.forge_execute) return fail(u, a, "--forge-cpu-reference needs --forge-execute", .{});
    if (out.swarm_final_stage and out.swarm_stage == null) return fail(u, a, "--swarm-final-stage needs --swarm-stage", .{});
    if (out.swarm_layer_range_set and out.swarm_stage == null) return fail(u, a, "--swarm-layer-start and --swarm-layer-end need --swarm-stage", .{});
    if (out.swarm_circuit_ttl_set and out.swarm_stage == null) return fail(u, a, "--swarm-circuit-ttl-ms needs --swarm-stage", .{});
    if (out.swarm_stage != null and out.swarm_layer_end < out.swarm_layer_start) return fail(u, a, "--swarm-layer-end must be >= --swarm-layer-start", .{});
    // a prefill variable the lane host would misread, refused here; --confidential names it later, never its value
    var env_buf: [192]u8 = undefined;
    if (!out.confidential) if (api.prefill_env.problem(&env_buf)) |why| return fail(u, a, "{s}", .{why});
    if ((out.workspace == null) != (out.workspace_state == null)) return fail(u, a, "--workspace and --workspace-state must be given together", .{});
    try spillWith(u, a, out);
    if (try glp_startup.read(a, &out.glp)) |why| return fail(u, a, "{s}", .{why});
    return out;
}

/// One flag's own checks and its effect on `out`; a config file's entry is checked with it before the merge.
pub fn one(a: Allocator, out: *Args, repeated: *Repeated, flag: Flag, value: ?[]const u8, u: *Usage) error{ Usage, OutOfMemory }!void {
    // --profile names its own refusals (apply); other flags keep the table's generic invalid-choice line
    if (value) |v| if (flag.choices.len > 0 and !std.mem.eql(u8, flag.name, "--profile")) for (flag.choices) |c| {
        if (std.mem.eql(u8, c, v)) break;
    } else return fail(u, a, "argument {s}: invalid choice: '{s}'", .{ flag.name, v });
    if (!flag.native) return fail(u, a, "{s} is not served by the native engine yet; the Python engine 0.6.6 serves it: python -m pip install git+https://github.com/ashhart/TensorFold.git@v0.6.6", .{flag.name});
    if (value) |v| if (std.mem.eql(u8, flag.name, "--backend") and std.mem.eql(u8, v, "cpu") and !served("--backend=cpu")) return fail(u, a, "--backend cpu is served by the CPU engine's own build: zig build native-cpu puts its tensorfold-native in zig-out/native-cpu/bin", .{});
    if (flag.native_values) |allowed| if (value) |v| for (allowed) |x| {
        if (std.mem.eql(u8, x, v)) break;
    } else return fail(u, a, "{s} {s} is not served by the native engine; the Python engine 0.6.6 serves it: python -m pip install git+https://github.com/ashhart/TensorFold.git@v0.6.6", .{ flag.name, v });
    try apply(a, out, flag.name, value, u, repeated);
}

/// --spill-gib writes to the conversation store: beside --learn's shared prefixes only with --learn-conversations.
fn spillWith(u: *Usage, a: Allocator, out: Args) error{ Usage, OutOfMemory }!void {
    if (spills(out) and out.learn and !out.learn_conversations) return fail(u, a, "--spill-gib writes evicted states to the conversation store, which --learn's shared prefixes do not use: use --prompt-cache-disk DIR without --learn-dir, add --learn-conversations, or serve without --learn", .{});
}

pub fn savedConversations(args: Args) bool {
    return (args.learn and args.learn_conversations) or spills(args);
}

fn spills(args: Args) bool {
    return (args.spill_gib orelse 0) > 0;
}
pub fn int(u: *Usage, a: Allocator, name: []const u8, v: []const u8) error{ Usage, OutOfMemory }!i64 {
    return std.fmt.parseInt(i64, std.mem.trim(u8, v, " "), 10) catch fail(u, a, "argument {s}: invalid int value: '{s}'", .{ name, v });
}
pub fn float(u: *Usage, a: Allocator, name: []const u8, v: []const u8) error{ Usage, OutOfMemory }!f64 {
    return @import("fields.zig").pyFloat(v) orelse fail(u, a, "argument {s}: invalid float value: '{s}'", .{ name, v });
}

/// A finite GiB count from 0 (off) to below 2^34, whose bytes fit a u64.
pub fn gib(u: *Usage, a: Allocator, name: []const u8, v: []const u8) error{ Usage, OutOfMemory }!f64 {
    const g = try float(u, a, name, v);
    if (!std.math.isFinite(g) or g < 0 or g >= 1 << 34) return fail(u, a, "argument {s}: expected GiB from 0 (off) to below 2^34: '{s}'", .{ name, v });
    return g;
}

pub const Repeated = struct { alias: std.ArrayList([]const u8) = .empty, priorities: std.ArrayList([]const u8) = .empty, keys: std.ArrayList([]const u8) = .empty, hosts: std.ArrayList([]const u8) = .empty, origins: std.ArrayList([]const u8) = .empty, cors: std.ArrayList([]const u8) = .empty, switches: std.ArrayList([]const u8) = .empty };

fn apply(a: Allocator, out: *Args, name: []const u8, value: ?[]const u8, u: *Usage, repeated: *Repeated) error{ Usage, OutOfMemory }!void {
    const v = value orelse "";
    const is = struct {
        fn f(x: []const u8, y: []const u8) bool {
            return std.mem.eql(u8, x, y);
        }
    }.f;
    if (is(name, "--video-store-mib")) {
        const n = try int(u, a, name, v);
        if (n < 1 or n > (1 << 20)) return fail(u, a, "argument --video-store-mib: expected 1 to 1048576 MiB: '{s}'", .{v});
        out.video_store_mib = @intCast(n);
        return;
    }
    if (is(name, "--video-ttl-seconds")) {
        const n = try int(u, a, name, v);
        if (n < 1 or n > 365 * 24 * 60 * 60) return fail(u, a, "argument --video-ttl-seconds: expected 1 to 31536000 seconds: '{s}'", .{v});
        out.video_ttl_seconds = @intCast(n);
        return;
    }
    if (is(name, "--video-max-jobs")) {
        const n = try int(u, a, name, v);
        if (n < 1 or n > 4096) return fail(u, a, "argument --video-max-jobs: expected 1 to 4096 jobs: '{s}'", .{v});
        out.video_max_jobs = @intCast(n);
        return;
    }
    if (is(name, "--video-queue-depth")) {
        const n = try int(u, a, name, v);
        if (n < 1 or n > 256) return fail(u, a, "argument --video-queue-depth: expected 1 to 256 jobs: '{s}'", .{v});
        out.video_queue_depth = @intCast(n);
        return;
    }
    if (is(name, "--silence-floor-dbfs") or is(name, "--silence-seconds")) {
        const level = try float(u, a, name, v);
        if (is(name, "--silence-floor-dbfs")) out.silence.floor_dbfs = level else out.silence.seconds = level;
        return;
    }
    if (is(name, "--silence-mid-s") or is(name, "--silence-mid-min-voiced-s")) {
        const seconds = try float(u, a, name, v);
        if (is(name, "--silence-mid-s")) out.silence.mid_seconds = seconds else out.silence.mid_min_voiced_s = seconds;
        return;
    }
    if (is(name, "--allowed-controls")) {
        out.allowed_controls = @import("drama_allow.zig").parse(v) catch
            return fail(u, a, "argument --allowed-controls: expected comma-separated UTF-8 names without square brackets: '{s}'", .{v});
        return;
    }
    if (is(name, "--allowed-host")) {
        if (!@import("request_guard.zig").validHost(v)) return fail(u, a, "argument --allowed-host: expected a hostname or bracketed IP without a port: '{s}'", .{v});
        return repeated.hosts.append(a, v);
    }
    if (is(name, "--allowed-origin") or is(name, "--cors-origin")) {
        if (!@import("request_guard.zig").validOrigin(v)) return fail(u, a, "argument {s}: expected http(s)://HOST[:PORT] with no path or userinfo: '{s}'", .{ name, v });
        return if (is(name, "--cors-origin")) repeated.cors.append(a, v) else repeated.origins.append(a, v);
    }
    if (try cudaFlag(a, out, name, v, u) or try gpuFlag(a, out, name, v, u)) return;
    if (try @import("cli_recall.zig").flag(a, out, name, v, u)) return;
    if (@import("voice_cli.zig").apply(&out.voice, name)) return;
    if (@import("speech_cli.zig").apply(&out.speech, name)) return;
    if (try @import("cli_remote.zig").flag(a, &out.remote_prefill, name, v, u)) return;
    if (out.cfg.set(name, v) catch return fail(u, a, "--cfg-gamma must be 0 (off) or 1 (unguided) through 5", .{})) return;
    if (@import("cli_fsr.zig").apply(out, name, v) catch |err| return fail(u, a, "argument {s}: {s}", .{ name, @errorName(err) })) return;
    if (@import("voice_cli.zig").value(out, name, v) catch return fail(u, a, "invalid --default-voice: {s}", .{v})) return;
    if (@import("zonos_steer.zig").flag(out, name, v) or @import("auto_fit_cli.zig").apply(out, name) or try @import("hc_cascade_cli.zig").apply(a, out, name, v, u)) return;
    if (is(name, "--chat-template")) {
        out.chat_template = v;
        return;
    }
    if (is(name, "--profile")) {
        if (is(v, "fast-exact")) return fail(u, a, "argument --profile: fast-exact is not yet qualified: it needs solo, concurrent 1/2/4/8 and resumed runs equal to stable, and a measurement where no served cell for its family gets slower", .{});
        if (is(v, "fast")) return fail(u, a, "argument --profile: fast is not planned: a speed mode that changes output tokens is not shipped, so the arithmetic class has no profile to join", .{});
        out.profile = std.meta.stringToEnum(api.profile.Profile, v) orelse return fail(u, a, "argument --profile: unknown profile '{s}': stable is the only served profile", .{v});
        return;
    }
    if (is(name, "--max-frames")) {
        const n = try int(u, a, name, v);
        if (n < 1 or n > 8190) return fail(u, a, "argument --max-frames: expected 1 through 8190: '{s}'", .{v});
        out.max_frames = @intCast(n);
        return;
    }
    if (try @import("admission_cli.zig").apply(a, &out.admission, name, v, u)) return;
    if (try @import("connection_cli.zig").apply(a, &out.connections, name, v, u)) return;
    if (try @import("vision_limits_cli.zig").apply(a, &out.vision_limits, name, v, u)) return;
    if (is(name, "--workspace") or is(name, "--workspace-state")) {
        if (is(name, "--workspace")) out.workspace = v else out.workspace_state = v;
        return;
    }
    if (is(name, "--silence-onset-s")) out.silence.onset_seconds = try float(u, a, name, v) else if (is(name, "--silence-onset-voiced-s")) out.silence.onset_voiced_seconds = try float(u, a, name, v) else if (is(name, "--host")) out.host = v else if (is(name, "--port")) {
        const p = try int(u, a, name, v);
        if (p < 0 or p > 65535) return fail(u, a, "argument --port: invalid port: '{s}'", .{v});
        out.port = @intCast(p);
    } else if (is(name, "--check-request")) out.check_request = v else if (is(name, "--unix-socket")) out.unix_socket = v else if (is(name, "--listen-fd")) out.listen_fd = try int(u, a, name, v) else if (is(name, "--name")) out.name = v else if (is(name, "--alias")) try repeated.alias.append(a, v) else if (is(name, "--name-priority")) try repeated.priorities.append(a, v) else if (is(name, "--api-key")) try repeated.keys.append(a, v) else if (is(name, "--api-key-file")) out.api_key_file = v else if (is(name, "--require-api-key")) out.require_api_key = true else if (is(name, "--metrics-open")) out.metrics_open = true else if (is(name, "--dashboard")) out.dashboard = true else if (is(name, "--stall-exit")) out.stall_exit = true else if (is(name, "--stall-seconds")) out.stall_ns = stallTimeoutNs(v) catch return fail(u, a, "argument --stall-seconds: expected whole seconds from 0 (off) without overflow: '{s}'", .{v}) else if (is(name, "--log-json")) out.log_json = true else if (is(name, "--context")) out.context = try int(u, a, name, v) else if (is(name, "--speed-up")) out.speed_up = v else if (is(name, "--prompt-cache-gib")) out.prompt_cache_gib = try gib(u, a, name, v) else if (is(name, "--prompt-cache-over-cap")) out.prompt_cache_over_cap = true else if (is(name, "--learn")) out.learn = true else if (is(name, "--learn-dir")) {
        out.learn = true;
        out.learn_dir = v;
    } else if (is(name, "--prompt-cache-disk")) {
        if (v.len == 0) return fail(u, a, "argument --prompt-cache-disk: directory must not be empty", .{});
        out.learn = true;
        out.learn_conversations = true;
        out.learn_dir = v;
    } else if (is(name, "--learn-min-free-gib")) {
        out.learn_min_free_gib = try gib(u, a, name, v);
    } else if (is(name, "--learn-gib")) {
        out.learn = true;
        out.learn_gib = try gib(u, a, name, v);
    } else if (is(name, "--learn-conversations")) {
        out.learn = true;
        out.learn_conversations = true;
    } else if (is(name, "--handover")) out.handover = true else if (is(name, "--learn-daily-gib")) {
        out.learn_daily_gib = try gib(u, a, name, v);
    } else if (is(name, "--learn-reclaim-others")) {
        out.learn_reclaim_others = true;
    } else if (is(name, "--spill-max-age")) {
        const days = try float(u, a, name, v);
        if (!(days >= 0 and days <= 3650)) return fail(u, a, "argument --spill-max-age: expected days from 0 (no limit) to 3650: '{s}'", .{v});
        out.spill_max_age_days = days;
    } else if (is(name, "--decode-share")) {
        out.decode_share = try float(u, a, name, v);
        if (!(out.decode_share.? >= 0 and out.decode_share.? < 1)) return fail(u, a, "argument --decode-share: expected a share from 0 to under 1: '{s}'", .{v});
    } else if (is(name, "--variant")) out.variant = v else if (is(name, "--prompt-seed")) out.prompt_seed = true else if (is(name, "--cache-salt-per-key")) out.cache_salt_per_key = true else if (is(name, "--max-tokens")) out.max_tokens = try int(u, a, name, v) else if (is(name, "--clamp-max-tokens")) out.clamp_max_tokens = true else if (is(name, "--temperature")) out.temperature = try float(u, a, name, v) else if (is(name, "--top-p")) out.top_p = try float(u, a, name, v) else if (is(name, "--top-k")) out.top_k = try int(u, a, name, v) else if (is(name, "--min-p")) out.min_p = try float(u, a, name, v) else if (is(name, "--instruct-sampling")) out.instruct_sampling = if (try @import("family_sampling.zig").pairsProblem(a, v)) |why| return fail(u, a, "argument {s}: {s}: '{s}'", .{ name, why, v }) else v else if (is(name, "--thinking")) out.thinking = true else if (is(name, "--no-thinking")) out.thinking = false else if (is(name, "--reasoning-effort")) out.reasoning_effort = v else if (is(name, "--thinking-budget")) out.thinking_budget = try int(u, a, name, v) else if (is(name, "--thinking-reserve")) out.thinking_reserve = try int(u, a, name, v) else if (is(name, "--loop-guard")) out.loop_guard = true else if (is(name, "--loop-guard-stop")) out.loop_guard_stop = true else if (is(name, "--tool-think-close")) out.tool_think_close = true else if (is(name, "--responses-strict")) out.responses_strict = true else if (is(name, "--execution-witness")) out.execution_witness = true else if (is(name, "--confidential")) out.confidential = true else if (is(name, "--confidential-keep-seconds")) out.confidential_keep_seconds = try int(u, a, name, v) else if (is(name, "--drafter")) out.drafter = v else if (is(name, "--drafter-bits")) out.drafter_bits = @intCast(try int(u, a, name, v)) else if (is(name, "--record")) out.record = v else if (is(name, "--record-lens")) out.record_lens = v else if (is(name, "--kv-cache")) out.kv_cache = v else if (is(name, "--prompt-precision")) out.prompt_precision = v else if (is(name, "--no-drafts")) out.no_drafts = true else if (is(name, "--keep-warm")) out.keep_warm = try int(u, a, name, v) else if (is(name, "--idle-unload")) out.idle_unload = try int(u, a, name, v) else if (is(name, "--allow-switch")) {
        const target = std.mem.trim(u8, v, " \t");
        if (target.len == 0) return fail(u, a, "argument --allow-switch: expected a model name or checkpoint folder, not a blank value", .{});
        try repeated.switches.append(a, target);
    } else if (is(name, "--compact-at")) {
        out.compact_auto = std.mem.eql(u8, v, "auto"); // each occurrence replaces both fields, so the last one wins
        out.compact_fraction = null;
        if (!out.compact_auto) {
            const f = try float(u, a, name, v);
            if (!(f > 0 and f <= 1)) return fail(u, a, "argument --compact-at: expected auto or a fraction in (0, 1]: '{s}'", .{v});
            out.compact_fraction = f;
        }
    } else if (is(name, "--compact-keep")) {
        const n = try int(u, a, name, v);
        if (n < 0) return fail(u, a, "argument --compact-keep: expected a token count from 0: '{s}'", .{v});
        out.compact_keep = @intCast(n);
    } else if (is(name, "--compact-memory")) out.compact_memory = v else if (is(name, "--media-jobs-dir")) out.media_jobs_dir = v else if (is(name, "--slide-forget")) out.slide_forget = true else if (is(name, "--slide")) out.slide = true else if (is(name, "--slide-drift-gate")) out.slide_drift_gate = true else if (is(name, "--slide-graph")) out.slide_graph = v else if (is(name, "--parallel")) out.parallel, out.parallel_named = .{ if (parallel(v) != null) v else return fail(u, a, "argument --parallel: expected auto, unlimited, 0 or a whole number of streams from 1: '{s}'", .{v}), true } else if (is(name, "--backend")) out.backend = v else if (is(name, "--cortheon")) out.cortheon = true else if (is(name, "--myelin")) out.myelin = true else if (is(name, "--myelin-cache-dir")) out.myelin_cache_dir = v else if (is(name, "--myelin-no-cache")) out.myelin_no_cache = true else if (is(name, "--myelin-day0")) out.myelin_day0 = true else if (is(name, "--vision")) out.vision = true else if (is(name, "--vision-urls")) out.vision_urls = true else if (is(name, "--vision-pdf")) out.vision_pdf = true else if (is(name, "--vision-image-share")) out.vision_image_share = if (std.mem.eql(u8, v, "fixed")) .fixed else .request else if (is(name, "--vision-max-images")) {
        const n = try int(u, a, name, v);
        if (n < 1 or n > 64) return fail(u, a, "argument --vision-max-images: expected 1 to 64 images: '{s}'", .{v});
        out.vision_max_images = @intCast(n);
    } else if (is(name, "--vision-max-videos")) {
        const n = try int(u, a, name, v);
        if (n < 1 or n > 16) return fail(u, a, "argument --vision-max-videos: expected 1 to 16 videos: '{s}'", .{v});
        out.vision_max_videos = @intCast(n);
    } else if (is(name, "--vision-image-cache-mib")) {
        const n = try int(u, a, name, v);
        if (n < 0 or n > (1 << 20)) return fail(u, a, "argument --vision-image-cache-mib: expected 0 (off) to 1048576 MiB: '{s}'", .{v});
        out.vision_image_cache_mib = @intCast(n);
    } else if (is(name, "--vision-video-tokens")) {
        const n = try int(u, a, name, v);
        if (n < video_floor or n > 262144) return fail(u, a, "argument --vision-video-tokens: expected 64 to 262144 tokens: '{s}'", .{v});
        out.vision_video_tokens = @intCast(n);
        out.vision_video_tokens_set = true;
    } else if (is(name, "--vision-image-tokens")) {
        const n = try int(u, a, name, v);
        if (n < 16 or n > 262144) return fail(u, a, "argument --vision-image-tokens: expected 16 to 262144 tokens: '{s}'", .{v});
        out.vision_image_tokens = @intCast(n);
        out.vision_image_tokens_set = true;
    } else if (is(name, "--silence-redraws")) {
        out.redraw.max = std.math.cast(u8, try int(u, a, name, v)) orelse return fail(u, a, "argument --silence-redraws: expected 0 to 255 redraws: '{s}'", .{v});
    } else if (is(name, "--silence-redraw-budget-s")) {
        out.redraw.budget_s = try float(u, a, name, v);
    } else if (is(name, "--short-reply-ratio")) out.redraw.short_ratio = try float(u, a, name, v) else if (is(name, "--short-reply-chars-per-s")) out.redraw.short_chars_per_s = try float(u, a, name, v) else if (is(name, "--silence-redraw-controls")) {
        out.redraw.controls = @import("drama_allow.zig").parse(v) catch return fail(u, a, "argument --silence-redraw-controls: expected comma-separated UTF-8 names without square brackets, or an empty list: '{s}'", .{v});
    } else if (is(name, "--register-redraw-st")) out.redraw.register.st = try float(u, a, name, v) else if (is(name, "--register-redraw-high")) out.redraw.register.high = try float(u, a, name, v) else if (is(name, "--register-high-hz")) out.redraw.register.high_hz = try float(u, a, name, v) else if (is(name, "--glp")) out.glp = glp_startup.withPath(out.glp, v) else if (is(name, "--glp-alpha")) out.glp = glp_startup.withAlpha(out.glp, glp_startup.strength(v) orelse return fail(u, a, "argument --glp-alpha: expected a finite strength above 0: '{s}'", .{v})) else if (is(name, "--forge-execute")) {
        out.forge_execute = true;
    } else if (is(name, "--forge-cpu-reference")) {
        out.forge_cpu_reference = true;
    } else if (is(name, "--swarm-stage")) {
        const n = try int(u, a, name, v);
        if (n < 0 or n > 65_534) return fail(u, a, "argument --swarm-stage: expected 0 to 65534: '{s}'", .{v});
        out.swarm_stage = @intCast(n);
    } else if (is(name, "--swarm-final-stage")) {
        out.swarm_final_stage = true;
    } else if (is(name, "--swarm-layer-start")) {
        const n = try int(u, a, name, v);
        if (n < 0 or n > 4096) return fail(u, a, "argument --swarm-layer-start: expected 0 to 4096: '{s}'", .{v});
        out.swarm_layer_start = @intCast(n);
        out.swarm_layer_range_set = true;
    } else if (is(name, "--swarm-layer-end")) {
        const n = try int(u, a, name, v);
        if (n < 0 or n > 4096) return fail(u, a, "argument --swarm-layer-end: expected 0 to 4096: '{s}'", .{v});
        out.swarm_layer_end = @intCast(n);
        out.swarm_layer_range_set = true;
    } else if (is(name, "--swarm-circuit-ttl-ms")) {
        const n = try int(u, a, name, v);
        if (n < 100 or n > 3_600_000) return fail(u, a, "argument --swarm-circuit-ttl-ms: expected 100 to 3600000 ms: '{s}'", .{v});
        out.swarm_circuit_ttl_ms = @intCast(n);
        out.swarm_circuit_ttl_set = true;
    }
}

pub const parallel = @import("cli_parallel.zig").parallel;
pub const parallelFixed = @import("cli_parallel.zig").parallelFixed;

/// What a server asks of its engine, from its flags.
pub fn request(a: Allocator, dir: []const u8, model_type: []const u8, args: Args) !api.Open {
    const reclaim = try @import("sys").environment.read(bool, "TENSORFOLD_LEARN_RECLAIM_OTHERS", false);
    return @import("hc_cascade_cli.zig").withCascade(args, try @import("drama_cfg.zig").withGuidance(args.cfg, .{
        .dir = dir,
        .model_type = model_type,
        .context = args.context,
        .max_frames = args.max_frames,
        .decoders = args.zonos.decoders,
        .silence = args.silence,
        .lanes = @import("cli_parallel.zig").parallel(args.parallel) orelse 8,
        .lanes_fixed = @import("cli_parallel.zig").parallelFixed(args.parallel),
        .drafts = !args.no_drafts,
        .drafter = args.drafter,
        .drafter_name = args.drafter_name orelse args.drafter,
        .drafter_bits = args.drafter_bits,
        .glp = try glp_startup.engine(a, dir, model_type, args.backend, args.glp),
        .rope_yarn = args.rope_yarn,
        .record = args.record,
        .record_lens = args.record_lens,
        .variant = args.variant,
        .kv8 = std.mem.eql(u8, args.kv_cache, "fp8"),
        .prompt_int8 = std.mem.eql(u8, args.prompt_precision, "int8"),
        .speed_up = args.speed_up,
        .prompt_cache_gib = if (args.confidential) (if (args.confidential_keep_seconds > 0) null else 0) else args.prompt_cache_gib,
        .confidential_keep_seconds = @intCast(@max(args.confidential_keep_seconds, 0)),
        .prompt_cache_over_cap = args.prompt_cache_over_cap,
        .ssd_experts_gib = args.ssd_experts_gib,
        .ple_on_ssd = args.ple_on_ssd,
        .fsr_trace = args.fsr_trace,
        .remote_prefill = args.remote_prefill,
        .learn = if (args.learn) args.learn_dir orelse try api.prompt_imprint.defaultRoot(a) else if (spills(args)) try api.prompt_cache.rows.spillRoot(a) else null,
        .learn_gib = if (spills(args)) @min(args.spill_gib.?, if (args.learn) args.learn_gib else std.math.inf(f64)) else args.learn_gib,
        .learn_min_free_gib = args.learn_min_free_gib,
        .learn_conversations = savedConversations(args),
        .learn_daily_gib = args.learn_daily_gib,
        .learn_reclaim_others = args.learn_reclaim_others or reclaim,
        .learn_max_age_s = if (args.spill_max_age_days == 0) 0 else @max(1, @as(u64, @intFromFloat(@round(args.spill_max_age_days * 86400)))),
        .spill = if (!spills(args)) .off else if (args.learn) .finish else .evicted,
        .slide = args.slide,
        .slide_forget = args.slide and args.slide_forget,
        .recall = args.recall,
        .device = args.device,
        .segments = args.segments,
        .loops = args.loops,
        .loop_adapter = args.loop_adapter orelse try @import("sys").environment.path("TF_LOOP_ADAPTER", @import("sys").environment.rawText("TF_LOOP_ADAPTER")), // nothing in a model folder names it
        .loop_passes = args.loop_passes,
        .loop_cd_omega = args.loop_cd_omega,
        .loop_cd_ref_first = args.loop_cd_ref_first,
        .precision = args.precision,
        .embedding_residency = args.embedding_residency,
        .mtp_drafts = args.mtp_drafts,
        .mtp_confidence = args.mtp_confidence,
        .decode_share = args.decode_share,
        .keep = if (args.confidential) null else args.checkpoint_slots,
        .tp = args.tp,
        .execution_witness = args.execution_witness,
        .rank = args.rank,
        .given = .{ .tp = args.tp_given, .rank = args.rank_given },
        .master = args.master,
        .master_port = args.master_port,
        .policy = args.policy,
        .vision = if (args.vision) .{ .image_tokens = args.vision_image_tokens, .image_tokens_set = args.vision_image_tokens_set, .max_images = args.vision_max_images, .max_videos = args.vision_max_videos, .video_tokens = args.vision_video_tokens, .image_share = args.vision_image_share } else null,
        .myelin = args.myelin,
        .myelin_cache_dir = args.myelin_cache_dir,
        .myelin_no_cache = args.myelin_no_cache,
        .myelin_day0 = args.myelin_day0,
    }));
}
/// --vision-video-tokens' floor: the fewest visual tokens a request's videos may share.
pub const video_floor: u32 = 64;

/// The video tokens a serve takes: the flag when given or a video library loads, else the floor (no rows for videos).
pub fn videoTokens(args: Args, library: bool) u32 {
    return if (args.vision_video_tokens_set or library) args.vision_video_tokens else video_floor;
}
/// ``capabilities --json`` (cli_capabilities.zig): the engine side, then the table's native flags and variables.
pub const Engines = @import("cli_capabilities.zig").Engines;
pub const capabilities = @import("cli_capabilities.zig").capabilities;
/// The CUDA build's and GPU engine's flag parsers (cli_gpu_flags.zig).
pub const cudaFlag = @import("cli_gpu_flags.zig").cudaFlag;
pub const gpuFlag = @import("cli_gpu_flags.zig").gpuFlag;
pub const ranks = @import("cli_gpu_flags.zig").ranks;
const cli = @This();
/// The private flag helpers cli_test.zig checks.
pub const Test = if (builtin.is_test) struct {
    pub const cuda_build = cli.cuda_build;
    pub const backend_values = cli.backend_values;
    pub const native_serves = cli.native_serves;
    pub const servedBy = cli.servedBy;
    pub const cudaFlag = cli.cudaFlag;
    pub const gpuFlag = cli.gpuFlag;
    pub const ranks = cli.ranks;
    pub const spillWith = cli.spillWith;
} else struct {};

fn stallTimeoutNs(v: []const u8) !u64 {
    const seconds = std.fmt.parseInt(u64, v, 10) catch return error.BadStallTimeout;
    return std.math.mul(u64, seconds, std.time.ns_per_s) catch error.BadStallTimeout;
}
