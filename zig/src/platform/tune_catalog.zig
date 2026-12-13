//! Curated catalog of runtime TF_* performance knobs classified by bit-exactness safety for per-device autotuning.

const std = @import("std");
const environment = @import("environment.zig");

pub const ExactnessClass = enum {
    order_preserving,
    order_affecting,

    pub fn label(self: ExactnessClass) []const u8 {
        return @tagName(self);
    }
};

pub const BackendScope = enum {
    cuda,
    metal,
    hip,
    all,

    pub fn label(self: BackendScope) []const u8 {
        return @tagName(self);
    }
};

pub const Knob = struct {
    name: [:0]const u8,
    exactness: ExactnessClass,
    backend: BackendScope,
    candidates: []const []const u8,
    summary: []const u8,
    /// The model_type values whose engine reads the knob; null: every family (a process-wide setting).
    families: ?[]const []const u8 = null,
    /// Lowest CUDA compute capability (10 * major + minor) on which the knob's path runs; 0: no floor.
    min_sm: u32 = 0,
    /// The candidate equal to leaving the knob unset; null when the family chooses (both ends are tried).
    default: ?[]const u8 = null,
};

pub const OverrideValidationError = error{
    UnknownKnob,
    OrderAffectingBlocked,
    InvalidCandidateValue,
    InvalidEnvironmentValue,
};

const flag_candidates: []const []const u8 = &.{ "0", "1" };
const qwen35: []const []const u8 = &.{ "qwen3_5", "qwen3_5_moe", "sensenova_loop" };
const glm: []const []const u8 = &.{ "glm5_next", "glm_moe_dsa" };
const flashnext: []const []const u8 = &.{ "qwen4_exp", "qwen4_exp_text" };
const deepseek: []const []const u8 = &.{ "deepseek_v4", "deepseek_v41" };
const hy4: []const []const u8 = &.{"hy_v4_flash"};

/// Performance-relevant TF_* runtime knobs validated against platform/environment.zig.
pub const knobs = [_]Knob{
    .{ .name = "TF_CUDA_SCHED", .exactness = .order_preserving, .backend = .cuda, .candidates = &.{ "auto", "spin", "yield", "blocking" }, .summary = "Host synchronization wait policy for CUDA streams", .default = "auto" },
    .{ .name = "TF_QWEN_PDL", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "Programmatic dependent launch overlap on Qwen CUDA lanes", .families = qwen35, .min_sm = 90 },
    .{ .name = "TF_QWEN_DECODE_W2", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "Warp-per-tile FP8 decode attention launch geometry", .families = qwen35, .default = "0" },
    .{ .name = "TF_QWEN_PROMPT_SPLITK", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "Split-K SM distribution for short FP8 prompt chunks", .families = qwen35, .default = "0" },
    .{ .name = "TF_QWEN_PROMPT_COOP", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "Cooperative warp sharing for medium FP8 prompt chunks", .families = qwen35, .default = "0" },
    .{ .name = "TF_QWEN_INT8_TILES", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "Smaller int8 prompt GEMM tile grid for low-occupancy shapes", .families = qwen35, .default = "0" },
    .{ .name = "TF_QWEN_LAZY_SAVE", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "Deferred prompt-state KV copy until cache overwrite", .families = qwen35, .default = "0" },
    .{ .name = "TF_QWEN_KV_SNAPSHOT_GPU", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "Keep shared-prefix KV snapshots resident on device", .families = qwen35, .default = "0" },
    .{ .name = "TF_GLM_GRAPHS", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "CUDA graph replay for GLM verify windows", .families = glm, .default = "0" },
    .{ .name = "TF_GLM_PDL", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "Programmatic dependent launches on GLM CUDA forward", .families = glm },
    .{ .name = "TF_GLM_HOST_CACHE", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "Pinned host memory cache for GLM prompt states", .families = glm, .default = "0" },
    .{ .name = "TF_DFLASH_GRAPH", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "CUDA graph replay for DFlash2 holds and live absorbs", .families = qwen35, .default = "0" },
    .{ .name = "TF_HY4_DFLY_GRAPH", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "CUDA graph replay for DFly2 draft steps", .families = hy4 },
    .{ .name = "TF_HY4_SWA_GRAPH", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "CUDA graph replay for sliding-window decode layers", .families = hy4 },
    .{ .name = "TF_MINIMAX_GRAPHS", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "CUDA graph replay for one-stream decode verify windows" },
    .{ .name = "TF_FLASHNEXT_WINDOW_GRAPH", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "CUDA graph replay for Flash Next verify windows", .families = flashnext },
    .{ .name = "TF_FLASHNEXT_DECODE_GRAPH", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "CUDA graph replay for Flash Next decode steps", .families = flashnext },
    .{ .name = "TF_FLASHNEXT_WARM_AHEAD", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "Prefetch Flash Next weights ahead of active pass", .families = flashnext },
    .{ .name = "TF_DSV41_GRAPHS", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "CUDA graph replay for DeepSeek-V4.1 decode passes", .families = deepseek },
    .{ .name = "TF_DSV41_ENGRAM_PREFETCH", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "Overlap DeepSeek-V4.1 Engram prefetch with execution", .families = deepseek },
    .{ .name = "TF_DSV41_PREFETCH_AHEAD", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "Async lookahead prefetch in DeepSeek-V4.1 forward", .families = deepseek },
    .{ .name = "TF_NVFP4_DECODE_WARPS", .exactness = .order_preserving, .backend = .cuda, .candidates = &.{ "1", "4" }, .summary = "NVFP4 decode launch warp geometry", .default = "4" },
    .{ .name = "TF_Q35_GROUP_PROJ", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "Group same-input ModelOpt decode projections in one launch", .families = qwen35, .default = "0" },
    .{ .name = "TF_QWEN35_CHUNK_SOLO", .exactness = .order_preserving, .backend = .cuda, .candidates = &.{ "4096", "8192" }, .summary = "Solo prompt pass chunk rows for Qwen3.5", .families = qwen35 },
    .{ .name = "TF_METAL4", .exactness = .order_preserving, .backend = .metal, .candidates = flag_candidates, .summary = "Use Metal 4 command queues where supported", .default = "0" },
    .{ .name = "TF_FN_GX_GATEUP_MB2", .exactness = .order_preserving, .backend = .metal, .candidates = flag_candidates, .summary = "Grouped gate/up dual-row decode with identical output bits", .families = flashnext },
    .{ .name = "TF_FN_GX_SHARED", .exactness = .order_preserving, .backend = .metal, .candidates = flag_candidates, .summary = "Grouped shared-round expert kernel preserving per-row bits", .families = flashnext },
    .{ .name = "TF_FN_SSD_FORECAST", .exactness = .order_preserving, .backend = .metal, .candidates = &.{ "0", "1", "2" }, .summary = "SSD read-ahead forecast policy for Flash Next", .families = flashnext },
    .{ .name = "TF_INKLING2_BATCH_RESET", .exactness = .order_preserving, .backend = .metal, .candidates = flag_candidates, .summary = "Batch reset bank copies without changing arithmetic", .default = "0" },
    .{ .name = "TF_INKLING2_PREFILL_CHUNKS", .exactness = .order_preserving, .backend = .metal, .candidates = flag_candidates, .summary = "Skip undrawn prompt logits and defer host waits", .default = "0" },
    .{ .name = "TF_Q27_DFLASH_ABSORB_BATCH", .exactness = .order_preserving, .backend = .metal, .candidates = flag_candidates, .summary = "Batch shared-round DFlash2 tap absorption across streams", .default = "0" },
    .{ .name = "TF_QWEN27_JOIN", .exactness = .order_preserving, .backend = .metal, .candidates = flag_candidates, .summary = "Run decode-tail rows in pairs on Metal", .default = "1" },
    .{ .name = "TF_LOAD_PREFETCH", .exactness = .order_preserving, .backend = .all, .candidates = &.{ "0", "2", "4", "8" }, .summary = "Checkpoint loader reader-thread prefetch concurrency" },
    .{ .name = "TF_FLASHNEXT_LOAD_THREADS", .exactness = .order_preserving, .backend = .all, .candidates = &.{ "2", "4", "8", "16" }, .summary = "NVFP4 checkpoint loading worker thread count", .families = flashnext },
    .{ .name = "TF_FLASHNEXT_PLE_IO", .exactness = .order_preserving, .backend = .all, .candidates = &.{ "mmap", "pread" }, .summary = "File I/O mechanism for PLE table reads", .families = flashnext },
    .{ .name = "TF_CACHE_EVICT", .exactness = .order_preserving, .backend = .all, .candidates = &.{ "main", "decayed_resume" }, .summary = "RAM prompt-snapshot eviction policy", .default = "main" },
    .{ .name = "TF_GLM_VISION_FUSED", .exactness = .order_affecting, .backend = .cuda, .candidates = flag_candidates, .summary = "Fused vision attention alters reduction order vs cuBLASLt" },
    .{ .name = "TF_PROMPT_ROWS", .exactness = .order_affecting, .backend = .metal, .candidates = &.{ "256", "512", "1024", "2048" }, .summary = "Prompt frame row geometry can change reduction order" },
    .{ .name = "TF_DSV41_ROWS_CAP", .exactness = .order_affecting, .backend = .cuda, .candidates = &.{ "8", "16", "32", "64" }, .summary = "Forward bucket row cap changes batching arithmetic" },
    .{ .name = "TF_Q27_GEMM", .exactness = .order_affecting, .backend = .cuda, .candidates = &.{"narrow"}, .summary = "Narrow GEMM tiling alters accumulation order" },
    .{ .name = "TF_ANE_COLUMNS", .exactness = .order_affecting, .backend = .metal, .candidates = &.{ "0", "64", "128" }, .summary = "FP16 Neural Engine prompt offload changes precision" },
    // default-off, reviewed identical, with forced-path or host byte-equality evidence (core/tune_enroll_test.zig)
    .{ .name = "TF_QWEN_MERGE_WIDE", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "One thread per head value in Qwen decode attention chunk merges" },
    .{ .name = "TF_QWEN_MLP_SEG", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "Segmented dense MLP gate/up launch for Qwen decode windows off GB10" },
    .{ .name = "TF_QWEN_STARTS_MERGE", .exactness = .order_preserving, .backend = .cuda, .candidates = flag_candidates, .summary = "Neighbouring message-start prompt chunks run as one Qwen forward" },
    .{ .name = "TF_QWEN4_FAST_PROJ", .exactness = .order_preserving, .backend = .all, .candidates = flag_candidates, .summary = "Exact-order vectorized Qwen4 weight-only projections on Metal and CUDA" },
};

comptime {
    @setEvalBranchQuota(500_000);
    for (knobs, 0..) |k, i| {
        if (!std.mem.startsWith(u8, k.name, "TF_")) {
            @compileError("tune_catalog knob must start with TF_: " ++ k.name);
        }
        environment.registered(k.name);
        if (k.candidates.len == 0) {
            @compileError("tune_catalog knob has no candidates: " ++ k.name);
        }
        for (knobs[0..i]) |prev| {
            if (std.mem.eql(u8, prev.name, k.name)) {
                @compileError("duplicate knob in tune_catalog: " ++ k.name);
            }
        }
        if (k.default) |d| if (!isCandidate(k, d)) @compileError("tune_catalog default is not a candidate: " ++ k.name);
        for (k.candidates, 0..) |cand, j| {
            if (cand.len == 0) {
                @compileError("empty candidate in tune_catalog: " ++ k.name);
            }
            for (k.candidates[0..j]) |prev_c| {
                if (std.mem.eql(u8, prev_c, cand)) {
                    @compileError("duplicate candidate in tune_catalog: " ++ k.name);
                }
            }
        }
    }
}

pub fn find(name: []const u8) ?Knob {
    for (knobs) |k| if (std.mem.eql(u8, k.name, name)) return k;
    return null;
}

pub fn parseBackend(text: []const u8) ?BackendScope {
    if (std.mem.eql(u8, text, "cuda")) return .cuda;
    if (std.mem.eql(u8, text, "metal")) return .metal;
    if (std.mem.eql(u8, text, "hip")) return .hip;
    if (std.mem.eql(u8, text, "all")) return .all;
    return null;
}

pub fn matchesBackend(k: Knob, scope: BackendScope) bool {
    return scope == .all or k.backend == .all or k.backend == scope;
}

pub fn isCandidate(k: Knob, value: []const u8) bool {
    for (k.candidates) |cand| if (std.mem.eql(u8, cand, value)) return true;
    return false;
}

pub fn isExactSafe(name: []const u8) bool {
    const k = find(name) orelse return false;
    return k.exactness == .order_preserving;
}

pub fn orderPreservingCount(scope: BackendScope) usize {
    var n: usize = 0;
    for (knobs) |k| {
        if (k.exactness == .order_preserving and matchesBackend(k, scope)) n += 1;
    }
    return n;
}

/// Validates an override against the catalog, exactness policy, and platform/environment.zig rules.
pub fn validateOverride(
    name: []const u8,
    value: []const u8,
    allow_order_affecting: bool,
) OverrideValidationError!void {
    const k = find(name) orelse return error.UnknownKnob;
    if (!allow_order_affecting and k.exactness != .order_preserving) return error.OrderAffectingBlocked;
    if (!isCandidate(k, value)) return error.InvalidCandidateValue;
    _ = environment.parse(k.name, value) catch return error.InvalidEnvironmentValue;
}

test "every cataloged knob exists in environment.zig and every candidate passes validation" {
    var preserving_count: usize = 0;
    var affecting_count: usize = 0;
    for (knobs) |k| {
        const r = environment.rule(k.name);
        try std.testing.expectEqualStrings(k.name, r.name);
        if (k.exactness == .order_preserving) preserving_count += 1 else affecting_count += 1;
        for (k.candidates) |cand| {
            _ = try environment.parse(k.name, cand);
            try validateOverride(k.name, cand, true);
            if (k.exactness == .order_preserving) {
                try validateOverride(k.name, cand, false);
            } else {
                try std.testing.expectError(error.OrderAffectingBlocked, validateOverride(k.name, cand, false));
            }
        }
    }
    try std.testing.expect(preserving_count > 0);
    try std.testing.expect(affecting_count > 0);
    try std.testing.expectError(error.UnknownKnob, validateOverride("TF_NOT_IN_CATALOG", "1", true));
    try std.testing.expectError(error.InvalidCandidateValue, validateOverride("TF_CUDA_SCHED", "busywait", false));
}
