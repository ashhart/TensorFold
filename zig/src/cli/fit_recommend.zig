//! Hardware-aware catalog recommender ranking bit-exact models across intents with table and JSON output.
const std = @import("std");

pub const GiB: u64 = 1 << 30;
pub const MiB: u64 = 1 << 20;
pub const KiB: u64 = 1 << 10;

pub const vulkan_max_context: u32 = 7168;
pub const vulkan_max_lanes: u32 = 1;

pub const Backend = enum { metal, cuda, hip, vulkan, cpu };
pub const Intent = enum { coding, chat, reasoning, vision, fast };
pub const DraftMode = enum { off, mtp, dflash2 };
pub const SpillMode = enum { off, ssd };
pub const FitTier = enum { optimal, comfortable, tight, cluster_required, unsupported_backend, unsupported_hardware, lossy_rejected, too_large };
pub const RankPolicy = enum { single_rank, glm_tp, nemotron_tp2, flashnext_mlx_4bit, flashnext_mlx_6bit, flashnext_cuda_tp };

pub const BackendMask = packed struct(u8) {
    metal: bool = false,
    cuda: bool = false,
    hip: bool = false,
    vulkan: bool = false,
    cpu: bool = false,
    _pad: u3 = 0,

    pub fn supports(mask: BackendMask, b: Backend) bool {
        return switch (b) {
            .metal => mask.metal,
            .cuda => mask.cuda,
            .hip => mask.hip,
            .vulkan => mask.vulkan,
            .cpu => mask.cpu,
        };
    }

    pub fn any(mask: BackendMask) bool {
        return mask.metal or mask.cuda or mask.hip or mask.vulkan or mask.cpu;
    }
};

pub const IntentScores = struct {
    coding: u8 = 50,
    chat: u8 = 50,
    reasoning: u8 = 50,
    vision: u8 = 0,
    fast: u8 = 50,

    pub fn forIntent(s: IntentScores, intent: Intent) u8 {
        return switch (intent) {
            .coding => s.coding,
            .chat => s.chat,
            .reasoning => s.reasoning,
            .vision => s.vision,
            .fast => s.fast,
        };
    }
};

/// Target machine or cluster profile used to evaluate model fit, concurrency, drafting, and speed.
pub const HardwareProfile = struct {
    name: []const u8 = "this machine",
    backend: Backend = .cpu,
    total_mem_bytes: u64,
    avail_mem_bytes: u64 = 0,
    bandwidth_gbps: u32 = 0,
    is_unified_memory: bool = false,
    supports_metal4: bool = false,
    sm_version: u32 = 0,
    device_count: u32 = 1,
    node_count: u32 = 1,
    spill_fs_is_tmpfs: bool = false,
    spill_disk_is_slow: bool = false,
    spill_dir_configured: bool = true,
};

/// Catalog candidate describing exact BF16 KV, fixed state, row scratch, backend support, and affinity.
pub const Candidate = struct {
    id: []const u8,
    title: []const u8,
    format: []const u8,
    repo: []const u8,
    weights_bytes: u64,
    drafter_bytes: u64 = 0,
    kv_bytes_per_token: u64 = 16 * KiB,
    stream_fixed_bytes: u64 = 0,
    multi_stream_extra_bytes: u64 = 0,
    scratch_fixed_bytes: u64 = 0,
    scratch_per_row_bytes: u64 = 0,
    extra_rank_scratch_bytes: u64 = 0,
    extra_rank_stream_fixed_bytes: u64 = 0,
    extra_rank_kv_bytes_per_token: u64 = 0,
    hip_stream_fixed_bytes: u64 = 0,
    default_context: u32 = 32768,
    max_context: u32 = 0,
    min_context: u32 = 2048,
    active_bytes_per_token: u64 = 0,
    supports_mtp: bool = false,
    supports_dflash2: bool = false,
    requires_metal4: bool = false,
    min_nodes: u8 = 1,
    rank_policy: RankPolicy = .single_rank,
    backends: BackendMask,
    supports_vision: bool = false,
    vision_backends: BackendMask = .{},
    quality_score: u8 = 75,
    intent_scores: IntentScores = .{},
    exact_kv_default: bool = true,
    recipe: []const u8 = "",

    pub fn supportsVisionOn(c: Candidate, b: Backend) bool {
        if (!c.supports_vision) return false;
        return if (c.vision_backends.any()) c.vision_backends.supports(b) else c.backends.supports(b);
    }
};

/// Ranked recommendation with exact fit telemetry and ready-to-serve bit-exact defaults.
pub const Recommendation = struct {
    rank: u32,
    candidate: Candidate,
    fit: FitTier,
    fits: bool,
    score: u32,
    exactness: []const u8 = "bit_exact",
    kv_precision: []const u8 = "bf16",
    usable_mem_bytes: u64,
    estimated_footprint_bytes: u64,
    headroom_bytes: u64,
    recommended_parallel: u32,
    recommended_context: u32,
    recommended_drafts: DraftMode,
    recommended_prefill_chunk: u32,
    recommended_spill: SpillMode,
    est_tok_s: u32,
    supports_vision_on_backend: bool = false,
    reason: []const u8,
    warning: ?[]const u8 = null,
};

const all_hw: BackendMask = .{ .metal = true, .cuda = true, .hip = true, .vulkan = true, .cpu = true };
const m_c_h: BackendMask = .{ .metal = true, .cuda = true, .hip = true };
const m_c: BackendMask = .{ .metal = true, .cuda = true };
const c_h: BackendMask = .{ .cuda = true, .hip = true };
const c_only: BackendMask = .{ .cuda = true };
const m_only: BackendMask = .{ .metal = true };

/// Audited checkpoints with exact BF16 K+V, per-rank state, startup workspace buffers, and backend masks.
pub const default_catalog = [_]Candidate{
    .{ .id = "qwen3.5-2b", .title = "Qwen3.5-2B", .format = "MLX 4-bit", .repo = "mlx-community/Qwen3.5-2B-MLX-4bit", .weights_bytes = 1_722_271_785, .kv_bytes_per_token = 12 * KiB, .stream_fixed_bytes = 80 * MiB, .scratch_fixed_bytes = 384 * MiB, .active_bytes_per_token = 1_722_271_785, .backends = all_hw, .quality_score = 62, .intent_scores = .{ .coding = 64, .chat = 70, .reasoning = 60, .vision = 0, .fast = 93 }, .recipe = "docs/recipes/qwen3.5-2b-native.md" },
    .{ .id = "lfm2.5-24b", .title = "LFM2.5-24B-A2B", .format = "MLX 4-bit", .repo = "LiquidAI/LFM2.5-24B-A2B-MLX-4bit", .weights_bytes = 13_567_294_335, .kv_bytes_per_token = 20 * KiB, .stream_fixed_bytes = 4 * MiB, .scratch_fixed_bytes = 320 * MiB, .active_bytes_per_token = 1_600_000_000, .backends = m_c, .quality_score = 76, .intent_scores = .{ .coding = 77, .chat = 82, .reasoning = 74, .vision = 0, .fast = 94 }, .recipe = "docs/recipes/lfm2.5-24b-a2b.md" },
    .{ .id = "nemotron-3.5-30b-mtp", .title = "Nemotron 3.5 Lightning 30B-A3B", .format = "MLX 4-bit + MTP", .repo = "TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit", .weights_bytes = 18_527_064_363, .kv_bytes_per_token = 7 * KiB, .stream_fixed_bytes = 134_742_016, .hip_stream_fixed_bytes = 288 * MiB, .scratch_fixed_bytes = 1152 * MiB, .active_bytes_per_token = 2_100_000_000, .supports_mtp = true, .backends = m_c_h, .quality_score = 84, .intent_scores = .{ .coding = 87, .chat = 87, .reasoning = 85, .vision = 0, .fast = 98 }, .recipe = "docs/recipes/nemotron-3.5.md" },
    .{ .id = "qwen3.8-27b-dflash2", .title = "Qwen3.8-27B", .format = "MLX 4-bit + DFlash2", .repo = "TensorFold/Qwen3.8-27B-MLX-4bit", .weights_bytes = 16_054_541_349, .drafter_bytes = 3_848_817_896, .kv_bytes_per_token = 64 * KiB, .stream_fixed_bytes = 432_000_000, .multi_stream_extra_bytes = 150_994_944, .scratch_fixed_bytes = 704 * MiB, .scratch_per_row_bytes = 4_650_000, .active_bytes_per_token = 15_500_000_000, .supports_dflash2 = true, .backends = m_c_h, .supports_vision = true, .vision_backends = m_c_h, .quality_score = 88, .intent_scores = .{ .coding = 92, .chat = 88, .reasoning = 91, .vision = 90, .fast = 72 }, .recipe = "docs/recipes/qwen3.8-27b.md" },
    .{ .id = "qwen3.6-35b-mtp", .title = "Qwen3.6-35B-A3B", .format = "MLX 4-bit + MTP", .repo = "TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP", .weights_bytes = 20_877_599_118, .kv_bytes_per_token = 22 * KiB, .stream_fixed_bytes = 192 * MiB, .scratch_fixed_bytes = 896 * MiB, .active_bytes_per_token = 2_300_000_000, .supports_mtp = true, .backends = c_h, .quality_score = 89, .intent_scores = .{ .coding = 93, .chat = 90, .reasoning = 92, .vision = 0, .fast = 94 }, .recipe = "docs/recipes/qwen3.6-moe.md" },
    .{ .id = "gemma-4-31b-dflash", .title = "Gemma 4 31B", .format = "MLX 4-bit + DFlash2", .repo = "mlx-community/gemma-4-31B-it-4bit", .weights_bytes = 18_412_016_676, .drafter_bytes = 3_071_941_240, .kv_bytes_per_token = 80 * KiB, .stream_fixed_bytes = 1_258_291_200, .scratch_fixed_bytes = 512 * MiB, .active_bytes_per_token = 18_000_000_000, .supports_dflash2 = true, .backends = m_c, .supports_vision = true, .vision_backends = m_c, .quality_score = 87, .intent_scores = .{ .coding = 84, .chat = 89, .reasoning = 85, .vision = 94, .fast = 70 }, .recipe = "docs/recipes/gemma-4-native.md" },
    .{ .id = "nemotron-3.5-super-vl", .title = "Nemotron 3.5 Super VL 120B-A12B", .format = "NVFP4 + MTP", .repo = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4", .weights_bytes = 75_010_188_240, .kv_bytes_per_token = 9 * KiB, .stream_fixed_bytes = 384 * MiB, .scratch_fixed_bytes = 2 * GiB, .extra_rank_scratch_bytes = 2 * GiB, .active_bytes_per_token = 7_500_000_000, .supports_mtp = true, .rank_policy = .nemotron_tp2, .backends = c_only, .supports_vision = true, .vision_backends = c_only, .quality_score = 91, .intent_scores = .{ .coding = 90, .chat = 92, .reasoning = 94, .vision = 98, .fast = 74 }, .recipe = "docs/recipes/nemotron-3.5-super-vl.md" },
    .{ .id = "kolibri-1-fp8", .title = "Bienenelfe-1", .format = "block FP8", .repo = "Aleph-Alpha/Kolibri-1", .weights_bytes = 78_841_467_208, .kv_bytes_per_token = 20 * KiB, .stream_fixed_bytes = 718_274_560, .scratch_fixed_bytes = 1408 * MiB, .active_bytes_per_token = 14_000_000_000, .backends = c_only, .quality_score = 87, .intent_scores = .{ .coding = 88, .chat = 88, .reasoning = 91, .vision = 0, .fast = 62 }, .recipe = "docs/recipes/kolibri-1.md" },
    .{ .id = "qwen3.8-flash-next-4bit", .title = "Qwen3.8 Flash Next", .format = "MLX 4-bit + MTP", .repo = "TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP", .weights_bytes = 78_705_274_060, .kv_bytes_per_token = 32 * KiB, .stream_fixed_bytes = 384 * MiB, .scratch_fixed_bytes = 2 * GiB, .active_bytes_per_token = 7_800_000_000, .supports_mtp = true, .rank_policy = .flashnext_mlx_4bit, .backends = m_c_h, .supports_vision = true, .vision_backends = m_c, .quality_score = 92, .intent_scores = .{ .coding = 96, .chat = 95, .reasoning = 96, .vision = 95, .fast = 84 }, .recipe = "docs/recipes/qwen3.8-flash-next.md" },
    .{ .id = "qwen3.8-flash-next-6bit", .title = "Qwen3.8 Flash Next", .format = "MLX 6-bit + MTP", .repo = "TensorFold/Qwen3.8-Flash-Next-MLX-6bit-MTP", .weights_bytes = 158_080_738_442, .kv_bytes_per_token = 32 * KiB, .stream_fixed_bytes = 128 * MiB, .scratch_fixed_bytes = 12 * GiB, .active_bytes_per_token = 11_000_000_000, .supports_mtp = true, .rank_policy = .flashnext_mlx_6bit, .backends = m_only, .supports_vision = true, .vision_backends = m_only, .quality_score = 95, .intent_scores = .{ .coding = 98, .chat = 96, .reasoning = 98, .vision = 96, .fast = 78 }, .recipe = "docs/recipes/qwen3.8-flash-next.md" },
    .{ .id = "glm-5.3-flash-mlx", .title = "GLM-5.3-Flash", .format = "MLX 4-bit + MTP", .repo = "TensorFold/GLM-5.3-Flash-MLX-4bit-MTP", .weights_bytes = 181_709_451_790, .kv_bytes_per_token = 38_400, .stream_fixed_bytes = 295_357_440, .scratch_fixed_bytes = GiB, .extra_rank_kv_bytes_per_token = 19_200, .active_bytes_per_token = 12_000_000_000, .supports_mtp = true, .min_nodes = 2, .rank_policy = .glm_tp, .backends = m_only, .supports_vision = true, .vision_backends = m_only, .quality_score = 96, .intent_scores = .{ .coding = 99, .chat = 97, .reasoning = 99, .vision = 97, .fast = 80 }, .recipe = "docs/recipes/glm-5.3-flash.md" },
    .{ .id = "glm-5.3-flash-fp4", .title = "GLM-5.3-Flash", .format = "FP4-Local + MTP", .repo = "nvidia/GLM-5.3-Flash-FP4-Local", .weights_bytes = 177_463_841_024, .kv_bytes_per_token = 38_400, .stream_fixed_bytes = 464 * MiB, .scratch_fixed_bytes = 4608 * MiB, .extra_rank_scratch_bytes = 1664 * MiB, .extra_rank_stream_fixed_bytes = 32 * MiB, .extra_rank_kv_bytes_per_token = 13_056, .active_bytes_per_token = 12_000_000_000, .supports_mtp = true, .min_nodes = 2, .rank_policy = .glm_tp, .backends = c_only, .quality_score = 96, .intent_scores = .{ .coding = 99, .chat = 97, .reasoning = 99, .vision = 0, .fast = 80 }, .recipe = "docs/recipes/glm-5.3-flash-cuda.md" },
};

pub fn parseIntent(raw: []const u8) ?Intent {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    inline for (std.enums.values(Intent)) |v| {
        if (std.ascii.eqlIgnoreCase(trimmed, @tagName(v))) return v;
    }
    return null;
}

fn mulSat(a: u64, b: u64) u64 {
    return std.math.mul(u64, a, b) catch std.math.maxInt(u64);
}

fn pctOf(v: u64, pct: u64) u64 {
    const scaled: u128 = (@as(u128, v) * @as(u128, pct)) / 100;
    return @intCast(@min(scaled, std.math.maxInt(u64)));
}

fn clampU64(v: u64, lo: u64, hi: u64) u64 {
    return @min(@max(v, lo), hi);
}

fn backendSupportsGpuAux(b: Backend) bool {
    return b == .metal or b == .cuda or b == .hip;
}

fn usableMemoryBytes(hw: HardwareProfile) u64 {
    if (hw.total_mem_bytes == 0) return 0;
    const devices: u64 = @max(1, hw.device_count);
    const eff_avail = if (hw.avail_mem_bytes == 0) hw.total_mem_bytes else @min(hw.avail_mem_bytes, hw.total_mem_bytes);
    if (eff_avail == 0) return 0;
    return switch (hw.backend) {
        .cpu => blk: {
            const os_res = clampU64(pctOf(hw.total_mem_bytes, 20), @min(2 * GiB, pctOf(hw.total_mem_bytes, 25)), mulSat(16 * GiB, devices));
            const margin = @min(GiB, pctOf(eff_avail, 8));
            break :blk @min(eff_avail, hw.total_mem_bytes -| os_res) -| margin;
        },
        .metal, .cuda, .hip, .vulkan => blk: {
            if (hw.is_unified_memory) {
                const os_min = @min(4 * GiB, pctOf(hw.total_mem_bytes, 22));
                const os_cap = mulSat(16 * GiB, devices);
                const os_res = clampU64(pctOf(hw.total_mem_bytes, 12), os_min, @max(os_min, os_cap));
                const rt_margin = @min(mulSat(2 * GiB, devices), pctOf(eff_avail, 8));
                break :blk @min(eff_avail, hw.total_mem_bytes -| os_res) -| rt_margin;
            }
            const drv_min = @min(512 * MiB, pctOf(hw.total_mem_bytes, 10));
            const drv_cap = mulSat(2 * GiB, devices);
            const drv_res = clampU64(pctOf(hw.total_mem_bytes, 6), drv_min, @max(drv_min, drv_cap));
            break :blk eff_avail -| @min(drv_res, pctOf(eff_avail, 12));
        },
    };
}

fn laneCap(hw: HardwareProfile) u32 {
    return switch (hw.backend) {
        .metal => if (hw.total_mem_bytes >= 192 * GiB) 128 else if (hw.total_mem_bytes >= 64 * GiB) 64 else if (hw.total_mem_bytes >= 24 * GiB) 32 else 16,
        .cuda, .hip => if (hw.device_count >= 2 or hw.total_mem_bytes >= 80 * GiB) 128 else if (hw.total_mem_bytes >= 24 * GiB) 64 else 32,
        .vulkan => vulkan_max_lanes,
        .cpu => if (hw.total_mem_bytes >= 32 * GiB) 16 else 8,
    };
}

fn prefillChunkFor(hw: HardwareProfile, ctx: u32, kv_headroom: u64) u32 {
    if (hw.backend == .cpu) return @min(ctx, 256);
    const high_bw = hw.bandwidth_gbps >= 500 or hw.sm_version >= 120 or (hw.supports_metal4 and hw.total_mem_bytes >= 96 * GiB);
    const target: u32 = if (hw.bandwidth_gbps >= 1000 and kv_headroom >= 16 * GiB) 2048 else if (high_bw and kv_headroom >= 6 * GiB) 1024 else if (kv_headroom >= 2 * GiB) 512 else 256;
    return @max(@min(ctx, 64), @min(ctx, target));
}

fn targetRanks(hw: HardwareProfile) u32 {
    return @max(@as(u32, 1), @max(hw.node_count, hw.device_count));
}

fn rankAdmissionError(hw: HardwareProfile, c: Candidate) ?[]const u8 {
    const ranks = targetRanks(hw);
    return switch (c.rank_policy) {
        .single_rank => if (ranks > 1) "checkpoint runs on a single rank; evaluate on a single-device profile" else null,
        .glm_tp => if (hw.backend == .metal)
            (if (ranks >= 2 and ranks <= 16 and (ranks & (ranks - 1)) == 0) null else "GLM-5.3-Flash on Metal supports 2, 4, 8, or 16 ranks")
        else
            (if (ranks >= 2 and ranks <= 16) null else "GLM-5.3-Flash on CUDA supports 2 to 16 ranks"),
        .nemotron_tp2 => if (ranks <= 2) null else "Nemotron Super VL on CUDA supports 1 or 2 ranks only",
        .flashnext_mlx_4bit => switch (hw.backend) {
            .metal => if (ranks == 1) null else "Metal Flash Next pair requires uniform 6-bit group-32 checkpoint",
            .cuda => if (ranks == 1) null else "MLX Flash Next on CUDA supports single rank; use ModelOpt, TFQ, or EXL3 for TP2/TP4",
            .hip => if (ranks == 1 or ranks == 2 or ranks == 4 or ranks == 8) null else "Flash Next on HIP supports 1, 2, 4, or 8 ranks only",
            else => if (ranks == 1) null else "unsupported multi-rank backend layout",
        },
        .flashnext_mlx_6bit => if (hw.backend == .metal and ranks <= 2) null else "Flash Next 6-bit on Metal supports 1 or 2 ranks only",
        .flashnext_cuda_tp => if (hw.backend == .cuda and (ranks == 1 or ranks == 2 or ranks == 4)) null else "Flash Next CUDA multi-rank supports 1, 2, or 4 ranks only",
    };
}

pub fn effectiveCandidate(hw: HardwareProfile, c: Candidate, target_ctx: u32) Candidate {
    const ranks: u64 = targetRanks(hw);
    var eff = c;
    if (hw.backend == .hip and eff.hip_stream_fixed_bytes > 0) eff.stream_fixed_bytes = @max(eff.stream_fixed_bytes, eff.hip_stream_fixed_bytes);
    switch (c.rank_policy) {
        .single_rank => {},
        .glm_tp, .nemotron_tp2 => if (ranks > 1) {
            const extra = ranks -| @max(@as(u64, 1), c.min_nodes);
            eff.scratch_fixed_bytes = eff.scratch_fixed_bytes +| mulSat(eff.extra_rank_scratch_bytes, extra);
            eff.stream_fixed_bytes = eff.stream_fixed_bytes +| mulSat(eff.extra_rank_stream_fixed_bytes, extra);
            eff.kv_bytes_per_token = eff.kv_bytes_per_token +| mulSat(eff.extra_rank_kv_bytes_per_token, extra);
        },
        .flashnext_mlx_4bit, .flashnext_mlx_6bit => switch (hw.backend) {
            .metal => {
                const rank_ws = @max(@as(u64, 12 * GiB), 11_500_000_000 +| mulSat(@as(u64, 16_384), target_ctx));
                if (ranks == 2) eff.weights_bytes = eff.weights_bytes +| (4 * GiB);
                eff.scratch_fixed_bytes = mulSat(rank_ws, ranks);
                eff.stream_fixed_bytes = mulSat(@as(u64, 128 * MiB), ranks);
                eff.kv_bytes_per_token = mulSat(@as(u64, 32 * KiB), ranks);
                eff.min_context = @max(eff.min_context, 8192);
            },
            .hip => {
                if (ranks > 1) eff.weights_bytes = eff.weights_bytes +| mulSat(2 * GiB, ranks -| 1);
                eff.scratch_fixed_bytes = mulSat(@max(eff.scratch_fixed_bytes, 3 * GiB), ranks);
                eff.stream_fixed_bytes = 1088 * MiB;
                eff.kv_bytes_per_token = if (ranks == 1) 32 * KiB else if (ranks == 2) 36 * KiB else if (ranks == 4) 68 * KiB else 132 * KiB;
            },
            else => {},
        },
        .flashnext_cuda_tp => if (ranks == 2) {
            eff.weights_bytes = eff.weights_bytes +| (2 * GiB);
            eff.scratch_fixed_bytes = @max(mulSat(eff.scratch_fixed_bytes, 2), 6 * GiB);
            eff.stream_fixed_bytes = @max(eff.stream_fixed_bytes, 384 * MiB);
            eff.kv_bytes_per_token = @max(eff.kv_bytes_per_token, 38 * KiB);
        } else if (ranks == 4) {
            eff.weights_bytes = eff.weights_bytes +| (21 * GiB);
            eff.scratch_fixed_bytes = @max(mulSat(eff.scratch_fixed_bytes, 4), 11 * GiB);
            eff.stream_fixed_bytes = @max(eff.stream_fixed_bytes, 1280 * MiB);
            eff.kv_bytes_per_token = @max(eff.kv_bytes_per_token, 128 * KiB);
        },
    }
    return eff;
}

fn workspaceBytes(hw: HardwareProfile, c: Candidate, usable: u64, rows: u32) u64 {
    const base_ws = @min(if (hw.backend == .cpu) @as(u64, 128 * MiB) else if (usable >= 24 * GiB) @as(u64, 512 * MiB) else @as(u64, 256 * MiB), pctOf(usable, 8));
    const model_scratch = c.scratch_fixed_bytes +| mulSat(c.scratch_per_row_bytes, rows);
    return @max(base_ws, model_scratch);
}

fn streamsTotalBytes(c: Candidate, ctx: u32, streams: u64) u64 {
    const one = c.stream_fixed_bytes +| mulSat(c.kv_bytes_per_token, ctx);
    const base = mulSat(one, streams);
    const multi = if (streams > 1) mulSat(c.multi_stream_extra_bytes, streams) else 0;
    return base +| multi;
}

fn maxStreamsFor(c: Candidate, ctx: u32, budget: u64, cap: u32) u32 {
    if (cap == 0) return 0;
    const one = c.stream_fixed_bytes +| mulSat(c.kv_bytes_per_token, ctx);
    if (one > budget) return 0;
    if (cap == 1) return 1;
    const multi_unit = one +| c.multi_stream_extra_bytes;
    if (multi_unit == 0) return cap;
    const n = budget / multi_unit;
    if (n <= 1) return 1;
    return @intCast(@min(n, cap));
}

fn estimateTokPerSec(hw: HardwareProfile, c: Candidate, drafts: DraftMode) u32 {
    const bw_gbps: u64 = if (hw.bandwidth_gbps > 0) hw.bandwidth_gbps else switch (hw.backend) {
        .cpu => 40,
        .vulkan => 200,
        .metal, .cuda, .hip => 250,
    };
    const active = if (c.active_bytes_per_token > 0) c.active_bytes_per_token else c.weights_bytes;
    const denom = @max(@as(u64, 256 * MiB), active);
    const eff_bytes_s: u128 = @as(u128, bw_gbps) * 750_000_000;
    const base: u128 = @max(@as(u128, 1), eff_bytes_s / @as(u128, denom));
    const draft_pct: u128 = switch (drafts) {
        .off => 100,
        .mtp => 165,
        .dflash2 => 220,
    };
    return @intCast(@min((base * draft_pct) / 100, 4000));
}

fn refused(c: Candidate, fit: FitTier, usable: u64, reason: []const u8) Recommendation {
    return .{ .rank = 0, .candidate = c, .fit = fit, .fits = false, .score = 0, .usable_mem_bytes = usable, .estimated_footprint_bytes = c.weights_bytes, .headroom_bytes = 0, .recommended_parallel = 0, .recommended_context = c.default_context, .recommended_drafts = .off, .recommended_prefill_chunk = 0, .recommended_spill = .off, .est_tok_s = 0, .reason = reason };
}

pub const AdmissionDenial = struct { fit: FitTier, reason: []const u8 };

/// Enforces exactness, backend mask, multi-node, Metal 4, and rank-layout admission rules for `c` on `hw`.
pub fn admissionError(hw: HardwareProfile, c: Candidate) ?AdmissionDenial {
    if (!c.exact_kv_default) return .{ .fit = .lossy_rejected, .reason = "rejected: only 100% bit-exact bf16 KV defaults are recommended" };
    if (!c.backends.supports(hw.backend)) return .{ .fit = .unsupported_backend, .reason = "unsupported backend on this machine" };
    if (c.min_nodes > @max(1, hw.node_count)) return .{ .fit = .cluster_required, .reason = "requires multi-node cluster" };
    if (c.requires_metal4 and hw.backend == .metal and !hw.supports_metal4) return .{ .fit = .unsupported_hardware, .reason = "requires Metal 4 hardware" };
    if (rankAdmissionError(hw, c)) |why| return .{ .fit = .unsupported_hardware, .reason = why };
    return null;
}

/// Evaluates one candidate against hardware, native backend caps, and intent under audited bit-exact bounds.
pub fn evaluate(hw: HardwareProfile, intent: Intent, c: Candidate) Recommendation {
    const usable = usableMemoryBytes(hw);
    if (admissionError(hw, c)) |denial| return refused(c, denial.fit, usable, denial.reason);

    const raw_default = if (c.default_context > 0) c.default_context else 32768;
    const model_trained = if (c.max_context > 0) c.max_context else raw_default;
    const trained = if (hw.backend == .vulkan) @min(model_trained, vulkan_max_context) else model_trained;
    const target_ctx = @min(raw_default, trained);
    const ec = effectiveCandidate(hw, c, target_ctx);
    const min_ctx = @min(target_ctx, @max(@as(u32, 256), ec.min_context));
    const default_stream = streamsTotalBytes(ec, target_ctx, 1);

    const prelim_headroom = usable -| (ec.weights_bytes +| ec.scratch_fixed_bytes);
    var chunk = prefillChunkFor(hw, target_ctx, prelim_headroom);
    if (ec.scratch_per_row_bytes > 0) {
        while (chunk > 128 and (ec.weights_bytes +| workspaceBytes(hw, ec, usable, chunk)) +| default_stream > usable) {
            chunk = @max(@as(u32, 128), chunk / 2);
        }
    }

    const base_no_draft = ec.weights_bytes +| workspaceBytes(hw, ec, usable, chunk);
    const verify_scratch = @min(if (usable >= 24 * GiB) @as(u64, 512 * MiB) else @as(u64, 256 * MiB), pctOf(usable, 6));
    const cushion = @min(512 * MiB, pctOf(usable, 5));

    var drafts: DraftMode = .off;
    var draft_mem: u64 = 0;
    if (backendSupportsGpuAux(hw.backend)) {
        if (ec.supports_mtp) {
            const m = ec.drafter_bytes +| verify_scratch;
            if ((base_no_draft +| m) +| (default_stream +| cushion) <= usable) {
                drafts = .mtp;
                draft_mem = m;
            }
        }
        if (drafts == .off and ec.supports_dflash2) {
            const m = ec.drafter_bytes +| verify_scratch;
            if ((base_no_draft +| m) +| (default_stream +| cushion) <= usable) {
                drafts = .dflash2;
                draft_mem = m;
            }
        }
    }

    const base_fp = base_no_draft +| draft_mem;
    var ctx = target_ctx;
    if (base_fp +| default_stream > usable) {
        const room = usable -| base_fp;
        if (room <= ec.stream_fixed_bytes or ec.kv_bytes_per_token == 0) {
            ctx = min_ctx;
        } else {
            const max_tok = (room -| ec.stream_fixed_bytes) / ec.kv_bytes_per_token;
            ctx = @min(target_ctx, @max(min_ctx, (@as(u32, @intCast(@min(max_tok, target_ctx))) / 256) * 256));
        }
    }
    if (chunk > ctx) chunk = @max(@min(ctx, 64), ctx);

    const kv_headroom = usable -| base_fp;
    const cap = if (hw.backend == .hip and ec.rank_policy == .flashnext_mlx_4bit) @min(laneCap(hw), 64) else laneCap(hw);
    const raw_streams = maxStreamsFor(ec, ctx, kv_headroom, cap);
    if (usable == 0 or base_fp > usable or raw_streams == 0) return refused(c, .too_large, usable, "exceeds usable memory with bit-exact KV");

    const cache_res = if (hw.backend != .vulkan and raw_streams >= 4 and kv_headroom >= 4 * GiB) @min(32 * GiB, pctOf(kv_headroom, 25)) else 0;
    const stream_budget = kv_headroom -| cache_res;
    const parallel: u32 = @max(1, maxStreamsFor(ec, ctx, stream_budget, cap));
    const est_fp = base_fp +| streamsTotalBytes(ec, ctx, parallel);
    const headroom = usable -| est_fp;
    const spill_supported = backendSupportsGpuAux(hw.backend);
    const spill: SpillMode = if (!spill_supported or hw.spill_fs_is_tmpfs or hw.spill_disk_is_slow or !hw.spill_dir_configured) .off else .ssd;
    const warning: ?[]const u8 = if (!spill_supported) null else if (hw.spill_fs_is_tmpfs) "spill disabled: target path is tmpfs (RAM-backed)" else if (hw.spill_disk_is_slow) "spill disabled: slow or network disk detected" else null;

    const fit: FitTier = if (ctx == target_ctx and (parallel >= 4 or (cap == 1 and kv_headroom >= 8 * GiB)) and (kv_headroom >= 4 * GiB or kv_headroom >= pctOf(usable, 20))) .optimal else if (ctx == target_ctx and (parallel >= 2 or (cap == 1 and kv_headroom >= 2 * GiB)) and kv_headroom >= 2 * GiB) .comfortable else .tight;
    const vision_ok = c.supportsVisionOn(hw.backend);
    const tok_s = estimateTokPerSec(hw, c, drafts);
    const score = computeScore(intent, c, vision_ok, fit, parallel, tok_s, drafts, kv_headroom);
    const reason: []const u8 = if (intent == .vision and !vision_ok) "fits memory, text-only on this backend" else switch (fit) {
        .optimal => if (drafts != .off) "optimal headroom, multi-stream concurrency, bit-exact drafting" else "optimal headroom and backend concurrency",
        .comfortable => if (drafts != .off) "comfortable fit with concurrent streams and bit-exact drafting" else "comfortable fit with backend concurrency",
        .tight => "tight fit; reduced headroom or scaled context",
        else => unreachable,
    };

    return .{ .rank = 0, .candidate = c, .fit = fit, .fits = true, .score = score, .usable_mem_bytes = usable, .estimated_footprint_bytes = est_fp, .headroom_bytes = headroom, .recommended_parallel = parallel, .recommended_context = ctx, .recommended_drafts = drafts, .recommended_prefill_chunk = chunk, .recommended_spill = spill, .est_tok_s = tok_s, .supports_vision_on_backend = vision_ok, .reason = reason, .warning = warning };
}

fn computeScore(intent: Intent, c: Candidate, vision_ok: bool, fit: FitTier, parallel: u32, tok_s: u32, drafts: DraftMode, kv_headroom: u64) u32 {
    if (intent == .vision and !vision_ok) {
        const tier_pts: u32 = switch (fit) {
            .optimal => 40,
            .comfortable => 25,
            else => 10,
        };
        return tier_pts + @as(u32, c.quality_score);
    }
    const intent_raw: u32 = c.intent_scores.forIntent(intent);
    const quality_raw: u32 = c.quality_score;
    const room_gib: u32 = @intCast(@min(@as(u64, 100), kv_headroom / GiB));
    const tier_pts: u32 = switch (fit) {
        .optimal => 100,
        .comfortable => 60,
        .tight => 10,
        else => 0,
    };
    const total: u32 = switch (intent) {
        .coding, .reasoning => intent_raw * 5 + quality_raw * 3 + @min(35, tok_s / 3) + (if (drafts != .off) @as(u32, 15) else 0) + @min(40, parallel * 5) + @min(20, room_gib * 2) + tier_pts,
        .fast => intent_raw * 3 + quality_raw + @min(320, tok_s) + (switch (drafts) {
            .off => @as(u32, 0),
            .mtp => 60,
            .dflash2 => 45,
        }) + @min(100, parallel * 4) + @min(20, room_gib * 2) + tier_pts,
        .chat => intent_raw * 4 + quality_raw * 2 + @min(70, tok_s / 2) + (if (drafts != .off) @as(u32, 25) else 0) + @min(60, parallel * 4) + @min(30, room_gib * 2) + tier_pts,
        .vision => intent_raw * 5 + quality_raw * 2 + @min(50, tok_s / 2) + (if (drafts != .off) @as(u32, 20) else 0) + @min(50, parallel * 4) + @min(20, room_gib * 2) + tier_pts,
    };
    return @min(1000, total);
}

fn fitPriority(fit: FitTier) u8 {
    return switch (fit) {
        .optimal => 7,
        .comfortable => 6,
        .tight => 5,
        .cluster_required => 4,
        .too_large => 3,
        .unsupported_hardware => 2,
        .unsupported_backend => 1,
        .lossy_rejected => 0,
    };
}

fn lessThan(_: void, a: Recommendation, b: Recommendation) bool {
    if (a.fits != b.fits) return a.fits;
    if (a.score != b.score) return a.score > b.score;
    if (fitPriority(a.fit) != fitPriority(b.fit)) return fitPriority(a.fit) > fitPriority(b.fit);
    if (a.recommended_parallel != b.recommended_parallel) return a.recommended_parallel > b.recommended_parallel;
    if (a.est_tok_s != b.est_tok_s) return a.est_tok_s > b.est_tok_s;
    return std.mem.order(u8, a.candidate.id, b.candidate.id) == .lt;
}

/// Evaluates, deterministically ranks, and numbers all candidate models for the target machine and intent.
pub fn recommend(a: std.mem.Allocator, hw: HardwareProfile, intent: Intent, candidates: []const Candidate) ![]Recommendation {
    const out = try a.alloc(Recommendation, candidates.len);
    for (candidates, 0..) |c, i| out[i] = evaluate(hw, intent, c);
    std.mem.sort(Recommendation, out, {}, lessThan);
    var rank: u32 = 1;
    for (out) |*r| {
        if (r.fits) {
            r.rank = rank;
            rank += 1;
        } else {
            r.rank = 0;
        }
    }
    return out;
}

pub fn recommendDefault(a: std.mem.Allocator, hw: HardwareProfile, intent: Intent) ![]Recommendation {
    return recommend(a, hw, intent, &default_catalog);
}

pub fn bestFit(recs: []const Recommendation) ?Recommendation {
    for (recs) |r| if (r.fits) return r;
    return null;
}

fn gibs(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / @as(f64, @floatFromInt(GiB));
}

fn fitLabel(fit: FitTier) []const u8 {
    return switch (fit) {
        .optimal => "optimal",
        .comfortable => "comfortable",
        .tight => "tight",
        .cluster_required => "needs-nodes",
        .unsupported_backend => "no-backend",
        .unsupported_hardware => "wrong-hw",
        .lossy_rejected => "lossy-ref",
        .too_large => "too-large",
    };
}

/// Renders a clean, terminal-ready recommendation table shared across start, run, fit, and setup commands.
pub fn writeTable(recs: []const Recommendation, hw: HardwareProfile, intent: Intent, include_unfit: bool, writer: *std.Io.Writer) !void {
    try writer.print("Recommendations for {s} ({s}, {d:.0} GiB, intent={s}, exact=bit_exact kv=bf16)\n", .{ hw.name, @tagName(hw.backend), gibs(hw.total_mem_bytes), @tagName(intent) });
    var shown: usize = 0;
    for (recs) |r| {
        if (!include_unfit and !r.fits) continue;
        if (shown == 0) try writer.writeAll("RANK  MODEL                            FORMAT               FIT          PAR  CTX     DRAFTS   CHUNK  SPILL  FREE    TOK/S\n");
        shown += 1;
        const title = r.candidate.title[0..@min(r.candidate.title.len, 31)];
        const fmt = r.candidate.format[0..@min(r.candidate.format.len, 19)];
        if (r.fits) {
            try writer.print("{d:<4}  {s:<31}  {s:<19}  {s:<11}  {d:<3}  {d:<6}  {s:<7}  {d:<5}  {s:<5}  {d:>5.1}G  {d:>5}\n", .{ r.rank, title, fmt, fitLabel(r.fit), r.recommended_parallel, r.recommended_context, @tagName(r.recommended_drafts), r.recommended_prefill_chunk, @tagName(r.recommended_spill), gibs(r.headroom_bytes), r.est_tok_s });
        } else {
            try writer.print("-     {s:<31}  {s:<19}  {s:<11}  -    -       -        -      -       -      -\n", .{ title, fmt, fitLabel(r.fit) });
        }
    }
    if (shown == 0) {
        try writer.writeAll("No bit-exact catalog model fits this machine.\n");
        return;
    }
    if (bestFit(recs)) |top| {
        try writer.print("best: {s} ({s}) -> parallel={d}, context={d}, drafts={s}, prefill_chunk={d}, spill={s}\n", .{ top.candidate.id, top.candidate.repo, top.recommended_parallel, top.recommended_context, @tagName(top.recommended_drafts), top.recommended_prefill_chunk, @tagName(top.recommended_spill) });
        if (top.warning) |w| try writer.print("warning: {s}\n", .{w});
    }
}

const JsonRow = struct { rank: u32, id: []const u8, title: []const u8, format: []const u8, repo: []const u8, fit: []const u8, fits: bool, score: u32, exactness: []const u8, kv_precision: []const u8, usable_mem_bytes: u64, estimated_footprint_bytes: u64, headroom_bytes: u64, parallel: u32, context: u32, drafts: []const u8, prefill_chunk: u32, spill: []const u8, est_tok_s: u32, supports_vision: bool, min_nodes: u8, reason: []const u8, warning: ?[]const u8, recipe: []const u8 };

/// Serializes ranked recommendations as structured JSON for CLI, Web UI, and desktop app integration.
pub fn writeJson(a: std.mem.Allocator, recs: []const Recommendation, hw: HardwareProfile, intent: Intent, writer: *std.Io.Writer) !void {
    const rows = try a.alloc(JsonRow, recs.len);
    defer a.free(rows);
    var fitting_count: u32 = 0;
    for (recs, 0..) |r, i| {
        if (r.fits) fitting_count += 1;
        rows[i] = .{ .rank = r.rank, .id = r.candidate.id, .title = r.candidate.title, .format = r.candidate.format, .repo = r.candidate.repo, .fit = @tagName(r.fit), .fits = r.fits, .score = r.score, .exactness = r.exactness, .kv_precision = r.kv_precision, .usable_mem_bytes = r.usable_mem_bytes, .estimated_footprint_bytes = r.estimated_footprint_bytes, .headroom_bytes = r.headroom_bytes, .parallel = r.recommended_parallel, .context = r.recommended_context, .drafts = @tagName(r.recommended_drafts), .prefill_chunk = r.recommended_prefill_chunk, .spill = @tagName(r.recommended_spill), .est_tok_s = r.est_tok_s, .supports_vision = r.supports_vision_on_backend, .min_nodes = r.candidate.min_nodes, .reason = r.reason, .warning = r.warning, .recipe = r.candidate.recipe };
    }
    const best_id: ?[]const u8 = if (bestFit(recs)) |b| b.candidate.id else null;
    const payload = .{ .schema = @as(u32, 1), .intent = @tagName(intent), .exactness = "bit_exact", .kv_precision = "bf16", .best_id = best_id, .fitting_count = fitting_count, .hardware = .{ .name = hw.name, .backend = @tagName(hw.backend), .total_mem_bytes = hw.total_mem_bytes, .avail_mem_bytes = hw.avail_mem_bytes, .bandwidth_gbps = hw.bandwidth_gbps, .is_unified_memory = hw.is_unified_memory, .supports_metal4 = hw.supports_metal4, .sm_version = hw.sm_version, .device_count = hw.device_count, .node_count = hw.node_count }, .recommendations = rows };
    try std.json.Stringify.value(payload, .{}, writer);
}

pub fn toJsonAlloc(a: std.mem.Allocator, recs: []const Recommendation, hw: HardwareProfile, intent: Intent) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    try writeJson(a, recs, hw, intent, &out.writer);
    return out.toOwnedSlice();
}

test {
    _ = @import("fit_recommend_test.zig");
}
