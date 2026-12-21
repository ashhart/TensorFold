//! SiOQ v0.9.8 DeepSeek-V4.1-Flash EP cold CPT + optional DynaMoE hot MXFP4 CUDA runtime.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const tp = @import("tp");
const dk = @import("dsv41_kernels");
const Config = @import("config.zig").Config;
const sioq = core.sioq_v098_types;
const sioq_hi = core.sioq_v098_hi;
const proto = core.sioq_dynamoe_proto;
const lru = core.sioq_dynamoe_lru;

pub const types = @import("sioq_dynamoe_cuda_types.zig");
pub const cfg = @import("sioq_dynamoe_cuda_cfg.zig");
pub const upload = @import("sioq_dynamoe_cuda_upload.zig");
const open_mod = @import("sioq_dynamoe_cuda_open.zig");
const hot_mod = @import("sioq_dynamoe_cuda_hot.zig");
const dispatch_mod = @import("sioq_dynamoe_cuda_dispatch.zig");
const commit_mod = @import("sioq_dynamoe_cuda_commit.zig");

pub const CptExpertMeta = dk.release.sioq.CptExpertMeta;
pub const CPT_EXPERT_ELIDED_OFF = dk.release.sioq.CPT_EXPERT_ELIDED_OFF;
pub const MAX_LAYERS = types.MAX_LAYERS;
pub const STAGING_SLOTS = types.STAGING_SLOTS;
pub const MAX_WORKERS = types.MAX_WORKERS;
pub const MIN_LAYER_FLOOR = types.MIN_LAYER_FLOOR;
pub const GRACE_STEPS = types.GRACE_STEPS;
pub const OFF_W1P = types.OFF_W1P;
pub const OFF_W1S = types.OFF_W1S;
pub const OFF_W3P = types.OFF_W3P;
pub const OFF_W3S = types.OFF_W3S;
pub const OFF_W2P = types.OFF_W2P;
pub const OFF_W2S = types.OFF_W2S;
pub const OFF_W2S_REL = types.OFF_W2S_REL;
pub const SLOT_BYTES = types.SLOT_BYTES;
pub const Mode = types.Mode;
pub const CommitMode = types.CommitMode;
pub const LayerCold = types.LayerCold;
pub const hasPop25Pack = types.hasPop25Pack;
pub const hasMtpPack = types.hasMtpPack;
pub const parseHotSplitEnv = cfg.parseHotSplitEnv;
pub const parseModeEnv = cfg.parseModeEnv;
pub const parseCarveoutGibEnv = cfg.parseCarveoutGibEnv;
pub const computeAutoHotGib = cfg.computeAutoHotGib;
pub const parseHotGibStr = cfg.parseHotGibStr;
pub const parseHotGibEnv = cfg.parseHotGibEnv;
pub const agreeMinHotGib = cfg.agreeMinHotGib;
pub const isSupportedRateQ4 = cfg.isSupportedRateQ4;
pub const isSupportedMixedRateQ4 = cfg.isSupportedMixedRateQ4;
pub const expectedExpertDataBytes = cfg.expectedExpertDataBytes;
pub const expectedExpertScaleBytes = cfg.expectedExpertScaleBytes;
pub const validateElidePinnedW2 = cfg.validateElidePinnedW2;
pub const parseMixedExpertAux = cfg.parseMixedExpertAux;
pub const CompactedProjPlan = cfg.CompactedProjPlan;
pub const buildCompactedProjPlan = cfg.buildCompactedProjPlan;
pub const DispatchArgs = upload.DispatchArgs;

const DescEntry = types.DescEntry;
const HiLayerFile = types.HiLayerFile;
const PoolSlot = types.PoolSlot;
const StagingEntry = types.StagingEntry;
const SwapJob = types.SwapJob;
const SpinLock = types.SpinLock;
const PreElidePlan = upload.PreElidePlan;
const Q_CAP = types.Q_CAP;
const INVALID_SLOT = types.INVALID_SLOT;
const HotExpertPtrs = dk.release.sioq.HotExpertPtrs;

pub const DynaMoE = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    cuda_ctx: cuda.abi.Context,
    num_layers: u32,
    num_experts: u32,
    world: u32,
    ep_lo: u32,
    ep_len: u32,
    hidden: u32,
    inter: u32,
    topk: u32,
    swiglu_limit: f32,
    mode: Mode,
    hot_split: lru.HotSplit = .hybrid21,
    slab_layout: lru.SlabLayout = .{},
    commit_mode: CommitMode = .async,
    freeze: bool = false,
    elide_pinned_w2: bool = false,
    elided_w2_count: u32 = 0,
    elided_w2_bytes: u64 = 0,
    pin_pct: u32 = 70,
    pinned_slots: u32 = 0,
    has_sensitivity: bool = false,
    layer_psi: [MAX_LAYERS]f32 = @splat(1.0),

    cold_weights_sha256: [32]u8,
    cold_source_sha256: [32]u8 = @splat(0),
    cold_total_bytes: u64,
    layers: []LayerCold,
    // Optional compressed DSpark MTP routed experts (`moe_mtp*.sioq`, cold-only CPT-FP8 + ROW_U4_G128)
    mtp_layers: []LayerCold = &.{},
    mtp_ep_len: u32 = 0,
    mtp_topk: u32 = 0,
    mtp_cold_bytes: u64 = 0,

    // Optional SIOQHI01 hot lossless MXFP4 companion + fixed GPU pool
    hi_files: [MAX_LAYERS]HiLayerFile = @splat(.{}),
    has_hi: bool = false,
    hot_pool: ?cuda.DeviceBuffer = null,
    d_hot_tables: [MAX_LAYERS]?cuda.DeviceBuffer = @splat(null),
    h_hot_tables_raw: ?*anyopaque = null, // pinned host memory for async HtoD
    h_hot_tables: []HotExpertPtrs = &.{}, // [num_layers * ep_len]
    d_tally: ?cuda.DeviceBuffer = null,
    async_tally: bool = false,
    prefill_tally: bool = false,
    h_tally_raw: [2]?*anyopaque = .{ null, null },
    h_tally: [2][]u32 = .{ &.{}, &.{} },
    tally_ev: [2]?cuda.abi.Event = .{ null, null },
    tally_pending: [2]bool = .{ false, false },
    tally_is_prefill: [2]bool = .{ false, false },
    tally_steps: [2]u32 = .{ 0, 0 },
    tally_cur: u1 = 0,
    steps_accum: u32 = 0,
    accum_any_prefill: bool = false,
    chosen_hot_gib: u64 = 0,
    avail_gib_at_boot: ?u64 = null,

    total_slots: u32 = 0,
    active_slots: u32 = 0,
    slots: []PoolSlot = &.{},
    expert_to_slot: []u32 = &.{}, // [num_layers * ep_len] -> pool slot or INVALID_SLOT
    layer_hot_count: [MAX_LAYERS]u32 = @splat(0),
    sens_score: []f32 = &.{}, // [num_layers * ep_len]
    ewma: []f32 = &.{},
    hit_streak: []u16 = &.{},
    inflight: []bool = &.{},

    // Persistent background DMA worker state (adaptive mode)
    copy_streams: [MAX_WORKERS]?cuda.Stream = @splat(null),
    bounce_raws: [MAX_WORKERS]?*anyopaque = @splat(null),
    workers: [MAX_WORKERS]?std.Thread = @splat(null),
    ev_pool: [Q_CAP]?cuda.abi.Event = @splat(null),
    ev_cursor: usize = 0,
    max_prom_per_step: usize = 8,
    stop_flag: std.atomic.Value(bool) = .init(false),
    q_lock: SpinLock = .{},
    req_q: [Q_CAP]SwapJob = undefined,
    req_head: usize = 0,
    req_tail: usize = 0,
    done_q: [Q_CAP]SwapJob = undefined,
    done_head: usize = 0,
    done_tail: usize = 0,
    free_staging: [STAGING_SLOTS]StagingEntry = undefined,
    free_staging_head: u32 = 0,
    free_staging_tail: u32 = 0,

    // Stats & Soft-LRU / SIQPROF2 state
    lru_cfg: lru.SoftLruConfig = lru.SoftLruConfig.stepOnly(),
    proto_bank: ?proto.ProtoBank = null,
    last_prompt_sketch: [proto.SKETCH_DIM]f32 = @splat(0.0),
    has_prompt_sketch: bool = false,
    stats_verbose: bool = false,
    logged_step64: bool = false,
    step: u64 = 0,
    total_routed: u64 = 0,
    total_hits: u64 = 0,
    first64_routed: u64 = 0,
    first64_hits: u64 = 0,
    layer_routed: [MAX_LAYERS]u64 = @splat(0),
    layer_hits: [MAX_LAYERS]u64 = @splat(0),
    first64_layer_routed: [MAX_LAYERS]u64 = @splat(0),
    first64_layer_hits: [MAX_LAYERS]u64 = @splat(0),
    promotions: u64 = 0,
    evictions: u64 = 0,
    soft_lru_evictions: u64 = 0,
    proto_switch_hits: u64 = 0,
    proto_preloads: u64 = 0,
    pread_errors: u64 = 0,

    pub const open = open_mod.open;
    pub const loadMtpPack = hot_mod.loadMtpPack;
    pub const initHotCompanion = hot_mod.initHotCompanion;
    pub const loadSensitivity = dispatch_mod.loadSensitivity;
    pub const prewarmPool = dispatch_mod.prewarmPool;
    pub const dispatch = dispatch_mod.dispatch;
    pub const freeStagingCount = dispatch_mod.freeStagingCount;
    pub const pushFreeStaging = dispatch_mod.pushFreeStaging;
    pub const popFreeStaging = dispatch_mod.popFreeStaging;
    pub const pushFrontFreeStaging = dispatch_mod.pushFrontFreeStaging;
    pub const commitDoneJobs = dispatch_mod.commitDoneJobs;
    pub const discardTally = commit_mod.discardTally;
    pub const stepAndCommit = commit_mod.stepAndCommit;
    pub const processTallySample = commit_mod.processTallySample;
    pub const logHitStats = commit_mod.logHitStats;
    pub const deinit = commit_mod.deinit;
};

test {
    _ = @import("sioq_dynamoe_cuda_test.zig");
}
