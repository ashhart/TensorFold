//! SiOQ v0.9.8 DeepSeek-V4.1-Flash zero-copy cold + SIOQHI01 DynaMoE hot Metal runtime.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const host = @import("dsv41");
const experts_mod = @import("experts.zig");
const weights_mod = @import("weights.zig");
const proto = core.sioq_dynamoe_proto;
const lru = core.sioq_dynamoe_lru;
const Config = host.config.Config;
const ExpertPtrs = experts_mod.ExpertPtrs;

pub const meta = @import("sioq_dynamoe_meta.zig");
pub const cfg = @import("sioq_dynamoe_cfg.zig");
const open_mod = @import("sioq_dynamoe_open.zig");
const hot_mod = @import("sioq_dynamoe_hot.zig");
const worker_mod = @import("sioq_dynamoe_worker.zig");
const encode_mod = @import("sioq_dynamoe_encode.zig");
const commit_mod = @import("sioq_dynamoe_commit.zig");

pub const MAX_LAYERS = meta.MAX_LAYERS;
pub const MAX_EXPERTS = meta.MAX_EXPERTS;
pub const STAGING_SLOTS = meta.STAGING_SLOTS;
pub const MIN_LAYER_FLOOR = meta.MIN_LAYER_FLOOR;
pub const GRACE_STEPS = meta.GRACE_STEPS;
pub const OFF_W1P = meta.OFF_W1P;
pub const OFF_W1S = meta.OFF_W1S;
pub const OFF_W3P = meta.OFF_W3P;
pub const OFF_W3S = meta.OFF_W3S;
pub const OFF_W2P = meta.OFF_W2P;
pub const OFF_W2S = meta.OFF_W2S;
pub const OFF_W2S_REL = meta.OFF_W2S_REL;
pub const SLOT_BYTES = meta.SLOT_BYTES;
pub const Mode = meta.Mode;
pub const CommitMode = meta.CommitMode;
pub const MixedExpertMeta = meta.MixedExpertMeta;
pub const TensorView = meta.TensorView;
pub const LayerViews = meta.LayerViews;
pub const validateColdShardHeader = meta.validateColdShardHeader;
pub const validateHiHeaderFd = meta.validateHiHeaderFd;
pub const fillSigns = meta.fillSigns;
pub const fillCptLut12 = meta.fillCptLut12;
pub const fillCptLut12I8 = meta.fillCptLut12I8;
pub const CPT_LUT_FP8_E4M3 = meta.CPT_LUT_FP8_E4M3;
pub const cptFp8ToF32 = meta.cptFp8ToF32;
pub const cptEvalFp8F32 = meta.cptEvalFp8F32;
pub const fillCptLut12Fp8 = meta.fillCptLut12Fp8;
pub const hasPop25Pack = meta.hasPop25Pack;
pub const parseHotSplitEnv = cfg.parseHotSplitEnv;
pub const AUTO_TRUNK_AND_HEADROOM_GIB = cfg.AUTO_TRUNK_AND_HEADROOM_GIB;
pub const AUTO_HOT_GIB_CAP = cfg.AUTO_HOT_GIB_CAP;
pub const computeAutoHotGib = cfg.computeAutoHotGib;
pub const parseHotGibStr = cfg.parseHotGibStr;
pub const CptNaxChoice = cfg.CptNaxChoice;
pub const selectCptNaxTiled = cfg.selectCptNaxTiled;
pub const isSupportedRateQ4 = cfg.isSupportedRateQ4;
pub const isSupportedMixedRateQ4 = cfg.isSupportedMixedRateQ4;
pub const expectedExpertDataBytes = cfg.expectedExpertDataBytes;
pub const expectedExpertScaleBytes = cfg.expectedExpertScaleBytes;
pub const parseMixedExpertAux = cfg.parseMixedExpertAux;

const ColdShard = meta.ColdShard;
const HiLayerFile = meta.HiLayerFile;
const PoolSlot = meta.PoolSlot;
const SwapJob = meta.SwapJob;
const SpinLock = meta.SpinLock;
const Q_CAP = meta.Q_CAP;

pub const DynaMoE = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    num_layers: u32,
    num_experts: u32,
    hidden: u32,
    inter: u32,
    topk: u32,
    swiglu_limit: f32,
    mode: Mode,
    hot_split: lru.HotSplit = .hybrid21,
    slab_layout: lru.SlabLayout = .{},
    commit_mode: CommitMode = .async,
    freeze: bool = false,
    /// When false (default, P14 exllamav3 #764 / ds41-gufo E105), prefill bursts never update decode EWMA/streaks or
    prefill_promote: bool = false,
    pin_pct: u32 = 70,
    pinned_slots: u32 = 0,
    has_sensitivity: bool = false,
    layer_psi: [MAX_LAYERS]f32 = @splat(1.0),
    dump_tally_path: ?[:0]u8 = null,
    expert_routed_total: []u64 = &.{},

    // Cold POP25 SIOQ0001 shards (zero-copy mmap -> MTLBuffer)
    cold_shards: []ColdShard,
    cold_weights_sha256: [32]u8,
    cold_source_sha256: [32]u8 = @splat(0),
    cold_total_bytes: u64,
    layers: []LayerViews,
    signs_buf: mtl.Buffer,
    mixed_meta_buf: mtl.Buffer,
    cpt_lut12: mtl.Buffer,
    cpt_lut12_fp8: mtl.Buffer,
    cpt_lut12_i8: mtl.Buffer,

    // Scratch buffers for cold POP25 forward (pre-sized to prompt chunk rows; retired buffers kept alive until deinit)
    x_rot: mtl.Buffer,
    act_rot: mtl.Buffer,
    cpt_tiles: mtl.Buffer,
    iota_buf: mtl.Buffer,
    scratch_max_rows: u32,
    retired_scratch: std.ArrayList(mtl.Buffer) = .empty,

    // Routing tally buffer [num_layers * num_experts] u32
    tally_buf: mtl.Buffer,

    // Compiled Metal 4.1 POP25 + MMA + NAX + tally pipelines
    p_fwht_x: mtl.Pipeline,
    p_inv_fwht_yr: mtl.Pipeline,
    p_combine_inv_fwht: mtl.Pipeline,
    p_cpt_tiles: ?mtl.Pipeline = null,
    p_up: mtl.Pipeline,
    p_up_mma: mtl.Pipeline,
    p_up_nax: ?mtl.Pipeline = null,
    p_up_nax64: ?mtl.Pipeline = null,
    p_up_nax128_i8: ?mtl.Pipeline = null,
    p_up_nax_bf64: ?mtl.Pipeline = null,
    p_up_dec_s32: ?mtl.Pipeline = null,
    p_up_dec_s32_f16: ?mtl.Pipeline = null,
    p_down: mtl.Pipeline,
    p_down_mma: mtl.Pipeline,
    p_down_nax: ?mtl.Pipeline = null,
    p_down_nax64: ?mtl.Pipeline = null,
    p_down_nax128_i8: ?mtl.Pipeline = null,
    p_down_nax_h64: ?mtl.Pipeline = null,
    p_down_dec_s32: ?mtl.Pipeline = null,
    p_down_dec_s32_f16: ?mtl.Pipeline = null,
    use_cpt_nax: bool = false,
    use_cpt_nax_i8: bool = false,
    use_cpt_nax_bf64: bool = false,
    use_cpt_s32: bool = true,
    use_w2_amort: bool = true,
    p_tally: mtl.Pipeline,

    // Hot lossless MXFP4 SIOQHI01 companion + single fixed wired MTLBuffer pool
    hi_files: [MAX_LAYERS]HiLayerFile = @splat(.{}),
    has_hi: bool = false,
    use_e8m0_lut: bool = false,
    overflow_scale_bufs: std.ArrayList(mtl.Buffer) = .empty,
    hot_pool: ?mtl.Buffer = null,
    hot_pool_gpu_addr: u64 = 0,
    total_slots: u32 = 0,
    active_slots: u32 = 0,
    slots: []PoolSlot = &.{},
    expert_to_slot: []u32 = &.{}, // [num_layers * num_experts] -> slot idx or INVALID_SLOT
    layer_hot_count: [MAX_LAYERS]u32 = @splat(0),
    sens_score: []f32 = &.{},
    ewma: []f32 = &.{},
    hit_streak: []u16 = &.{},
    inflight: []bool = &.{},

    // Async F_NOCACHE pread worker state
    stop_flag: std.atomic.Value(bool) = .init(false),
    engram_busy: std.atomic.Value(bool) = .init(false),
    workers: [2]?std.Thread = .{ null, null },
    max_prom_per_step: usize = 8,
    q_lock: SpinLock = .{},
    req_q: [Q_CAP]SwapJob = undefined,
    req_head: usize = 0,
    req_tail: usize = 0,
    done_q: [Q_CAP]SwapJob = undefined,
    done_head: usize = 0,
    done_tail: usize = 0,
    free_staging: [STAGING_SLOTS]u32 = undefined,
    free_staging_len: u32 = 0,

    // Stats & Soft-LRU / SIQPROF2 state
    lru_cfg: lru.SoftLruConfig = lru.SoftLruConfig.stepOnly(),
    proto_bank: ?proto.ProtoBank = null,
    last_prompt_sketch: [proto.SKETCH_DIM]f32 = @splat(0.0),
    has_prompt_sketch: bool = false,
    chosen_hot_gib: u64 = 0,
    ws_gib_at_boot: u64 = 0,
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
    pub const initHotCompanion = hot_mod.initHotCompanion;
    pub const setEngramBusy = worker_mod.setEngramBusy;
    pub const collectBuffers = worker_mod.collectBuffers;
    pub const ensureScratch = worker_mod.ensureScratch;
    pub const useColdResources = worker_mod.useColdResources;
    pub const shouldTallyPrefill = encode_mod.shouldTallyPrefill;
    pub const encodeTally = encode_mod.encodeTally;
    pub const canAmortizeDownRot = encode_mod.canAmortizeDownRot;
    pub const encodeInvFwhtYr = encode_mod.encodeInvFwhtYr;
    pub const encodeCombineInvFwht = encode_mod.encodeCombineInvFwht;
    pub const needsFwhtX = encode_mod.needsFwhtX;
    pub const encodeFwhtX = encode_mod.encodeFwhtX;
    pub const encodeUp = encode_mod.encodeUp;
    pub const encodeDown = encode_mod.encodeDown;
    pub const stepAndCommit = commit_mod.stepAndCommit;
    pub const deinit = commit_mod.deinit;
};

test {
    _ = @import("sioq_dynamoe_test_host.zig");
}
