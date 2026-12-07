//! Inkling 2 Mini on vulkan_tf as its importers see it: each name lives in an inkling2_NN or inkling2_model_NN part.
pub const std = @import("inkling2_01.zig").std;
pub const is_windows = @import("inkling2_01.zig").is_windows;
pub const NUM_LAYERS = @import("inkling2_01.zig").NUM_LAYERS;
pub const NUM_VISITS = @import("inkling2_01.zig").NUM_VISITS;
pub const HIDDEN_SIZE = @import("inkling2_01.zig").HIDDEN_SIZE;
pub const FFN_INTERMEDIATE = @import("inkling2_01.zig").FFN_INTERMEDIATE;
pub const NUM_EXPERTS = @import("inkling2_01.zig").NUM_EXPERTS;
pub const TOP_K = @import("inkling2_01.zig").TOP_K;
pub const NUM_HEADS = @import("inkling2_01.zig").NUM_HEADS;
pub const NUM_KV_HEADS = @import("inkling2_01.zig").NUM_KV_HEADS;
pub const HEAD_DIM = @import("inkling2_01.zig").HEAD_DIM;
pub const Q_DIM = @import("inkling2_01.zig").Q_DIM;
pub const KV_DIM = @import("inkling2_01.zig").KV_DIM;
pub const D_REL = @import("inkling2_01.zig").D_REL;
pub const REL_DIM = @import("inkling2_01.zig").REL_DIM;
pub const REL_EXTENT = @import("inkling2_01.zig").REL_EXTENT;
pub const SWA_WINDOW = @import("inkling2_01.zig").SWA_WINDOW;
pub const CONV_TAPS = @import("inkling2_01.zig").CONV_TAPS;
pub const DYN_CONV_DIM = @import("inkling2_01.zig").DYN_CONV_DIM;
pub const LOOP_START = @import("inkling2_01.zig").LOOP_START;
pub const LOOP_END = @import("inkling2_01.zig").LOOP_END;
pub const LOOP_CORE_LAYERS = @import("inkling2_01.zig").LOOP_CORE_LAYERS;
pub const LOOP_COUNT = @import("inkling2_01.zig").LOOP_COUNT;
pub const GATE_RANK = @import("inkling2_01.zig").GATE_RANK;
pub const QGRS_STRIDE = @import("inkling2_01.zig").QGRS_STRIDE;
pub const KV_FUSED_ROWS = @import("inkling2_01.zig").KV_FUSED_ROWS;
pub const DEFAULT_VOCAB = @import("inkling2_01.zig").DEFAULT_VOCAB;
pub const DEFAULT_UNPADDED_VOCAB = @import("inkling2_01.zig").DEFAULT_UNPADDED_VOCAB;
pub const DEFAULT_EOS_ID = @import("inkling2_01.zig").DEFAULT_EOS_ID;
pub const RMS_EPS = @import("inkling2_01.zig").RMS_EPS;
pub const MAX_PREFILL_CHUNK = @import("inkling2_01.zig").MAX_PREFILL_CHUNK;
pub const TOTAL_TILES_BUF_BYTES = @import("inkling2_01.zig").TOTAL_TILES_BUF_BYTES;
pub const DEFAULT_DSPARK_THRESH = @import("inkling2_01.zig").DEFAULT_DSPARK_THRESH;
pub const DEFAULT_DSPARK_GAMMA = @import("inkling2_01.zig").DEFAULT_DSPARK_GAMMA;
pub const DEFAULT_DFLASH2_GAMMA = @import("inkling2_01.zig").DEFAULT_DFLASH2_GAMMA;
pub const PACKED_ENTRY_COUNT = @import("inkling2_01.zig").PACKED_ENTRY_COUNT;
pub const KV_SPLIT_BYTE_OFF = @import("inkling2_01.zig").KV_SPLIT_BYTE_OFF;
pub const KV_SPLIT_BYTE_OFF_QK3 = @import("inkling2_01.zig").KV_SPLIT_BYTE_OFF_QK3;
pub const CONV_SITE_OFF_K = @import("inkling2_01.zig").CONV_SITE_OFF_K;
pub const CONV_SITE_OFF_V = @import("inkling2_01.zig").CONV_SITE_OFF_V;
pub const CONV_SITE_OFF_ATTN = @import("inkling2_01.zig").CONV_SITE_OFF_ATTN;
pub const CONV_SITE_OFF_MLP = @import("inkling2_01.zig").CONV_SITE_OFF_MLP;
pub const CONV_VISIT_STRIDE = @import("inkling2_01.zig").CONV_VISIT_STRIDE;
pub const SPLITK_BUF_BYTES = @import("inkling2_01.zig").SPLITK_BUF_BYTES;
pub const ATTN_MAX_SPLITS = @import("inkling2_01.zig").ATTN_MAX_SPLITS;
pub const ATTN_SPLIT_MAX_ROWS = @import("inkling2_01.zig").ATTN_SPLIT_MAX_ROWS;
pub const prefillChunkRows = @import("inkling2_01.zig").prefillChunkRows;
pub const Error = @import("inkling2_01.zig").Error;
pub const Stats = @import("inkling2_01.zig").Stats;
pub const SpeculativeStepResult = @import("inkling2_01.zig").SpeculativeStepResult;
pub const VisitInfo = @import("inkling2_01.zig").VisitInfo;
pub const isGlobalLayer = @import("inkling2_01.zig").isGlobalLayer;
pub const parseDsparkThreshold = @import("inkling2_01.zig").parseDsparkThreshold;
pub const computePrunedDraftCount = @import("inkling2_01.zig").computePrunedDraftCount;
pub const parseDsparkGamma = @import("inkling2_01.zig").parseDsparkGamma;
pub const computeOptimalDraftCountGamma = @import("inkling2_01.zig").computeOptimalDraftCountGamma;
pub const computeOptimalDraftCount = @import("inkling2_01.zig").computeOptimalDraftCount;
pub const selectDraftVerifyCountWithGamma = @import("inkling2_01.zig").selectDraftVerifyCountWithGamma;
pub const selectDraftVerifyCount = @import("inkling2_01.zig").selectDraftVerifyCount;
pub const computeSafeReachEarlyExitThresh = @import("inkling2_01.zig").computeSafeReachEarlyExitThresh;
pub const useFusedMoeGu = @import("inkling2_01.zig").useFusedMoeGu;
pub const useMoeDown64x128 = @import("inkling2_01.zig").useMoeDown64x128;
pub const useAtomicMoeDown = @import("inkling2_01.zig").useAtomicMoeDown;
pub const useParBucket = @import("inkling2_01.zig").useParBucket;
pub const useMoeDownF16 = @import("inkling2_01.zig").useMoeDownF16;
pub const useMoeK64 = @import("inkling2_01.zig").useMoeK64;
pub const useDenseK64 = @import("inkling2_01.zig").useDenseK64;
pub const useLdsV4 = @import("inkling2_01.zig").useLdsV4;
pub const useAttnBn64 = @import("inkling2_01.zig").useAttnBn64;
pub const useBucketGemvM4 = @import("inkling2_01.zig").useBucketGemvM4;
pub const useLoopCtrlQkvBlend = @import("inkling2_01.zig").useLoopCtrlQkvBlend;
pub const useLoopYF16 = @import("inkling2_01.zig").useLoopYF16;
pub const useAttnPrepPrefill = @import("inkling2_01.zig").useAttnPrepPrefill;
pub const useBgemvF16Act = @import("inkling2_01.zig").useBgemvF16Act;
pub const useDsparkOverlap = @import("inkling2_01.zig").useDsparkOverlap;
pub const useKvSplitK = @import("inkling2_01.zig").useKvSplitK;
pub const useWaveRmsNorm = @import("inkling2_01.zig").useWaveRmsNorm;
pub const useGemvRow2 = @import("inkling2_01.zig").useGemvRow2;
pub const useM8Burst = @import("inkling2_01.zig").useM8Burst;
pub const useIndirectMoe = @import("inkling2_01.zig").useIndirectMoe;
pub const useAttnBm64 = @import("inkling2_01.zig").useAttnBm64;
pub const useMoe128K32 = @import("inkling2_01.zig").useMoe128K32;
pub const packIndirectGridX = @import("inkling2_01.zig").packIndirectGridX;
pub const isExplicitNon64MoeTile = @import("inkling2_01.zig").isExplicitNon64MoeTile;
pub const selectFusedMoeTileM = @import("inkling2_01.zig").selectFusedMoeTileM;
pub const selectMoePrefillTileM = @import("inkling2_01.zig").selectMoePrefillTileM;
pub const DispatchEnv = @import("inkling2_01.zig").DispatchEnv;
pub const PipeFlags = @import("inkling2_01.zig").PipeFlags;
pub const DispatchConfig = @import("inkling2_02.zig").DispatchConfig;
pub const visitSchedule = @import("inkling2_02.zig").visitSchedule;
pub const buildCopyRowsF32 = @import("inkling2_02.zig").buildCopyRowsF32;
pub const buildZeroU32 = @import("inkling2_02.zig").buildZeroU32;
pub const buildSituF32 = @import("inkling2_02.zig").buildSituF32;
pub const win = @import("inkling2_02.zig").win;
pub const posix = @import("inkling2_02.zig").posix;
pub const currentPid = @import("inkling2_02.zig").currentPid;
pub const removeFilePath = @import("inkling2_02.zig").removeFilePath;
pub const atomicRenamePath = @import("inkling2_02.zig").atomicRenamePath;
pub const align256 = @import("inkling2_02.zig").align256;
pub const fnvUpdate = @import("inkling2_02.zig").fnvUpdate;
pub const computeFingerprint = @import("inkling2_02.zig").computeFingerprint;
pub const computeFingerprintFor = @import("inkling2_02.zig").computeFingerprintFor;
pub const cacheFilePath = @import("inkling2_02.zig").cacheFilePath;
pub const cacheFilePathFor = @import("inkling2_02.zig").cacheFilePathFor;
pub const PackKind = @import("inkling2_02.zig").PackKind;
pub const PackSpec = @import("inkling2_02.zig").PackSpec;
pub const buildPackSpecs = @import("inkling2_02.zig").buildPackSpecs;
pub const CacheStreamWriter = @import("inkling2_03.zig").CacheStreamWriter;
pub const ControllerWeights = @import("inkling2_03.zig").ControllerWeights;
pub const LayerWeights = @import("inkling2_03.zig").LayerWeights;
pub const Inkling2Weights = @import("inkling2_03.zig").Inkling2Weights;
pub const validateMetadata = @import("inkling2_04.zig").validateMetadata;
pub const requireTensor = @import("inkling2_04.zig").requireTensor;
pub const packSpecFromGguf = @import("inkling2_04.zig").packSpecFromGguf;
pub const Pipelines = @import("inkling2_04.zig").Pipelines;
pub const chooseSplitK = @import("inkling2_04.zig").chooseSplitK;
pub const PrefixSnapshot = @import("inkling2_05.zig").PrefixSnapshot;
pub const SharedPrefixHeader = @import("inkling2_05.zig").SharedPrefixHeader;
pub const shared_prefix_max_tokens = @import("inkling2_05.zig").shared_prefix_max_tokens;
pub const PrefixChecksum = @import("inkling2_05.zig").PrefixChecksum;
pub const readSnapshotBuffer = @import("inkling2_05.zig").readSnapshotBuffer;
pub const writeSnapshotBuffer = @import("inkling2_05.zig").writeSnapshotBuffer;
pub const writeSnapshotRange = @import("inkling2_05.zig").writeSnapshotRange;
pub const INITIAL_GLOBAL_RING = @import("inkling2_05.zig").INITIAL_GLOBAL_RING;
pub const Inkling2Model = @import("inkling2_05.zig").Inkling2Model;

/// Every source file of this module, for a cache key over the kernels' text.
pub const source_files = [_][]const u8{
    @embedFile("inkling2.zig"),
    @embedFile("inkling2_01.zig"),
    @embedFile("inkling2_02.zig"),
    @embedFile("inkling2_03.zig"),
    @embedFile("inkling2_04.zig"),
    @embedFile("inkling2_05.zig"),
    @embedFile("inkling2_06.zig"),
    @embedFile("inkling2_07.zig"),
    @embedFile("inkling2_08.zig"),
    @embedFile("inkling2_09.zig"),
    @embedFile("inkling2_model_01.zig"),
    @embedFile("inkling2_model_02.zig"),
    @embedFile("inkling2_model_03.zig"),
    @embedFile("inkling2_model_04.zig"),
    @embedFile("inkling2_model_05.zig"),
    @embedFile("inkling2_model_06.zig"),
    @embedFile("inkling2_model_07.zig"),
    @embedFile("inkling2_model_08.zig"),
};

// Resolves every re-export above, so a name moved or renamed in a part fails the host tests.
test {
    std.testing.refAllDecls(@This());
    _ = @import("inkling2_01.zig");
    _ = @import("inkling2_02.zig");
    _ = @import("inkling2_03.zig");
    _ = @import("inkling2_04.zig");
    _ = @import("inkling2_05.zig");
    _ = @import("inkling2_06.zig");
    _ = @import("inkling2_07.zig");
    _ = @import("inkling2_08.zig");
    _ = @import("inkling2_09.zig");
    _ = @import("inkling2_model_01.zig");
    _ = @import("inkling2_model_02.zig");
    _ = @import("inkling2_model_03.zig");
    _ = @import("inkling2_model_04.zig");
    _ = @import("inkling2_model_05.zig");
    _ = @import("inkling2_model_06.zig");
    _ = @import("inkling2_model_07.zig");
    _ = @import("inkling2_model_08.zig");
}
