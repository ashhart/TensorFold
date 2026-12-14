//! Part 6 of 9 of inkling2.zig: tests.
const kops = @import("kernels_ops.zig");
const kpack = @import("kernels_pack.zig");
const kink2 = @import("kernels_inkling2.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");
const kdsp = @import("kernels_dspark.zig");
const dspark = @import("dspark.zig");
const ceilDiv = kink2.ceilDiv;
const ATTN_MAX_SPLITS = @import("inkling2_01.zig").ATTN_MAX_SPLITS;
const ATTN_SPLIT_MAX_ROWS = @import("inkling2_01.zig").ATTN_SPLIT_MAX_ROWS;
const CONV_VISIT_STRIDE = @import("inkling2_01.zig").CONV_VISIT_STRIDE;
const DEFAULT_DSPARK_GAMMA = @import("inkling2_01.zig").DEFAULT_DSPARK_GAMMA;
const DEFAULT_UNPADDED_VOCAB = @import("inkling2_01.zig").DEFAULT_UNPADDED_VOCAB;
const DispatchConfig = @import("inkling2_02.zig").DispatchConfig;
const FFN_INTERMEDIATE = @import("inkling2_01.zig").FFN_INTERMEDIATE;
const GATE_RANK = @import("inkling2_01.zig").GATE_RANK;
const HIDDEN_SIZE = @import("inkling2_01.zig").HIDDEN_SIZE;
const Inkling2Model = @import("inkling2_05.zig").Inkling2Model;
const Inkling2Weights = @import("inkling2_03.zig").Inkling2Weights;
const KV_DIM = @import("inkling2_01.zig").KV_DIM;
const MAX_PREFILL_CHUNK = @import("inkling2_01.zig").MAX_PREFILL_CHUNK;
const NUM_EXPERTS = @import("inkling2_01.zig").NUM_EXPERTS;
const PipeFlags = @import("inkling2_01.zig").PipeFlags;
const Pipelines = @import("inkling2_04.zig").Pipelines;
const QGRS_STRIDE = @import("inkling2_01.zig").QGRS_STRIDE;
const Q_DIM = @import("inkling2_01.zig").Q_DIM;
const SPLITK_BUF_BYTES = @import("inkling2_01.zig").SPLITK_BUF_BYTES;
const SWA_WINDOW = @import("inkling2_01.zig").SWA_WINDOW;
const TOP_K = @import("inkling2_01.zig").TOP_K;
const TOTAL_TILES_BUF_BYTES = @import("inkling2_01.zig").TOTAL_TILES_BUF_BYTES;
const align256 = @import("inkling2_02.zig").align256;
const chooseSplitK = @import("inkling2_04.zig").chooseSplitK;
const computeOptimalDraftCount = @import("inkling2_01.zig").computeOptimalDraftCount;
const computeOptimalDraftCountGamma = @import("inkling2_01.zig").computeOptimalDraftCountGamma;
const isExplicitNon64MoeTile = @import("inkling2_01.zig").isExplicitNon64MoeTile;
const packIndirectGridX = @import("inkling2_01.zig").packIndirectGridX;
const parseDsparkGamma = @import("inkling2_01.zig").parseDsparkGamma;
const selectDraftVerifyCount = @import("inkling2_01.zig").selectDraftVerifyCount;
const selectDraftVerifyCountWithGamma = @import("inkling2_01.zig").selectDraftVerifyCountWithGamma;
const selectFusedMoeTileM = @import("inkling2_01.zig").selectFusedMoeTileM;
const selectMoePrefillTileM = @import("inkling2_01.zig").selectMoePrefillTileM;
const std = @import("inkling2_01.zig").std;
const useAtomicMoeDown = @import("inkling2_01.zig").useAtomicMoeDown;
const useBucketGemvM4 = @import("inkling2_01.zig").useBucketGemvM4;
const useDenseK64 = @import("inkling2_01.zig").useDenseK64;
const useFusedMoeGu = @import("inkling2_01.zig").useFusedMoeGu;
const useGemvRow2 = @import("inkling2_01.zig").useGemvRow2;
const useIndirectMoe = @import("inkling2_01.zig").useIndirectMoe;
const useKvSplitK = @import("inkling2_01.zig").useKvSplitK;
const useLdsV4 = @import("inkling2_01.zig").useLdsV4;
const useM8Burst = @import("inkling2_01.zig").useM8Burst;
const useMoeDown64x128 = @import("inkling2_01.zig").useMoeDown64x128;
const useMoeDownF16 = @import("inkling2_01.zig").useMoeDownF16;
const useMoeK64 = @import("inkling2_01.zig").useMoeK64;
const useParBucket = @import("inkling2_01.zig").useParBucket;
const useWaveRmsNorm = @import("inkling2_01.zig").useWaveRmsNorm;

test "inkling2 optimal expected tok/s draft length and env override" {
    const hi = [_]f32{ 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99 };
    try std.testing.expectEqual(@as(usize, 7), computeOptimalDraftCount(&hi));
    try std.testing.expectEqual(@as(usize, 7), selectDraftVerifyCount(&hi, null));
    try std.testing.expectEqual(@as(usize, 7), selectDraftVerifyCountWithGamma(&hi, null, null));

    const rebound = [_]f32{ 0.54, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99 };
    const rebound_k = computeOptimalDraftCount(&rebound);
    try std.testing.expect(rebound_k >= 4);
    try std.testing.expectEqual(rebound_k, selectDraftVerifyCount(&rebound, null));
    try std.testing.expectEqual(rebound_k, selectDraftVerifyCount(&rebound, " \t\n"));
    try std.testing.expectEqual(@as(usize, 0), selectDraftVerifyCount(&rebound, "0.55"));
    try std.testing.expectEqual(@as(usize, 0), selectDraftVerifyCountWithGamma(&rebound, "0.55", "1.0"));

    const low = [_]f32{ 0.30, 0.20 };
    try std.testing.expectEqual(@as(usize, 0), computeOptimalDraftCount(&low));
    try std.testing.expectEqual(@as(usize, 2), selectDraftVerifyCount(&low, "0.0"));

    const tail_drop = [_]f32{ 0.99, 0.99, 0.10 };
    try std.testing.expectEqual(@as(usize, 2), computeOptimalDraftCount(&tail_drop));

    const mid = [_]f32{ 0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70 };
    const k_g1 = computeOptimalDraftCountGamma(&mid, 1.0);
    const k_gdef = computeOptimalDraftCountGamma(&mid, DEFAULT_DSPARK_GAMMA);
    const k_ghi = computeOptimalDraftCountGamma(&mid, 3.0);
    try std.testing.expect(k_g1 >= k_gdef);
    try std.testing.expect(k_gdef >= k_ghi);
    try std.testing.expectEqual(k_g1, selectDraftVerifyCountWithGamma(&mid, null, "1.0"));
    try std.testing.expectEqual(k_ghi, selectDraftVerifyCountWithGamma(&mid, " ", "3.0"));
    try std.testing.expectEqual(k_gdef, computeOptimalDraftCountGamma(&mid, std.math.nan(f32)));
    try std.testing.expectEqual(k_gdef, computeOptimalDraftCountGamma(&mid, -1.0));

    const empty: []const f32 = &.{};
    try std.testing.expectEqual(@as(usize, 0), computeOptimalDraftCount(empty));

    const with_nan = [_]f32{ 0.99, std.math.nan(f32), 0.99 };
    try std.testing.expectEqual(@as(usize, 1), computeOptimalDraftCount(&with_nan));

    const with_zero = [_]f32{ 0.99, 0.0, 0.99 };
    try std.testing.expectEqual(@as(usize, 1), computeOptimalDraftCount(&with_zero));

    const with_neg = [_]f32{ 0.99, -0.25, 0.99 };
    try std.testing.expectEqual(@as(usize, 1), computeOptimalDraftCount(&with_neg));

    const clamped = [_]f32{ 1.5, 1.5 };
    try std.testing.expectEqual(@as(usize, 2), computeOptimalDraftCount(&clamped));
}

test "inkling2 fused moe gu selection and wave 10 tile constants" {
    try std.testing.expect(!useFusedMoeGu(383, null, true));
    try std.testing.expect(!useFusedMoeGu(383, "1", true));
    try std.testing.expect(!useFusedMoeGu(2048, null, false));
    try std.testing.expect(!useFusedMoeGu(2048, "1", false));
    try std.testing.expect(useFusedMoeGu(384, null, true));
    try std.testing.expect(useFusedMoeGu(2048, null, true));
    try std.testing.expect(useFusedMoeGu(2048, " 1\n", true));
    try std.testing.expect(!useFusedMoeGu(2048, "0", true));
    try std.testing.expect(!useFusedMoeGu(384, " 0\r\n", true));
    try std.testing.expect(useFusedMoeGu(512, "", true));
    try std.testing.expect(useFusedMoeGu(512, "invalid", true));

    try std.testing.expect(!isExplicitNon64MoeTile(null));
    try std.testing.expect(!isExplicitNon64MoeTile(""));
    try std.testing.expect(!isExplicitNon64MoeTile("64"));
    try std.testing.expect(!isExplicitNon64MoeTile("invalid"));
    try std.testing.expect(isExplicitNon64MoeTile("128"));
    try std.testing.expect(isExplicitNon64MoeTile(" 128\n"));
    try std.testing.expect(isExplicitNon64MoeTile("32"));
    try std.testing.expect(isExplicitNon64MoeTile("16"));

    try std.testing.expectEqual(@as(u32, 32), kink2.ATTN_PREFILL_TILE_M);
    try std.testing.expectEqual(@as(u32, 128), kink2.SHORT_CONV_PREFILL_TILE_C);
    try std.testing.expectEqual(@as(u32, 32), kink2.SHORT_CONV_PREFILL_TILE_R);
    try std.testing.expectEqual(@as(u32, 64), kprefill.WMMA_TILE_M64);
    try std.testing.expectEqual(@as(u32, 128), kprefill.WMMA_TILE_M128);
    try std.testing.expectEqual(@as(u32, 64), kprefill.WMMA_TILE_N);
}

test "inkling2 fused moe 128x64 vs 64x64 selection and overrides" {
    try std.testing.expectEqual(@as(?u32, null), selectFusedMoeTileM(383, null, null, true, true));
    try std.testing.expectEqual(@as(?u32, 64), selectFusedMoeTileM(384, null, null, true, true));
    try std.testing.expectEqual(@as(?u32, 64), selectFusedMoeTileM(512, null, null, true, true));
    try std.testing.expectEqual(@as(?u32, 64), selectFusedMoeTileM(1023, null, null, true, true));
    try std.testing.expectEqual(@as(?u32, 64), selectFusedMoeTileM(1024, null, null, true, true));
    try std.testing.expectEqual(@as(?u32, 64), selectFusedMoeTileM(2048, null, null, true, true));
    try std.testing.expectEqual(@as(?u32, 64), selectFusedMoeTileM(2048, null, null, true, false));
    try std.testing.expectEqual(@as(?u32, null), selectFusedMoeTileM(2048, null, null, false, false));

    try std.testing.expectEqual(@as(?u32, null), selectFusedMoeTileM(2048, "0", null, true, true));
    try std.testing.expectEqual(@as(?u32, null), selectFusedMoeTileM(2048, " 0\n", "128", true, true));
    try std.testing.expectEqual(@as(?u32, null), selectFusedMoeTileM(2048, "0", "64", true, true));

    try std.testing.expectEqual(@as(?u32, null), selectFusedMoeTileM(2048, null, "16", true, true));
    try std.testing.expectEqual(@as(?u32, null), selectFusedMoeTileM(2048, null, "32", true, true));
    try std.testing.expectEqual(@as(?u32, 64), selectFusedMoeTileM(2048, null, "64", true, true));
    try std.testing.expectEqual(@as(?u32, null), selectFusedMoeTileM(2048, null, "64", false, true));
    try std.testing.expectEqual(@as(?u32, 128), selectFusedMoeTileM(512, null, "128", true, true));
    try std.testing.expectEqual(@as(?u32, 128), selectFusedMoeTileM(2048, "1", " 128\n", true, true));
    try std.testing.expectEqual(@as(?u32, null), selectFusedMoeTileM(2048, null, "128", true, false));
    try std.testing.expectEqual(@as(?u32, 64), selectFusedMoeTileM(2048, "1", "invalid", true, true));
}

test "inkling2 moe prefill tile_m selection and wave 7 scratch bounds" {
    try std.testing.expectEqual(@as(u32, 2048), MAX_PREFILL_CHUNK);
    try std.testing.expectEqual(@as(u32, 8), ATTN_SPLIT_MAX_ROWS);

    try std.testing.expectEqual(@as(u32, 16), selectMoePrefillTileM(64, null, true, true, true));
    try std.testing.expectEqual(@as(u32, 32), selectMoePrefillTileM(192, null, true, true, true));
    try std.testing.expectEqual(@as(u32, 32), selectMoePrefillTileM(383, null, true, true, true));
    try std.testing.expectEqual(@as(u32, 64), selectMoePrefillTileM(384, null, true, true, true));
    try std.testing.expectEqual(@as(u32, 64), selectMoePrefillTileM(512, null, true, true, true));
    try std.testing.expectEqual(@as(u32, 64), selectMoePrefillTileM(640, null, true, true, true));
    try std.testing.expectEqual(@as(u32, 128), selectMoePrefillTileM(1536, null, true, true, true));
    try std.testing.expectEqual(@as(u32, 128), selectMoePrefillTileM(2048, null, true, true, true));
    try std.testing.expectEqual(@as(u32, 64), selectMoePrefillTileM(2048, null, true, true, false));
    try std.testing.expectEqual(@as(u32, 128), selectMoePrefillTileM(128, "128", true, true, true));
    try std.testing.expectEqual(@as(u32, 64), selectMoePrefillTileM(2048, " 64\n", true, true, true));
    try std.testing.expectEqual(@as(u32, 32), selectMoePrefillTileM(2048, "32", true, true, true));
    try std.testing.expectEqual(@as(u32, 16), selectMoePrefillTileM(2048, "16", true, true, true));
    try std.testing.expectEqual(@as(u32, 64), selectMoePrefillTileM(512, "128", true, true, false));
    try std.testing.expectEqual(@as(u32, 128), selectMoePrefillTileM(2048, "invalid", true, true, true));

    const cap_tiles = kink2.maxBucketTiles(MAX_PREFILL_CHUNK, TOP_K);
    try std.testing.expect(cap_tiles >= kprefill.maxBucketTilesTiled(8, TOP_K, kprefill.MOE_BUCKET_GEMV_TILE_M));
    try std.testing.expect(cap_tiles >= kprefill.maxBucketTilesTiled(MAX_PREFILL_CHUNK, TOP_K, 16));
    try std.testing.expect(cap_tiles >= kprefill.maxBucketTilesTiled(MAX_PREFILL_CHUNK, TOP_K, 32));
    try std.testing.expect(cap_tiles >= kprefill.maxBucketTilesTiled(MAX_PREFILL_CHUNK, TOP_K, 64));
    try std.testing.expect(cap_tiles >= kprefill.maxBucketTilesTiled(MAX_PREFILL_CHUNK, TOP_K, 128));
}

test "inkling2 splitk and decl check" {
    try std.testing.expectEqual(@as(u32, 4), chooseSplitK(HIDDEN_SIZE, QGRS_STRIDE, 8, SPLITK_BUF_BYTES));
    try std.testing.expectEqual(@as(u32, 4), chooseSplitK(Q_DIM, HIDDEN_SIZE, 16, SPLITK_BUF_BYTES));
    try std.testing.expectEqual(@as(u32, 1), chooseSplitK(HIDDEN_SIZE, DEFAULT_UNPADDED_VOCAB, 1, SPLITK_BUF_BYTES));
    try std.testing.expectEqual(@as(usize, 79_872), CONV_VISIT_STRIDE);
    std.testing.refAllDecls(Inkling2Model);
    std.testing.refAllDecls(Inkling2Weights);
    std.testing.refAllDecls(Pipelines);
}

test "inkling2 wave 12 compact msg weights, loop ctrl wmma, down gemv, and argmax invariants" {
    const msg_w_bytes: usize = @as(usize, kink2.LOOP_MSG_COUNT) * @as(usize, MAX_PREFILL_CHUNK) * 2 * 4;
    try std.testing.expectEqual(@as(usize, 786_432), msg_w_bytes);
    try std.testing.expectEqual(@as(u32, 64), kprefill.LOOP_CTRL_WMMA_TILE_M);
    try std.testing.expectEqual(@as(u32, 64), kprefill.LOOP_CTRL_WMMA_TILE_N);
    try std.testing.expectEqual(@as(u32, 36), ceilDiv(HIDDEN_SIZE, kprefill.LOOP_CTRL_WMMA_TILE_N));
    try std.testing.expectEqual(@as(u32, 32), ceilDiv(MAX_PREFILL_CHUNK, kprefill.LOOP_CTRL_WMMA_TILE_M));
    try std.testing.expectEqual(@as(u32, 8), kprefill.MOE_DOWN_GEMV_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 8), kink2.MOE_DOWN_GEMV_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 4), kprefill.MOE_GEMV_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 4), kink2.MOE_GEMV_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 288), ceilDiv(HIDDEN_SIZE, kink2.MOE_DOWN_GEMV_ROWS_PER_WG));
    try std.testing.expectEqual(@as(u32, 288), ceilDiv(HIDDEN_SIZE, kprefill.MOE_DOWN_GEMV_ROWS_PER_WG));
    try std.testing.expectEqual(@as(u32, 64), kink2.ARGMAX_STAGE0_GROUPS);
    const argmax_stage_bytes: usize = @as(usize, MAX_PREFILL_CHUNK) * @as(usize, kink2.ARGMAX_STAGE0_GROUPS) * 4;
    try std.testing.expectEqual(@as(usize, 524_288), argmax_stage_bytes);
    const qkv_down_sk_bytes: usize = 3 * align256(4 * @as(usize, MAX_PREFILL_CHUNK) * @as(usize, GATE_RANK) * 4);
    const ffn_down_sk_bytes: usize = align256(8 * @as(usize, MAX_PREFILL_CHUNK) * @as(usize, GATE_RANK) * 4);
    const rtr_sk_bytes: usize = align256(4 * @as(usize, MAX_PREFILL_CHUNK) * @as(usize, NUM_EXPERTS) * 4);
    try std.testing.expect(qkv_down_sk_bytes <= SPLITK_BUF_BYTES);
    try std.testing.expect(ffn_down_sk_bytes <= SPLITK_BUF_BYTES);
    try std.testing.expect(rtr_sk_bytes <= SPLITK_BUF_BYTES);
}

test "inkling2 wave 14 attn tile_m, moe 64x128 down selection, and fused qkv norm stride invariants" {
    try std.testing.expectEqual(@as(u32, 32), kink2.ATTN_PREFILL_TILE_M);
    try std.testing.expectEqual(@as(u32, 64), ceilDiv(MAX_PREFILL_CHUNK, kink2.ATTN_PREFILL_TILE_M));
    try std.testing.expectEqual(@as(u32, 128), kprefill.WMMA_TILE_N128);
    try std.testing.expectEqual(@as(u32, 18), ceilDiv(HIDDEN_SIZE, kprefill.WMMA_TILE_N128));

    try std.testing.expect(useMoeDown64x128(64, null, true));
    try std.testing.expect(useMoeDown64x128(64, "0", true));
    try std.testing.expect(useMoeDown64x128(64, "", true));
    try std.testing.expect(useMoeDown64x128(64, "invalid", true));
    try std.testing.expect(!useMoeDown64x128(64, "1", true));
    try std.testing.expect(!useMoeDown64x128(64, " 1\r\n", true));
    try std.testing.expect(!useMoeDown64x128(64, null, false));
    try std.testing.expect(!useMoeDown64x128(128, null, true));
    try std.testing.expect(!useMoeDown64x128(32, null, true));
    try std.testing.expect(!useMoeDown64x128(16, null, true));

    const row_hm_f16_bytes: usize = 2 * @as(usize, HIDDEN_SIZE) * 2;
    try std.testing.expectEqual(@as(usize, 9_216), row_hm_f16_bytes);
    try std.testing.expectEqual(@as(usize, 0), row_hm_f16_bytes % 256);
    const max_hm_f16_stride: usize = @as(usize, MAX_PREFILL_CHUNK) * row_hm_f16_bytes;
    try std.testing.expectEqual(@as(usize, 18_874_368), max_hm_f16_stride);
    try std.testing.expectEqual(align256(max_hm_f16_stride), max_hm_f16_stride);
    const sample_rows = [_]u32{ 16, 17, 64, 512, MAX_PREFILL_CHUNK };
    for (sample_rows) |r| {
        const hm_f16_stride: usize = @as(usize, r) * (2 * @as(usize, HIDDEN_SIZE)) * 2;
        try std.testing.expectEqual(align256(hm_f16_stride), hm_f16_stride);
        try std.testing.expect(3 * hm_f16_stride <= 3 * align256(max_hm_f16_stride));
    }
}

test "inkling2 wave 15b par bucket, fp16 moe down, opt-in atomic/m8, and fused fp16 invariants" {
    try std.testing.expectEqual(@as(u32, 4), kink2.MOE_GU_GEMV_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 4), kprefill.MOE_GU_GEMV_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 288), ceilDiv(FFN_INTERMEDIATE, kink2.MOE_GU_GEMV_ROWS_PER_WG));
    try std.testing.expectEqual(@as(u32, 288), ceilDiv(FFN_INTERMEDIATE, kprefill.MOE_GU_GEMV_ROWS_PER_WG));
    try std.testing.expectEqual(@as(u32, 32), kprefill.MOE_BUCKET_PAR_CHUNKS);

    try std.testing.expect(!useAtomicMoeDown(null, true));
    try std.testing.expect(!useAtomicMoeDown("0", true));
    try std.testing.expect(!useAtomicMoeDown("", true));
    try std.testing.expect(!useAtomicMoeDown("invalid", true));
    try std.testing.expect(useAtomicMoeDown("1", true));
    try std.testing.expect(useAtomicMoeDown(" 1\r\n", true));
    try std.testing.expect(!useAtomicMoeDown("1", false));
    try std.testing.expect(!useAtomicMoeDown(null, false));

    try std.testing.expect(!useParBucket(255, null, true, false));
    try std.testing.expect(useParBucket(256, null, true, false));
    try std.testing.expect(useParBucket(2048, null, true, false));
    try std.testing.expect(useParBucket(2048, "1", true, false));
    try std.testing.expect(useParBucket(2048, "", true, false));
    try std.testing.expect(useParBucket(2048, "invalid", true, false));
    try std.testing.expect(!useParBucket(2048, "0", true, false));
    try std.testing.expect(!useParBucket(2048, " 0\r\n", true, false));
    try std.testing.expect(!useParBucket(2048, null, false, false));
    try std.testing.expect(!useParBucket(2048, null, true, true));

    try std.testing.expect(useMoeDownF16(null, true, true));
    try std.testing.expect(useMoeDownF16("0", true, true));
    try std.testing.expect(useMoeDownF16("", true, true));
    try std.testing.expect(useMoeDownF16("invalid", true, true));
    try std.testing.expect(!useMoeDownF16("1", true, true));
    try std.testing.expect(!useMoeDownF16(" 1\r\n", true, true));
    try std.testing.expect(!useMoeDownF16(null, false, true));
    try std.testing.expect(!useMoeDownF16(null, true, false));

    try std.testing.expect(!useM8Burst(1, "1", true));
    try std.testing.expect(!useM8Burst(2, null, true));
    try std.testing.expect(!useM8Burst(5, "0", true));
    try std.testing.expect(!useM8Burst(8, "", true));
    try std.testing.expect(!useM8Burst(4, "invalid", true));
    try std.testing.expect(useM8Burst(2, "1", true));
    try std.testing.expect(useM8Burst(5, " 1\n", true));
    try std.testing.expect(useM8Burst(8, "1", true));
    try std.testing.expect(!useM8Burst(9, "1", true));
    try std.testing.expect(!useM8Burst(16, "1", true));
    try std.testing.expect(!useM8Burst(4, "1", false));

    try std.testing.expectEqual(@as(u32, 0x8000_0000), kink2.ATTN_PREFILL_OUT_F16_BIT);
    try std.testing.expectEqual(@as(u32, 0), SWA_WINDOW & kink2.ATTN_PREFILL_OUT_F16_BIT);
    try std.testing.expectEqual(@as(u32, 2), kink2.ATTN_RES_NORM_F16);
    try std.testing.expectEqual(@as(u32, 2), kops.RMS_FLAG_OUT_F16);
    try std.testing.expectEqual(@as(u32, 0), kops.RMS_FLAG_PLUS_ONE & kops.RMS_FLAG_OUT_F16);
    try std.testing.expectEqual(@as(u32, 0x8000_0000), kpack.SPLITK_OUT_F16_BIT);
    try std.testing.expectEqual(@as(u32, 0), @as(u32, 8) & kpack.SPLITK_OUT_F16_BIT);

    const x_f16_stride_bytes: usize = align256(@as(usize, MAX_PREFILL_CHUNK) * (2 * @as(usize, HIDDEN_SIZE)) * 2);
    const x_f16_buf_bytes: usize = 3 * x_f16_stride_bytes;
    const attn_out_f16_bytes: usize = @as(usize, MAX_PREFILL_CHUNK) * @as(usize, Q_DIM) * 2;
    const qkv_contig_f16_bytes: usize = 3 * @as(usize, MAX_PREFILL_CHUNK) * @as(usize, HIDDEN_SIZE) * 2;
    const par_bucket_bytes: usize = @as(usize, kprefill.MOE_BUCKET_PAR_CHUNKS) * @as(usize, NUM_EXPERTS) * 4;
    const gu_bucket_bytes: usize = @as(usize, MAX_PREFILL_CHUNK) * @as(usize, TOP_K) * (2 * @as(usize, FFN_INTERMEDIATE)) * 4;
    const down_f16_bytes: usize = @as(usize, MAX_PREFILL_CHUNK) * @as(usize, TOP_K) * @as(usize, HIDDEN_SIZE) * 2;
    try std.testing.expect(x_f16_buf_bytes >= attn_out_f16_bytes);
    try std.testing.expect(x_f16_buf_bytes >= qkv_contig_f16_bytes);
    try std.testing.expectEqual(@as(usize, 0), (@as(usize, HIDDEN_SIZE) * 2) % 256);
    try std.testing.expectEqual(@as(usize, 65_536), @as(usize, MAX_PREFILL_CHUNK) * @as(usize, TOP_K) * 4);
    try std.testing.expectEqual(@as(usize, 16_384), par_bucket_bytes);
    try std.testing.expect(down_f16_bytes <= gu_bucket_bytes);
}

test "inkling2 wave 16 k64 moe super-kernels and dspark gamma calibration" {
    try std.testing.expectApproxEqAbs(@as(f32, 1.70), DEFAULT_DSPARK_GAMMA, 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_GAMMA, parseDsparkGamma(null), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_GAMMA, parseDsparkGamma(""), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_GAMMA, parseDsparkGamma(" \t\r\n"), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_GAMMA, parseDsparkGamma("not_a_float"), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_GAMMA, parseDsparkGamma("nan"), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_GAMMA, parseDsparkGamma("inf"), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_GAMMA, parseDsparkGamma("-inf"), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_GAMMA, parseDsparkGamma("0.0"), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_GAMMA, parseDsparkGamma("-1.2"), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), parseDsparkGamma("0.1"), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), parseDsparkGamma("9.5"), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.85), parseDsparkGamma(" 1.85\n"), 1e-6);

    try std.testing.expect(useMoeK64(null, true));
    try std.testing.expect(useMoeK64("1", true));
    try std.testing.expect(useMoeK64("", true));
    try std.testing.expect(useMoeK64("invalid", true));
    try std.testing.expect(!useMoeK64("0", true));
    try std.testing.expect(!useMoeK64(" 0\r\n", true));
    try std.testing.expect(!useMoeK64(null, false));
    try std.testing.expect(!useMoeK64("1", false));

    try std.testing.expectEqual(@as(u32, 64), kprefill.WMMA_K_TILE64);
    try std.testing.expectEqual(@as(u32, 72), kprefill.LDS_STRIDE_K64);
    try std.testing.expectEqual(@as(u32, 320), kdsp.LOGITS_STAGE0_GROUPS);
    try std.testing.expectEqual(@as(u32, 2), kdsp.RESID_NORM_FLAG_OUT_F16);
    try std.testing.expectEqual(@as(u32, 2), kdsp.ATTN_FLAG_OUT_F16);
    try std.testing.expectEqual(@as(u32, 1), kdsp.SWIGLU_FLAG_OUT_F16);
    try std.testing.expectEqual(@as(u32, 0x8000_0000), kdsp.FUSE_TAPS_OUT_F16_BIT);
}

test "inkling2 wave 17 dense k64, dspark verify overdrive, wave rms, and row2 gemv" {
    try std.testing.expectApproxEqAbs(@as(f32, 1.70), DEFAULT_DSPARK_GAMMA, 1e-6);

    try std.testing.expect(useDenseK64(null, null, true));
    try std.testing.expect(useDenseK64("1", "1", true));
    try std.testing.expect(useDenseK64("", "", true));
    try std.testing.expect(useDenseK64("invalid", "invalid", true));
    try std.testing.expect(!useDenseK64("0", null, true));
    try std.testing.expect(!useDenseK64(" 0\r\n", "1", true));
    try std.testing.expect(!useDenseK64(null, "0", true));
    try std.testing.expect(!useDenseK64("1", " 0\n", true));
    try std.testing.expect(!useDenseK64(null, null, false));
    try std.testing.expect(!useDenseK64("1", "1", false));

    try std.testing.expect(!useKvSplitK(0, null, true));
    try std.testing.expect(!useKvSplitK(1, null, true));
    try std.testing.expect(useKvSplitK(2, null, true));
    try std.testing.expect(useKvSplitK(5, null, true));
    try std.testing.expect(useKvSplitK(8, null, true));
    try std.testing.expect(useKvSplitK(4, "1", true));
    try std.testing.expect(useKvSplitK(4, "", true));
    try std.testing.expect(useKvSplitK(4, "invalid", true));
    try std.testing.expect(!useKvSplitK(4, "0", true));
    try std.testing.expect(!useKvSplitK(8, " 0\r\n", true));
    try std.testing.expect(!useKvSplitK(4, null, false));
    try std.testing.expect(!useKvSplitK(9, null, true));
    try std.testing.expect(!useKvSplitK(16, null, true));

    try std.testing.expect(!useWaveRmsNorm(0, "1", true));
    try std.testing.expect(!useWaveRmsNorm(1, null, true));
    try std.testing.expect(!useWaveRmsNorm(8, null, true));
    try std.testing.expect(!useWaveRmsNorm(16, null, true));
    try std.testing.expect(useWaveRmsNorm(1, "1", true));
    try std.testing.expect(useWaveRmsNorm(8, " 1\r\n", true));
    try std.testing.expect(useWaveRmsNorm(16, "1", true));
    try std.testing.expect(!useWaveRmsNorm(1, "", true));
    try std.testing.expect(!useWaveRmsNorm(1, "invalid", true));
    try std.testing.expect(!useWaveRmsNorm(1, "0", true));
    try std.testing.expect(!useWaveRmsNorm(1, "1", false));
    try std.testing.expect(!useWaveRmsNorm(17, "1", true));
    try std.testing.expect(!useWaveRmsNorm(64, "1", true));

    try std.testing.expect(!useGemvRow2(null, true));
    try std.testing.expect(useGemvRow2("1", true));
    try std.testing.expect(useGemvRow2(" 1\n", true));
    try std.testing.expect(!useGemvRow2("", true));
    try std.testing.expect(!useGemvRow2("invalid", true));
    try std.testing.expect(!useGemvRow2("0", true));
    try std.testing.expect(!useGemvRow2(null, false));
    try std.testing.expect(!useGemvRow2("1", false));

    try std.testing.expectEqual(@as(u32, 0x8000_0000), kink2.ATTN_DECODE_OUT_F16_BIT);
    try std.testing.expectEqual(@as(u32, 0), ATTN_MAX_SPLITS & kink2.ATTN_DECODE_OUT_F16_BIT);
    try std.testing.expectEqual(@as(u32, 8), kpack.QK4_ROW2_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 819), ceilDiv(QGRS_STRIDE, kpack.QK4_ROW2_ROWS_PER_WG));
    try std.testing.expectEqual(@as(u32, 128), ceilDiv(KV_DIM, kpack.QK4_ROW2_ROWS_PER_WG));
    try std.testing.expectEqual(@as(u32, 288), ceilDiv(HIDDEN_SIZE, kpack.QK4_ROW2_ROWS_PER_WG));
    try std.testing.expectEqual(@as(u32, 25008), ceilDiv(DEFAULT_UNPADDED_VOCAB, kpack.QK4_ROW2_ROWS_PER_WG));

    const kv_sk_stride: usize = align256(2 * @as(usize, ATTN_SPLIT_MAX_ROWS) * @as(usize, KV_DIM) * 4);
    try std.testing.expectEqual(@as(usize, 65_536), kv_sk_stride);
    try std.testing.expect(2 * kv_sk_stride <= SPLITK_BUF_BYTES);
    try std.testing.expectEqual(@as(u32, 1024), dspark.MIN_DRAFT_VOCAB);
}

test "inkling2 wave 18 v4 lds, m4 bucket gemv, and dspark hot vocab invariants" {
    try std.testing.expect(useLdsV4(null, true));
    try std.testing.expect(useLdsV4("1", true));
    try std.testing.expect(useLdsV4("", true));
    try std.testing.expect(useLdsV4("invalid", true));
    try std.testing.expect(!useLdsV4("0", true));
    try std.testing.expect(!useLdsV4(" 0\r\n", true));
    try std.testing.expect(!useLdsV4(null, false));
    try std.testing.expect(!useLdsV4("1", false));

    try std.testing.expect(useBucketGemvM4(null, true));
    try std.testing.expect(useBucketGemvM4("1", true));
    try std.testing.expect(useBucketGemvM4("", true));
    try std.testing.expect(useBucketGemvM4("invalid", true));
    try std.testing.expect(!useBucketGemvM4("0", true));
    try std.testing.expect(!useBucketGemvM4(" 0\r\n", true));
    try std.testing.expect(!useBucketGemvM4(null, false));
    try std.testing.expect(!useBucketGemvM4("1", false));

    try std.testing.expectEqual(@as(u32, 4), kprefill.MOE_BUCKET_GEMV_TILE_M4);
    try std.testing.expectEqual(@as(u32, 9), kprefill.LDS_STRIDE_K64_V4);
    try std.testing.expectEqual(@as(u32, 65536), dspark.HOT_VOCAB_MAX);
    try std.testing.expectEqual(@as(u32, 32768), dspark.DEFAULT_HOT_VOCAB);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), dspark.HOT_RANK_NONE);

    const m4_tiles_8 = kprefill.maxBucketTilesTiled(8, 8, 4);
    try std.testing.expectEqual(@as(u32, 64), m4_tiles_8);
    const cap_tiles = kink2.maxBucketTiles(MAX_PREFILL_CHUNK, TOP_K);
    try std.testing.expect(cap_tiles >= m4_tiles_8);
    try std.testing.expectEqual(@as(u32, 16), kprefill.maxBucketTilesTiled(2, TOP_K, kprefill.MOE_BUCKET_GEMV_TILE_M4));
    const m4_down_f16_bytes: usize = 8 * @as(usize, TOP_K) * @as(usize, HIDDEN_SIZE) * 2;
    const gu_bucket_bytes: usize = @as(usize, MAX_PREFILL_CHUNK) * @as(usize, TOP_K) * (2 * @as(usize, FFN_INTERMEDIATE)) * 4;
    try std.testing.expect(m4_down_f16_bytes <= gu_bucket_bytes);
}

test "inkling2 wave 19 dispatch config, loopctrl k64v4, and indirect moe invariants" {
    try std.testing.expect(useIndirectMoe(null));
    try std.testing.expect(useIndirectMoe("1"));
    try std.testing.expect(useIndirectMoe(""));
    try std.testing.expect(useIndirectMoe("invalid"));
    try std.testing.expect(!useIndirectMoe("0"));
    try std.testing.expect(!useIndirectMoe(" 0\r\n"));

    try std.testing.expectEqual(@as(u32, 16), kprefill.INDIRECT_CMD_GU_BYTE_OFF);
    try std.testing.expectEqual(@as(u32, 32), kprefill.INDIRECT_CMD_DN_BYTE_OFF);
    try std.testing.expect(TOTAL_TILES_BUF_BYTES >= 64);
    try std.testing.expect(TOTAL_TILES_BUF_BYTES >= kprefill.INDIRECT_CMD_DN_BYTE_OFF + 12);

    const bgemv_gu_gx = ceilDiv(FFN_INTERMEDIATE, kprefill.MOE_GU_GEMV_ROWS_PER_WG);
    const bgemv_dn_gx = ceilDiv(HIDDEN_SIZE, kprefill.MOE_DOWN_GEMV_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 288), bgemv_gu_gx);
    try std.testing.expectEqual(@as(u32, 288), bgemv_dn_gx);
    const packed_288 = packIndirectGridX(bgemv_gu_gx, bgemv_dn_gx);
    try std.testing.expectEqual(@as(u32, (288 << 16) | 288), packed_288);
    try std.testing.expectEqual(@as(u32, 288), packed_288 & 0xFFFF);
    try std.testing.expectEqual(@as(u32, 288), packed_288 >> 16);

    const pref_gu_gx = ceilDiv(FFN_INTERMEDIATE, kprefill.WMMA_TILE_N);
    const pref_dn_gx = ceilDiv(HIDDEN_SIZE, kprefill.WMMA_TILE_N128);
    try std.testing.expectEqual(@as(u32, 18), pref_gu_gx);
    try std.testing.expectEqual(@as(u32, 18), pref_dn_gx);
    const packed_18 = packIndirectGridX(pref_gu_gx, pref_dn_gx);
    try std.testing.expectEqual(@as(u32, (18 << 16) | 18), packed_18);

    try std.testing.expect(@hasField(Pipelines, "loop_ctrl_up_blend_wmma_k64_v4"));
    try std.testing.expect(@hasField(Inkling2Model, "cur_cfg"));

    const all_pipes = PipeFlags{
        .has_rms_norm_wave = true,
        .has_gemv_qk4_row2 = true,
        .has_gemm_qk4_m8_burst = true,
        .has_splitk_reduce = true,
        .has_moe_bucket_build_tiled = true,
        .has_par_bucket = true,
        .has_bgemv_m4 = true,
        .has_bgemv_down_atomic = true,
        .has_wmma_64x64_gu_k64 = true,
        .has_wmma_64x64_gu_k64_v4 = true,
        .has_wmma_64x128_dn_k64 = true,
        .has_wmma_64x128_dn_k64_v4 = true,
        .has_wmma_64x128_dn_f16 = true,
        .has_wmma_64x128_dn = true,
        .has_wmma_64x128_dn_atomic = true,
        .has_unbucket_f16 = true,
        .has_wmma_64x64_dn = true,
        .has_wmma_32x64_gu = true,
        .has_wmma_32x64_dn = true,
        .has_wmma_64x64_gu = true,
        .has_wmma_64x64_gu_situ_f16 = true,
        .has_wmma_128x64_gu = true,
        .has_wmma_128x64_gu_situ_f16 = true,
        .has_wmma_128x64_dn = true,
    };

    const pref_cfg = DispatchConfig.resolve(.{}, all_pipes, 512, 0);
    try std.testing.expect(!pref_cfg.use_wave_rms);
    try std.testing.expect(!pref_cfg.use_gemv_row2);
    try std.testing.expect(!pref_cfg.use_m8_burst);
    try std.testing.expect(pref_cfg.use_dense_k64);
    try std.testing.expect(pref_cfg.use_moe_k64);
    try std.testing.expect(pref_cfg.use_lds_v4);
    try std.testing.expect(!pref_cfg.use_kv_sk);
    try std.testing.expect(!pref_cfg.use_atomic_bgemv);
    try std.testing.expect(pref_cfg.use_bgemv_m4);
    try std.testing.expect(pref_cfg.use_par_bucket);
    try std.testing.expect(pref_cfg.use_down_f16);
    try std.testing.expect(pref_cfg.use_indirect_moe);
    try std.testing.expectEqual(@as(?u32, 64), pref_cfg.fused_tile_m);
    try std.testing.expectEqual(@as(u32, 64), pref_cfg.moe_tile_m);
    try std.testing.expect(pref_cfg.use_dn_64x128);
    try std.testing.expect(!pref_cfg.use_atomic_dn_64x128);
    try std.testing.expect(pref_cfg.use_dn_64x128_f16);
    try std.testing.expect(!pref_cfg.prof_on);

    const ver_cfg = DispatchConfig.resolve(.{ .wave_rms = "1", .m8_burst = "1", .profile = "1" }, all_pipes, 4, 30);
    try std.testing.expect(ver_cfg.use_wave_rms);
    try std.testing.expect(ver_cfg.use_m8_burst);
    try std.testing.expect(ver_cfg.use_kv_sk);
    try std.testing.expect(ver_cfg.use_bgemv_m4);
    try std.testing.expect(!ver_cfg.use_par_bucket);
    try std.testing.expect(ver_cfg.use_indirect_moe);
    try std.testing.expect(ver_cfg.prof_on);

    const ovr_cfg = DispatchConfig.resolve(.{
        .gemv_row2 = "1",
        .k64 = "0",
        .lds_v4 = "0",
        .kv_sk = "0",
        .bgemv_m4 = "0",
        .atomic_down = "1",
        .par_bucket = "0",
        .down_f32 = "1",
        .indirect_moe = "0",
        .moe_tile_m = "32",
        .down_n64 = "1",
        .fused_gu = "0",
        .profile = "1",
    }, all_pipes, 512, 0);
    try std.testing.expect(ovr_cfg.use_gemv_row2);
    try std.testing.expect(!ovr_cfg.use_dense_k64);
    try std.testing.expect(!ovr_cfg.use_moe_k64);
    try std.testing.expect(!ovr_cfg.use_lds_v4);
    try std.testing.expect(!ovr_cfg.use_bgemv_m4);
    try std.testing.expect(ovr_cfg.use_atomic_bgemv);
    try std.testing.expect(!ovr_cfg.use_par_bucket);
    try std.testing.expect(!ovr_cfg.use_down_f16);
    try std.testing.expect(!ovr_cfg.use_indirect_moe);
    try std.testing.expectEqual(@as(?u32, null), ovr_cfg.fused_tile_m);
    try std.testing.expectEqual(@as(u32, 32), ovr_cfg.moe_tile_m);
    try std.testing.expect(!ovr_cfg.use_dn_64x128);
    try std.testing.expect(ovr_cfg.prof_on);
}
