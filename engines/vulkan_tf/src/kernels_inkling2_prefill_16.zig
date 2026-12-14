//! Part 16 of 34 of kernels_inkling2_prefill.zig: tests.
const LOOP_CTRL_OUT_F16_BIT = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_OUT_F16_BIT;
const MOE_BUCKET_GEMV_TILE_M4 = @import("kernels_inkling2_prefill_01.zig").MOE_BUCKET_GEMV_TILE_M4;
const QK4_128_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_HEADER_BYTES;
const QK4_128_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_BYTES;
const QK4_128_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_ELEMS;
const QK4_256_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_HEADER_BYTES;
const QK4_256_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_BYTES;
const QK4_256_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_ELEMS;
const WMMA_K_TILE = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE;
const buildInk2GemmQk4M8Burst = @import("kernels_inkling2_prefill_13.zig").buildInk2GemmQk4M8Burst;
const buildInk2GemmWmma128x64Qk4_256 = @import("kernels_inkling2_prefill_04.zig").buildInk2GemmWmma128x64Qk4_256;
const buildInk2GemmWmma128x64Qk4_256K64 = @import("kernels_inkling2_prefill_04.zig").buildInk2GemmWmma128x64Qk4_256K64;
const buildInk2GemmWmma128x64Qk4_256K64V4 = @import("kernels_inkling2_prefill_04.zig").buildInk2GemmWmma128x64Qk4_256K64V4;
const buildInk2GemmWmma64x64F16Nt = @import("kernels_inkling2_prefill_10.zig").buildInk2GemmWmma64x64F16Nt;
const buildInk2GemmWmma64x64F16NtK64 = @import("kernels_inkling2_prefill_11.zig").buildInk2GemmWmma64x64F16NtK64;
const buildInk2GemmWmma64x64F16NtK64V4 = @import("kernels_inkling2_prefill_11.zig").buildInk2GemmWmma64x64F16NtK64V4;
const buildInk2GemmWmma64x64Qk4_128 = @import("kernels_inkling2_prefill_04.zig").buildInk2GemmWmma64x64Qk4_128;
const buildInk2GemmWmma64x64Qk4_256 = @import("kernels_inkling2_prefill_04.zig").buildInk2GemmWmma64x64Qk4_256;
const buildInk2LoopCtrlUpBlendQkvWmmaK64V4 = @import("kernels_inkling2_prefill_12.zig").buildInk2LoopCtrlUpBlendQkvWmmaK64V4;
const buildInk2LoopCtrlUpBlendWmma = @import("kernels_inkling2_prefill_11.zig").buildInk2LoopCtrlUpBlendWmma;
const buildInk2LoopCtrlUpBlendWmmaK64V4 = @import("kernels_inkling2_prefill_12.zig").buildInk2LoopCtrlUpBlendWmmaK64V4;
const buildInk2MoeBucketBuildTiled = @import("kernels_inkling2_prefill_03.zig").buildInk2MoeBucketBuildTiled;
const buildInk2MoeBucketGemvDown = @import("kernels_inkling2_prefill_13.zig").buildInk2MoeBucketGemvDown;
const buildInk2MoeBucketGemvDownAtomic = @import("kernels_inkling2_prefill_13.zig").buildInk2MoeBucketGemvDownAtomic;
const buildInk2MoeBucketGemvDownF16M4 = @import("kernels_inkling2_prefill_13.zig").buildInk2MoeBucketGemvDownF16M4;
const buildInk2MoeBucketGemvGuSitu = @import("kernels_inkling2_prefill_13.zig").buildInk2MoeBucketGemvGuSitu;
const buildInk2MoeBucketGemvGuSituM4 = @import("kernels_inkling2_prefill_13.zig").buildInk2MoeBucketGemvGuSituM4;
const buildInk2MoeBucketParHist = @import("kernels_inkling2_prefill_03.zig").buildInk2MoeBucketParHist;
const buildInk2MoeBucketParPrefix = @import("kernels_inkling2_prefill_03.zig").buildInk2MoeBucketParPrefix;
const buildInk2MoeBucketParScatter = @import("kernels_inkling2_prefill_03.zig").buildInk2MoeBucketParScatter;
const buildInk2MoeBucketParScatterMeta = @import("kernels_inkling2_prefill_03.zig").buildInk2MoeBucketParScatterMeta;
const buildInk2MoeWmma128x64DownQk4 = @import("kernels_inkling2_prefill_05.zig").buildInk2MoeWmma128x64DownQk4;
const buildInk2MoeWmma128x64GuQk4 = @import("kernels_inkling2_prefill_05.zig").buildInk2MoeWmma128x64GuQk4;
const buildInk2MoeWmma128x64GuSituF16 = @import("kernels_inkling2_prefill_08.zig").buildInk2MoeWmma128x64GuSituF16;
const buildInk2MoeWmma32x64DownQk4 = @import("kernels_inkling2_prefill_05.zig").buildInk2MoeWmma32x64DownQk4;
const buildInk2MoeWmma32x64GuQk4 = @import("kernels_inkling2_prefill_05.zig").buildInk2MoeWmma32x64GuQk4;
const buildInk2MoeWmma64x128DownQk4 = @import("kernels_inkling2_prefill_05.zig").buildInk2MoeWmma64x128DownQk4;
const buildInk2MoeWmma64x128DownQk4Atomic = @import("kernels_inkling2_prefill_05.zig").buildInk2MoeWmma64x128DownQk4Atomic;
const buildInk2MoeWmma64x128DownQk4F16 = @import("kernels_inkling2_prefill_05.zig").buildInk2MoeWmma64x128DownQk4F16;
const buildInk2MoeWmma64x128DownQk4F16K64 = @import("kernels_inkling2_prefill_06.zig").buildInk2MoeWmma64x128DownQk4F16K64;
const buildInk2MoeWmma64x128DownQk4F16K64V4 = @import("kernels_inkling2_prefill_06.zig").buildInk2MoeWmma64x128DownQk4F16K64V4;
const buildInk2MoeWmma64x64DownQk4 = @import("kernels_inkling2_prefill_05.zig").buildInk2MoeWmma64x64DownQk4;
const buildInk2MoeWmma64x64GuQk4 = @import("kernels_inkling2_prefill_05.zig").buildInk2MoeWmma64x64GuQk4;
const buildInk2MoeWmma64x64GuSituF16 = @import("kernels_inkling2_prefill_06.zig").buildInk2MoeWmma64x64GuSituF16;
const buildInk2MoeWmma64x64GuSituF16K64 = @import("kernels_inkling2_prefill_07.zig").buildInk2MoeWmma64x64GuSituF16K64;
const buildInk2MoeWmma64x64GuSituF16K64V4 = @import("kernels_inkling2_prefill_07.zig").buildInk2MoeWmma64x64GuSituF16K64V4;
const findSpirvValPath = @import("kernels_inkling2_prefill_15.zig").findSpirvValPath;
const maxBucketTilesTiled = @import("kernels_inkling2_prefill_01.zig").maxBucketTilesTiled;
const spirvValSupportsCoopMatKhr = @import("kernels_inkling2_prefill_15.zig").spirvValSupportsCoopMatKhr;
const std = @import("kernels_inkling2_prefill_01.zig").std;
const validateDeepModule = @import("kernels_inkling2_prefill_14.zig").validateDeepModule;
const validateWithKhronosSpirvVal = @import("kernels_inkling2_prefill_15.zig").validateWithKhronosSpirvVal;

test "validate all 36 wave 22 inkling2 prefill and burst spirv modules" {
    try std.testing.expectEqual(@as(u32, 0x8000_0000), LOOP_CTRL_OUT_F16_BIT);
    const a = std.testing.allocator;
    const spirv_tool = try findSpirvValPath(a);
    defer if (spirv_tool) |p| a.free(p);
    const spirv_has_coop = if (spirv_tool) |t| try spirvValSupportsCoopMatKhr(a, t) else false;

    const Case = struct {
        name: []const u8,
        build_fn: *const fn (std.mem.Allocator) anyerror![]u32,
        expect_coop: bool,
        expect_atomic: bool,
        local_x: u32,
        local_y: u32,
        local_z: u32,
        expected_lds: u64,
        expect_dont_unroll: u32,
        expect_v2f16_fma: bool,
        expect_barriers: ?u32,
        expect_sg_barriers: u32,
        max_words: usize,
    };

    const cases = [_]Case{
        .{ .name = "moe_bucket_build_tiled", .build_fn = buildInk2MoeBucketBuildTiled, .expect_coop = false, .expect_atomic = false, .local_x = 128, .local_y = 1, .local_z = 1, .expected_lds = 1536, .expect_dont_unroll = 0, .expect_v2f16_fma = false, .expect_barriers = 2, .expect_sg_barriers = 0, .max_words = 3000 },
        .{ .name = "moe_bucket_par_hist", .build_fn = buildInk2MoeBucketParHist, .expect_coop = false, .expect_atomic = false, .local_x = 128, .local_y = 1, .local_z = 1, .expected_lds = 0, .expect_dont_unroll = 0, .expect_v2f16_fma = false, .expect_barriers = 0, .expect_sg_barriers = 0, .max_words = 1500 },
        .{ .name = "moe_bucket_par_prefix", .build_fn = buildInk2MoeBucketParPrefix, .expect_coop = false, .expect_atomic = false, .local_x = 128, .local_y = 1, .local_z = 1, .expected_lds = 1536, .expect_dont_unroll = 0, .expect_v2f16_fma = false, .expect_barriers = 2, .expect_sg_barriers = 0, .max_words = 2000 },
        .{ .name = "moe_bucket_par_scatter", .build_fn = buildInk2MoeBucketParScatter, .expect_coop = false, .expect_atomic = false, .local_x = 128, .local_y = 1, .local_z = 1, .expected_lds = 0, .expect_dont_unroll = 0, .expect_v2f16_fma = false, .expect_barriers = 0, .expect_sg_barriers = 0, .max_words = 2500 },
        .{ .name = "moe_bucket_par_scatter_meta", .build_fn = buildInk2MoeBucketParScatterMeta, .expect_coop = false, .expect_atomic = false, .local_x = 128, .local_y = 1, .local_z = 1, .expected_lds = 1536, .expect_dont_unroll = 0, .expect_v2f16_fma = false, .expect_barriers = 2, .expect_sg_barriers = 0, .max_words = 3500 },
        .{ .name = "dense_64x64_qk4_256", .build_fn = buildInk2GemmWmma64x64Qk4_256, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 14336, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = null, .expect_sg_barriers = 0, .max_words = 6500 },
        .{ .name = "dense_64x64_qk4_128", .build_fn = buildInk2GemmWmma64x64Qk4_128, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 14336, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = null, .expect_sg_barriers = 0, .max_words = 6500 },
        .{ .name = "dense_128x64_qk4_256", .build_fn = buildInk2GemmWmma128x64Qk4_256, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 19456, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = null, .expect_sg_barriers = 0, .max_words = 7000 },
        .{ .name = "dense_128x64_qk4_256_k64", .build_fn = buildInk2GemmWmma128x64Qk4_256K64, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 31744, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = 18, .expect_sg_barriers = 8, .max_words = 9000 },
        .{ .name = "dense_128x64_qk4_256_k64_v4", .build_fn = buildInk2GemmWmma128x64Qk4_256K64V4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 27648, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = 11, .expect_sg_barriers = 7, .max_words = 9000 },
        .{ .name = "moe_32x64_gu_qk4", .build_fn = buildInk2MoeWmma32x64GuQk4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 11776, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = null, .expect_sg_barriers = 0, .max_words = 5500 },
        .{ .name = "moe_64x64_gu_qk4", .build_fn = buildInk2MoeWmma64x64GuQk4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 14336, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = null, .expect_sg_barriers = 0, .max_words = 6500 },
        .{ .name = "moe_128x64_gu_qk4", .build_fn = buildInk2MoeWmma128x64GuQk4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 19456, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = null, .expect_sg_barriers = 0, .max_words = 7000 },
        .{ .name = "moe_32x64_down_qk4", .build_fn = buildInk2MoeWmma32x64DownQk4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 11776, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = null, .expect_sg_barriers = 0, .max_words = 5500 },
        .{ .name = "moe_64x64_down_qk4", .build_fn = buildInk2MoeWmma64x64DownQk4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 14336, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = null, .expect_sg_barriers = 0, .max_words = 6500 },
        .{ .name = "moe_128x64_down_qk4", .build_fn = buildInk2MoeWmma128x64DownQk4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 19456, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = null, .expect_sg_barriers = 0, .max_words = 7000 },
        .{ .name = "moe_64x128_down_qk4", .build_fn = buildInk2MoeWmma64x128DownQk4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 19456, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = 18, .expect_sg_barriers = 0, .max_words = 7000 },
        .{ .name = "moe_64x128_down_qk4_f16", .build_fn = buildInk2MoeWmma64x128DownQk4F16, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 19456, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = 18, .expect_sg_barriers = 8, .max_words = 7000 },
        .{ .name = "moe_64x128_down_qk4_f16_k64", .build_fn = buildInk2MoeWmma64x128DownQk4F16K64, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 31744, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = 18, .expect_sg_barriers = 8, .max_words = 9000 },
        .{ .name = "moe_64x128_down_qk4_f16_k64_v4", .build_fn = buildInk2MoeWmma64x128DownQk4F16K64V4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 27648, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = 11, .expect_sg_barriers = 7, .max_words = 9000 },
        .{ .name = "moe_64x128_down_qk4_atomic", .build_fn = buildInk2MoeWmma64x128DownQk4Atomic, .expect_coop = true, .expect_atomic = true, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 19968, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = 19, .expect_sg_barriers = 0, .max_words = 7500 },
        .{ .name = "moe_64x64_gu_situ_f16", .build_fn = buildInk2MoeWmma64x64GuSituF16, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 23552, .expect_dont_unroll = 5, .expect_v2f16_fma = true, .expect_barriers = 10, .expect_sg_barriers = 0, .max_words = 7000 },
        .{ .name = "moe_64x64_gu_situ_f16_k64", .build_fn = buildInk2MoeWmma64x64GuSituF16K64, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 31744, .expect_dont_unroll = 5, .expect_v2f16_fma = true, .expect_barriers = 18, .expect_sg_barriers = 0, .max_words = 9500 },
        .{ .name = "moe_64x64_gu_situ_f16_k64_v4", .build_fn = buildInk2MoeWmma64x64GuSituF16K64V4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 27648, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = 11, .expect_sg_barriers = 0, .max_words = 9500 },
        .{ .name = "moe_128x64_gu_situ_f16", .build_fn = buildInk2MoeWmma128x64GuSituF16, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 28672, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = 18, .expect_sg_barriers = 15, .max_words = 12000 },
        .{ .name = "dense_64x64_f16_nt", .build_fn = buildInk2GemmWmma64x64F16Nt, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 14336, .expect_dont_unroll = 1, .expect_v2f16_fma = false, .expect_barriers = null, .expect_sg_barriers = 0, .max_words = 6000 },
        .{ .name = "dense_64x64_f16_nt_k64", .build_fn = buildInk2GemmWmma64x64F16NtK64, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 22528, .expect_dont_unroll = 1, .expect_v2f16_fma = false, .expect_barriers = 10, .expect_sg_barriers = 7, .max_words = 9000 },
        .{ .name = "dense_64x64_f16_nt_k64_v4", .build_fn = buildInk2GemmWmma64x64F16NtK64V4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 22528, .expect_dont_unroll = 1, .expect_v2f16_fma = false, .expect_barriers = 10, .expect_sg_barriers = 7, .max_words = 9000 },
        .{ .name = "loop_ctrl_up_blend_wmma", .build_fn = buildInk2LoopCtrlUpBlendWmma, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 24064, .expect_dont_unroll = 6, .expect_v2f16_fma = false, .expect_barriers = 10, .expect_sg_barriers = 0, .max_words = 5000 },
        .{ .name = "loop_ctrl_up_blend_wmma_k64_v4", .build_fn = buildInk2LoopCtrlUpBlendWmmaK64V4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 28160, .expect_dont_unroll = 1, .expect_v2f16_fma = false, .expect_barriers = 9, .expect_sg_barriers = 0, .max_words = 9000 },
        .{ .name = "loop_ctrl_up_blend_qkv_wmma_k64_v4", .build_fn = buildInk2LoopCtrlUpBlendQkvWmmaK64V4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 28160, .expect_dont_unroll = 3, .expect_v2f16_fma = false, .expect_barriers = 29, .expect_sg_barriers = 0, .max_words = 24000 },
        .{ .name = "dense_qk4_m8_burst", .build_fn = buildInk2GemmQk4M8Burst, .expect_coop = false, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 0, .expect_dont_unroll = 4, .expect_v2f16_fma = false, .expect_barriers = 0, .expect_sg_barriers = 0, .max_words = 2500 },
        .{ .name = "moe_bucket_gemv_gu_situ", .build_fn = buildInk2MoeBucketGemvGuSitu, .expect_coop = false, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 0, .expect_dont_unroll = 0, .expect_v2f16_fma = false, .expect_barriers = 0, .expect_sg_barriers = 0, .max_words = 25000 },
        .{ .name = "moe_bucket_gemv_gu_situ_m4", .build_fn = buildInk2MoeBucketGemvGuSituM4, .expect_coop = false, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 0, .expect_dont_unroll = 0, .expect_v2f16_fma = false, .expect_barriers = 0, .expect_sg_barriers = 0, .max_words = 14000 },
        .{ .name = "moe_bucket_gemv_down", .build_fn = buildInk2MoeBucketGemvDown, .expect_coop = false, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 0, .expect_dont_unroll = 0, .expect_v2f16_fma = false, .expect_barriers = 0, .expect_sg_barriers = 0, .max_words = 30000 },
        .{ .name = "moe_bucket_gemv_down_atomic", .build_fn = buildInk2MoeBucketGemvDownAtomic, .expect_coop = false, .expect_atomic = true, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 0, .expect_dont_unroll = 0, .expect_v2f16_fma = false, .expect_barriers = 0, .expect_sg_barriers = 0, .max_words = 32000 },
        .{ .name = "moe_bucket_gemv_down_f16_m4", .build_fn = buildInk2MoeBucketGemvDownF16M4, .expect_coop = false, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 0, .expect_dont_unroll = 0, .expect_v2f16_fma = false, .expect_barriers = 0, .expect_sg_barriers = 0, .max_words = 18000 },
    };

    var spirv_val_count: usize = 0;
    for (cases) |c| {
        const words = try c.build_fn(a);
        defer a.free(words);
        const st = try validateDeepModule(a, words, c.expect_coop, c.expect_atomic);
        if (spirv_tool) |t| {
            if (!c.expect_coop or spirv_has_coop) {
                try validateWithKhronosSpirvVal(a, t, c.name, words);
                spirv_val_count += 1;
            }
        }
        try std.testing.expectEqual(c.local_x, st.local_x);
        try std.testing.expectEqual(c.local_y, st.local_y);
        try std.testing.expectEqual(c.local_z, st.local_z);
        try std.testing.expectEqual(c.expected_lds, st.lds_bytes);
        try std.testing.expectEqual(c.expect_dont_unroll, st.dont_unroll_loops);
        try std.testing.expectEqual(c.expect_sg_barriers, st.subgroup_barrier_count);
        try std.testing.expect(words.len < c.max_words);
        if (c.expect_v2f16_fma) {
            try std.testing.expect(st.v2f16_fma_count >= 4);
        } else {
            try std.testing.expectEqual(@as(u32, 0), st.v2f16_fma_count);
        }
        if (c.expect_barriers) |eb| {
            try std.testing.expectEqual(eb, st.barrier_count);
        }
        if (std.mem.eql(u8, c.name, "moe_bucket_build_tiled")) {
            try std.testing.expectEqual(@as(u32, 8), st.max_push_slot);
            try std.testing.expectEqual(@as(u32, 20), st.psb_u32_store_count);
        }
        if (std.mem.eql(u8, c.name, "moe_bucket_par_hist")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 1), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 3), st.max_push_slot);
        }
        if (std.mem.eql(u8, c.name, "moe_bucket_par_prefix")) {
            try std.testing.expectEqual(@as(u32, 1), st.ret_count);
            try std.testing.expectEqual(@as(u32, 5), st.max_push_slot);
            try std.testing.expectEqual(@as(u32, 11), st.psb_u32_store_count);
        }
        if (std.mem.eql(u8, c.name, "moe_bucket_par_scatter")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 1), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 5), st.max_push_slot);
        }
        // Fused prefix+scatter: slots 0-8, total_tiles 1 + indirect grids 6 + tile_meta 3 + scatter 10 stores.
        if (std.mem.eql(u8, c.name, "moe_bucket_par_scatter_meta")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 1), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 8), st.max_push_slot);
            try std.testing.expectEqual(@as(u32, 20), st.psb_u32_store_count);
        }
        if (std.mem.eql(u8, c.name, "moe_bucket_gemv_gu_situ") or std.mem.eql(u8, c.name, "moe_bucket_gemv_gu_situ_m4")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 2), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 6), st.max_push_slot);
            try std.testing.expectEqual(@as(u32, 0), st.pack_half_2x16_count);
        }
        if (std.mem.eql(u8, c.name, "moe_bucket_gemv_down") or std.mem.eql(u8, c.name, "moe_bucket_gemv_down_atomic") or std.mem.eql(u8, c.name, "moe_bucket_gemv_down_f16_m4")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 0), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 3), st.v4u32_align8_loads);
            try std.testing.expectEqual(@as(u32, 1), st.v2u32_align8_loads);
            if (c.expect_atomic) {
                try std.testing.expectEqual(@as(u32, 16), st.atomic_fadd_count);
                try std.testing.expectEqual(@as(u32, 7), st.max_push_slot);
                try std.testing.expectEqual(@as(u32, 0), st.pack_half_2x16_count);
            } else if (std.mem.eql(u8, c.name, "moe_bucket_gemv_down_f16_m4")) {
                try std.testing.expectEqual(@as(u32, 5), st.max_push_slot);
                try std.testing.expectEqual(@as(u32, MOE_BUCKET_GEMV_TILE_M4), st.pack_half_2x16_count);
            } else {
                try std.testing.expectEqual(@as(u32, 5), st.max_push_slot);
                try std.testing.expectEqual(@as(u32, 0), st.pack_half_2x16_count);
            }
        }
        if (std.mem.eql(u8, c.name, "dense_64x64_f16_nt")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 8), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 4), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_store_count);
        }
        if (std.mem.eql(u8, c.name, "dense_128x64_qk4_256_k64") or std.mem.eql(u8, c.name, "dense_128x64_qk4_256_k64_v4")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 8), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 2), st.v2u32_align8_loads);
            try std.testing.expectEqual(@as(u32, 16), st.v2f16_fma_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 4), st.max_push_slot);
            if (std.mem.eql(u8, c.name, "dense_128x64_qk4_256_k64_v4")) {
                try std.testing.expectEqual(@as(u32, 4), st.coop_store_count);
                try std.testing.expectEqual(@as(u32, 4), st.coop_store_v4_stride4);
                try std.testing.expectEqual(@as(u32, 0), st.epilogue_wg_barriers);
                try std.testing.expectEqual(@as(u32, 8), st.wg_v4u32_load_count);
                try std.testing.expectEqual(@as(u32, 8), st.psb_v4f32_align16_stores);
                try std.testing.expectEqual(@as(u32, 2), st.wg_v4u32_arr_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_f16_arr_count);
                try std.testing.expectEqual(@as(u32, 16), st.wg_v4u32_store_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_f16_store_count);
                try std.testing.expectEqual(@as(u32, 0), st.u_to_f_count);
                try std.testing.expect(st.has_const_6400);
                try std.testing.expect(st.has_const_e400);
            } else {
                try std.testing.expectEqual(@as(u32, 8), st.coop_store_count);
                try std.testing.expectEqual(@as(u32, 7), st.epilogue_wg_barriers);
                try std.testing.expectEqual(@as(u32, 0), st.wg_v4u32_arr_count);
                try std.testing.expectEqual(@as(u32, 2), st.wg_f16_arr_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_v4u32_store_count);
                try std.testing.expect(st.u_to_f_count > 0);
                try std.testing.expect(!st.has_const_6400);
                try std.testing.expect(!st.has_const_e400);
            }
        }
        if (std.mem.eql(u8, c.name, "dense_64x64_f16_nt_k64") or std.mem.eql(u8, c.name, "dense_64x64_f16_nt_k64_v4")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 16), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 0), st.v2u32_align8_loads);
            try std.testing.expectEqual(@as(u32, 4), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_store_count);
            try std.testing.expectEqual(@as(u32, 4), st.max_push_slot);
            if (std.mem.eql(u8, c.name, "dense_64x64_f16_nt_k64_v4")) {
                try std.testing.expectEqual(@as(u32, 2), st.wg_v4u32_arr_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_f16_arr_count);
                try std.testing.expectEqual(@as(u32, 24), st.wg_v4u32_store_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_f16_store_count);
            } else {
                try std.testing.expectEqual(@as(u32, 0), st.wg_v4u32_arr_count);
                try std.testing.expectEqual(@as(u32, 2), st.wg_f16_arr_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_v4u32_store_count);
            }
        }
        if (std.mem.eql(u8, c.name, "loop_ctrl_up_blend_wmma")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 0), st.v2u32_align8_loads);
            try std.testing.expectEqual(@as(u32, 6), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 4), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_store_count);
            try std.testing.expectEqual(@as(u32, 8), st.max_push_slot);
        }
        if (std.mem.eql(u8, c.name, "loop_ctrl_up_blend_wmma_k64_v4")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 0), st.v2u32_align8_loads);
            try std.testing.expectEqual(@as(u32, 6), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 2), st.wg_v4u32_arr_count);
            try std.testing.expectEqual(@as(u32, 0), st.wg_f16_arr_count);
            try std.testing.expectEqual(@as(u32, 6), st.wg_v4u32_store_count);
            try std.testing.expectEqual(@as(u32, 0), st.wg_f16_store_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_store_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_store_v4_stride4);
            try std.testing.expectEqual(@as(u32, 7), st.epilogue_wg_barriers);
            try std.testing.expectEqual(@as(u32, 8), st.wg_v4u32_load_count);
            try std.testing.expectEqual(@as(u32, 12), st.psb_v4f32_align16_loads);
            try std.testing.expectEqual(@as(u32, 4), st.psb_v4f32_align16_stores);
            try std.testing.expectEqual(@as(u32, 8), st.pack_half_2x16_count);
            try std.testing.expectEqual(@as(u32, 4), st.psb_v2u32_align8_stores);
            try std.testing.expectEqual(@as(u32, 16), st.psb_f16_align2_stores);
            try std.testing.expect(st.has_const_loop_f16_bit);
            try std.testing.expectEqual(@as(u32, 8), st.max_push_slot);
        }
        if (std.mem.eql(u8, c.name, "loop_ctrl_up_blend_qkv_wmma_k64_v4")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 0), st.v2u32_align8_loads);
            try std.testing.expectEqual(@as(u32, 18), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 2), st.wg_v4u32_arr_count);
            try std.testing.expectEqual(@as(u32, 0), st.wg_f16_arr_count);
            try std.testing.expectEqual(@as(u32, 18), st.wg_v4u32_store_count);
            try std.testing.expectEqual(@as(u32, 0), st.wg_f16_store_count);
            try std.testing.expectEqual(@as(u32, 12), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 12), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 12), st.coop_store_count);
            try std.testing.expectEqual(@as(u32, 12), st.coop_store_v4_stride4);
            try std.testing.expectEqual(@as(u32, 24), st.wg_v4u32_load_count);
            try std.testing.expectEqual(@as(u32, 20), st.psb_v4f32_align16_loads);
            try std.testing.expectEqual(@as(u32, 12), st.psb_v4f32_align16_stores);
            try std.testing.expectEqual(@as(u32, 24), st.pack_half_2x16_count);
            try std.testing.expectEqual(@as(u32, 12), st.psb_v2u32_align8_stores);
            try std.testing.expectEqual(@as(u32, 48), st.psb_f16_align2_stores);
            try std.testing.expect(st.has_const_loop_f16_bit);
            try std.testing.expectEqual(@as(u32, 13), st.max_push_slot);
        }
        if (std.mem.eql(u8, c.name, "dense_64x64_qk4_128") or std.mem.eql(u8, c.name, "moe_32x64_down_qk4") or std.mem.eql(u8, c.name, "moe_64x64_down_qk4")) {
            try std.testing.expectEqual(@as(u32, 2), st.v2u32_align8_loads);
        }
        if (std.mem.eql(u8, c.name, "moe_64x128_down_qk4") or std.mem.eql(u8, c.name, "moe_64x128_down_qk4_f16") or std.mem.eql(u8, c.name, "moe_64x128_down_qk4_atomic")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 2), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 2), st.v2u32_align8_loads);
            try std.testing.expectEqual(@as(u32, 16), st.v2f16_fma_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 8), st.coop_store_count);
            if (c.expect_atomic) {
                try std.testing.expectEqual(@as(u32, 8), st.atomic_fadd_count);
                try std.testing.expectEqual(@as(u32, 7), st.max_push_slot);
            } else {
                try std.testing.expectEqual(@as(u32, 5), st.max_push_slot);
            }
        }
        if (std.mem.eql(u8, c.name, "moe_64x128_down_qk4_f16_k64") or std.mem.eql(u8, c.name, "moe_64x128_down_qk4_f16_k64_v4")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 4), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 32), st.v2f16_fma_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 5), st.max_push_slot);
            if (std.mem.eql(u8, c.name, "moe_64x128_down_qk4_f16_k64_v4")) {
                try std.testing.expectEqual(@as(u32, 4), st.coop_store_count);
                try std.testing.expectEqual(@as(u32, 4), st.coop_store_v4_stride4);
                try std.testing.expectEqual(@as(u32, 0), st.epilogue_wg_barriers);
                try std.testing.expectEqual(@as(u32, 8), st.wg_v4u32_load_count);
                try std.testing.expectEqual(@as(u32, 16), st.pack_half_2x16_count);
                try std.testing.expectEqual(@as(u32, 8), st.psb_v2u32_align8_stores);
                try std.testing.expectEqual(@as(u32, 2), st.v4u32_align8_loads);
                try std.testing.expectEqual(@as(u32, 0), st.v2u32_align8_loads);
                try std.testing.expectEqual(@as(u32, 2), st.wg_v4u32_arr_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_f16_arr_count);
                try std.testing.expectEqual(@as(u32, 14), st.wg_v4u32_store_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_f16_store_count);
                try std.testing.expectEqual(@as(u32, 0), st.u_to_f_count);
                try std.testing.expect(st.has_const_6400);
                try std.testing.expect(st.has_const_e400);
            } else {
                try std.testing.expectEqual(@as(u32, 8), st.coop_store_count);
                try std.testing.expectEqual(@as(u32, 7), st.epilogue_wg_barriers);
                try std.testing.expectEqual(@as(u32, 0), st.v4u32_align8_loads);
                try std.testing.expectEqual(@as(u32, 4), st.v2u32_align8_loads);
                try std.testing.expectEqual(@as(u32, 0), st.wg_v4u32_arr_count);
                try std.testing.expectEqual(@as(u32, 2), st.wg_f16_arr_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_v4u32_store_count);
                try std.testing.expect(st.u_to_f_count > 0);
                try std.testing.expect(!st.has_const_6400);
                try std.testing.expect(!st.has_const_e400);
            }
        }
        if (std.mem.eql(u8, c.name, "moe_64x64_gu_situ_f16")) {
            try std.testing.expectEqual(@as(u32, 16), st.v2f16_fma_count);
            try std.testing.expectEqual(@as(u32, 2), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 4), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_store_count);
        }
        if (std.mem.eql(u8, c.name, "moe_64x64_gu_situ_f16_k64") or std.mem.eql(u8, c.name, "moe_64x64_gu_situ_f16_k64_v4")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 4), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 4), st.v2u32_align8_loads);
            try std.testing.expectEqual(@as(u32, 32), st.v2f16_fma_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 6), st.max_push_slot);
            if (std.mem.eql(u8, c.name, "moe_64x64_gu_situ_f16_k64_v4")) {
                try std.testing.expectEqual(@as(u32, 4), st.coop_store_count);
                try std.testing.expectEqual(@as(u32, 4), st.coop_store_v4_stride4);
                try std.testing.expectEqual(@as(u32, 7), st.epilogue_wg_barriers);
                try std.testing.expectEqual(@as(u32, 8), st.wg_v4u32_load_count);
                try std.testing.expectEqual(@as(u32, 8), st.pack_half_2x16_count);
                try std.testing.expectEqual(@as(u32, 4), st.psb_v2u32_align8_stores);
                try std.testing.expectEqual(@as(u32, 2), st.wg_v4u32_arr_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_f16_arr_count);
                try std.testing.expectEqual(@as(u32, 14), st.wg_v4u32_store_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_f16_store_count);
                try std.testing.expectEqual(@as(u32, 0), st.u_to_f_count);
                try std.testing.expect(st.has_const_6400);
                try std.testing.expect(st.has_const_e400);
            } else {
                try std.testing.expectEqual(@as(u32, 8), st.coop_store_count);
                try std.testing.expectEqual(@as(u32, 15), st.epilogue_wg_barriers);
                try std.testing.expectEqual(@as(u32, 0), st.wg_v4u32_arr_count);
                try std.testing.expectEqual(@as(u32, 2), st.wg_f16_arr_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_v4u32_store_count);
                try std.testing.expect(st.u_to_f_count > 0);
                try std.testing.expect(!st.has_const_6400);
                try std.testing.expect(!st.has_const_e400);
            }
        }
        if (std.mem.eql(u8, c.name, "moe_128x64_gu_situ_f16")) {
            try std.testing.expectEqual(@as(u32, 16), st.v2f16_fma_count);
            try std.testing.expectEqual(@as(u32, 4), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 6), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 8), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 8), st.coop_store_count);
        }
    }
    if (spirv_tool != null) {
        const expected_validated: usize = if (spirv_has_coop) cases.len else 11;
        try std.testing.expectEqual(expected_validated, spirv_val_count);
    }
}

test "maxBucketTilesTiled covers tile_m 8 16 32 64 128" {
    try std.testing.expectEqual(@as(u32, 0), maxBucketTilesTiled(0, 8, 8));
    try std.testing.expectEqual(@as(u32, 16), maxBucketTilesTiled(2, 8, 8));
    try std.testing.expectEqual(@as(u32, 64), maxBucketTilesTiled(8, 8, 8));
    try std.testing.expectEqual(@as(u32, 128), maxBucketTilesTiled(16, 8, 8));
    try std.testing.expectEqual(@as(u32, 160), maxBucketTilesTiled(32, 8, 8));
    try std.testing.expectEqual(@as(u32, 256), maxBucketTilesTiled(512, 8, 32));
    try std.testing.expectEqual(@as(u32, 192), maxBucketTilesTiled(512, 8, 64));
    try std.testing.expectEqual(@as(u32, 192), maxBucketTilesTiled(1024, 8, 128));
    try std.testing.expectEqual(@as(u32, 256), maxBucketTilesTiled(2048, 8, 128));
}

test "wave 7 K_TILE=32 thread coverage for 32x64 64x64 and 128x64 WMMA" {
    // 1. Verify cooperative A load coverage for 32x32 (128 thr), 64x32 (128 thr), and 128x32 (256 thr).
    inline for (.{ .{ 32, 128, 1 }, .{ 64, 128, 2 }, .{ 128, 256, 2 } }) |cfg| {
        const tm: usize = cfg[0];
        const n_thr: usize = cfg[1];
        const r_steps: usize = cfg[2];
        const half_rows: usize = tm / 2;
        var seen = std.mem.zeroes([128][32]u8);
        for (0..n_thr) |tid| {
            const r0 = tid >> 2;
            const col = (tid & 3) * 8;
            for (0..r_steps) |rs| {
                const rr = r0 + rs * half_rows;
                for (0..8) |c| seen[rr][col + c] += 1;
            }
        }
        for (0..tm) |r| {
            for (0..32) |c| try std.testing.expectEqual(@as(u8, 1), seen[r][c]);
        }
    }

    // 2. Verify cooperative B load (64x32) for 4-wave (v2u32, 16 elems/thr) and 8-wave (u32, 8 elems/thr) plus QK4_128/256 alignment.
    inline for (.{ .{ 4, 128 }, .{ 8, 256 } }) |wcfg| {
        const n_waves: u32 = wcfg[0];
        const n_thr: usize = wcfg[1];
        var seen_b = std.mem.zeroes([64][32]u8);
        for (0..n_thr) |tid| {
            const b_ln = tid >> (if (n_waves == 8) 2 else 1);
            const b_part = tid & (if (n_waves == 8) 3 else 1);
            const b_col = b_part << (if (n_waves == 8) 3 else 4);
            const elems: usize = if (n_waves == 8) 8 else 16;
            for (0..elems) |c| seen_b[b_ln][b_col + c] += 1;
        }
        for (0..64) |n| {
            for (0..32) |k| try std.testing.expectEqual(@as(u8, 1), seen_b[n][k]);
        }

        // Verify QK4_128 (72B tile, 8B aligned) and QK4_256 (144B tile, 16B aligned) payload offsets across K_TILE=32 steps.
        inline for (.{ .{ QK4_256_TILE_ELEMS, QK4_256_TILE_BYTES, QK4_256_HEADER_BYTES, 8 }, .{ QK4_128_TILE_ELEMS, QK4_128_TILE_BYTES, QK4_128_HEADER_BYTES, 7 } }) |qcfg| {
            const tile_elems: u32 = qcfg[0];
            const tile_bytes: u32 = qcfg[1];
            const hdr_bytes: u32 = qcfg[2];
            const k_shift: u5 = qcfg[3];
            const req_align: u32 = if (n_waves == 8) 4 else 8;
            var kt: u32 = 0;
            while (kt < 1024) : (kt += WMMA_K_TILE) {
                const t_col = kt >> k_shift;
                const in_tile_pay = (kt & (tile_elems - 1)) >> 1;
                for (0..@as(u32, if (n_waves == 8) 4 else 2)) |bp_idx| {
                    const bp: u32 = @intCast(bp_idx);
                    const b_pay_part_off = hdr_bytes + (bp << (if (n_waves == 8) 2 else 3));
                    const abs_off = t_col * tile_bytes + b_pay_part_off + in_tile_pay;
                    try std.testing.expectEqual(@as(u32, 0), abs_off % req_align);
                }
            }
        }
    }

    // 3. Verify wave output tiling covers 32x64 (4w 1x2), 64x64 (4w 2x2), and 128x64 (8w 2x2) with zero overlap.
    inline for (.{ .{ 32, 4, 2 }, .{ 64, 4, 4 }, .{ 128, 8, 4 } }) |ocfg| {
        const tm: usize = ocfg[0];
        const nw: usize = ocfg[1];
        const na: usize = ocfg[2];
        const dm = if (na == 4) [4]usize{ 0, 0, 16, 16 } else [2]usize{ 0, 0 };
        const dn = if (na == 4) [4]usize{ 0, 16, 0, 16 } else [2]usize{ 0, 16 };
        var covered = std.mem.zeroes([128][64]u8);
        for (0..nw) |ly| {
            const wy = ly >> 1;
            const wm = wy << (if (tm == 32) 4 else 5);
            const wn = (ly & 1) << 5;
            for (0..na) |ti| {
                for (0..16) |r| {
                    for (0..16) |c| covered[wm + dm[ti] + r][wn + dn[ti] + c] += 1;
                }
            }
        }
        for (0..tm) |r| {
            for (0..64) |c| try std.testing.expectEqual(@as(u8, 1), covered[r][c]);
        }
    }
}

test "wave 8 M8 burst and bucketed GEMV tile offsets and alignment" {
    // QK4_256 4-tile burst: 32 lanes cover 1024 elements with 16-byte aligned v4u32 payload offsets.
    var cov_256: [1024]u8 = @splat(0);
    for (0..32) |lane| {
        const tile_in_4: u32 = @intCast(lane >> 3);
        const v4_in_tile: u32 = @intCast(lane & 7);
        const pay_off = tile_in_4 * QK4_256_TILE_BYTES + QK4_256_HEADER_BYTES + v4_in_tile * 16;
        try std.testing.expectEqual(@as(u32, 0), pay_off % 16);
        const k0 = lane * 32;
        for (0..32) |i| cov_256[k0 + i] += 1;
    }
    for (cov_256) |v| try std.testing.expectEqual(@as(u8, 1), v);

    // QK4_128 8-tile burst + unified 2/1-tile tail: prove exact coverage across n_tiles in 1..10.
    for ([_]usize{ 1, 2, 3, 4, 7, 8, 9, 10 }) |n_tiles| {
        var cov = std.mem.zeroes([10 * 128]u8);
        const n_tiles_8 = n_tiles & ~@as(usize, 7);
        var t: usize = 0;
        while (t < n_tiles_8) : (t += 8) {
            for (0..32) |lane| {
                const tile8_in: u32 = @intCast(lane >> 2);
                const v4_in: u32 = @intCast(lane & 3);
                const pay_off = (@as(u32, @intCast(t)) + tile8_in) * QK4_128_TILE_BYTES + QK4_128_HEADER_BYTES + v4_in * 16;
                try std.testing.expectEqual(@as(u32, 0), pay_off % 8);
                const k0 = t * 128 + lane * 32;
                for (0..32) |i| cov[k0 + i] += 1;
            }
        }
        while (t < n_tiles) : (t += 2) {
            const has_2 = (t + 2) <= n_tiles;
            for (0..32) |lane| {
                if (has_2 or lane < 16) {
                    const tile2_in: u32 = @intCast(lane >> 4);
                    const w2_in: u32 = @intCast(lane & 15);
                    const hdr_off = (w2_in >> 3) * 4;
                    const pay_off = (@as(u32, @intCast(t)) + tile2_in) * QK4_128_TILE_BYTES + QK4_128_HEADER_BYTES + w2_in * 4;
                    try std.testing.expect(hdr_off == 0 or hdr_off == 4);
                    try std.testing.expectEqual(@as(u32, 0), pay_off % 4);
                    const k0 = t * 128 + lane * 8;
                    for (0..8) |i| cov[k0 + i] += 1;
                }
            }
        }
        for (0..n_tiles * 128) |i| try std.testing.expectEqual(@as(u8, 1), cov[i]);
    }
}
