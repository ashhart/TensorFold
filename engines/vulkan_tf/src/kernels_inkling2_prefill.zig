//! Inkling 2 prefill kernels as their importers see them: each name lives in a kernels_inkling2_prefill_NN part.
pub const QK4_256_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_ELEMS;
pub const QK4_256_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_BYTES;
pub const QK4_256_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_HEADER_BYTES;
pub const QK4_128_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_ELEMS;
pub const QK4_128_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_BYTES;
pub const QK4_128_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_HEADER_BYTES;
pub const NUM_EXPERTS = @import("kernels_inkling2_prefill_01.zig").NUM_EXPERTS;
pub const WMMA_TILE_M32 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M32;
pub const WMMA_TILE_M64 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M64;
pub const WMMA_TILE_M128 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M128;
pub const WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N;
pub const WMMA_TILE_N128 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N128;
pub const WMMA_TILE_N256 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N256;
pub const WMMA_K_TILE = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE;
pub const WMMA_K_TILE64 = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE64;
pub const LDS_STRIDE_K64 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K64;
pub const LDS_STRIDE_K64_V4 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K64_V4;
pub const LDS_STRIDE_K32_V4 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K32_V4;
pub const LOOP_CTRL_WMMA_TILE_M = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_WMMA_TILE_M;
pub const LOOP_CTRL_WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_WMMA_TILE_N;
pub const LOOP_CTRL_OUT_F16_BIT = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_OUT_F16_BIT;
pub const MOE_BUCKET_PAR_CHUNKS = @import("kernels_inkling2_prefill_01.zig").MOE_BUCKET_PAR_CHUNKS;
pub const MOE_BUCKET_GEMV_TILE_M = @import("kernels_inkling2_prefill_01.zig").MOE_BUCKET_GEMV_TILE_M;
pub const MOE_BUCKET_GEMV_TILE_M4 = @import("kernels_inkling2_prefill_01.zig").MOE_BUCKET_GEMV_TILE_M4;
pub const MOE_GEMV_ROWS_PER_WG = @import("kernels_inkling2_prefill_01.zig").MOE_GEMV_ROWS_PER_WG;
pub const MOE_GU_GEMV_ROWS_PER_WG = @import("kernels_inkling2_prefill_01.zig").MOE_GU_GEMV_ROWS_PER_WG;
pub const MOE_DOWN_GEMV_ROWS_PER_WG = @import("kernels_inkling2_prefill_01.zig").MOE_DOWN_GEMV_ROWS_PER_WG;
pub const INDIRECT_CMD_GU_BYTE_OFF = @import("kernels_inkling2_prefill_01.zig").INDIRECT_CMD_GU_BYTE_OFF;
pub const INDIRECT_CMD_DN_BYTE_OFF = @import("kernels_inkling2_prefill_01.zig").INDIRECT_CMD_DN_BYTE_OFF;
pub const ceilDiv = @import("kernels_inkling2_prefill_01.zig").ceilDiv;
pub const maxBucketTilesTiled = @import("kernels_inkling2_prefill_01.zig").maxBucketTilesTiled;
pub const buildInk2MoeBucketBuildTiled = @import("kernels_inkling2_prefill_03.zig").buildInk2MoeBucketBuildTiled;
pub const buildInk2MoeBucketParHist = @import("kernels_inkling2_prefill_03.zig").buildInk2MoeBucketParHist;
pub const buildInk2MoeBucketParPrefix = @import("kernels_inkling2_prefill_03.zig").buildInk2MoeBucketParPrefix;
pub const buildInk2MoeBucketParScatter = @import("kernels_inkling2_prefill_03.zig").buildInk2MoeBucketParScatter;
pub const buildInk2MoeBucketParScatterMeta = @import("kernels_inkling2_prefill_03.zig").buildInk2MoeBucketParScatterMeta;
pub const buildInk2GemmWmma64x64Qk4_256 = @import("kernels_inkling2_prefill_04.zig").buildInk2GemmWmma64x64Qk4_256;
pub const buildInk2GemmWmma64x64Qk4_128 = @import("kernels_inkling2_prefill_04.zig").buildInk2GemmWmma64x64Qk4_128;
pub const buildInk2GemmWmma128x64Qk4_256 = @import("kernels_inkling2_prefill_04.zig").buildInk2GemmWmma128x64Qk4_256;
pub const buildInk2GemmWmma128x64Qk4_256K64 = @import("kernels_inkling2_prefill_04.zig").buildInk2GemmWmma128x64Qk4_256K64;
pub const buildInk2GemmWmma128x64Qk4_256K64V4 = @import("kernels_inkling2_prefill_04.zig").buildInk2GemmWmma128x64Qk4_256K64V4;
pub const buildInk2MoeWmma32x64GuQk4 = @import("kernels_inkling2_prefill_05.zig").buildInk2MoeWmma32x64GuQk4;
pub const buildInk2MoeWmma64x64GuQk4 = @import("kernels_inkling2_prefill_05.zig").buildInk2MoeWmma64x64GuQk4;
pub const buildInk2MoeWmma128x64GuQk4 = @import("kernels_inkling2_prefill_05.zig").buildInk2MoeWmma128x64GuQk4;
pub const buildInk2MoeWmma32x64DownQk4 = @import("kernels_inkling2_prefill_05.zig").buildInk2MoeWmma32x64DownQk4;
pub const buildInk2MoeWmma64x64DownQk4 = @import("kernels_inkling2_prefill_05.zig").buildInk2MoeWmma64x64DownQk4;
pub const buildInk2MoeWmma128x64DownQk4 = @import("kernels_inkling2_prefill_05.zig").buildInk2MoeWmma128x64DownQk4;
pub const buildInk2MoeWmma64x128DownQk4 = @import("kernels_inkling2_prefill_05.zig").buildInk2MoeWmma64x128DownQk4;
pub const buildInk2MoeWmma64x128DownQk4F16 = @import("kernels_inkling2_prefill_05.zig").buildInk2MoeWmma64x128DownQk4F16;
pub const buildInk2MoeWmma64x128DownQk4Atomic = @import("kernels_inkling2_prefill_05.zig").buildInk2MoeWmma64x128DownQk4Atomic;
pub const buildInk2MoeWmma64x128DownQk4F16K64 = @import("kernels_inkling2_prefill_06.zig").buildInk2MoeWmma64x128DownQk4F16K64;
pub const buildInk2MoeWmma64x128DownQk4F16K64V4 = @import("kernels_inkling2_prefill_06.zig").buildInk2MoeWmma64x128DownQk4F16K64V4;
pub const buildInk2MoeWmma64x64GuSituF16 = @import("kernels_inkling2_prefill_06.zig").buildInk2MoeWmma64x64GuSituF16;
pub const buildInk2MoeWmma64x64GuSituF16K64 = @import("kernels_inkling2_prefill_07.zig").buildInk2MoeWmma64x64GuSituF16K64;
pub const buildInk2MoeWmma64x64GuSituF16K64V4 = @import("kernels_inkling2_prefill_07.zig").buildInk2MoeWmma64x64GuSituF16K64V4;
pub const buildInk2MoeWmma128x64GuSituF16 = @import("kernels_inkling2_prefill_08.zig").buildInk2MoeWmma128x64GuSituF16;
pub const buildInk2MoeWmma128x64GuSituF16K32V4 = @import("kernels_inkling2_prefill_08.zig").buildInk2MoeWmma128x64GuSituF16K32V4;
pub const buildInk2MoeWmma128x128DownQk4F16K32V4 = @import("kernels_inkling2_prefill_09.zig").buildInk2MoeWmma128x128DownQk4F16K32V4;
pub const buildInk2MoeWmma128x128GuSituF16K32V4 = @import("kernels_inkling2_prefill_09.zig").buildInk2MoeWmma128x128GuSituF16K32V4;
pub const buildInk2MoeWmma128x256DownQk4F16K32V4 = @import("kernels_inkling2_prefill_10.zig").buildInk2MoeWmma128x256DownQk4F16K32V4;
pub const buildInk2GemmWmma128x128Qk4_256K32V4 = @import("kernels_inkling2_prefill_10.zig").buildInk2GemmWmma128x128Qk4_256K32V4;
pub const buildInk2GemmWmma64x64F16Nt = @import("kernels_inkling2_prefill_10.zig").buildInk2GemmWmma64x64F16Nt;
pub const buildInk2GemmWmma64x64F16NtK64 = @import("kernels_inkling2_prefill_11.zig").buildInk2GemmWmma64x64F16NtK64;
pub const buildInk2GemmWmma64x64F16NtK64V4 = @import("kernels_inkling2_prefill_11.zig").buildInk2GemmWmma64x64F16NtK64V4;
pub const buildInk2LoopCtrlUpBlendWmma = @import("kernels_inkling2_prefill_11.zig").buildInk2LoopCtrlUpBlendWmma;
pub const buildInk2LoopCtrlUpBlendWmmaK64V4 = @import("kernels_inkling2_prefill_12.zig").buildInk2LoopCtrlUpBlendWmmaK64V4;
pub const buildInk2LoopCtrlUpBlendQkvWmmaK64V4 = @import("kernels_inkling2_prefill_12.zig").buildInk2LoopCtrlUpBlendQkvWmmaK64V4;
pub const buildInk2GemmQk4M8Burst = @import("kernels_inkling2_prefill_13.zig").buildInk2GemmQk4M8Burst;
pub const buildInk2MoeBucketGemvGuSitu = @import("kernels_inkling2_prefill_13.zig").buildInk2MoeBucketGemvGuSitu;
pub const buildInk2MoeBucketGemvGuSituM4 = @import("kernels_inkling2_prefill_13.zig").buildInk2MoeBucketGemvGuSituM4;
pub const buildInk2MoeBucketGemvDown = @import("kernels_inkling2_prefill_13.zig").buildInk2MoeBucketGemvDown;
pub const buildInk2MoeBucketGemvDownAtomic = @import("kernels_inkling2_prefill_13.zig").buildInk2MoeBucketGemvDownAtomic;
pub const buildInk2MoeBucketGemvDownF16M4 = @import("kernels_inkling2_prefill_13.zig").buildInk2MoeBucketGemvDownF16M4;

/// Every source file of this module, for a cache key over the kernels' text.
pub const source_files = [_][]const u8{
    @embedFile("kernels_inkling2_prefill.zig"),
    @embedFile("kernels_inkling2_prefill_01.zig"),
    @embedFile("kernels_inkling2_prefill_02.zig"),
    @embedFile("kernels_inkling2_prefill_03.zig"),
    @embedFile("kernels_inkling2_prefill_04.zig"),
    @embedFile("kernels_inkling2_prefill_05.zig"),
    @embedFile("kernels_inkling2_prefill_06.zig"),
    @embedFile("kernels_inkling2_prefill_07.zig"),
    @embedFile("kernels_inkling2_prefill_08.zig"),
    @embedFile("kernels_inkling2_prefill_09.zig"),
    @embedFile("kernels_inkling2_prefill_10.zig"),
    @embedFile("kernels_inkling2_prefill_11.zig"),
    @embedFile("kernels_inkling2_prefill_12.zig"),
    @embedFile("kernels_inkling2_prefill_13.zig"),
    @embedFile("kernels_inkling2_prefill_14.zig"),
    @embedFile("kernels_inkling2_prefill_15.zig"),
    @embedFile("kernels_inkling2_prefill_16.zig"),
    @embedFile("kernels_inkling2_prefill_17.zig"),
    @embedFile("kernels_inkling2_prefill_18.zig"),
    @embedFile("kernels_inkling2_prefill_19.zig"),
    @embedFile("kernels_inkling2_prefill_20.zig"),
    @embedFile("kernels_inkling2_prefill_21.zig"),
    @embedFile("kernels_inkling2_prefill_22.zig"),
    @embedFile("kernels_inkling2_prefill_23.zig"),
    @embedFile("kernels_inkling2_prefill_24.zig"),
    @embedFile("kernels_inkling2_prefill_25.zig"),
    @embedFile("kernels_inkling2_prefill_26.zig"),
    @embedFile("kernels_inkling2_prefill_27.zig"),
    @embedFile("kernels_inkling2_prefill_28.zig"),
    @embedFile("kernels_inkling2_prefill_29.zig"),
    @embedFile("kernels_inkling2_prefill_30.zig"),
    @embedFile("kernels_inkling2_prefill_31.zig"),
    @embedFile("kernels_inkling2_prefill_32.zig"),
    @embedFile("kernels_inkling2_prefill_33.zig"),
    @embedFile("kernels_inkling2_prefill_34.zig"),
};

// Resolves every re-export above, so a name moved or renamed in a part fails the host tests.
test {
    @import("std").testing.refAllDecls(@This());
    _ = @import("kernels_inkling2_prefill_01.zig");
    _ = @import("kernels_inkling2_prefill_02.zig");
    _ = @import("kernels_inkling2_prefill_03.zig");
    _ = @import("kernels_inkling2_prefill_04.zig");
    _ = @import("kernels_inkling2_prefill_05.zig");
    _ = @import("kernels_inkling2_prefill_06.zig");
    _ = @import("kernels_inkling2_prefill_07.zig");
    _ = @import("kernels_inkling2_prefill_08.zig");
    _ = @import("kernels_inkling2_prefill_09.zig");
    _ = @import("kernels_inkling2_prefill_10.zig");
    _ = @import("kernels_inkling2_prefill_11.zig");
    _ = @import("kernels_inkling2_prefill_12.zig");
    _ = @import("kernels_inkling2_prefill_13.zig");
    _ = @import("kernels_inkling2_prefill_14.zig");
    _ = @import("kernels_inkling2_prefill_15.zig");
    _ = @import("kernels_inkling2_prefill_16.zig");
    _ = @import("kernels_inkling2_prefill_17.zig");
    _ = @import("kernels_inkling2_prefill_18.zig");
    _ = @import("kernels_inkling2_prefill_19.zig");
    _ = @import("kernels_inkling2_prefill_20.zig");
    _ = @import("kernels_inkling2_prefill_21.zig");
    _ = @import("kernels_inkling2_prefill_22.zig");
    _ = @import("kernels_inkling2_prefill_23.zig");
    _ = @import("kernels_inkling2_prefill_24.zig");
    _ = @import("kernels_inkling2_prefill_25.zig");
    _ = @import("kernels_inkling2_prefill_26.zig");
    _ = @import("kernels_inkling2_prefill_27.zig");
    _ = @import("kernels_inkling2_prefill_28.zig");
    _ = @import("kernels_inkling2_prefill_29.zig");
    _ = @import("kernels_inkling2_prefill_30.zig");
    _ = @import("kernels_inkling2_prefill_31.zig");
    _ = @import("kernels_inkling2_prefill_32.zig");
    _ = @import("kernels_inkling2_prefill_33.zig");
    _ = @import("kernels_inkling2_prefill_34.zig");
}
