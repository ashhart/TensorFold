//! Bit-exact QSA BF16 Tensor-Core MMA (`m16n8k16`) indexer scoring reference, tile planner, and parity checks.
pub const tile_plan = @import("tile_plan.zig");
pub const mma_ref = @import("mma_ref.zig");
pub const parity = @import("parity.zig");

pub const Error = tile_plan.Error;
pub const head_dim = tile_plan.head_dim;
pub const default_heads = tile_plan.default_heads;
pub const max_heads = tile_plan.max_heads;
pub const mma_m = tile_plan.mma_m;
pub const mma_n = tile_plan.mma_n;
pub const mma_k = tile_plan.mma_k;
pub const k_tiles = tile_plan.k_tiles;
pub const default_bm = tile_plan.default_bm;
pub const default_bn = tile_plan.default_bn;
pub const default_stages = tile_plan.default_stages;
pub const default_min_rows_for_tc = tile_plan.default_min_rows_for_tc;
pub const smem_driver_reserve_bytes = tile_plan.smem_driver_reserve_bytes;
pub const smem_3cta_budget_bytes = tile_plan.smem_3cta_budget_bytes;
pub const smem_2cta_budget_bytes = tile_plan.smem_2cta_budget_bytes;

pub const DispatchKind = tile_plan.DispatchKind;
pub const Config = tile_plan.Config;
pub const TilePlan = tile_plan.TilePlan;
pub const PageTable = tile_plan.PageTable;
pub const completeBlocks = tile_plan.completeBlocks;
pub const pooledRowOffset = tile_plan.pooledRowOffset;
pub const planDispatch = tile_plan.planDispatch;

pub const MmaReduceOrder = mma_ref.MmaReduceOrder;
pub const BinaryStack = mma_ref.BinaryStack;
pub const bf16ToF32 = mma_ref.bf16ToF32;
pub const f32ToBf16Rne = mma_ref.f32ToBf16Rne;
pub const isFiniteBf16 = mma_ref.isFiniteBf16;
pub const rev5 = mma_ref.rev5;
pub const dotScalarStack = mma_ref.dotScalarStack;
pub const dotWarpSumButterfly = mma_ref.dotWarpSumButterfly;
pub const dotTcMmaK16 = mma_ref.dotTcMmaK16;
pub const scoreScalarBitExact = mma_ref.scoreScalarBitExact;
pub const scoreTcMmaReference = mma_ref.scoreTcMmaReference;
pub const scoreF64Reference = mma_ref.scoreF64Reference;

pub const ParityStats = parity.ParityStats;
pub const TopKAgreement = parity.TopKAgreement;
pub const ulpDistance = parity.ulpDistance;
pub const compareScores = parity.compareScores;
pub const verifyMaskedUntouched = parity.verifyMaskedUntouched;
pub const selectTopKBlocks = parity.selectTopKBlocks;
pub const compareTopK = parity.compareTopK;

test {
    _ = @import("qsa_tc_index_test.zig");
    _ = @import("qsa_tc_index_regression_test.zig");
}
