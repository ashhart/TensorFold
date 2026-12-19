//! Public surface for the unified LJF grouped MoE FC1 and 512-expert top-10 dispatch foundation.
pub const ljf_plan = @import("ljf_plan.zig");
pub const fc1_ref = @import("fc1_ref.zig");

pub const MAX_EXPERTS = ljf_plan.MAX_EXPERTS;
pub const MAX_TOP_K = ljf_plan.MAX_TOP_K;
pub const MAX_BATCH_TOKENS = ljf_plan.MAX_BATCH_TOKENS;
pub const SUPPORTED_TILE_M = ljf_plan.SUPPORTED_TILE_M;
pub const PlanError = ljf_plan.PlanError;
pub const PlanConfig = ljf_plan.PlanConfig;
pub const ExpertJob = ljf_plan.ExpertJob;
pub const TileWorkUnit = ljf_plan.TileWorkUnit;
pub const ScratchBudget = ljf_plan.ScratchBudget;
pub const LjfPlan = ljf_plan.LjfPlan;
pub const isValidTileBucket = ljf_plan.isValidTileBucket;
pub const selectTileM = ljf_plan.selectTileM;
pub const computeScratchBudget = ljf_plan.computeScratchBudget;
pub const buildLjfPlan = ljf_plan.buildLjfPlan;

pub const Fc1Error = fc1_ref.Fc1Error;
pub const Activation = fc1_ref.Activation;
pub const ExpertWeights = fc1_ref.ExpertWeights;
pub const BitExactReport = fc1_ref.BitExactReport;
pub const dotStrictF32 = fc1_ref.dotStrictF32;
pub const applyActivationStrict = fc1_ref.applyActivationStrict;
pub const evalUngroupedFc1 = fc1_ref.evalUngroupedFc1;
pub const evalLjfGroupedFc1 = fc1_ref.evalLjfGroupedFc1;
pub const compareBitExact = fc1_ref.compareBitExact;

comptime {
    _ = @import("moe_grouped_fc1_test.zig");
}
