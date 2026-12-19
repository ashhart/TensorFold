pub const plan = @import("plan.zig");
pub const wy_ref = @import("wy_ref.zig");
pub const parity = @import("parity.zig");

pub const Error = plan.Error;
pub const DispatchMode = plan.DispatchMode;
pub const GemmPrecision = plan.GemmPrecision;
pub const WyConfig = plan.WyConfig;
pub const GdnShape = plan.GdnShape;
pub const DispatchPlan = plan.DispatchPlan;
pub const isValidChunkSize = plan.isValidChunkSize;
pub const parseOptInFlag = plan.parseOptInFlag;
pub const estimateSmemBytes = plan.estimateSmemBytes;
pub const estimateScratchBytes = plan.estimateScratchBytes;
pub const planGdnWyDispatch = plan.planGdnWyDispatch;

pub const Inputs = wy_ref.Inputs;
pub const validateInputs = wy_ref.validateInputs;
pub const roundToTf32 = wy_ref.roundToTf32;
pub const runSequentialF64 = wy_ref.runSequentialF64;
pub const runSequentialF32 = wy_ref.runSequentialF32;
pub const runChunkwiseWy = wy_ref.runChunkwiseWy;

pub const ParityStats = parity.ParityStats;
pub const ParityTolerance = parity.ParityTolerance;
pub const orderedUlpDiffF32 = parity.orderedUlpDiffF32;
pub const compareF32 = parity.compareF32;
pub const compareF32AgainstF64 = parity.compareF32AgainstF64;
pub const compareOutputs = parity.compareOutputs;
pub const compareStates = parity.compareStates;
pub const withinTolerance = parity.withinTolerance;

test {
    _ = @import("gdn_fast_wy_test.zig");
}
