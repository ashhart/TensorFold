//! Mathematically bit-exact two-stage Cauchy-Schwarz pruned LM-head argmax and top-k foundation.
pub const bound = @import("bound.zig");
pub const prune = @import("prune.zig");

pub const BuildError = bound.BuildError;
pub const RowBounds = bound.RowBounds;
pub const buildRowBounds = bound.buildRowBounds;
pub const dotApproxF64 = bound.dotApproxF64;
pub const exactDotF32 = bound.exactDotF32;
pub const mayOverflowF32 = bound.mayOverflowF32;
pub const upperBoundF64 = bound.upperBoundF64;
pub const l2NormUpF64 = bound.l2NormUpF64;
pub const gamma32 = bound.gamma32;
pub const gamma64 = bound.gamma64;

pub const PruneError = prune.PruneError;
pub const ScoredToken = prune.ScoredToken;
pub const NonFinitePolicy = prune.NonFinitePolicy;
pub const ArgmaxOptions = prune.ArgmaxOptions;
pub const TopKOptions = prune.TopKOptions;
pub const StageStats = prune.StageStats;
pub const ArgmaxResult = prune.ArgmaxResult;
pub const TopKResult = prune.TopKResult;
pub const Scratch = prune.Scratch;
pub const isBetter = prune.isBetter;
pub const exactArgmax = prune.exactArgmax;
pub const exactArgmaxWithScratch = prune.exactArgmaxWithScratch;
pub const exactArgmaxCustom = prune.exactArgmaxCustom;
pub const exactTopK = prune.exactTopK;
pub const exactTopKWithScratch = prune.exactTopKWithScratch;
pub const exactTopKCustom = prune.exactTopKCustom;
pub const referenceArgmax = prune.referenceArgmax;
pub const referenceTopK = prune.referenceTopK;

test {
    _ = bound;
    _ = prune;
    _ = @import("exact_lm_prune_test.zig");
}
