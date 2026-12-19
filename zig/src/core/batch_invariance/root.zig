//! Pure-Zig strict batch-invariant canonical reductions and SHA-256 sealed cross-batch exactness auditor.
pub const canonical_reduce = @import("canonical_reduce.zig");
pub const invariance_audit = @import("invariance_audit.zig");

pub const Error = canonical_reduce.Error;
pub const max_batch = canonical_reduce.max_batch;
pub const default_tree_chunk = canonical_reduce.default_tree_chunk;
pub const default_k_tile = canonical_reduce.default_k_tile;
pub const StrictTreeReducer = canonical_reduce.StrictTreeReducer;
pub const pairwiseSumStrict = canonical_reduce.pairwiseSumStrict;
pub const rmsnormBatch = canonical_reduce.rmsnormBatch;
pub const ropeBatch = canonical_reduce.ropeBatch;
pub const softmaxBatch = canonical_reduce.softmaxBatch;
pub const chunkedSplitKGemmBatch = canonical_reduce.chunkedSplitKGemmBatch;

pub const ArgmaxResult = invariance_audit.ArgmaxResult;
pub const MismatchKind = invariance_audit.MismatchKind;
pub const StreamTranscript = invariance_audit.StreamTranscript;
pub const InvarianceReceipt = invariance_audit.InvarianceReceipt;
pub const argmaxExact = invariance_audit.argmaxExact;
pub const ulpDistance = invariance_audit.ulpDistance;
pub const perturbUlps = invariance_audit.perturbUlps;
pub const digestKvPrefix = invariance_audit.digestKvPrefix;
pub const verifyBatchInvariant = invariance_audit.verifyBatchInvariant;

test {
    _ = @import("batch_invariance_test.zig");
}
