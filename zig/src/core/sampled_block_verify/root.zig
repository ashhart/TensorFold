//! Exact FP64-promoted sampled block and multi-branch tree speculative verifier foundation.
pub const block_verify = @import("block_verify.zig");
pub const batch_verify = @import("batch_verify.zig");

pub const max_block_len = block_verify.max_block_len;
pub const draft_sum_tol = block_verify.draft_sum_tol;
pub const DeterministicRng = block_verify.DeterministicRng;
pub const SamplingConfig = block_verify.SamplingConfig;
pub const TreeNode = block_verify.TreeNode;
pub const LinearBlockSpec = block_verify.LinearBlockSpec;
pub const TreeBlockSpec = block_verify.TreeBlockSpec;
pub const VerifyOutcome = block_verify.VerifyOutcome;
pub const validateSampling = block_verify.validateSampling;
pub const greedyArgmaxF64 = block_verify.greedyArgmaxF64;
pub const logitsToProbsF64 = block_verify.logitsToProbsF64;
pub const validateAndNormalizeDraftProbsF64 = block_verify.validateAndNormalizeDraftProbsF64;
pub const acceptStepF64 = block_verify.acceptStepF64;
pub const computeResidualF64 = block_verify.computeResidualF64;
pub const sampleFromWeightsF64 = block_verify.sampleFromWeightsF64;
pub const sampleResidualF64 = block_verify.sampleResidualF64;
pub const validateTreeTopology = block_verify.validateTreeTopology;
pub const verifyLinearProbsF64 = block_verify.verifyLinearProbsF64;
pub const verifyLinearBlock = block_verify.verifyLinearBlock;
pub const verifyTreeBlock = block_verify.verifyTreeBlock;

pub const max_batch_streams = batch_verify.max_batch_streams;
pub const BlockSpec = batch_verify.BlockSpec;
pub const StreamRequest = batch_verify.StreamRequest;
pub const StreamOutcome = batch_verify.StreamOutcome;
pub const BatchResult = batch_verify.BatchResult;
pub const verifySingleStream = batch_verify.verifySingleStream;
pub const verifyBatch = batch_verify.verifyBatch;

test {
    _ = block_verify;
    _ = batch_verify;
    _ = @import("sampled_block_verify_test.zig");
}
