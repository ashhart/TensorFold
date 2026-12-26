//! Bit-exact edit-aware rolling suffix-copy index and neural speculative arbitration controller.
pub const suffix_index = @import("suffix_index.zig");
pub const arbiter = @import("arbiter.zig");
pub const transcript = @import("transcript.zig");

pub const Token = suffix_index.Token;
pub const Config = suffix_index.Config;
pub const MatchProposal = suffix_index.MatchProposal;
pub const IndexCounters = suffix_index.IndexCounters;
pub const SuffixIndex = suffix_index.SuffixIndex;

pub const Strategy = arbiter.Strategy;
pub const SamplingMode = arbiter.SamplingMode;
pub const ArbiterConfig = arbiter.ArbiterConfig;
pub const RoundPlan = arbiter.RoundPlan;
pub const RoundOutcome = arbiter.RoundOutcome;
pub const VerifyReceipt = arbiter.VerifyReceipt;
pub const ArbiterCounters = arbiter.ArbiterCounters;
pub const Arbiter = arbiter.Arbiter;
pub const CandidateDist = arbiter.CandidateDist;
pub const TranscriptProof = arbiter.TranscriptProof;
pub const samplePosition = arbiter.samplePosition;
pub const verifyTranscript = arbiter.verifyTranscript;

test {
    _ = @import("edit_copy_drafter_test.zig");
    _ = @import("edit_copy_drafter_sim_test.zig");
}
