/// Bit-exact adaptive multilingual vocabulary shortlist and batched MTP planner.
pub const shortlist = @import("shortlist.zig");
pub const adaptive_cache = @import("adaptive_cache.zig");
pub const mtp_batch_plan = @import("mtp_batch_plan.zig");

pub const ScriptClass = shortlist.ScriptClass;
pub const ScriptQuotas = shortlist.ScriptQuotas;
pub const ScriptCounts = shortlist.ScriptCounts;
pub const TokenEntry = shortlist.TokenEntry;
pub const ShortlistConfig = shortlist.ShortlistConfig;
pub const ShortlistError = shortlist.ShortlistError;
pub const StaticShortlist = shortlist.StaticShortlist;
pub const buildStaticShortlist = shortlist.buildStaticShortlist;
pub const classifyPiece = shortlist.classifyPiece;

pub const AdaptiveError = adaptive_cache.AdaptiveError;
pub const SessionHotSet = adaptive_cache.SessionHotSet;
pub const CertificateStatus = adaptive_cache.CertificateStatus;
pub const ScoredToken = adaptive_cache.ScoredToken;
pub const ArgmaxCertificate = adaptive_cache.ArgmaxCertificate;
pub const TopKCertificate = adaptive_cache.TopKCertificate;
pub const collectEffectiveIds = adaptive_cache.collectEffectiveIds;
pub const cauchySchwarzBound = adaptive_cache.cauchySchwarzBound;
pub const verifyOrFallback = adaptive_cache.verifyOrFallback;
pub const verifyTopKOrFallback = adaptive_cache.verifyTopKOrFallback;
pub const verifyBoundSoundness = adaptive_cache.verifyBoundSoundness;

pub const MAX_STREAMS = mtp_batch_plan.MAX_STREAMS;
pub const DEFAULT_GRAPH_BUCKETS = mtp_batch_plan.DEFAULT_GRAPH_BUCKETS;
pub const PlanError = mtp_batch_plan.PlanError;
pub const StreamDemand = mtp_batch_plan.StreamDemand;
pub const BatchMtpConfig = mtp_batch_plan.BatchMtpConfig;
pub const StreamPlan = mtp_batch_plan.StreamPlan;
pub const BatchMtpPlan = mtp_batch_plan.BatchMtpPlan;
pub const emaFromFloat = mtp_batch_plan.emaFromFloat;
pub const planBatchMtpSteps = mtp_batch_plan.planBatchMtpSteps;

test {
    _ = @import("vocab_shortlist_test.zig");
}
