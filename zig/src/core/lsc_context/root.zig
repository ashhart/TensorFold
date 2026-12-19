//! Standalone Log-Structured Context (LSC) hysteretic KV boundary trimming and canonical replay core module.
pub const rounds = @import("rounds.zig");
pub const trimmer = @import("trimmer.zig");
pub const canonical = @import("canonical.zig");
pub const timestamp = @import("timestamp.zig");

pub const Role = rounds.Role;
pub const Message = rounds.Message;
pub const Round = rounds.Round;
pub const Grouped = rounds.Grouped;
pub const GroupError = rounds.GroupError;
pub const group = rounds.group;
pub const hasOrphanLeadingTool = rounds.hasOrphanLeadingTool;

pub const Config = trimmer.Config;
pub const ConfigError = trimmer.ConfigError;
pub const StepError = trimmer.StepError;
pub const TrimOutcome = trimmer.TrimOutcome;
pub const KeptSpan = trimmer.KeptSpan;
pub const StepResult = trimmer.StepResult;
pub const Telemetry = trimmer.Telemetry;
pub const Trimmer = trimmer.Trimmer;

pub const default_max_depth = canonical.default_max_depth;
pub const CanonicalOptions = canonical.CanonicalOptions;
pub const JsonError = canonical.JsonError;
pub const PreserveError = canonical.PreserveError;
pub const CanonicalResult = canonical.CanonicalResult;
pub const ReplySeal = canonical.ReplySeal;
pub const canonicalizeJson = canonical.canonicalizeJson;
pub const canonicalizeToolJson = canonical.canonicalizeToolJson;
pub const sealAssistantReply = canonical.sealAssistantReply;
pub const verifyAssistantReply = canonical.verifyAssistantReply;
pub const verifyTranscriptReplies = canonical.verifyTranscriptReplies;

pub const TimestampError = timestamp.TimestampError;
pub const FrozenTimestamp = timestamp.FrozenTimestamp;
pub const SessionClock = timestamp.SessionClock;

test {
    _ = @import("lsc_context_test.zig");
    _ = @import("canonical_test.zig");
}
