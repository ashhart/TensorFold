//! Pure-integer, zero-drift speculative strategy arbiter across plain, suffix-copy, MTP, DFlash-2, and hybrid.

pub const arbiter = @import("arbiter.zig");
pub const bandit = @import("bandit.zig");
pub const bandit_store = @import("bandit_store.zig");

pub const Strategy = arbiter.Strategy;
pub const strategy_count = arbiter.strategy_count;
pub const Capabilities = arbiter.Capabilities;
pub const TurnConstraints = arbiter.TurnConstraints;
pub const Config = arbiter.Config;
pub const RoundReceipt = arbiter.RoundReceipt;
pub const Reason = arbiter.Reason;
pub const Decision = arbiter.Decision;
pub const StrategyStats = arbiter.StrategyStats;
pub const Session = arbiter.Session;
pub const Arbiter = arbiter.Arbiter;

pub const tokensPerSecMilli = arbiter.tokensPerSecMilli;
pub const ewmaUpdate = arbiter.ewmaUpdate;
pub const exceedsMarginBps = arbiter.exceedsMarginBps;
pub const strictlyBeatsByBps = arbiter.strictlyBeatsByBps;
pub const acceptanceBps = arbiter.acceptanceBps;

pub const BanditError = bandit.BanditError;
pub const StepFeatures = bandit.StepFeatures;
pub const WidthReason = bandit.WidthReason;
pub const WidthDecision = bandit.WidthDecision;
pub const FloorGateState = bandit.FloorGateState;
pub const StartupGateOutcome = bandit.StartupGateOutcome;
pub const BanditConfig = bandit.BanditConfig;
pub const ArmState = bandit.ArmState;
pub const VerifyWidthBandit = bandit.VerifyWidthBandit;
pub const BatchStreamInput = bandit.BatchStreamInput;
pub const BatchAllocSummary = bandit.BatchAllocSummary;
pub const updateSurvivalEwmaBps = bandit.updateSurvivalEwmaBps;
pub const allocateBatchVerifyWidths = bandit.allocateBatchVerifyWidths;
pub const PersistedBanditState = bandit_store.PersistedBanditState;
pub const LoadOutcome = bandit_store.LoadOutcome;
pub const resolveStateDir = bandit_store.resolveStateDir;
pub const stateFileName = bandit_store.stateFileName;
pub const StagingNameHook = bandit_store.StagingNameHook;
pub const saveAtomic = bandit_store.saveAtomic;
pub const saveAtomicWithHook = bandit_store.saveAtomicWithHook;
pub const loadVerified = bandit_store.loadVerified;

test {
    _ = arbiter;
    _ = bandit;
    _ = bandit_store;
    _ = @import("arbiter_test.zig");
    _ = @import("bandit_test.zig");
}
