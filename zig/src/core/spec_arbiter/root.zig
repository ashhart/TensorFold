//! Pure-integer, zero-drift speculative strategy arbiter across plain, suffix-copy, MTP, DFlash-2, and hybrid.

pub const arbiter = @import("arbiter.zig");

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

test {
    _ = arbiter;
    _ = @import("arbiter_test.zig");
}
