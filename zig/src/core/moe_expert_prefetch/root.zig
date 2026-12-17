//! Deterministic MoE lookahead expert prefetcher and pinning-budget controller.
pub const config = @import("config.zig");
pub const prefetcher = @import("prefetcher.zig");

pub const PrefetchPolicy = config.PrefetchPolicy;
pub const PolicyError = config.PolicyError;
pub const Residency = config.Residency;
pub const ExpertState = config.ExpertState;
pub const LayerSummary = config.LayerSummary;
pub const PrefetchAction = config.PrefetchAction;
pub const PrefetchPlan = config.PrefetchPlan;
pub const PrefetchStats = config.PrefetchStats;

pub const ExpertPrefetcher = prefetcher.ExpertPrefetcher;
pub const Error = prefetcher.Error;

comptime {
    _ = @import("moe_expert_prefetch_test.zig");
}
