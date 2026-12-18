//! Deterministic MoE lookahead expert prefetcher and pinning-budget controller.
pub const config = @import("config.zig");
pub const prefetcher = @import("prefetcher.zig");
pub const horizon_queue = @import("horizon_queue.zig");
pub const budget_controller = @import("budget_controller.zig");
pub const routing_guard = @import("routing_guard.zig");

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

pub const HorizonConfig = horizon_queue.HorizonConfig;
pub const HorizonError = horizon_queue.HorizonError;
pub const LayerCandidates = horizon_queue.LayerCandidates;
pub const QueuedPrefetch = horizon_queue.QueuedPrefetch;
pub const ReceiptKind = horizon_queue.ReceiptKind;
pub const ResidencyReceipt = horizon_queue.ResidencyReceipt;
pub const HorizonPlan = horizon_queue.HorizonPlan;
pub const HorizonStats = horizon_queue.HorizonStats;
pub const HorizonQueue = horizon_queue.HorizonQueue;

pub const BudgetConfig = budget_controller.BudgetConfig;
pub const BudgetError = budget_controller.BudgetError;
pub const PressureLevel = budget_controller.PressureLevel;
pub const PressureSnapshot = budget_controller.PressureSnapshot;
pub const ResizePlan = budget_controller.ResizePlan;
pub const BudgetStats = budget_controller.BudgetStats;
pub const PinBudgetController = budget_controller.PinBudgetController;

pub const RoutingSnapshot = routing_guard.RoutingSnapshot;
pub const RoutingGuard = routing_guard.RoutingGuard;
pub const GuardError = routing_guard.GuardError;

comptime {
    _ = @import("moe_expert_prefetch_test.zig");
    _ = @import("horizon_budget_test.zig");
    _ = @import("budget_controller_test.zig");
}
