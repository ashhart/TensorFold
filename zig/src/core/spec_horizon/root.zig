//! Concurrency-aware speculative verify-depth EMA controller and intermediate prefix checkpoint planner.

pub const horizon = @import("horizon.zig");
pub const checkpoint_budget = @import("checkpoint_budget.zig");

pub const ContentType = horizon.ContentType;
pub const Roofline = horizon.Roofline;
pub const HorizonConfig = horizon.Config;
pub const TransitionReason = horizon.TransitionReason;
pub const Decision = horizon.Decision;
pub const HorizonTelemetry = horizon.Telemetry;
pub const HorizonController = horizon.Controller;
pub const HorizonError = horizon.Error;
pub const validateConcurrency = horizon.validateConcurrency;

pub const CostModel = checkpoint_budget.CostModel;
pub const CheckpointRequest = checkpoint_budget.Request;
pub const PlanSummary = checkpoint_budget.PlanSummary;
pub const SlicePlan = checkpoint_budget.SlicePlan;
pub const OwnedPlan = checkpoint_budget.OwnedPlan;
pub const WarmHitStats = checkpoint_budget.WarmHitStats;
pub const CheckpointError = checkpoint_budget.Error;
pub const checkedLcm = checkpoint_budget.checkedLcm;
pub const isPromptTooShort = checkpoint_budget.isPromptTooShort;
pub const extraWorkFraction = checkpoint_budget.extraWorkFraction;
pub const planSummary = checkpoint_budget.planSummary;
pub const planInto = checkpoint_budget.planInto;
pub const planCheckpoints = checkpoint_budget.plan;
pub const nearestCheckpointForEdit = checkpoint_budget.nearestCheckpointForEdit;
pub const warmHitStats = checkpoint_budget.warmHitStats;
