pub const planner = @import("planner.zig");
pub const executor = @import("executor.zig");

pub const PlanError = planner.PlanError;
pub const ValidateError = planner.ValidateError;
pub const ExecError = executor.ExecError;
pub const SlotOccupant = planner.SlotOccupant;
pub const Slot = planner.Slot;
pub const FragmentationMetrics = planner.FragmentationMetrics;
pub const CompactionBudget = planner.CompactionBudget;
pub const MoveStep = planner.MoveStep;
pub const CompactionPlan = planner.CompactionPlan;
pub const externalFragmentationBps = planner.externalFragmentationBps;
pub const computeMetrics = planner.computeMetrics;
pub const validatePool = planner.validatePool;
pub const validatePlan = planner.validatePlan;
pub const planCompaction = planner.planCompaction;

pub const StepPhase = executor.StepPhase;
pub const AuditEvent = executor.AuditEvent;
pub const ExecutionReceipt = executor.ExecutionReceipt;
pub const SimulatedPageStore = executor.SimulatedPageStore;
pub const sha256Bytes = executor.sha256Bytes;
pub const compactTick = executor.compactTick;

test {
    _ = @import("kv_defrag_test.zig");
    _ = @import("monotonic_test.zig");
}
