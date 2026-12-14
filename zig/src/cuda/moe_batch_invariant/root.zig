//! Dormant host MoE planner and reference executor; CUDA dispatch is not integrated.
pub const policy = @import("policy.zig");
pub const plan = @import("plan.zig");
pub const executor = @import("executor.zig");

test {
    _ = @import("moe_batch_invariant_test.zig");
}
