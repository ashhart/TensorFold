//! Per-target admission for optional CUDA variants.
const limits = @import("limits.zig");
pub const TargetDecision = enum { applicable, below_minimum, not_launched, optional_shared_limit };
pub fn targetDecision(r: anytype, t: limits.Sm, u: limits.Usage) TargetDecision {
    if (r.launch.only_sm != 0 and t.sm != r.launch.only_sm) return .not_launched;
    if (t.sm < r.launch.min_sm) return .below_minimum;
    if (r.optional_shared and !@import("gpu_memory").fits(u.static, r.launch.dynamic, t.smem_optin)) return .optional_shared_limit;
    return .applicable;
}
