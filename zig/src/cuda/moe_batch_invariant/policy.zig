//! Admission for the dormant host planner and reference executor.
const admission = @import("sys").cuda_moe_admission;
pub const switch_name = admission.switch_name;
pub const unsupported_message = admission.unsupported_message;
pub const refusal = admission.refusal;
pub fn enabled() !bool {
    return @import("sys").environment.read(bool, "TF_CUDA_BATCH_INVARIANT_MOE", false);
}
pub fn refusalFor(_: []const u8, _: bool) ?[]const u8 {
    return refusal(true);
}
