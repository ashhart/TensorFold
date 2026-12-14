//! The host planner remains dormant until CUDA kernel dispatch is integrated.
pub const switch_name = "TF_CUDA_BATCH_INVARIANT_MOE";
pub const unsupported_message = "TF_CUDA_BATCH_INVARIANT_MOE=1 has no live CUDA kernel dispatch; unset it or set TF_CUDA_BATCH_INVARIANT_MOE=0";
pub fn refusal(enabled: bool) ?[]const u8 {
    return if (enabled) unsupported_message else null;
}
