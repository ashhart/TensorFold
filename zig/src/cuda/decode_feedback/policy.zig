//! TF_X_DECODE_FEEDBACK: dormant until a CUDA family decodes through this ring; every CUDA open path refuses 1 by name.
pub const switch_name = "TF_X_DECODE_FEEDBACK";

/// The switch as startup parsed it, unset as 0. No family reads it: native/cuda_decode_feedback_refusal.zig refuses 1.
pub fn enabled() !bool {
    return @import("sys").environment.read(bool, switch_name, false);
}
