//! The expert cache's switches that are read once at its opening.
const std = @import("std");
const sys = @import("sys");

/// TF_QWEN4_EXPERT_POLICY: `lfu` (default) keeps the most demanded experts (a decaying count); `clock`: CLOCK.
pub fn heat() bool {
    return (sys.environment.read(u8, "TF_QWEN4_EXPERT_POLICY", 0) catch 0) == 0;
}

/// TF_QWEN4_NOCACHE (default 1): 1 reads the experts with F_NOCACHE, past the OS file cache.
pub fn nocache() bool {
    return (sys.environment.read(bool, "TF_QWEN4_NOCACHE", true) catch true);
}

/// TF_QWEN4_EXPERT_FAIL_LAYER=L (diagnostic, fault injection).
pub fn failLayer() ?usize {
    return (sys.environment.read(?usize, "TF_QWEN4_EXPERT_FAIL_LAYER", null) catch null);
}

/// TF_QWEN4_EXPERT_PIPELINE: 1 (default) makes demands on the cache's thread while the GPU waits; 0 drains.
pub fn pipeline() bool {
    return (sys.environment.read(bool, "TF_QWEN4_EXPERT_PIPELINE", true) catch true);
}

/// TF_QWEN4_EXPERT_Q2=1 (fast mode, default off).
pub fn q2() bool {
    return (sys.environment.read(bool, "TF_QWEN4_EXPERT_Q2", false) catch false);
}
