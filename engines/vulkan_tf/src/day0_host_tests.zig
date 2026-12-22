//! Host test aggregator for Vulkan Myelin Day-0 admission, SPIR-V synthesis, verifier, cache, and tuner.
test {
    _ = @import("day0_admit_test.zig");
    _ = @import("day0_muse_glimmer_test.zig");
    _ = @import("day0_forward_test.zig");
    _ = @import("day0_prefix_cache_test.zig");
    _ = @import("day0_spv_test.zig");
    _ = @import("day0_tuner_test.zig");
}
