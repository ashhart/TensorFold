//! Host test entry rooted at `zig/` so Qwen4's relative imports resolve cleanly.
test {
    _ = @import("src/families/qwen4/vulkan_nvfp4_pool_test.zig");
    _ = @import("src/families/qwen4/vulkan_nvfp4_pool_open_test.zig");
    _ = @import("src/families/qwen4/vulkan_nvfp4_pool_driver_test.zig");
}
