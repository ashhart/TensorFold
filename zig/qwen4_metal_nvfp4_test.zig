//! Root of `zig build test-qwen4-metal-nvfp4` (package root at `zig/`): the NVFP4 expert kernels on this GPU.
test {
    _ = @import("tests/qwen4/metal_nvfp4_experts_test.zig");
    _ = @import("src/families/qwen4/metal_nvfp4_experts.zig");
}
