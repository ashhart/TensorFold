//! CUDA VMM sleep/wake on the host: the region manager on an injected driver, the flag and both entrypoint refusals.
test {
    _ = @import("core/cuda_vmm_sleep_test.zig");
    _ = @import("core/cuda_vmm_sleep_cleanup_test.zig");
}
