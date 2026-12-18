//! Host root for the barrier-free HC encoder twins and the in-frame MTP interleave: no GPU, no family build.
test {
    _ = @import("src/families/qwen4/metal_gpu_nobarrier_test.zig");
    _ = @import("src/families/qwen4/metal_inframe_mtp_test.zig");
}
