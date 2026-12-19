//! Host root for coalesced Qwen4 CUDA DFlash2/MTP sync regressions in Debug and ReleaseSafe.
test {
    _ = @import("src/families/qwen4/cuda_drafter_sync_test.zig");
}
