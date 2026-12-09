//! Dory Metal end-to-end parity test suite.
test {
    _ = @import("dory_metal/bf16_exl3_test.zig");
    _ = @import("dory_metal/embeds_attn_test.zig");
    _ = @import("dory_metal/head_test.zig");
    _ = @import("dory_metal/sample_test.zig");
    _ = @import("dory_metal/fused_loop_test.zig");
    _ = @import("dory_metal/dflash2_core_test.zig");
    _ = @import("dory_metal/dflash2_cascade_test.zig");
    _ = @import("dory_metal/dflash2_batch_test.zig");
    _ = @import("dory_metal/dflash2_k5_snap_test.zig");
    _ = @import("dory_metal/dflash2_prefill_step_test.zig");
    _ = @import("dory_metal/score_test.zig");
}
