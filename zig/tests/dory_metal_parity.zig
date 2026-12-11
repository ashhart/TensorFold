//! Dory Metal end-to-end parity test suite.
test {
    _ = @import("dory_metal/bf16_exl3_test.zig");
    _ = @import("dory_metal/embeds_attn_test.zig");
    _ = @import("dory_metal/head_test.zig");
    _ = @import("dory_metal/sample_test.zig");
    _ = @import("dory_metal/fused_loop_test.zig");
}
