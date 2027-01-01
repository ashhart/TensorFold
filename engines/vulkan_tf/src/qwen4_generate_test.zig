//! Host test entry for `engines/vulkan_tf/src/qwen4_generate.zig` (CLI flags, prompt encoding, summary printing).
pub const qwen4_ultra = @import("qwen4_ultra");

test {
    _ = @import("qwen4_generate.zig");
}
