//! prompt16's two Ripple prompt-pass kernels with no measured usage yet (BF16 wide, lean gate/up): no usage.
const registry = @import("registry.zig");
const none = registry.none;

pub const cuda = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "prompt16 tf_prompt_bf16_wide", .symbol = "tf_prompt_bf16_wide", .image = "prompt16", .threads = 256, .dynamic = 98304, .opt_in = true }, .usage = none },
    .{ .launch = .{ .name = "prompt16 tf_prompt_lean_gu", .symbol = "tf_prompt_lean_gu", .image = "prompt16", .threads = 256, .dynamic = 76848, .opt_in = true }, .usage = none },
};
