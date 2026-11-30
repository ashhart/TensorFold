//! prompt16's Ripple prompt-pass kernel with no measured usage yet (the one-slice BF16 wide tile): no usage.
const registry = @import("registry.zig");
const none = registry.none;

pub const cuda = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "prompt16 tf_prompt_bf16_wide", .symbol = "tf_prompt_bf16_wide", .image = "prompt16", .threads = 256, .dynamic = 98304, .opt_in = true }, .usage = none },
};
