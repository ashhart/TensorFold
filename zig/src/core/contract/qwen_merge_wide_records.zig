//! qwen35.cu's tf_q35_attn_merge_wide (TF_QWEN_MERGE_WIDE): five-SM usage as nvcc 13.0.88 compiles it.
const reg = @import("registry.zig");

pub const records = [_]reg.CudaRecord{
    .{ .launch = .{ .name = "qwen35 tf_q35_attn_merge_wide", .symbol = "tf_q35_attn_merge_wide", .image = "qwen35", .threads = 256 }, .usage = .{ .{ .regs = 32, .static = 512, .bound = 256 }, .{ .regs = 40, .static = 512, .bound = 256 }, .{ .regs = 40, .static = 512, .bound = 256 }, .{ .regs = 35, .static = 512, .bound = 256 }, .{ .regs = 35, .static = 512, .bound = 256 } } },
};
