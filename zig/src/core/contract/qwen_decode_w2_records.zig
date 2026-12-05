//! qwen35_kv8.cu's tf_q35_attn_rows8_w2_whole (TF_QWEN_DECODE_W2): five-SM usage as nvcc 13.0.88 compiles it.
const reg = @import("registry.zig");

pub const records = [_]reg.CudaRecord{
    .{ .launch = .{ .name = "tf_q35_attn_rows8_w2_whole", .symbol = "tf_q35_attn_rows8_w2_whole", .image = "qwen35_kv8", .threads = 128, .min_sm = 120 }, .usage = .{ .{ .regs = 0, .static = 0 }, .{ .regs = 0, .static = 0 }, .{ .regs = 0, .static = 0 }, .{ .regs = 255, .static = 47360, .bound = 128 }, .{ .regs = 255, .static = 47360, .bound = 128 } } },
};
