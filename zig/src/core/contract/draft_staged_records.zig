//! Native compiler usage receipts are required before these default-off launches qualify.
const r = @import("registry.zig");
pub const records = [_]r.CudaRecord{
    .{ .launch = .{ .name = "qwen35_draft tf_q35d_attn_partial_kv", .symbol = "tf_q35d_attn_partial_kv", .image = "qwen35_draft", .threads = 256 }, .usage = r.none, .later_pending = true },
};
