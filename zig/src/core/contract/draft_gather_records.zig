//! Native compiler usage receipts are required before these default-off launches qualify.
const r = @import("registry.zig");
pub const records = [_]r.CudaRecord{
    .{ .launch = .{ .name = "qwen35_draft tf_q35d_gather_taps_vec", .symbol = "tf_q35d_gather_taps_vec", .image = "qwen35_draft", .threads = 256 }, .usage = r.none, .later_pending = true },
    .{ .launch = .{ .name = "qwen35_draft tf_q35d_gather_rows_vec", .symbol = "tf_q35d_gather_rows_vec", .image = "qwen35_draft", .threads = 256 }, .usage = r.none, .later_pending = true },
};
