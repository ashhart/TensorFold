//! Qwen3.5 draft gather vectorized launches with nvcc 13.0.88 compiled usage receipts across sm_80/86/89/120/121.
const r = @import("registry.zig");
pub const records = [_]r.CudaRecord{
    .{ .launch = .{ .name = "qwen35_draft tf_q35d_gather_taps_vec", .symbol = "tf_q35d_gather_taps_vec", .image = "qwen35_draft", .threads = 256 }, .usage = .{ .{ .regs = 20, .static = 0, .bound = 0 }, .{ .regs = 20, .static = 0, .bound = 0 }, .{ .regs = 20, .static = 0, .bound = 0 }, .{ .regs = 20, .static = 0, .bound = 0 }, .{ .regs = 20, .static = 0, .bound = 0 } }, .later_pending = true },
    .{ .launch = .{ .name = "qwen35_draft tf_q35d_gather_rows_vec", .symbol = "tf_q35d_gather_rows_vec", .image = "qwen35_draft", .threads = 256 }, .usage = .{ .{ .regs = 20, .static = 0, .bound = 0 }, .{ .regs = 20, .static = 0, .bound = 0 }, .{ .regs = 20, .static = 0, .bound = 0 }, .{ .regs = 20, .static = 0, .bound = 0 }, .{ .regs = 20, .static = 0, .bound = 0 } }, .later_pending = true },
};
