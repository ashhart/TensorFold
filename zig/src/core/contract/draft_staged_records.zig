//! Native nvcc 13.0.88 5-SM usage receipts (sm_80/86/89/120/121) for staged-key DFlash2 attention partials.
const r = @import("registry.zig");
pub const records = [_]r.CudaRecord{
    .{ .launch = .{ .name = "qwen35_draft tf_q35d_attn_partial_kv", .symbol = "tf_q35d_attn_partial_kv", .image = "qwen35_draft", .threads = 256 }, .usage = .{ .{ .regs = 121, .static = 42240, .bound = 256 }, .{ .regs = 121, .static = 42240, .bound = 256 }, .{ .regs = 121, .static = 42240, .bound = 256 }, .{ .regs = 125, .static = 42240, .bound = 256 }, .{ .regs = 125, .static = 42240, .bound = 256 } } },
};
