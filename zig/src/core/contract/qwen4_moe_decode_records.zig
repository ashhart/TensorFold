//! One-row direct expert kernels; measured across all five SMs under nvcc 13.0.88 (later compilers stay pending).
const r = @import("registry.zig");
pub const cuda = [_]r.CudaRecord{
    .{
        .launch = .{ .name = "qwen4_moe_decode q4_moe_decode_gu", .image = "qwen4_moe_decode", .symbol = "q4_moe_decode_gu", .threads = 256, .min_sm = 80 },
        .usage = .{ .{ .regs = 69, .static = 1168, .bound = 256 }, .{ .regs = 71, .static = 1168, .bound = 256 }, .{ .regs = 71, .static = 1168, .bound = 256 }, .{ .regs = 110, .static = 1168, .bound = 256 }, .{ .regs = 110, .static = 1168, .bound = 256 } },
        .later_pending = true,
    },
    .{
        .launch = .{ .name = "qwen4_moe_decode q4_moe_decode_down", .image = "qwen4_moe_decode", .symbol = "q4_moe_decode_down", .threads = 256, .min_sm = 80 },
        .usage = .{ .{ .regs = 69, .static = 1168, .bound = 256 }, .{ .regs = 71, .static = 1168, .bound = 256 }, .{ .regs = 71, .static = 1168, .bound = 256 }, .{ .regs = 95, .static = 1168, .bound = 256 }, .{ .regs = 95, .static = 1168, .bound = 256 } },
        .later_pending = true,
    },
};
