//! MTP rank-scan launch declarations and nvcc 13.0.88 -O3 Gate 5 usage across all five release SMs.
const registry = @import("registry.zig");

pub const records = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "glm MTP rank pick", .symbol = "tf_glm_mtp_pick", .image = "glm_glue", .threads = 32, .min_sm = 80 }, .usage = .{ .{ .regs = 18, .static = 0, .bound = 32 }, .{ .regs = 18, .static = 0, .bound = 32 }, .{ .regs = 18, .static = 0, .bound = 32 }, .{ .regs = 18, .static = 0, .bound = 32 }, .{ .regs = 18, .static = 0, .bound = 32 } }, .later_pending = true },
    .{ .launch = .{ .name = "glm MTP rank pick tie control", .symbol = "tf_ctl_glm_mtp_pick_tie", .image = "contract_controls", .threads = 32, .min_sm = 80 }, .usage = .{ .{ .regs = 18, .static = 0, .bound = 32 }, .{ .regs = 18, .static = 0, .bound = 32 }, .{ .regs = 18, .static = 0, .bound = 32 }, .{ .regs = 18, .static = 0, .bound = 32 }, .{ .regs = 18, .static = 0, .bound = 32 } }, .later_pending = true },
    .{ .launch = .{ .name = "glm MTP rank pick NaN control", .symbol = "tf_ctl_glm_mtp_pick_nan", .image = "contract_controls", .threads = 32, .min_sm = 80 }, .usage = .{ .{ .regs = 18, .static = 0, .bound = 32 }, .{ .regs = 16, .static = 0, .bound = 32 }, .{ .regs = 17, .static = 0, .bound = 32 }, .{ .regs = 18, .static = 0, .bound = 32 }, .{ .regs = 18, .static = 0, .bound = 32 } }, .later_pending = true },
};
