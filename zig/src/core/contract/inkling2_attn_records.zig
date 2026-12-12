//! Inkling 2's inkling2_attn, inkling2_pattn images: every SM's compile records (nvcc 13.0, 13.2, 13.3).
const registry = @import("registry.zig");

/// nvcc 13.0's usage, the compiler of the release fatbins.
pub const cuda = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "inkling2_attn tf_ink2_prep", .symbol = "tf_ink2_prep", .image = "inkling2_attn", .threads = 32, .min_sm = 80 }, .usage = .{ .{ .regs = 26, .static = 0 }, .{ .regs = 26, .static = 0 }, .{ .regs = 26, .static = 0 }, .{ .regs = 28, .static = 0 }, .{ .regs = 28, .static = 0 } } },
    .{ .launch = .{ .name = "inkling2_attn tf_ink2_rel_table", .symbol = "tf_ink2_rel_table", .image = "inkling2_attn", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 31, .static = 0 }, .{ .regs = 38, .static = 0 }, .{ .regs = 38, .static = 0 }, .{ .regs = 39, .static = 0 }, .{ .regs = 39, .static = 0 } } },
    .{ .launch = .{ .name = "inkling2_attn tf_ink2_attn", .symbol = "tf_ink2_attn", .image = "inkling2_attn", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 208, .static = 34816, .bound = 128 }, .{ .regs = 208, .static = 34816, .bound = 128 }, .{ .regs = 208, .static = 34816, .bound = 128 }, .{ .regs = 196, .static = 34816, .bound = 128 }, .{ .regs = 188, .static = 34816, .bound = 128 } } },
    .{ .launch = .{ .name = "inkling2_attn tf_ink2_attn_fold", .symbol = "tf_ink2_attn_fold", .image = "inkling2_attn", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 254, .static = 34816, .bound = 128 }, .{ .regs = 254, .static = 34816, .bound = 128 }, .{ .regs = 254, .static = 34816, .bound = 128 }, .{ .regs = 255, .static = 34816, .bound = 128 }, .{ .regs = 255, .static = 34816, .bound = 128 } } },
    .{ .launch = .{ .name = "inkling2_attn tf_ink2_merge", .symbol = "tf_ink2_merge", .image = "inkling2_attn", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 32, .static = 0 }, .{ .regs = 40, .static = 0 }, .{ .regs = 40, .static = 0 }, .{ .regs = 40, .static = 0 }, .{ .regs = 40, .static = 0 } } },
    .{ .launch = .{ .name = "inkling2_pattn tf_ink2_attn_prompt", .symbol = "tf_ink2_attn_prompt", .image = "inkling2_pattn", .threads = 256, .dynamic = 98304, .opt_in = true, .min_sm = 80 }, .usage = .{ .{ .regs = 255, .static = 0, .bound = 256 }, .{ .regs = 255, .static = 0, .bound = 256 }, .{ .regs = 255, .static = 0, .bound = 256 }, .{ .regs = 255, .static = 0, .bound = 256 }, .{ .regs = 255, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "inkling2_pattn tf_ink2_attn_slide", .symbol = "tf_ink2_attn_slide", .image = "inkling2_pattn", .threads = 256, .dynamic = 98304, .opt_in = true, .min_sm = 80 }, .usage = .{ .{ .regs = 255, .static = 0, .bound = 256 }, .{ .regs = 255, .static = 0, .bound = 256 }, .{ .regs = 255, .static = 0, .bound = 256 }, .{ .regs = 255, .static = 0, .bound = 256 }, .{ .regs = 255, .static = 0, .bound = 256 } } },
};
/// nvcc 13.2's measured register usage for the split and sliding attention kernel.
pub const cuda_132 = [_]registry.Override{
    .{ .name = "inkling2_attn tf_ink2_attn", .usage = .{ .{ .regs = 208, .static = 34816, .bound = 128 }, .{ .regs = 208, .static = 34816, .bound = 128 }, .{ .regs = 208, .static = 34816, .bound = 128 }, .{ .regs = 202, .static = 34816, .bound = 128 }, .{ .regs = 202, .static = 34816, .bound = 128 } } },
};
/// nvcc 13.3 matches the 13.2 override for these launches.
pub const cuda_133 = cuda_132;
/// Unmeasured launches awaiting five-SM nvcc cubin receipts on a CUDA runner.
pub const pending = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "inkling2_attn tf_ink2_attn_slide_v2", .symbol = "tf_ink2_attn_slide_v2", .image = "inkling2_attn", .threads = 128, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
};
