//! TFQ expert windows: launch geometry and nvcc 13.0's usage on five SMs; nvcc 13.3 compiles the same.
const std = @import("std");
const reg = @import("registry.zig");
const U = @FieldType(reg.CudaRecord, "usage");
const measured = [_]struct { []const u8, u32, U }{
    .{ "tf_tfq6_moe_gu_half", 256, .{ .{ .regs = 80, .static = 4688, .bound = 256 }, .{ .regs = 80, .static = 4688, .bound = 256 }, .{ .regs = 80, .static = 4688, .bound = 256 }, .{ .regs = 80, .static = 4660, .bound = 256 }, .{ .regs = 80, .static = 4660, .bound = 256 } } },
    .{ "tf_tfq6_moe_gu_finish", 32, .{ .{ .regs = 30, .static = 0, .bound = 32 }, .{ .regs = 30, .static = 0, .bound = 32 }, .{ .regs = 30, .static = 0, .bound = 32 }, .{ .regs = 32, .static = 0, .bound = 32 }, .{ .regs = 32, .static = 0, .bound = 32 } } },
    .{ "tf_tfq6_moe_gu_group", 256, .{ .{ .regs = 126, .static = 18512, .bound = 256 }, .{ .regs = 110, .static = 18512, .bound = 256 }, .{ .regs = 110, .static = 18512, .bound = 256 }, .{ .regs = 128, .static = 18484, .bound = 256 }, .{ .regs = 128, .static = 18484, .bound = 256 } } },
    .{ "tf_tfq6_moe_down_group", 256, .{ .{ .regs = 119, .static = 18460, .bound = 256 }, .{ .regs = 106, .static = 18460, .bound = 256 }, .{ .regs = 106, .static = 18460, .bound = 256 }, .{ .regs = 128, .static = 18460, .bound = 256 }, .{ .regs = 128, .static = 18460, .bound = 256 } } },
    .{ "tf_tfq6_moe_plan", 512, .{ .{ .regs = 29, .static = 4096, .bound = 512 }, .{ .regs = 27, .static = 4096, .bound = 512 }, .{ .regs = 27, .static = 4096, .bound = 512 }, .{ .regs = 27, .static = 4096, .bound = 512 }, .{ .regs = 27, .static = 4096, .bound = 512 } } },
    .{ "tf_tfq6_moe_gu_plan", 256, .{ .{ .regs = 126, .static = 18512, .bound = 256 }, .{ .regs = 110, .static = 18512, .bound = 256 }, .{ .regs = 110, .static = 18512, .bound = 256 }, .{ .regs = 128, .static = 18484, .bound = 256 }, .{ .regs = 128, .static = 18484, .bound = 256 } } },
    .{ "tf_tfq6_moe_down_plan", 256, .{ .{ .regs = 119, .static = 18460, .bound = 256 }, .{ .regs = 106, .static = 18460, .bound = 256 }, .{ .regs = 106, .static = 18460, .bound = 256 }, .{ .regs = 128, .static = 18460, .bound = 256 }, .{ .regs = 128, .static = 18460, .bound = 256 } } },
};
/// Experts on FP16 inputs (tfq6_moe_f16.cuh): nvcc 13.0's usage, later compilers' pending.
const halves = [_]struct { []const u8, u32, U }{
    .{ "tf_tfq6_moe_gu_f16_16", 512, .{ .{ .regs = 126, .static = 39376, .bound = 512 }, .{ .regs = 125, .static = 39376, .bound = 512 }, .{ .regs = 125, .static = 39376, .bound = 512 }, .{ .regs = 122, .static = 40400, .bound = 512 }, .{ .regs = 122, .static = 40400, .bound = 512 } } },
    .{ "tf_tfq6_moe_gu_f16_64", 256, .{ .{ .regs = 128, .static = 33360, .bound = 256 }, .{ .regs = 128, .static = 33360, .bound = 256 }, .{ .regs = 128, .static = 33360, .bound = 256 }, .{ .regs = 128, .static = 34384, .bound = 256 }, .{ .regs = 128, .static = 34384, .bound = 256 } } },
    .{ "tf_tfq6_moe_down_f16_16", 256, .{ .{ .regs = 118, .static = 8796, .bound = 256 }, .{ .regs = 118, .static = 8796, .bound = 256 }, .{ .regs = 118, .static = 8796, .bound = 256 }, .{ .regs = 125, .static = 9824, .bound = 256 }, .{ .regs = 125, .static = 9824, .bound = 256 } } },
    .{ "tf_tfq6_moe_down_f16_64", 256, .{ .{ .regs = 128, .static = 35100, .bound = 256 }, .{ .regs = 128, .static = 35100, .bound = 256 }, .{ .regs = 128, .static = 35100, .bound = 256 }, .{ .regs = 128, .static = 36128, .bound = 256 }, .{ .regs = 128, .static = 36128, .bound = 256 } } },
};
/// One row's gate and up in one block: nvcc 13.0's usage, later compilers' pending.
const pair: reg.CudaRecord = .{
    .launch = .{ .name = "tfq6 tf_tfq6_moe_gu_pair_a8", .symbol = "tf_tfq6_moe_gu_pair_a8", .image = "tfq6", .threads = 512, .min_sm = 80 },
    .usage = .{ .{ .regs = 80, .static = 1024, .bound = 512 }, .{ .regs = 95, .static = 1024, .bound = 512 }, .{ .regs = 95, .static = 1024, .bound = 512 }, .{ .regs = 96, .static = 1024, .bound = 512 }, .{ .regs = 96, .static = 1024, .bound = 512 } },
    .later_pending = true,
};
pub const cuda = blk: {
    var out: [measured.len + halves.len + 1]reg.CudaRecord = undefined;
    out[measured.len + halves.len] = pair;
    for (measured ++ halves, out[0 .. measured.len + halves.len], 0..) |m, *r, i| r.* = .{
        .launch = .{ .name = "tfq6 " ++ m[0], .symbol = m[0], .image = "tfq6", .threads = m[1], .min_sm = 80 },
        .usage = m[2],
        .later_pending = i >= measured.len,
    };
    break :blk out;
};
