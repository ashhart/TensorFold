//! W4A4 NVFP4 expert tiles (nvfp4_experts_w4a4_sm120.cu): launch identities stay pending except bound nvcc 13.3 tuples.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

const image = "nvfp4_experts_w4a4_sm120";

pub const records = [_]registry.CudaRecord{
    .{
        .launch = .{ .name = image ++ " tf_nvfp4_quant_act_b16", .symbol = "tf_nvfp4_quant_act_b16", .image = image, .threads = 256, .min_sm = 80 },
        .usage = registry.none,
    },
    .{
        .launch = .{ .name = image ++ " tf_nvfp4_w4a4_swiglu_sm120", .symbol = "tf_nvfp4_w4a4_swiglu_sm120", .image = image, .threads = 256, .min_sm = 120 },
        .usage = registry.none,
    },
    .{
        .launch = .{ .name = image ++ " tf_nvfp4_w4a4_down_f32_sm120", .symbol = "tf_nvfp4_w4a4_down_f32_sm120", .image = image, .threads = 256, .min_sm = 120 },
        .usage = registry.none,
    },
};

/// Measured nvcc 13.3 resource tuples bound specifically to compiler release 13.3 via pending_132.zig.
pub const cuda_133 = [_]registry.Override{
    .{
        .name = image ++ " tf_nvfp4_quant_act_b16",
        .usage = .{ .{ .regs = 34, .static = 0, .bound = 256 }, .{ .regs = 34, .static = 0, .bound = 256 }, .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 } },
    },
    .{
        .name = image ++ " tf_nvfp4_w4a4_swiglu_sm120",
        .usage = .{ .{ .regs = 0, .static = 0, .bound = 256 }, .{ .regs = 0, .static = 0, .bound = 256 }, .{ .regs = 0, .static = 0, .bound = 256 }, .{ .regs = 126, .static = 36864, .bound = 256 }, .{ .regs = 126, .static = 36864, .bound = 256 } },
    },
    .{
        .name = image ++ " tf_nvfp4_w4a4_down_f32_sm120",
        .usage = .{ .{ .regs = 0, .static = 0, .bound = 256 }, .{ .regs = 0, .static = 0, .bound = 256 }, .{ .regs = 0, .static = 0, .bound = 256 }, .{ .regs = 119, .static = 27648, .bound = 256 }, .{ .regs = 119, .static = 27648, .bound = 256 } },
    },
};

test "W4A4 records stay pending on unmeasured compilers and fit applicable SMs under bound nvcc 13.3" {
    const t = std.testing;
    for (records) |r| {
        for ([_]?limits.Nvcc{ null, .{ .major = 13, .minor = 0 }, .{ .major = 13, .minor = 2 }, .{ .major = 14, .minor = 0 } }) |release| {
            for (registry.usageFor(r, release)) |u| try t.expectEqual(@as(u32, 0), u.regs);
        }
        var bound = r;
        bound.usage = registry.usageFor(r, .{ .major = 13, .minor = 3 });
        try t.expectEqual(@as(usize, 0), try registry.checkCuda(t.allocator, &.{bound}, false));
    }
}
