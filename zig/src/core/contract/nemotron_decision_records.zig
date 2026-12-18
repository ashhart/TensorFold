//! Nemotron 3.5 Decision's CUDA launches: nemotron_decision.cu's glue and attention, and the opt-in FP8 attention.
const registry = @import("registry.zig");

fn glue(comptime name: []const u8, regs: [5]u32, static: u32) registry.CudaRecord {
    var usage: [5]@import("limits.zig").Usage = undefined;
    for (&usage, regs) |*u, r| u.* = .{ .regs = r, .static = static, .bound = 256 };
    return .{ .launch = .{ .name = "nemotron_decision " ++ name, .symbol = name, .image = "nemotron_decision", .threads = 256 }, .usage = usage };
}

/// nvcc 13.0's usage (nvcc -cubin per SM at the image's flags), the compiler of the release fatbins.
pub const cuda = [_]registry.CudaRecord{
    glue("tf_nd_add_rms", .{ 40, 40, 40, 40, 40 }, 32),
    glue("tf_nd_rope", .{ 32, 36, 36, 36, 36 }, 0),
    glue("tf_nd_rope_table", .{ 22, 22, 22, 22, 22 }, 0),
    glue("tf_nd_silu_mul", .{ 19, 22, 22, 20, 20 }, 0),
    glue("tf_nd_readout", .{ 40, 40, 40, 38, 38 }, 32),
    glue("tf_nd_quant_fp8", .{ 12, 12, 10, 10, 10 }, 0),
    glue("tf_nd_quant_nvfp4", .{ 34, 34, 35, 35, 35 }, 0),
    glue("tf_nd_silu_quant", .{ 34, 35, 34, 34, 35 }, 0),
    glue("tf_nd_add_rms_quant", .{ 45, 45, 45, 42, 42 }, 32),
    .{ .launch = .{ .name = "nemotron_decision tf_nd16_attn", .symbol = "tf_nd16_attn", .image = "nemotron_decision", .threads = 256, .dynamic = 65536, .opt_in = true }, .usage = .{ .{ .regs = 207, .static = 0, .bound = 256 }, .{ .regs = 207, .static = 0, .bound = 256 }, .{ .regs = 207, .static = 0, .bound = 256 }, .{ .regs = 254, .static = 0, .bound = 256 }, .{ .regs = 254, .static = 0, .bound = 256 } } },
    fp8("tf_nd8_amax", 20, 0, 0, false),
    fp8("tf_nd8_pack", 36, 0, 0, false),
    fp8("tf_nd8_attn", 214, 256, 65536, true),
};

/// The opt-in FP8 attention's image (nemotron_decision_fp8.cu) is built for sm_120a and later only.
fn fp8(comptime name: []const u8, regs: u32, bound: u32, dynamic: u32, opt_in: bool) registry.CudaRecord {
    const u: @import("limits.zig").Usage = .{ .regs = regs, .static = 0, .bound = bound };
    const off: @import("limits.zig").Usage = .{ .regs = 0, .static = 0 };
    return .{ .launch = .{ .name = "nemotron_decision_fp8 " ++ name, .symbol = name, .image = "nemotron_decision_fp8", .threads = 256, .dynamic = dynamic, .opt_in = opt_in, .min_sm = 120 }, .usage = .{ off, off, off, u, u } };
}

test "Nemotron Decision CUDA: every launch is in the live registry and fits every SM" {
    const t = @import("std").testing;
    for (cuda) |r| {
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(@import("std").mem.eql(u8, active.launch.name, r.launch.name));
        try t.expectEqual(@as(usize, 1), found);
        try t.expectEqual(@as(usize, 0), try registry.checkCuda(t.allocator, &.{r}, true));
    }
}
