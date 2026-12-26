//! Nemotron 3.5 Decision's CUDA launches (nemotron_decision.cu): its glue and bidirectional attention.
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
    glue("tf_nd_quant_nvfp4", .{ 32, 32, 32, 35, 35 }, 0),
    glue("tf_nd_silu_quant", .{ 35, 36, 36, 34, 36 }, 0),
    glue("tf_nd_add_rms_quant", .{ 43, 43, 44, 42, 42 }, 32),
    .{ .launch = .{ .name = "nemotron_decision tf_nd16_attn", .symbol = "tf_nd16_attn", .image = "nemotron_decision", .threads = 256, .dynamic = 65536, .opt_in = true }, .usage = .{ .{ .regs = 229, .static = 0, .bound = 256 }, .{ .regs = 229, .static = 0, .bound = 256 }, .{ .regs = 229, .static = 0, .bound = 256 }, .{ .regs = 230, .static = 0, .bound = 256 }, .{ .regs = 230, .static = 0, .bound = 256 } } },
};

test "Nemotron Decision CUDA: every launch is in the live registry and fits every SM" {
    const t = @import("std").testing;
    for (cuda) |r| {
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(@import("std").mem.eql(u8, active.launch.name, r.launch.name));
        try t.expectEqual(@as(usize, 1), found);
        try t.expectEqual(@as(usize, 0), try registry.checkCuda(t.allocator, &.{r}, true));
    }
}
