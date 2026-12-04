//! Grouped GLM TFQ3 launch geometry and nvcc 13.0.88 usage on sm_80/86/89/120/121.
const limits = @import("limits.zig");
const reg = @import("registry.zig");

// Match the driver: Blackwell's reserved 1 KiB is outside these kernel allocations.
fn usage(ampere_ada: limits.Usage, blackwell: limits.Usage) [limits.sms.len]limits.Usage {
    return .{ ampere_ada, ampere_ada, ampere_ada, blackwell, blackwell };
}

fn record(comptime symbol: []const u8, measured: [limits.sms.len]limits.Usage) reg.CudaRecord {
    return .{
        .launch = .{ .name = "tfq3 " ++ symbol, .symbol = symbol, .image = "tfq3_moe", .threads = 256, .min_sm = 80 },
        .usage = measured,
        .later_pending = true,
    };
}

pub const cuda = [_]reg.CudaRecord{
    record("tf_tfq3_moe_prompt_gu", usage(.{ .regs = 78, .static = 4096 }, .{ .regs = 72, .static = 4096 })),
    record("tf_tfq3_moe_prompt_down", usage(.{ .regs = 56, .static = 2048 }, .{ .regs = 62, .static = 2048 })),
    record("tf_tfq3_moe_prompt_gu_4b", usage(.{ .regs = 72, .static = 4096 }, .{ .regs = 78, .static = 4096 })),
    record("tf_tfq3_moe_prompt_down_4b", usage(.{ .regs = 48, .static = 2048 }, .{ .regs = 62, .static = 2048 })),
};

/// Entries measured with nvcc 13.3.73; other newer compilers keep their own pending records.
pub const cuda_133 = [_]reg.Override{
    .{ .name = "tfq3 tf_tfq3_moe_prompt_gu", .usage = cuda[0].usage },
    .{ .name = "tfq3 tf_tfq3_moe_prompt_down", .usage = cuda[1].usage },
    .{ .name = "tfq3 tf_tfq3_moe_prompt_gu_4b", .usage = usage(.{ .regs = 72, .static = 4096 }, .{ .regs = 80, .static = 4096 }) },
    .{ .name = "tfq3 tf_tfq3_moe_prompt_down_4b", .usage = usage(.{ .regs = 48, .static = 2048 }, .{ .regs = 64, .static = 2048 }) },
};
