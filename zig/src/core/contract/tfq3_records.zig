//! TFQ3 launch geometry: nvcc 13.0's usage on sm_80/86/89/120/121 (GB10; later compilers pending) and Metal's.
const std = @import("std");
const reg = @import("registry.zig");
const M = @import("limits.zig").MetalLaunch;
/// Flash Next's parallel dedup: 160 threads reserved in its source; M1 and M2 compile it for 160.
pub const metal = [_]M{
    .{ .name = "flashnext tfq3 fn_pw_dedup_par", .threads = 160, .tg_memory = 160 * 4 + 160, .reserved = 160, .m1 = 160, .m2 = 160 },
};
const U = @FieldType(reg.CudaRecord, "usage");
const measured = [_]struct { []const u8, U }{
    .{ "tf_tfq3_fwht_x", .{ .{ .regs = 14, .static = 0, .bound = 0 }, .{ .regs = 14, .static = 0, .bound = 0 }, .{ .regs = 14, .static = 0, .bound = 0 }, .{ .regs = 16, .static = 0, .bound = 0 }, .{ .regs = 16, .static = 0, .bound = 0 } } },
    .{ "tf_tfq3_fwht_y", .{ .{ .regs = 32, .static = 0, .bound = 0 }, .{ .regs = 35, .static = 0, .bound = 0 }, .{ .regs = 35, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 } } },
    .{ "tf_tfq3_moe_gu_swiglu", .{ .{ .regs = 32, .static = 1024, .bound = 0 }, .{ .regs = 40, .static = 1024, .bound = 0 }, .{ .regs = 40, .static = 1024, .bound = 0 }, .{ .regs = 46, .static = 1024, .bound = 0 }, .{ .regs = 46, .static = 1024, .bound = 0 } } },
    .{ "tf_tfq3_moe_gu_softcap", .{ .{ .regs = 32, .static = 1024, .bound = 0 }, .{ .regs = 40, .static = 1024, .bound = 0 }, .{ .regs = 40, .static = 1024, .bound = 0 }, .{ .regs = 43, .static = 1024, .bound = 0 }, .{ .regs = 43, .static = 1024, .bound = 0 } } },
    .{ "tf_tfq3_moe_down", .{ .{ .regs = 40, .static = 512, .bound = 0 }, .{ .regs = 43, .static = 512, .bound = 0 }, .{ .regs = 43, .static = 512, .bound = 0 }, .{ .regs = 43, .static = 512, .bound = 0 }, .{ .regs = 43, .static = 512, .bound = 0 } } },
    .{ "tf_tfq3_moe_gu_swiglu_mma16", .{ .{ .regs = 64, .static = 16512, .bound = 0 }, .{ .regs = 64, .static = 16512, .bound = 0 }, .{ .regs = 64, .static = 16512, .bound = 0 }, .{ .regs = 64, .static = 16512, .bound = 0 }, .{ .regs = 64, .static = 16512, .bound = 0 } } },
    .{ "tf_tfq3_moe_gu_swiglu_mma32", .{ .{ .regs = 96, .static = 33024, .bound = 0 }, .{ .regs = 96, .static = 33024, .bound = 0 }, .{ .regs = 96, .static = 33024, .bound = 0 }, .{ .regs = 102, .static = 33024, .bound = 0 }, .{ .regs = 102, .static = 33024, .bound = 0 } } },
    .{ "tf_tfq3_moe_gu_swiglu_mma64", .{ .{ .regs = 128, .static = 40448, .bound = 256 }, .{ .regs = 128, .static = 40448, .bound = 256 }, .{ .regs = 128, .static = 40448, .bound = 256 }, .{ .regs = 128, .static = 40448, .bound = 256 }, .{ .regs = 128, .static = 40448, .bound = 256 } } },
    .{ "tf_tfq3_moe_down_mma16", .{ .{ .regs = 56, .static = 10560, .bound = 0 }, .{ .regs = 56, .static = 10560, .bound = 0 }, .{ .regs = 56, .static = 10560, .bound = 0 }, .{ .regs = 56, .static = 10560, .bound = 0 }, .{ .regs = 56, .static = 10560, .bound = 0 } } },
    .{ "tf_tfq3_moe_down_mma32", .{ .{ .regs = 72, .static = 16512, .bound = 0 }, .{ .regs = 72, .static = 16512, .bound = 0 }, .{ .regs = 72, .static = 16512, .bound = 0 }, .{ .regs = 70, .static = 16512, .bound = 0 }, .{ .regs = 70, .static = 16512, .bound = 0 } } },
    .{ "tf_tfq3_moe_down_mma64", .{ .{ .regs = 128, .static = 33024, .bound = 0 }, .{ .regs = 128, .static = 33024, .bound = 0 }, .{ .regs = 128, .static = 33024, .bound = 0 }, .{ .regs = 102, .static = 33024, .bound = 0 }, .{ .regs = 102, .static = 33024, .bound = 0 } } },
    .{ "tf_tfq3_moe_gu_swiglu_grouped8", .{ .{ .regs = 126, .static = 0, .bound = 256 }, .{ .regs = 124, .static = 0, .bound = 256 }, .{ .regs = 124, .static = 0, .bound = 256 }, .{ .regs = 125, .static = 0, .bound = 256 }, .{ .regs = 125, .static = 0, .bound = 256 } } },
    .{ "tf_tfq3_moe_gu_swiglu_grouped16", .{ .{ .regs = 122, .static = 0, .bound = 256 }, .{ .regs = 126, .static = 0, .bound = 256 }, .{ .regs = 126, .static = 0, .bound = 256 }, .{ .regs = 125, .static = 0, .bound = 256 }, .{ .regs = 125, .static = 0, .bound = 256 } } },
    .{ "tf_tfq3_moe_down_grouped8", .{ .{ .regs = 113, .static = 0, .bound = 256 }, .{ .regs = 117, .static = 0, .bound = 256 }, .{ .regs = 117, .static = 0, .bound = 256 }, .{ .regs = 124, .static = 0, .bound = 256 }, .{ .regs = 124, .static = 0, .bound = 256 } } },
    .{ "tf_tfq3_moe_down_grouped16", .{ .{ .regs = 116, .static = 0, .bound = 256 }, .{ .regs = 121, .static = 0, .bound = 256 }, .{ .regs = 121, .static = 0, .bound = 256 }, .{ .regs = 126, .static = 0, .bound = 256 }, .{ .regs = 126, .static = 0, .bound = 256 } } },
    .{ "tf_tfq3_glu_contract", .{ .{ .regs = 8, .static = 0, .bound = 0 }, .{ .regs = 8, .static = 0, .bound = 0 }, .{ .regs = 8, .static = 0, .bound = 0 }, .{ .regs = 8, .static = 0, .bound = 0 }, .{ .regs = 8, .static = 0, .bound = 0 } } },
    .{ "tf_tfq3_wmma_sk8_3b", .{ .{ .regs = 60, .static = 7424, .bound = 0 }, .{ .regs = 48, .static = 7424, .bound = 0 }, .{ .regs = 48, .static = 7424, .bound = 0 }, .{ .regs = 40, .static = 7424, .bound = 0 }, .{ .regs = 40, .static = 7424, .bound = 0 } } },
    .{ "tf_tfq3_wmma_fused_3b", .{ .{ .regs = 47, .static = 10496, .bound = 0 }, .{ .regs = 47, .static = 10496, .bound = 0 }, .{ .regs = 47, .static = 10496, .bound = 0 }, .{ .regs = 48, .static = 10496, .bound = 0 }, .{ .regs = 48, .static = 10496, .bound = 0 } } },
    .{ "tf_tfq3_wmma_prefill64_3b", .{ .{ .regs = 128, .static = 32768, .bound = 0 }, .{ .regs = 122, .static = 32768, .bound = 0 }, .{ .regs = 122, .static = 32768, .bound = 0 }, .{ .regs = 130, .static = 32768, .bound = 0 }, .{ .regs = 130, .static = 32768, .bound = 0 } } },
    .{ "tf_tfq3_wmma_sk8_4b", .{ .{ .regs = 55, .static = 7424, .bound = 0 }, .{ .regs = 48, .static = 7424, .bound = 0 }, .{ .regs = 48, .static = 7424, .bound = 0 }, .{ .regs = 48, .static = 7424, .bound = 0 }, .{ .regs = 48, .static = 7424, .bound = 0 } } },
    .{ "tf_tfq3_wmma_fused_4b", .{ .{ .regs = 47, .static = 10496, .bound = 0 }, .{ .regs = 47, .static = 10496, .bound = 0 }, .{ .regs = 47, .static = 10496, .bound = 0 }, .{ .regs = 48, .static = 10496, .bound = 0 }, .{ .regs = 48, .static = 10496, .bound = 0 } } },
    .{ "tf_tfq3_wmma_prefill64_4b", .{ .{ .regs = 128, .static = 32768, .bound = 0 }, .{ .regs = 128, .static = 32768, .bound = 0 }, .{ .regs = 128, .static = 32768, .bound = 0 }, .{ .regs = 128, .static = 32768, .bound = 0 }, .{ .regs = 128, .static = 32768, .bound = 0 } } },
    .{ "tf_tfq3_wmma_sk8_5b", .{ .{ .regs = 62, .static = 7424, .bound = 0 }, .{ .regs = 48, .static = 7424, .bound = 0 }, .{ .regs = 48, .static = 7424, .bound = 0 }, .{ .regs = 48, .static = 7424, .bound = 0 }, .{ .regs = 48, .static = 7424, .bound = 0 } } },
    .{ "tf_tfq3_wmma_fused_5b", .{ .{ .regs = 48, .static = 10496, .bound = 0 }, .{ .regs = 48, .static = 10496, .bound = 0 }, .{ .regs = 48, .static = 10496, .bound = 0 }, .{ .regs = 48, .static = 10496, .bound = 0 }, .{ .regs = 48, .static = 10496, .bound = 0 } } },
    .{ "tf_tfq3_wmma_prefill64_5b", .{ .{ .regs = 128, .static = 32768, .bound = 0 }, .{ .regs = 128, .static = 32768, .bound = 0 }, .{ .regs = 128, .static = 32768, .bound = 0 }, .{ .regs = 128, .static = 32768, .bound = 0 }, .{ .regs = 128, .static = 32768, .bound = 0 } } },
    .{ "tf_tfq4_fwht_x", .{ .{ .regs = 18, .static = 0, .bound = 0 }, .{ .regs = 18, .static = 0, .bound = 0 }, .{ .regs = 18, .static = 0, .bound = 0 }, .{ .regs = 16, .static = 0, .bound = 0 }, .{ .regs = 16, .static = 0, .bound = 0 } } },
    .{ "tf_tfq4_e8p_dense_trained", .{ .{ .regs = 94, .static = 13312, .bound = 0 }, .{ .regs = 95, .static = 13312, .bound = 0 }, .{ .regs = 95, .static = 13312, .bound = 0 }, .{ .regs = 89, .static = 13312, .bound = 0 }, .{ .regs = 89, .static = 13312, .bound = 0 } } },
    .{ "tf_tfq4_e8p_dense_e8p", .{ .{ .regs = 127, .static = 13824, .bound = 0 }, .{ .regs = 127, .static = 13824, .bound = 0 }, .{ .regs = 127, .static = 13824, .bound = 0 }, .{ .regs = 92, .static = 13824, .bound = 0 }, .{ .regs = 92, .static = 13824, .bound = 0 } } },
    .{ "tf_tfq4_e8p_dense_e8p1024", .{ .{ .regs = 127, .static = 26880, .bound = 0 }, .{ .regs = 127, .static = 26880, .bound = 0 }, .{ .regs = 127, .static = 26880, .bound = 0 }, .{ .regs = 92, .static = 26880, .bound = 0 }, .{ .regs = 92, .static = 26880, .bound = 0 } } },
    .{ "tf_tfq4_moe_gu_swiglu", .{ .{ .regs = 72, .static = 18752, .bound = 0 }, .{ .regs = 66, .static = 18752, .bound = 0 }, .{ .regs = 66, .static = 18752, .bound = 0 }, .{ .regs = 54, .static = 18752, .bound = 0 }, .{ .regs = 54, .static = 18752, .bound = 0 } } },
    .{ "tf_tfq4_moe_gu_softcap", .{ .{ .regs = 72, .static = 18752, .bound = 0 }, .{ .regs = 65, .static = 18752, .bound = 0 }, .{ .regs = 65, .static = 18752, .bound = 0 }, .{ .regs = 54, .static = 18752, .bound = 0 }, .{ .regs = 54, .static = 18752, .bound = 0 } } },
    .{ "tf_tfq4_moe_down", .{ .{ .regs = 56, .static = 18240, .bound = 0 }, .{ .regs = 52, .static = 18240, .bound = 0 }, .{ .regs = 52, .static = 18240, .bound = 0 }, .{ .regs = 50, .static = 18240, .bound = 0 }, .{ .regs = 50, .static = 18240, .bound = 0 } } },
};
fn usage(comptime symbol: []const u8) U {
    @setEvalBranchQuota(4000);
    for (measured) |m| if (std.mem.eql(u8, m[0], symbol)) return m[1];
    @compileError("no measured TFQ3 usage for " ++ symbol);
}
pub const cuda = blk: {
    @setEvalBranchQuota(10_000);
    var out: [32]reg.CudaRecord = undefined;
    const fixed = .{
        .{ "tf_tfq3_fwht_x", "tfq3", 32 },
        .{ "tf_tfq3_fwht_y", "tfq3", 32 },
        .{ "tf_tfq3_moe_gu_swiglu", "tfq3_moe", 256 },
        .{ "tf_tfq3_moe_gu_softcap", "tfq3_moe", 256 },
        .{ "tf_tfq3_moe_down", "tfq3_moe", 256 },
        .{ "tf_tfq3_moe_gu_swiglu_mma16", "tfq3_moe", 256 },
        .{ "tf_tfq3_moe_gu_swiglu_mma32", "tfq3_moe", 256 },
        .{ "tf_tfq3_moe_gu_swiglu_mma64", "tfq3_moe", 256 },
        .{ "tf_tfq3_moe_down_mma16", "tfq3_moe", 256 },
        .{ "tf_tfq3_moe_down_mma32", "tfq3_moe", 256 },
        .{ "tf_tfq3_moe_down_mma64", "tfq3_moe", 256 },
        .{ "tf_tfq3_glu_contract", "tfq3_moe", 32 },
        .{ "tf_tfq4_fwht_x", "tfq4", 32 },
        .{ "tf_tfq4_e8p_dense_trained", "tfq4", 256 },
        .{ "tf_tfq4_e8p_dense_e8p", "tfq4", 256 },
        .{ "tf_tfq4_e8p_dense_e8p1024", "tfq4", 256 },
        .{ "tf_tfq4_moe_gu_swiglu", "tfq4", 256 },
        .{ "tf_tfq4_moe_gu_softcap", "tfq4", 256 },
        .{ "tf_tfq4_moe_down", "tfq4", 256 },
    };
    for (fixed, 0..) |entry, i| out[i] = .{
        .launch = .{ .name = "tfq3 " ++ entry[0], .symbol = entry[0], .image = entry[1], .threads = entry[2], .min_sm = 80 },
        .usage = usage(entry[0]),
        .later_pending = true,
    };
    var i: usize = fixed.len;
    // the grouped experts' dynamic shared bytes (cuda/tfq3_groups.zig sharedBytes); only the wide gate / up opts in
    for (.{ .{ "gu_swiglu_grouped8", 40_960 }, .{ "gu_swiglu_grouped16", 81_920 }, .{ "down_grouped8", 24_576 }, .{ "down_grouped16", 49_152 } }) |entry| {
        const symbol = "tf_tfq3_moe_" ++ entry[0];
        out[i] = .{
            .launch = .{ .name = "tfq3 " ++ symbol, .symbol = symbol, .image = "tfq3_moe", .threads = 256, .dynamic = entry[1], .opt_in = entry[1] > 49_152, .min_sm = 80 },
            .usage = usage(symbol),
            .later_pending = true,
        };
        i += 1;
    }
    for (.{ "3b", "4b", "5b" }) |bits| for (.{ "sk8", "fused", "prefill64" }) |kind| {
        const symbol = "tf_tfq3_wmma_" ++ kind ++ "_" ++ bits;
        out[i] = .{
            .launch = .{ .name = "tfq3 " ++ symbol, .symbol = symbol, .image = "tfq3", .threads = if (kind[0] == 's') 128 else 256, .min_sm = 80 },
            .usage = usage(symbol),
            .later_pending = true,
        };
        i += 1;
    };
    break :blk out;
};
