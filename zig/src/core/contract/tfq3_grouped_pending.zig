//! Opt-in TFQ3 fused dense SwiGLU and grouped MoE prefill kernels: launch geometry pending per-SM nvcc measurement.
const std = @import("std");
const registry = @import("registry.zig");

fn entry(comptime symbol: []const u8, comptime threads: u32) registry.CudaRecord {
    return .{
        .launch = .{ .name = "tfq3 " ++ symbol, .symbol = symbol, .image = "tfq3_grouped", .threads = threads, .opt_in = true, .min_sm = 80 },
        .usage = @splat(.{ .regs = 0, .static = 0 }),
    };
}

/// Every entry point of the opt-in tfq3_grouped image at its launch width; the shipped tfq3 and tfq3_moe gain none.
pub const records = [_]registry.CudaRecord{
    entry("tf_tfq3_wmma_prefill64_swiglu_3b", 256),
    entry("tf_tfq3_wmma_prefill64_swiglu_4b", 256),
    entry("tf_tfq3_wmma_prefill64_swiglu_5b", 256),
    entry("tf_tfq3_moe_grouped_gateup_3b", 256),
    entry("tf_tfq3_moe_grouped_gateup_4b", 256),
    entry("tf_tfq3_moe_grouped_gateup_5b", 256),
    entry("tf_tfq3_moe_grouped_down_3b", 256),
    entry("tf_tfq3_moe_grouped_down_4b", 256),
    entry("tf_tfq3_moe_grouped_down_5b", 256),
    entry("tf_tfq3_pdl_fwht_x", 32),
    entry("tf_tfq3_pdl_fwht_y", 32),
    entry("tf_tfq3_pdl_moe_gu_swiglu", 256),
    entry("tf_tfq3_pdl_moe_down", 256),
    entry("tf_tfq3_pdl_wmma_sk8_3b", 128),
    entry("tf_tfq3_pdl_wmma_sk8_4b", 128),
    entry("tf_tfq3_pdl_wmma_sk8_5b", 128),
    entry("tf_tfq3_pdl_wmma_fused_3b", 256),
    entry("tf_tfq3_pdl_wmma_fused_4b", 256),
    entry("tf_tfq3_pdl_wmma_fused_5b", 256),
    entry("tf_tfq3_pdl_wmma_prefill64_3b", 256),
    entry("tf_tfq3_pdl_wmma_prefill64_4b", 256),
    entry("tf_tfq3_pdl_wmma_prefill64_5b", 256),
};

test "TFQ3 grouped MoE, fused dense SwiGLU and PDL copies: all 22 symbols are registered unmeasured in cuda_pending" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 22), records.len);
    for (records) |rec| {
        try t.expect(rec.launch.opt_in);
        try t.expectEqualStrings("tfq3_grouped", rec.launch.image);
        for (rec.usage) |u| try t.expectEqual(@as(u32, 0), u.regs);
        for (registry.cuda_pending) |r| {
            if (std.mem.eql(u8, r.launch.symbol, rec.launch.symbol)) break;
        } else return error.TestUnexpectedResult;
    }
}
