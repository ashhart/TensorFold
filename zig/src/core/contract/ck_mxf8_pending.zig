//! The opt-in Blackwell MXFP8 prompt kernels and the zero-sync W4A8 prefill: launch geometry, usage pending per SM.
const std = @import("std");
const registry = @import("registry.zig");

/// A ck_experts launch: the NVFP4 SwiGLU tile builds wherever its siblings do, the MXFP8 mmas only for sm_12x.
fn ck(comptime symbol: []const u8, threads: u32, dynamic: u32) registry.CudaRecord {
    const mxf8 = comptime std.mem.startsWith(u8, symbol, "tf_ck_mxf8");
    return .{ .launch = .{ .name = "ck_experts " ++ symbol, .symbol = symbol, .image = "ck_experts", .threads = threads, .dynamic = dynamic, .min_sm = 120, .max_sm = if (mxf8) 121 else 0 }, .usage = registry.none };
}

/// cuda/ck_mxf8.zig's six entries at their launch widths, then tf_w4a8_prefill_pred at w4a8.zig's `smem`.
pub const records = [_]registry.CudaRecord{
    ck("tf_ck4_up_swiglu_nvfp4_prompt", 256, 0),
    ck("tf_ck_mxf8_quant", 128, 0),
    ck("tf_ck_mxf8_128", 256, 33792),
    ck("tf_ck_mxf8_up_swiglu_prompt", 256, 0),
    ck("tf_ck_mxf8_down_prompt", 256, 0),
    ck("tf_ck_mxf8_down_fused_prompt", 256, 0),
    .{ .launch = .{ .name = "w4a8_prefill tf_w4a8_prefill_pred", .symbol = "tf_w4a8_prefill_pred", .image = "w4a8_prefill", .threads = 256, .dynamic = 55296, .opt_in = true }, .usage = registry.none },
};

test "MXFP8 prompt and zero-sync W4A8 launches: all 7 registered unmeasured in cuda_pending at their geometry" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 7), records.len);
    try t.expectEqual(@as(u32, 33792), records[2].launch.dynamic); // cuda/ck_mxf8.zig lane_smem: no opt-in needed
    try t.expectEqual(@as(u32, 55296), records[6].launch.dynamic); // cuda/w4a8.zig smem, raised by resolveZeroSync
    for (records, 0..) |rec, i| {
        try t.expect(rec.launch.opt_in == (i == 6) and rec.launch.dynamic <= @as(u32, if (i == 6) 99 * 1024 else 48 * 1024));
        for (rec.usage) |u| try t.expectEqual(@as(u32, 0), u.regs);
        for (registry.cuda_pending) |r| {
            if (std.mem.eql(u8, r.launch.symbol, rec.launch.symbol)) break;
        } else return error.TestUnexpectedResult;
    }
}
