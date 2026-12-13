//! Launch identities for sm_120a W8A8 FP8 quantizer and four GEMMs; compiler usage stays pending until raw receipts.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

pub const records = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "qmmf_prompt_fp8 quant_x", .symbol = "tf_qmmf_quant_x_fp8_rowwise", .image = "qmmf_prompt_fp8_sm120", .threads = 256, .dynamic = 0, .min_sm = 120 }, .usage = registry.none },
    .{ .launch = .{ .name = "qmmf_prompt_fp8 mxfp8 bf16", .symbol = "tf_qmmf_prompt_fp8_mxfp8_bf16_sm120", .image = "qmmf_prompt_fp8_sm120", .threads = 256, .dynamic = 49152, .opt_in = true, .min_sm = 120 }, .usage = registry.none },
    .{ .launch = .{ .name = "qmmf_prompt_fp8 mxfp8 f32", .symbol = "tf_qmmf_prompt_fp8_mxfp8_f32_sm120", .image = "qmmf_prompt_fp8_sm120", .threads = 256, .dynamic = 49152, .opt_in = true, .min_sm = 120 }, .usage = registry.none },
    .{ .launch = .{ .name = "qmmf_prompt_fp8 bf16 bf16", .symbol = "tf_qmmf_prompt_fp8_bf16_bf16_sm120", .image = "qmmf_prompt_fp8_sm120", .threads = 256, .dynamic = 41472, .opt_in = true, .min_sm = 120 }, .usage = registry.none },
    .{ .launch = .{ .name = "qmmf_prompt_fp8 bf16 f32", .symbol = "tf_qmmf_prompt_fp8_bf16_f32_sm120", .image = "qmmf_prompt_fp8_sm120", .threads = 256, .dynamic = 41472, .opt_in = true, .min_sm = 120 }, .usage = registry.none },
};

test "qmmf prompt FP8 records keep all five kernels pending without raw compiler receipts" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 5), records.len);
    for (records) |r| {
        try t.expectEqual(@as(u32, 256), r.launch.threads);
        try t.expectEqual(@as(u32, 120), r.launch.min_sm);
        for ([_]?limits.Nvcc{ null, .{ .major = 13, .minor = 0 }, .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 }, .{ .major = 14, .minor = 0 } }) |release| {
            for (registry.usageFor(r, release)) |u| try t.expectEqual(@as(u32, 0), u.regs);
        }
    }
    try t.expectEqual(@as(u32, 0), records[0].launch.dynamic);
    try t.expectEqual(@as(u32, 49152), records[1].launch.dynamic);
    try t.expectEqual(@as(u32, 49152), records[2].launch.dynamic);
    try t.expectEqual(@as(u32, 41472), records[3].launch.dynamic);
    try t.expectEqual(@as(u32, 41472), records[4].launch.dynamic);
}
