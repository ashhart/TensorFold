//! Hyper-connection tiles measured with nvcc 13.0 on SM 80, 86, 89, 120 and 121.
const reg = @import("registry.zig");
const measured = [_]struct { []const u8, u32, [5]u32, u32 }{
    .{ "tf_qwen4_hcn_downinj_bf16_m1", 32, .{ 32, 40, 40, 38, 38 }, 0 },
    .{ "tf_qwen4_hcn_downinj_bf16_m16", 32, .{ 96, 96, 96, 56, 56 }, 0 },
    .{ "tf_qwen4_hcn_downinj_bf16_m2", 32, .{ 48, 48, 48, 40, 40 }, 0 },
    .{ "tf_qwen4_hcn_downinj_bf16_m4", 32, .{ 56, 56, 56, 55, 55 }, 0 },
    .{ "tf_qwen4_hcn_downinj_bf16_m8", 32, .{ 64, 56, 56, 48, 48 }, 0 },
    .{ "tf_qwen4_hcn_downinj_f16_m1", 32, .{ 32, 37, 37, 34, 34 }, 0 },
    .{ "tf_qwen4_hcn_downinj_f16_m16", 32, .{ 96, 96, 96, 56, 56 }, 0 },
    .{ "tf_qwen4_hcn_downinj_f16_m2", 32, .{ 48, 48, 48, 40, 40 }, 0 },
    .{ "tf_qwen4_hcn_downinj_f16_m4", 32, .{ 53, 54, 54, 55, 55 }, 0 },
    .{ "tf_qwen4_hcn_downinj_f16_m8", 32, .{ 64, 56, 56, 48, 48 }, 0 },
    .{ "tf_qwen4_hcn_upmix_bf16_m1", 128, .{ 30, 32, 32, 36, 36 }, 32 },
    .{ "tf_qwen4_hcn_upmix_bf16_m16", 128, .{ 48, 48, 48, 40, 40 }, 512 },
    .{ "tf_qwen4_hcn_upmix_bf16_m2", 128, .{ 40, 40, 40, 40, 40 }, 64 },
    .{ "tf_qwen4_hcn_upmix_bf16_m4", 128, .{ 48, 48, 48, 40, 40 }, 128 },
    .{ "tf_qwen4_hcn_upmix_bf16_m8", 128, .{ 48, 48, 48, 40, 40 }, 256 },
    .{ "tf_qwen4_hcn_upmix_f16_m1", 128, .{ 30, 35, 35, 34, 34 }, 32 },
    .{ "tf_qwen4_hcn_upmix_f16_m16", 128, .{ 48, 48, 48, 40, 40 }, 512 },
    .{ "tf_qwen4_hcn_upmix_f16_m2", 128, .{ 40, 40, 40, 40, 40 }, 64 },
    .{ "tf_qwen4_hcn_upmix_f16_m4", 128, .{ 48, 48, 48, 40, 40 }, 128 },
    .{ "tf_qwen4_hcn_upmix_f16_m8", 128, .{ 48, 48, 48, 40, 40 }, 256 },
};
pub const cuda = blk: {
    var out: [measured.len]reg.CudaRecord = undefined;
    for (measured, &out) |m, *r| {
        var usage: @FieldType(reg.CudaRecord, "usage") = undefined;
        for (m[2], &usage) |regs, *u| u.* = .{ .regs = regs, .static = m[3], .bound = 128 };
        r.* = .{
            .launch = .{ .name = "qwen4_projection " ++ m[0], .symbol = m[0], .image = "qwen4_projection", .threads = m[1] },
            .usage = usage,
            .later_pending = true,
        };
    }
    break :blk out;
};
