//! Projection tile registers from nvcc 13.0 for SM 80, 86, 89, 120 and 121.
const reg = @import("registry.zig");
const measured = [_]struct { []const u8, u32, [5]u32 }{
    .{ "tf_qwen4_fast_f16_k256_m1", 128, .{ 32, 36, 36, 35, 35 } },
    .{ "tf_qwen4_fast_f16_k256_m16", 128, .{ 128, 128, 128, 70, 70 } },
    .{ "tf_qwen4_fast_f16_k256_m2", 128, .{ 48, 48, 48, 48, 48 } },
    .{ "tf_qwen4_fast_f16_k256_m4", 128, .{ 64, 64, 64, 56, 56 } },
    .{ "tf_qwen4_fast_f16_k256_m8", 128, .{ 96, 80, 80, 62, 62 } },
    .{ "tf_qwen4_fast_f16_k512_m1", 128, .{ 38, 38, 38, 34, 34 } },
    .{ "tf_qwen4_fast_f16_k512_m16", 128, .{ 128, 96, 96, 64, 64 } },
    .{ "tf_qwen4_fast_f16_k512_m2", 128, .{ 48, 48, 48, 48, 48 } },
    .{ "tf_qwen4_fast_f16_k512_m4", 128, .{ 62, 59, 59, 64, 64 } },
    .{ "tf_qwen4_fast_f16_k512_m8", 128, .{ 72, 64, 64, 62, 62 } },
    .{ "tf_qwen4_pack_columns", 256, .{ 12, 12, 12, 12, 12 } },
    .{ "tf_qwen4_split_bf16_r16", 128, .{ 64, 64, 64, 56, 56 } },
    .{ "tf_qwen4_split_f16_r16", 128, .{ 64, 64, 64, 56, 56 } },
    .{ "tf_qwen4_split_finish", 256, .{ 32, 36, 36, 40, 40 } },
    .{ "tf_qwen4_wide4_bf16_r16", 128, .{ 237, 237, 237, 206, 206 } },
    .{ "tf_qwen4_wide4_bf16_r8", 128, .{ 128, 128, 128, 168, 168 } },
    .{ "tf_qwen4_wide4_f16_r16", 128, .{ 237, 237, 237, 206, 206 } },
    .{ "tf_qwen4_wide4_f16_r8", 128, .{ 128, 128, 128, 168, 168 } },
    .{ "tf_qwen4_wide_bf16_r24", 128, .{ 205, 210, 210, 210, 210 } },
    .{ "tf_qwen4_wide_bf16_r32", 128, .{ 240, 244, 244, 250, 250 } },
    .{ "tf_qwen4_wide_f16_r24", 128, .{ 205, 210, 210, 210, 210 } },
    .{ "tf_qwen4_wide_f16_r32", 128, .{ 240, 244, 244, 250, 250 } },
    .{ "tf_qwen4_wide_permute", 256, .{ 16, 16, 16, 16, 16 } },
};
pub const cuda = blk: {
    var out: [measured.len]reg.CudaRecord = undefined;
    for (measured, &out) |m, *r| {
        var usage: @FieldType(reg.CudaRecord, "usage") = undefined;
        for (m[2], &usage) |regs, *u| u.* = .{ .regs = regs, .static = 0, .bound = if (m[1] == 128) 128 else 0 };
        r.* = .{
            .launch = .{ .name = "qwen4_projection " ++ m[0], .symbol = m[0], .image = "qwen4_projection", .threads = m[1] },
            .usage = usage,
            .later_pending = true,
        };
    }
    break :blk out;
};
