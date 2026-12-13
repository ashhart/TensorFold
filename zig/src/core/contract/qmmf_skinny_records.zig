//! Launch identities for qmmf_skinny_sm120 GEMV, fused shared SwiGLU and reduce kernels; compiler usage stays pending.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

const image = "qmmf_skinny_sm120";

fn rec(comptime symbol: []const u8, threads: u32, cluster: u32, min_sm: u32) registry.CudaRecord {
    return .{
        .launch = .{
            .name = image ++ " " ++ symbol,
            .symbol = symbol,
            .image = image,
            .threads = threads,
            .dynamic = 0,
            .cluster = cluster,
            .min_sm = min_sm,
        },
        .usage = registry.none,
    };
}

pub const records = [_]registry.CudaRecord{
    rec("tf_qmmf_bf16_skinny_na128_bf16_bm1", 128, 1, 80),
    rec("tf_qmmf_bf16_skinny_na128_bf16_bm1c", 128, 8, 90),
    rec("tf_qmmf_bf16_skinny_na128_bf16_bm4", 128, 1, 80),
    rec("tf_qmmf_bf16_skinny_na128_bf16_bm4c", 128, 8, 90),
    rec("tf_qmmf_bf16_skinny_na128_bf16_bm8", 128, 1, 80),
    rec("tf_qmmf_bf16_skinny_na128_bf16_bm8c", 128, 8, 90),
    rec("tf_qmmf_bf16_skinny_na128_bf16_bm16", 128, 1, 80),
    rec("tf_qmmf_bf16_skinny_na128_bf16_bm16c", 128, 8, 90),
    rec("tf_qmmf_bf16_skinny_na128_f32_bm1", 128, 1, 80),
    rec("tf_qmmf_bf16_skinny_na128_f32_bm1c", 128, 8, 90),
    rec("tf_qmmf_bf16_skinny_na128_f32_bm4", 128, 1, 80),
    rec("tf_qmmf_bf16_skinny_na128_f32_bm4c", 128, 8, 90),
    rec("tf_qmmf_bf16_skinny_na128_f32_bm8", 128, 1, 80),
    rec("tf_qmmf_bf16_skinny_na128_f32_bm8c", 128, 8, 90),
    rec("tf_qmmf_bf16_skinny_na128_f32_bm16", 128, 1, 80),
    rec("tf_qmmf_bf16_skinny_na128_f32_bm16c", 128, 8, 90),
    rec("tf_qmmf_bf16_skinny_reduce", 256, 1, 80),
    rec("tf_qmmf_bf16_skinny_reduce_f32", 256, 1, 80),
    rec("tf_qmmf_shared_swiglu_bf16_bm1", 128, 1, 80),
    rec("tf_qmmf_shared_swiglu_bf16_bm1c", 128, 8, 90),
    rec("tf_qmmf_shared_swiglu_bf16_bm4", 128, 1, 80),
    rec("tf_qmmf_shared_swiglu_bf16_bm4c", 128, 8, 90),
    rec("tf_qmmf_shared_swiglu_bf16_bm8", 128, 1, 80),
    rec("tf_qmmf_shared_swiglu_bf16_bm8c", 128, 8, 90),
    rec("tf_qmmf_shared_swiglu_bf16_bm16", 128, 1, 80),
    rec("tf_qmmf_shared_swiglu_bf16_bm16c", 128, 8, 90),
    rec("tf_qmmf_shared_swiglu_reduce", 256, 1, 80),
};

test "qmmf skinny records keep all 27 kernels pending without raw compiler receipts" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 27), records.len);
    for (records) |r| {
        try t.expectEqual(@as(u32, 0), r.launch.dynamic);
        if (r.launch.cluster > 1) {
            try t.expectEqual(@as(u32, 8), r.launch.cluster);
            try t.expectEqual(@as(u32, 90), r.launch.min_sm);
            try t.expectEqual(@as(u32, 128), r.launch.threads);
        } else {
            try t.expectEqual(@as(u32, 80), r.launch.min_sm);
        }
        for ([_]?limits.Nvcc{ null, .{ .major = 13, .minor = 0 }, .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 }, .{ .major = 14, .minor = 0 } }) |release| {
            for (registry.usageFor(r, release)) |u| try t.expectEqual(@as(u32, 0), u.regs);
        }
    }
}
