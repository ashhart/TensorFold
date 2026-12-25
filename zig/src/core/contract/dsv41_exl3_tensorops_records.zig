//! The opt-in Metal 4 tensor-unit EXL3 prefill: the rotated prepass, its twenty dense kernels, the MoE's twenty-eight.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

const base = "dsv41 exl3 tensorops ";

/// A dense kernel's declaration: 128 threads, its simdgroups' 8 KiB of fp16 weights, the two BM x 64 fp32 sums.
fn dense(comptime name: []const u8, comptime bm: u32) M {
    return .{ .name = base ++ name, .threads = 128, .tg_memory = @max(@as(u32, 8192), bm * 512), .reserved = 128, .offline = false };
}

fn dense_mhalf(comptime name: []const u8) M {
    return .{ .name = base ++ name, .threads = 128, .tg_memory = 16384, .reserved = 128, .offline = false };
}

pub const records = [_]M{
    .{ .name = base ++ "tf_exl3_to_rot_in", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },
    dense("tf_exl3_to_dense_h4_bm16", 16),
    dense("tf_exl3_to_dense_h4_bm32", 32),
    dense_mhalf("tf_exl3_to_dense_h4_bm64"),
    dense("tf_exl3_to_dense_h4_bm32t", 16),
    dense("tf_exl3_to_dense_h6_bm16", 16),
    dense("tf_exl3_to_dense_h6_bm32", 32),
    dense_mhalf("tf_exl3_to_dense_h6_bm64"),
    dense("tf_exl3_to_dense_h6_bm32t", 16),
    dense("tf_exl3_to_dense_h8_bm16", 16),
    dense("tf_exl3_to_dense_h8_bm32", 32),
    dense_mhalf("tf_exl3_to_dense_h8_bm64"),
    dense("tf_exl3_to_dense_h8_bm32t", 16),
    dense("tf_exl3_to_dense_h10_bm16", 16),
    dense("tf_exl3_to_dense_h10_bm32", 32),
    dense_mhalf("tf_exl3_to_dense_h10_bm64"),
    dense("tf_exl3_to_dense_h10_bm32t", 16),
    dense("tf_exl3_to_dense_h12_bm16", 16),
    dense("tf_exl3_to_dense_h12_bm32", 32),
    dense_mhalf("tf_exl3_to_dense_h12_bm64"),
    dense("tf_exl3_to_dense_h12_bm32t", 16),
    .{ .name = base ++ "moe tf_exl3_to_moe_plan", .threads = 512, .tg_memory = 4112, .reserved = 512, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_rot_in", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h4_bm16", .threads = 128, .tg_memory = 8192, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h5_bm16", .threads = 128, .tg_memory = 8192, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h6_bm16", .threads = 128, .tg_memory = 8192, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h8_bm16", .threads = 128, .tg_memory = 8192, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h10_bm16", .threads = 128, .tg_memory = 8192, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h12_bm16", .threads = 128, .tg_memory = 8192, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h4_bm32", .threads = 128, .tg_memory = 16384, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h5_bm32", .threads = 128, .tg_memory = 16384, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h5_bm32m", .threads = 128, .tg_memory = 8192, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h5_bm64m", .threads = 128, .tg_memory = 16384, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h6_bm32", .threads = 128, .tg_memory = 16384, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h6_bm32m", .threads = 128, .tg_memory = 8192, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h6_bm64m", .threads = 128, .tg_memory = 16384, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h8_bm32", .threads = 128, .tg_memory = 16384, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h8_bm32m", .threads = 128, .tg_memory = 8192, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h8_bm64m", .threads = 128, .tg_memory = 16384, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h10_bm32", .threads = 128, .tg_memory = 16384, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h12_bm32", .threads = 128, .tg_memory = 16384, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h4_bm32t", .threads = 128, .tg_memory = 8192, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h5_bm32t", .threads = 128, .tg_memory = 8192, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h6_bm32t", .threads = 128, .tg_memory = 8192, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h8_bm32t", .threads = 128, .tg_memory = 8192, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h10_bm32t", .threads = 128, .tg_memory = 8192, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_h12_bm32t", .threads = 128, .tg_memory = 8192, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_swiglu_actq", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },
    .{ .name = base ++ "moe tf_exl3_to_moe_combine", .threads = 256, .tg_memory = 4144, .reserved = 256, .offline = false },
};

test "the opt-in EXL3 TensorOps prefill launches fit every Apple family" {
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
