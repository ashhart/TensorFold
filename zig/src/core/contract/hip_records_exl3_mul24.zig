//! Gate 5 records for EXL3 fused HC/prologues (exl3_hc) and exact-activation FP16 mul24 (exl3_mul24) kernels.
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

const U = limits.HipUsage;

fn rec(comptime image: []const u8, comptime symbol: []const u8, threads: u32, dynamic: u32, u: [limits.rdna.len][3]u32) Record {
    var usage: [limits.rdna.len]U = undefined;
    for (&usage, u) |*x, v| x.* = .{ .vgprs = v[0], .sgprs = v[1], .lds = v[2], .bound = threads };
    return .{
        .launch = .{ .name = image ++ " " ++ symbol, .symbol = symbol, .image = image, .threads = threads, .dynamic = dynamic },
        .usage = usage,
    };
}

fn gfx12(comptime image: []const u8, comptime symbol: []const u8, threads: u32, u: [3]u32) Record {
    const unserved: U = .{ .vgprs = 0, .served = false };
    return .{
        .launch = .{ .name = image ++ " " ++ symbol, .symbol = symbol, .image = image, .threads = threads },
        .usage = .{
            unserved,
            unserved,
            unserved,
            .{ .vgprs = u[0], .sgprs = u[1], .lds = u[2], .private = 0, .bound = threads, .wave = 32 },
        },
    };
}

pub const records = [_]Record{
    rec("exl3_hc", "tf_exl3_hc_down_gates_f16", 256, 0, .{ .{ 165, 50, 26240 }, .{ 165, 50, 26240 }, .{ 164, 50, 26240 }, .{ 182, 52, 26240 } }),
    rec("exl3_hc", "tf_exl3_hc_down_gates_bf16", 256, 0, .{ .{ 167, 50, 26240 }, .{ 166, 50, 26240 }, .{ 165, 50, 26240 }, .{ 182, 52, 26240 } }),
    rec("exl3_hc", "tf_exl3_hc_down_gates_n128_f16", 256, 0, .{ .{ 119, 50, 32000 }, .{ 119, 50, 32000 }, .{ 118, 52, 32000 }, .{ 126, 52, 32000 } }),
    rec("exl3_hc", "tf_exl3_hc_down_gates_n128_bf16", 256, 0, .{ .{ 120, 50, 32000 }, .{ 119, 50, 32000 }, .{ 118, 52, 32000 }, .{ 126, 52, 32000 } }),
    rec("exl3_hc", "tf_exl3_hc_up_mix_rot_f16", 256, 0, .{ .{ 159, 87, 30720 }, .{ 159, 87, 30720 }, .{ 159, 87, 30720 }, .{ 176, 86, 30720 } }),
    rec("exl3_hc", "tf_exl3_hc_up_mix_rot_bf16", 256, 0, .{ .{ 158, 87, 30720 }, .{ 159, 87, 30720 }, .{ 159, 87, 30720 }, .{ 176, 86, 30720 } }),
    rec("exl3_hc", "tf_exl3_hc_down_gates_w12_f16", 256, 0, .{ .{ 119, 50, 32000 }, .{ 119, 50, 32000 }, .{ 118, 52, 32000 }, .{ 184, 48, 24576 } }),
    rec("exl3_hc", "tf_exl3_hc_down_gates_w12_bf16", 256, 0, .{ .{ 120, 50, 32000 }, .{ 119, 50, 32000 }, .{ 118, 52, 32000 }, .{ 184, 48, 24576 } }),
    rec("exl3_hc", "tf_exl3_hc_up_mix_rot_w12_f16", 256, 0, .{ .{ 159, 87, 30720 }, .{ 159, 87, 30720 }, .{ 159, 87, 30720 }, .{ 155, 56, 26624 } }),
    rec("exl3_hc", "tf_exl3_hc_up_mix_rot_w12_bf16", 256, 0, .{ .{ 158, 87, 30720 }, .{ 159, 87, 30720 }, .{ 159, 87, 30720 }, .{ 153, 56, 26624 } }),
    rec("exl3_hc", "tf_exl3_gnorm_rot_in", 128, 0, .{ .{ 28, 18, 2048 }, .{ 23, 22, 2048 }, .{ 23, 18, 2048 }, .{ 23, 17, 2048 } }),
    rec("exl3_hc", "tf_exl3_attn_gate_rot_in", 128, 0, .{ .{ 19, 17, 0 }, .{ 19, 18, 0 }, .{ 19, 17, 0 }, .{ 19, 18, 0 } }),
    rec("exl3_hc", "tf_exl3_rms_rot_in_group", 256, 0, .{ .{ 24, 38, 32772 }, .{ 17, 40, 32772 }, .{ 17, 40, 32772 }, .{ 17, 40, 32772 } }),
    rec("exl3_hc", "tf_exl3_moe_combine_hc", 128, 0, .{ .{ 50, 76, 0 }, .{ 49, 76, 0 }, .{ 49, 76, 0 }, .{ 49, 76, 0 } }),
    rec("exl3_hc", "tf_exl3_hc_branch_sq", 128, 0, .{ .{ 54, 42, 0 }, .{ 53, 42, 0 }, .{ 53, 42, 0 }, .{ 53, 43, 0 } }),
    gfx12("exl3_hc", "tf_exl3_hc_down_gates_w12f_f16", 128, .{ 114, 48, 32768 }),
    gfx12("exl3_hc", "tf_exl3_hc_down_gates_w12f_bf16", 128, .{ 110, 48, 32768 }),
    gfx12("exl3_hc", "tf_exl3_hc_down_gates_w12p_f16", 256, .{ 189, 49, 16384 }),
    gfx12("exl3_hc", "tf_exl3_hc_up_mix_rot_w12p_f16", 256, .{ 155, 75, 26624 }),
    rec("exl3_hc", "tf_exl3_hc_embed_sq", 128, 0, .{ .{ 15, 24, 0 }, .{ 15, 24, 0 }, .{ 15, 24, 0 }, .{ 15, 24, 0 } }),
    gfx12("exl3_mul24", "tf_exl3_m24_dense_f16_k8", 256, .{ 186, 38, 25600 }),
    gfx12("exl3_mul24", "tf_exl3_m24_dense_f16_k12", 256, .{ 187, 38, 26112 }),
    gfx12("exl3_mul24", "tf_exl3_m24_moe_gu_f16_k8", 256, .{ 171, 48, 28672 }),
    gfx12("exl3_mul24", "tf_exl3_m24_moe_gu_f16_k12", 256, .{ 174, 48, 30720 }),
    gfx12("exl3_mul24", "tf_exl3_m24_moe_dn_f16_k8", 256, .{ 96, 39, 14336 }),
    gfx12("exl3_mul24", "tf_exl3_m24_moe_dn_f16_k12", 256, .{ 99, 40, 15360 }),
    gfx12("exl3_mul24", "tf_exl3_m24_mm16_f16_k8", 256, .{ 35, 54, 8192 }),
    gfx12("exl3_mul24", "tf_exl3_m24_mm16_f16_k12", 256, .{ 42, 54, 8192 }),
    gfx12("exl3_mul24", "tf_exl3_m24_mm16_f16_m32_k8", 256, .{ 48, 56, 8192 }),
    gfx12("exl3_mul24", "tf_exl3_m24_mm16_f16_m32_k12", 256, .{ 55, 56, 8192 }),
    gfx12("exl3_mul24", "tf_exl3_m24_mm16_f16_group", 256, .{ 43, 67, 8192 }),
    gfx12("exl3_mul24", "tf_exl3_m24_mm16_f16_group_m32", 256, .{ 56, 68, 8192 }),
    gfx12("exl3_mul24", "tf_exl3_m24_mm16_list_k8", 256, .{ 35, 60, 8192 }),
    gfx12("exl3_mul24", "tf_exl3_m24_mm16_list_k12", 256, .{ 42, 61, 8192 }),
    gfx12("exl3_mul24", "tf_exl3_m24_rot_f16_group", 256, .{ 14, 12, 0 }),
    gfx12("exl3_mul24", "tf_exl3_m24_mm16_f16_pr_m32_k8", 256, .{ 49, 30, 4100 }),
    gfx12("exl3_mul24", "tf_exl3_m24_mm16_f16_pr_m32_k12", 256, .{ 58, 31, 4100 }),
    gfx12("exl3_mul24", "tf_exl3_m24_mm16_f16_pr_m64_k8", 256, .{ 79, 30, 4100 }),
    gfx12("exl3_mul24", "tf_exl3_m24_mm16_f16_pr_m64_k12", 256, .{ 88, 30, 4100 }),
    gfx12("exl3_mul24", "tf_exl3_m24_mm16_f16_pr_group_m32", 256, .{ 58, 43, 8200 }),
    gfx12("exl3_mul24", "tf_exl3_m24_mm16_f16_pr_group_m64", 256, .{ 87, 41, 8200 }),
    gfx12("exl3_mul24", "tf_exl3_m24_prepack_f16_nb_group_k8", 256, .{ 14, 40, 1024 }),
    gfx12("exl3_mul24", "tf_exl3_m24_prepack_f16_nb_group_k12", 256, .{ 10, 32, 1536 }),
};
