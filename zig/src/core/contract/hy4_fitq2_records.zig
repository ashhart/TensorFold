//! Hy4-flash FITQ 2.0 routed expert launches on Metal (tests/contract/metal_hy4_fitq2*.zig).
const M = @import("limits.zig").MetalLaunch;

fn stage(comptime name: []const u8) M {
    return .{ .name = "hy4 fitq2 " ++ name, .threads = 256, .reserved = 256, .tg_memory = 1024, .m1 = 256, .m2 = 256 };
}

fn nax(comptime name: []const u8) M {
    return .{ .name = "hy4 units fitq2 " ++ name, .threads = 128, .reserved = 128, .tg_memory = 12544, .offline = false };
}

pub const records = [_]M{
    .{ .name = "hy4 fitq2 tf_hy4_fitq2_rot_in_bf16", .threads = 128, .reserved = 128, .tg_memory = 2560, .m1 = 128, .m2 = 128 },
    .{ .name = "hy4 fitq2 bad-rot tf_hy4_fitq2_rot_in_bf16", .threads = 128, .reserved = 128, .tg_memory = 2560, .m1 = 128, .m2 = 128 },
    .{ .name = "hy4 fitq2 tf_hy4_fitq2_moe_pack", .threads = 256, .reserved = 256, .tg_memory = 4224, .m1 = 256, .m2 = 256 },
    .{ .name = "hy4 fitq2 bad-pack tf_hy4_fitq2_moe_pack", .threads = 256, .reserved = 256, .tg_memory = 4224, .m1 = 256, .m2 = 256 },
    stage("tf_hy4_fitq2_moe_gu_r1_c8"),
    stage("tf_hy4_fitq2_moe_gu_m4_c8"),
    stage("tf_hy4_fitq2_moe_gu_r1_c7"),
    stage("tf_hy4_fitq2_moe_gu_m4_c7"),
    stage("tf_hy4_fitq2_moe_gu_r1_any"),
    stage("tf_hy4_fitq2_moe_gu_m4_any"),
    .{ .name = "hy4 fitq2 tf_hy4_fitq2_moe_gu_epilogue", .threads = 128, .reserved = 128, .tg_memory = 512, .m1 = 128, .m2 = 128 },
    .{ .name = "hy4 fitq2 bad-swiglu tf_hy4_fitq2_moe_gu_epilogue", .threads = 128, .reserved = 128, .tg_memory = 512, .m1 = 128, .m2 = 128 },
    stage("tf_hy4_fitq2_moe_dn_r1_c8"),
    stage("tf_hy4_fitq2_moe_dn_m4_c8"),
    stage("tf_hy4_fitq2_moe_dn_r1_c7"),
    stage("tf_hy4_fitq2_moe_dn_m4_c7"),
    stage("tf_hy4_fitq2_moe_dn_r1_any"),
    stage("tf_hy4_fitq2_moe_dn_m4_any"),
    .{ .name = "hy4 fitq2 tf_hy4_fitq2_moe_dn_epilogue", .threads = 128, .reserved = 128, .tg_memory = 512, .m1 = 128, .m2 = 128 },
    .{ .name = "hy4 fitq2 bad-dn-sign tf_hy4_fitq2_moe_dn_epilogue", .threads = 128, .reserved = 128, .tg_memory = 512, .m1 = 128, .m2 = 128 },
    nax("tf_hy4_nax_fitq2_moe_gu_part_c8"),
    nax("tf_hy4_nax_fitq2_moe_gu_part_c7"),
    nax("tf_hy4_nax_fitq2_moe_gu_part_any"),
    nax("tf_hy4_nax_fitq2_moe_dn_part_c8"),
    nax("tf_hy4_nax_fitq2_moe_dn_part_c7"),
    nax("tf_hy4_nax_fitq2_moe_dn_part_any"),
};
