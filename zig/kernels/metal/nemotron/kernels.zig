//! Each Nemotron kernel's function name and source (first emitted by the since removed gen_nemotron_kernels.py).

const std = @import("std");

/// attn_partial.metal's template at SG tiles a threadgroup, under the function name the hosts look up.
fn partial(comptime name: []const u8, comptime sg: usize) []const u8 {
    const args = std.fmt.comptimePrint("<16, 128, {d}, 512, 64>", .{sg});
    return @embedFile("attn_partial.metal") ++ "template [[host_name(\"" ++ name ++ "\")]] [[kernel]] decltype(nemotron_attn_partial" ++
        args ++ ") nemotron_attn_partial" ++ args ++ ";\n";
}

/// group_norm_xs.metal's template at MP rows, under the function name the hosts look up.
fn groupNorm(comptime name: []const u8, comptime mp: usize) []const u8 {
    const args = std.fmt.comptimePrint("<{d}>", .{mp});
    return @embedFile("group_norm_xs.metal") ++ "template [[host_name(\"" ++ name ++ "\")]] [[kernel]] decltype(nemotron_group_norm_xs" ++
        args ++ ") nemotron_group_norm_xs" ++ args ++ ";\n";
}

/// Bolt's group norm: group_norm_xs.metal's body at width 8192 and group 1024, its eight row counts.
const group_norm_bolt = "#define TF_GN_NAME tf_nemotron_group_norm_xs_bolt\n#define TF_GN_XD 8192\n" ++
    "#define TF_GN_GS 1024\n" ++ @embedFile("group_norm_xs.metal") ++ @embedFile("group_norm_xs_bolt.metal");

/// Packed cooperative matmul templates parameterized by "<TMR, N, K, SK, GS, EDGE>".
fn packedSource(comptime template: []const u8, comptime symbol: []const u8, comptime name: []const u8, comptime args: []const u8) []const u8 {
    return template ++ "template [[host_name(\"" ++ name ++ "\")]] [[kernel]] decltype(" ++ symbol ++
        args ++ ") " ++ symbol ++ args ++ ";\n";
}

fn coop(comptime name: []const u8, comptime args: []const u8) []const u8 {
    return packedSource(@embedFile("coop.metal"), "nemotron_lane_qmm_coop", name, args);
}

fn coopSk(comptime name: []const u8, comptime args: []const u8) []const u8 {
    return packedSource(@embedFile("coop_sk.metal"), "nemotron_lane_qmm_coop_sk", name, args);
}

fn upRelu2(comptime name: []const u8, comptime args: []const u8) []const u8 {
    return packedSource(@embedFile("up_relu2.metal"), "nemotron_lane_up_relu2", name, args);
}

fn expertRows(comptime name: []const u8, comptime args: []const u8) []const u8 {
    return packedSource(@embedFile("rowdot.h") ++ "\n" ++ @embedFile("expert_rows.metal") ++ "\n", "nemotron_rows_expert", name, args);
}

fn xsum(comptime name: []const u8, comptime k: []const u8) []const u8 {
    return packedSource(@embedFile("xsum.metal"), "nemotron_lane_qmm_xsum", name, "<" ++ k ++ ">");
}

fn sample(comptime name: []const u8, comptime ids: bool) []const u8 {
    const mode = if (ids) "#define TF_SAMPLE_IDS 1\n" else "";
    return "#define TF_SAMPLE_FN " ++ name ++ "\n" ++ mode ++ @embedFile("sample.metal");
}

pub const Kernel = struct { key: []const u8, function: [:0]const u8, source: []const u8 };

pub const all = [_]Kernel{
    .{ .key = "xsum_2688", .function = "custom_kernel_lane_qmm_xsum_8e840c6f3ffb9838_bfloat16_t_int32_t_float", .source = xsum("custom_kernel_lane_qmm_xsum_8e840c6f3ffb9838_bfloat16_t_int32_t_float", "2688") },
    .{ .key = "xsum_4096", .function = "custom_kernel_lane_qmm_xsum_6902641c761b7636_bfloat16_t_int32_t_float", .source = xsum("custom_kernel_lane_qmm_xsum_6902641c761b7636_bfloat16_t_int32_t_float", "4096") },
    .{ .key = "xsum_3712", .function = "custom_kernel_lane_qmm_xsum_b74f870c45676ff1_bfloat16_t_int32_t_float", .source = xsum("custom_kernel_lane_qmm_xsum_b74f870c45676ff1_bfloat16_t_int32_t_float", "3712") },
    .{ .key = "xsum_5376", .function = "custom_kernel_lane_qmm_xsum_28dbe6341ee44cdb_bfloat16_t_int32_t_float", .source = xsum("custom_kernel_lane_qmm_xsum_28dbe6341ee44cdb_bfloat16_t_int32_t_float", "5376") },
    .{ .key = "coop_in_1_0", .function = "custom_kernel_lane_qmm_coop_be5ed53207180aa6_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_be5ed53207180aa6_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<1, 10304, 2688, 4, 64, 0>") },
    .{ .key = "coop_in_1_0_sk", .function = "custom_kernel_lane_qmm_coop_sk_0dfca98dc3af6502_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_float", .source = coopSk("custom_kernel_lane_qmm_coop_sk_0dfca98dc3af6502_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_float", "<1, 10304, 2688, 4, 64, 0>") },
    .{ .key = "coop_in_2_0", .function = "custom_kernel_lane_qmm_coop_abb1874db28ad0f1_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_abb1874db28ad0f1_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<2, 10304, 2688, 4, 64, 0>") },
    .{ .key = "coop_in_2_0_sk", .function = "custom_kernel_lane_qmm_coop_sk_ec966a77a9a6ad16_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_float", .source = coopSk("custom_kernel_lane_qmm_coop_sk_ec966a77a9a6ad16_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_float", "<2, 10304, 2688, 4, 64, 0>") },
    .{ .key = "coop_in_2_1", .function = "custom_kernel_lane_qmm_coop_37b481c991921038_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_37b481c991921038_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<2, 10304, 2688, 4, 64, 1>") },
    .{ .key = "coop_in_2_1_sk", .function = "custom_kernel_lane_qmm_coop_sk_55cde4e5b95c0f45_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_float", .source = coopSk("custom_kernel_lane_qmm_coop_sk_55cde4e5b95c0f45_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_float", "<2, 10304, 2688, 4, 64, 1>") },
    .{ .key = "coop_out_1_0", .function = "custom_kernel_lane_qmm_coop_f0841e0fb465f1e4_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_f0841e0fb465f1e4_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<1, 2688, 4096, 8, 64, 0>") },
    .{ .key = "coop_out_1_0_sk", .function = "custom_kernel_lane_qmm_coop_sk_d521c7b2fd89610d_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_float", .source = coopSk("custom_kernel_lane_qmm_coop_sk_d521c7b2fd89610d_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_float", "<1, 2688, 4096, 8, 64, 0>") },
    .{ .key = "coop_out_2_0", .function = "custom_kernel_lane_qmm_coop_65631edac897b114_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_65631edac897b114_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<2, 2688, 4096, 8, 64, 0>") },
    .{ .key = "coop_out_2_0_sk", .function = "custom_kernel_lane_qmm_coop_sk_96d7e870f60d4d07_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_float", .source = coopSk("custom_kernel_lane_qmm_coop_sk_96d7e870f60d4d07_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_float", "<2, 2688, 4096, 8, 64, 0>") },
    .{ .key = "coop_out_2_1", .function = "custom_kernel_lane_qmm_coop_ea55622ed45d5ac4_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_ea55622ed45d5ac4_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<2, 2688, 4096, 8, 64, 1>") },
    .{ .key = "coop_out_2_1_sk", .function = "custom_kernel_lane_qmm_coop_sk_69dad70fc2413cfc_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_float", .source = coopSk("custom_kernel_lane_qmm_coop_sk_69dad70fc2413cfc_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_float", "<2, 2688, 4096, 8, 64, 1>") },
    .{ .key = "coop_down_1_0", .function = "custom_kernel_lane_qmm_coop_b8e6f3fa04e56ee6_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_b8e6f3fa04e56ee6_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<1, 2688, 3712, 4, 64, 0>") },
    .{ .key = "coop_down_2_0", .function = "custom_kernel_lane_qmm_coop_04da295c6d1530b5_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_04da295c6d1530b5_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<2, 2688, 3712, 4, 64, 0>") },
    .{ .key = "coop_down_2_1", .function = "custom_kernel_lane_qmm_coop_0cd515214a35d1de_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_0cd515214a35d1de_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<2, 2688, 3712, 4, 64, 1>") },
    .{ .key = "coop_qkv_1_0", .function = "custom_kernel_lane_qmm_coop_c85a2eb32f8b453e_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_c85a2eb32f8b453e_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<1, 4608, 2688, 4, 64, 0>") },
    .{ .key = "coop_qkv_2_0", .function = "custom_kernel_lane_qmm_coop_260354f463500030_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_260354f463500030_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<2, 4608, 2688, 4, 64, 0>") },
    .{ .key = "coop_qkv_2_1", .function = "custom_kernel_lane_qmm_coop_56605072e599c3fc_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_56605072e599c3fc_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<2, 4608, 2688, 4, 64, 1>") },
    .{ .key = "coop_head_1_0", .function = "custom_kernel_lane_qmm_coop_c52fd89bfd6fb912_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_c52fd89bfd6fb912_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<1, 131072, 2688, 1, 64, 0>") },
    .{ .key = "coop_head_2_0", .function = "custom_kernel_lane_qmm_coop_a95f15631c84cb0f_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_a95f15631c84cb0f_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<2, 131072, 2688, 1, 64, 0>") },
    .{ .key = "coop_head_2_1", .function = "custom_kernel_lane_qmm_coop_965c8dbe0a145820_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_965c8dbe0a145820_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<2, 131072, 2688, 1, 64, 1>") },
    .{ .key = "coop_eh_1_0", .function = "custom_kernel_lane_qmm_coop_9e4cbc62b5e688cb_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_9e4cbc62b5e688cb_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<1, 2688, 5376, 8, 64, 0>") },
    .{ .key = "coop_eh_1_0_sk", .function = "custom_kernel_lane_qmm_coop_sk_3ae75679c96b1229_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_float", .source = coopSk("custom_kernel_lane_qmm_coop_sk_3ae75679c96b1229_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_float", "<1, 2688, 5376, 8, 64, 0>") },
    .{ .key = "coop_eh_2_0", .function = "custom_kernel_lane_qmm_coop_4f2bcc8a45894365_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_4f2bcc8a45894365_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<2, 2688, 5376, 8, 64, 0>") },
    .{ .key = "coop_eh_2_0_sk", .function = "custom_kernel_lane_qmm_coop_sk_3860ffb5671693da_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_float", .source = coopSk("custom_kernel_lane_qmm_coop_sk_3860ffb5671693da_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_float", "<2, 2688, 5376, 8, 64, 0>") },
    .{ .key = "coop_eh_2_1", .function = "custom_kernel_lane_qmm_coop_41ca06f3e97f3e2e_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_41ca06f3e97f3e2e_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<2, 2688, 5376, 8, 64, 1>") },
    .{ .key = "coop_eh_2_1_sk", .function = "custom_kernel_lane_qmm_coop_sk_5b5df4535cbd3657_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_float", .source = coopSk("custom_kernel_lane_qmm_coop_sk_5b5df4535cbd3657_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_float", "<2, 2688, 5376, 8, 64, 1>") },
    .{ .key = "coop_draft_1_0", .function = "custom_kernel_lane_qmm_coop_4c35d74043a34ef6_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_4c35d74043a34ef6_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<1, 49152, 2688, 1, 64, 0>") },
    .{ .key = "coop_draft_2_0", .function = "custom_kernel_lane_qmm_coop_aff8c89fa45bf1ae_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_aff8c89fa45bf1ae_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<2, 49152, 2688, 1, 64, 0>") },
    .{ .key = "coop_draft_2_1", .function = "custom_kernel_lane_qmm_coop_d7b813599db81398_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_d7b813599db81398_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<2, 49152, 2688, 1, 64, 1>") },
    .{ .key = "coop_up_1_0", .function = "custom_kernel_lane_qmm_coop_4227ce6bf430ddea_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_4227ce6bf430ddea_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<1, 3712, 2688, 4, 64, 0>") },
    .{ .key = "coop_up_2_0", .function = "custom_kernel_lane_qmm_coop_ed0d9930224491eb_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_ed0d9930224491eb_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<2, 3712, 2688, 4, 64, 0>") },
    .{ .key = "coop_up_2_1", .function = "custom_kernel_lane_qmm_coop_6a90b660f80b6a12_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", .source = coop("custom_kernel_lane_qmm_coop_6a90b660f80b6a12_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t", "<2, 3712, 2688, 4, 64, 1>") },
    .{ .key = "up_relu2_1_0", .function = "custom_kernel_nemotron_lane_up_relu2_090709f730e8c237_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t_float", .source = upRelu2("custom_kernel_nemotron_lane_up_relu2_090709f730e8c237_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t_float", "<1, 3712, 2688, 4, 64, 0>") },
    .{ .key = "up_relu2_2_0", .function = "custom_kernel_nemotron_lane_up_relu2_6b2e65a73d7027d0_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t_float", .source = upRelu2("custom_kernel_nemotron_lane_up_relu2_6b2e65a73d7027d0_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t_float", "<2, 3712, 2688, 4, 64, 0>") },
    .{ .key = "up_relu2_2_1", .function = "custom_kernel_nemotron_lane_up_relu2_d68559363a899336_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t_float", .source = upRelu2("custom_kernel_nemotron_lane_up_relu2_d68559363a899336_bfloat16_t_float_uint32_t_bfloat16_t_int32_t_bfloat16_t_float", "<2, 3712, 2688, 4, 64, 1>") },
    .{ .key = "group_norm_xs_16", .function = "custom_kernel_nemotron_group_norm_xs_d5ea27bb1dcaa1a5_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_float", .source = groupNorm("custom_kernel_nemotron_group_norm_xs_d5ea27bb1dcaa1a5_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_float", 16) },
    .{ .key = "group_norm_xs_32", .function = "custom_kernel_nemotron_group_norm_xs_ecb62fc8bae57a0c_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_float", .source = groupNorm("custom_kernel_nemotron_group_norm_xs_ecb62fc8bae57a0c_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_float", 32) },
    .{ .key = "group_norm_xs_48", .function = "custom_kernel_nemotron_group_norm_xs_2eaf152cbecc189f_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_float", .source = groupNorm("custom_kernel_nemotron_group_norm_xs_2eaf152cbecc189f_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_float", 48) },
    .{ .key = "group_norm_xs_64", .function = "custom_kernel_nemotron_group_norm_xs_e6ad27e0e98b80d0_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_float", .source = groupNorm("custom_kernel_nemotron_group_norm_xs_e6ad27e0e98b80d0_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_float", 64) },
    .{ .key = "group_norm_xs_80", .function = "custom_kernel_nemotron_group_norm_xs_990d36bef878e5ae_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_float", .source = groupNorm("custom_kernel_nemotron_group_norm_xs_990d36bef878e5ae_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_float", 80) },
    .{ .key = "group_norm_xs_96", .function = "custom_kernel_nemotron_group_norm_xs_a13cecd18562d797_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_float", .source = groupNorm("custom_kernel_nemotron_group_norm_xs_a13cecd18562d797_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_float", 96) },
    .{ .key = "group_norm_xs_112", .function = "custom_kernel_nemotron_group_norm_xs_f1410833a53def6c_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_float", .source = groupNorm("custom_kernel_nemotron_group_norm_xs_f1410833a53def6c_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_float", 112) },
    .{ .key = "group_norm_xs_128", .function = "custom_kernel_nemotron_group_norm_xs_6588f0366ec0aaeb_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_float", .source = groupNorm("custom_kernel_nemotron_group_norm_xs_6588f0366ec0aaeb_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_float", 128) },
    .{ .key = "add_norm_xs", .function = "custom_kernel_nemotron_add_norm_xs_ff2bfad9575aba69__2688_896_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_bfloat16_t_float", .source = @embedFile("add_norm_xs.metal") },
    .{ .key = "add_norm_moe_xs", .function = "custom_kernel_nemotron_add_norm_moe_xs_a50e79554f8d9c70__2688_896_6_bfloat16_t_bfloat16_t_float_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_bfloat16_t_float", .source = @embedFile("add_norm_moe_xs.metal") },
    .{ .key = "router", .function = "custom_kernel_nemotron_router_84d0c5e2f26dd05a__2688_128_8_16_bfloat16_t_bfloat16_t_int32_tc_bfloat16_t", .source = @embedFile("router.metal") },
    .{ .key = "route", .function = "custom_kernel_nemotron_route_8776d7e9b3d3f6f3__128_6_bfloat16_t_float_floatc_uint32_t_float", .source = @embedFile("route.metal") },
    .{ .key = "add_norm_moe_xs_bolt", .function = "tf_nemotron_add_norm_moe_xs_bolt", .source = @embedFile("add_norm_moe_xs.metal") }, // hand-authored <4096,512,1> instantiation
    .{ .key = "add_norm_xs_bolt", .function = "tf_nemotron_add_norm_xs_bolt", .source = @embedFile("add_norm_xs.metal") }, // hand-authored <4096,512> instantiation
    .{ .key = "group_norm_xs_bolt_16", .function = "tf_nemotron_group_norm_xs_bolt_16", .source = group_norm_bolt }, // hand-authored: Bolt mamba inner 8192
    .{ .key = "group_norm_xs_bolt_32", .function = "tf_nemotron_group_norm_xs_bolt_32", .source = group_norm_bolt },
    .{ .key = "group_norm_xs_bolt_48", .function = "tf_nemotron_group_norm_xs_bolt_48", .source = group_norm_bolt },
    .{ .key = "group_norm_xs_bolt_64", .function = "tf_nemotron_group_norm_xs_bolt_64", .source = group_norm_bolt },
    .{ .key = "group_norm_xs_bolt_80", .function = "tf_nemotron_group_norm_xs_bolt_80", .source = group_norm_bolt },
    .{ .key = "group_norm_xs_bolt_96", .function = "tf_nemotron_group_norm_xs_bolt_96", .source = group_norm_bolt },
    .{ .key = "group_norm_xs_bolt_112", .function = "tf_nemotron_group_norm_xs_bolt_112", .source = group_norm_bolt },
    .{ .key = "group_norm_xs_bolt_128", .function = "tf_nemotron_group_norm_xs_bolt_128", .source = group_norm_bolt },
    .{ .key = "mamba_conv", .function = "custom_kernel_nemotron_mamba_conv_83552c1c128bdbca__4096_8_128_4_10304_4096_bfloat16_t_bfloat16_t_float_float_int32_t_int32_t_int32_t_int32_t_bfloat16_t_bfloat16_t", .source = @embedFile("mamba_conv.metal") },
    .{ .key = "mamba_scan", .function = "custom_kernel_nemotron_mamba_scan_52242b2ed609b53e__64_64_8_128_4096_10304_10240_524288_bfloat16_t_bfloat16_t_float_float_float_float_floatc_int32_tc_int32_t_int32_t_int32_t_bfloat16_t_float", .source = @embedFile("mamba_scan.metal") },
    .{ .key = "expert_up", .function = "custom_kernel_nemotron_rows_expert_up_3c904b6b27dccc2b__2688_1856_64_4_2_6_bfloat16_t_uint32_t_int32_t_int32_t_int32_t_int32_tc_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t", .source = expertRows("custom_kernel_nemotron_rows_expert_up_3c904b6b27dccc2b__2688_1856_64_4_2_6_bfloat16_t_uint32_t_int32_t_int32_t_int32_t_int32_tc_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t", "<2688, 1856, 64, 4, 2, 6>") },
    .{ .key = "expert_down", .function = "custom_kernel_nemotron_rows_expert_down_7cd919f2cf068abd__1856_2688_64_4_2_bfloat16_t_uint32_t_int32_t_int32_t_int32_t_int32_tc_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t", .source = expertRows("custom_kernel_nemotron_rows_expert_down_7cd919f2cf068abd__1856_2688_64_4_2_bfloat16_t_uint32_t_int32_t_int32_t_int32_t_int32_tc_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t", "<1856, 2688, 64, 4, 2>") },
    .{ .key = "route_group", .function = "custom_kernel_nemotron_rows_route_group_128_6_4fa7b8da8d929d0d_bfloat16_t_float_floatc_int32_tc_uint32_t_float_uint32_t_int32_t_int32_t_int32_t_int32_t", .source = @embedFile("route_group.metal") },
    .{ .key = "sample", .function = "custom_kernel_tf_gpu_sample_8c4c58e786a0306b_bfloat16_t_uint32_t_uint32_t_float_uint32_t_uint32_t", .source = sample("custom_kernel_tf_gpu_sample_8c4c58e786a0306b_bfloat16_t_uint32_t_uint32_t_float_uint32_t_uint32_t", false) },
    .{ .key = "sample_ids", .function = "custom_kernel_tf_gpu_sample_ids_73b577bd038b04ad_bfloat16_t_uint32_t_uint32_t_float_uint32_t_uint32_t_uint32_t", .source = sample("custom_kernel_tf_gpu_sample_ids_73b577bd038b04ad_bfloat16_t_uint32_t_uint32_t_float_uint32_t_uint32_t_uint32_t", true) },
    .{ .key = "attn_partial_1", .function = "custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_1_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", .source = partial("custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_1_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", 1) },
    .{ .key = "attn_partial_2", .function = "custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_2_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", .source = partial("custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_2_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", 2) },
    .{ .key = "attn_partial_3", .function = "custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_3_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", .source = partial("custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_3_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", 3) },
    .{ .key = "attn_partial_4", .function = "custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_4_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", .source = partial("custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_4_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", 4) },
    .{ .key = "attn_partial_5", .function = "custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_5_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", .source = partial("custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_5_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", 5) },
    .{ .key = "attn_partial_6", .function = "custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_6_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", .source = partial("custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_6_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", 6) },
    .{ .key = "attn_partial_7", .function = "custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_7_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", .source = partial("custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_7_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", 7) },
    .{ .key = "attn_partial_8", .function = "custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_8_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", .source = partial("custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_8_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", 8) },
    .{ .key = "attn_partial_9", .function = "custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_9_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", .source = partial("custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_9_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", 9) },
    .{ .key = "attn_partial_10", .function = "custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_10_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", .source = partial("custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_10_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", 10) },
    .{ .key = "attn_partial_11", .function = "custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_11_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", .source = partial("custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_11_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", 11) },
    .{ .key = "attn_partial_12", .function = "custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_12_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", .source = partial("custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_12_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", 12) },
    .{ .key = "attn_partial_13", .function = "custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_13_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", .source = partial("custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_13_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", 13) },
    .{ .key = "attn_partial_14", .function = "custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_14_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", .source = partial("custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_14_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", 14) },
    .{ .key = "attn_partial_15", .function = "custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_15_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", .source = partial("custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_15_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", 15) },
    .{ .key = "attn_partial_16", .function = "custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_16_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", .source = partial("custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_16_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float", 16) },
    .{ .key = "attn_merge", .function = "custom_kernel_lane_attention_merge_da4fb5aad03402b1__16_128_float_float_float_int32_tc_bfloat16_t", .source = @embedFile("attn_merge.metal") },
};
