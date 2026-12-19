//! GLM-5.3-Flash kernel registry (tools/zig/gen_glm_kernels.py).

/// A qmv or qmvp entry: the shared qmv.metal template at "<K, N, RPS, OUT_T>" under the name hosts look up.
fn qmv(comptime shape: []const u8, comptime name: [:0]const u8, comptime args: []const u8) Kernel {
    const source = @embedFile("qmv.metal") ++ "\ntemplate [[host_name(\"" ++ name ++
        "\")]] [[kernel]] decltype(tf_glm5_qmv_rows64" ++ args ++ ") tf_glm5_qmv_rows64" ++ args ++ ";\n";
    return .{ .key = shape, .functions = &.{name}, .source = source };
}

/// A moe_gateup entry: the shared moe_gateup.metal template at "<K, ..., SLB>" under its host name.
fn moeGateup(comptime key: []const u8, comptime name: [:0]const u8, comptime args: []const u8) Kernel {
    const source = @embedFile("moe_gateup.metal") ++ "\ntemplate [[host_name(\"" ++ name ++
        "\")]] [[kernel]] decltype(tf_glm5_fused_moe_gateup" ++ args ++ ") tf_glm5_fused_moe_gateup" ++ args ++ ";\n";
    return .{ .key = key, .functions = &.{name}, .source = source };
}

/// A moe_down entry: the shared moe_down.metal template at "<K, ..., SLB, OUT_T>" under its host name.
fn moeDown(comptime key: []const u8, comptime name: [:0]const u8, comptime args: []const u8) Kernel {
    const source = @embedFile("moe_down.metal") ++ "\ntemplate [[host_name(\"" ++ name ++
        "\")]] [[kernel]] decltype(tf_glm5_fused_moe_down" ++ args ++ ") tf_glm5_fused_moe_down" ++ args ++ ";\n";
    return .{ .key = key, .functions = &.{name}, .source = source };
}

/// A gemv_t entry: the shared gemv_t.metal template at "<T, BM, BN, SM, SN, TM, TN>" under its host name.
fn gemvT(comptime key: []const u8, comptime name: [:0]const u8, comptime args: []const u8) Kernel {
    const source = @embedFile("gemv_t.metal") ++ "\ntemplate [[host_name(\"" ++ name ++
        "\")]] [[kernel]] decltype(tf_glm5_gemv_t_rows" ++ args ++ ") tf_glm5_gemv_t_rows" ++ args ++ ";\n";
    return .{ .key = key, .functions = &.{name}, .source = source };
}

/// A gemv_scores entry: the shared gemv_scores.metal template at "<T, BM, BN, SM, SN, TM, TN>" under its host name.
fn gemvScores(comptime key: []const u8, comptime name: [:0]const u8, comptime args: []const u8) Kernel {
    const source = @embedFile("gemv_scores.metal") ++ "\ntemplate [[host_name(\"" ++ name ++
        "\")]] [[kernel]] decltype(tf_glm5_gemv_rows" ++ args ++ ") tf_glm5_gemv_rows" ++ args ++ ";\n";
    return .{ .key = key, .functions = &.{name}, .source = source };
}

pub const Kernel = struct { key: []const u8, functions: []const [:0]const u8, source: []const u8 };

pub const all = [_]Kernel{
    qmv("qmv_4096_24896", "custom_kernel_tf_glm5_qmv_rows64_c8929b27db__4096_24896_4_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t", "<4096, 24896, 4, bfloat16_t>"),
    qmv("qmv_8192_4096", "custom_kernel_tf_glm5_qmv_rows64_c8929b27db__8192_4096_4_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t", "<8192, 4096, 4, bfloat16_t>"),
    qmv("qmv_4096_2208", "custom_kernel_tf_glm5_qmv_rows64_c8929b27db__4096_2208_4_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t", "<4096, 2208, 4, bfloat16_t>"),
    qmv("qmv_1536_20480", "custom_kernel_tf_glm5_qmv_rows64_c8929b27db__1536_20480_4_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t", "<1536, 20480, 4, bfloat16_t>"),
    qmv("qmv_16384_4096", "custom_kernel_tf_glm5_qmv_rows64_c8929b27db__16384_4096_4_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t", "<16384, 4096, 4, bfloat16_t>"),
    qmv("qmv_4096_24576", "custom_kernel_tf_glm5_qmv_rows64_c8929b27db__4096_24576_4_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t", "<4096, 24576, 4, bfloat16_t>"),
    qmv("qmv_12288_4096", "custom_kernel_tf_glm5_qmv_rows64_c8929b27db__12288_4096_4_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t", "<12288, 4096, 4, bfloat16_t>"),
    qmv("qmv_4096_154880", "custom_kernel_tf_glm5_qmv_rows64_c8929b27db__4096_154880_4_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t", "<4096, 154880, 4, bfloat16_t>"),
    qmv("qmv_4096_12576", "custom_kernel_tf_glm5_qmv_rows64_c8929b27db__4096_12576_4_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t", "<4096, 12576, 4, bfloat16_t>"),
    qmv("qmv_4096_77440", "custom_kernel_tf_glm5_qmv_rows64_c8929b27db__4096_77440_4_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t", "<4096, 77440, 4, bfloat16_t>"),
    qmv("qmv_1536_12288", "custom_kernel_tf_glm5_qmv_rows64_c8929b27db__1536_12288_4_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t", "<1536, 12288, 4, bfloat16_t>"),
    qmv("qmv_4096_12288", "custom_kernel_tf_glm5_qmv_rows64_c8929b27db__4096_12288_4_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t", "<4096, 12288, 4, bfloat16_t>"),
    qmv("qmvp_4096_4096", "custom_kernel_tf_glm5_qmv_rows64_partial_d2ceb8772a__4096_4096_4_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_float", "<4096, 4096, 4, float>"),
    qmv("qmvp_8192_4096", "custom_kernel_tf_glm5_qmv_rows64_partial_d2ceb8772a__8192_4096_4_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_float", "<8192, 4096, 4, float>"),
    qmv("qmvp_6144_4096", "custom_kernel_tf_glm5_qmv_rows64_partial_d2ceb8772a__6144_4096_4_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_float", "<6144, 4096, 4, float>"),
    gemvT("gemv_t_igate", "custom_kernel_tf_glm5_gemv_t_rows_c310753f1d__bfloat16_t_1_2_8_4_4_4_bfloat16_t_bfloat16_t_bfloat16_t", "<bfloat16_t, 1, 2, 8, 4, 4, 4>"),
    gemvT("gemv_t_values", "custom_kernel_tf_glm5_gemv_t_rows_c310753f1d__bfloat16_t_1_4_8_4_4_4_bfloat16_t_bfloat16_t_bfloat16_t", "<bfloat16_t, 1, 4, 8, 4, 4, 4>"),
    gemvScores("gemv_scores_lt4", "custom_kernel_tf_glm5_gemv_rows_49bf57fb01__bfloat16_t_1_8_1_32_1_4_bfloat16_t_bfloat16_t_bfloat16_t", "<bfloat16_t, 1, 8, 1, 32, 1, 4>"),
    gemvScores("gemv_scores_le32", "custom_kernel_tf_glm5_gemv_rows_49bf57fb01__bfloat16_t_1_8_1_32_4_4_bfloat16_t_bfloat16_t_bfloat16_t", "<bfloat16_t, 1, 8, 1, 32, 4, 4>"),
    gemvScores("gemv_scores", "custom_kernel_tf_glm5_gemv_rows_49bf57fb01__bfloat16_t_4_1_1_32_4_4_bfloat16_t_bfloat16_t_bfloat16_t", "<bfloat16_t, 4, 1, 1, 32, 4, 4>"),
    .{ .key = "hc_expand_10", .functions = &.{"custom_kernel_tf_glm5_fused_hc_expand_cc77af98f2__4096_1_0_0_0_bfloat16_t_bfloat16_t_float_float_floatc_bfloat16_t_float_float"}, .source = @embedFile("hc_expand_10.metal") },
    .{ .key = "kda_rows", .functions = &.{"custom_kernel_tf_glm5_kda_rows_918a341e71__64_128_4_32_4_4_bfloat16_t_bfloat16_t_float_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_float_float_float_float_floatc_floatc_bfloat16_t_float_bfloat16_t"}, .source = @embedFile("kda_rows.metal") ++ "\ntemplate [[host_name(\"custom_kernel_tf_glm5_kda_rows_918a341e71__64_128_4_32_4_4_bfloat16_t_bfloat16_t_float_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_float_float_float_float_floatc_floatc_bfloat16_t_float_bfloat16_t\")]] [[kernel]] decltype(custom_kernel_tf_glm5_kda_rows_918a341e71__64_128_4_32_4_4_bfloat16_t_bfloat16_t_float_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_float_float_float_float_floatc_floatc_bfloat16_t_float_bfloat16_t<64, 128, 4, 32, 4, 4>) custom_kernel_tf_glm5_kda_rows_918a341e71__64_128_4_32_4_4_bfloat16_t_bfloat16_t_float_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_float_float_float_float_floatc_floatc_bfloat16_t_float_bfloat16_t<64, 128, 4, 32, 4, 4>;\n" },
    .{ .key = "kda_rows_tp", .functions = &.{"custom_kernel_tf_glm5_kda_rows_918a341e71__32_128_4_32_4_4_bfloat16_t_bfloat16_t_float_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_float_float_float_float_floatc_floatc_bfloat16_t_float_bfloat16_t"}, .source = @embedFile("kda_rows.metal") ++ "\ntemplate [[host_name(\"custom_kernel_tf_glm5_kda_rows_918a341e71__32_128_4_32_4_4_bfloat16_t_bfloat16_t_float_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_float_float_float_float_floatc_floatc_bfloat16_t_float_bfloat16_t\")]] [[kernel]] decltype(custom_kernel_tf_glm5_kda_rows_918a341e71__64_128_4_32_4_4_bfloat16_t_bfloat16_t_float_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_float_float_float_float_floatc_floatc_bfloat16_t_float_bfloat16_t<32, 128, 4, 32, 4, 4>) custom_kernel_tf_glm5_kda_rows_918a341e71__64_128_4_32_4_4_bfloat16_t_bfloat16_t_float_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_float_float_float_float_floatc_floatc_bfloat16_t_float_bfloat16_t<32, 128, 4, 32, 4, 4>;\n" },
    .{ .key = "router", .functions = &.{ "custom_kernel_tf_glm5_fused_router_tg_331f012361__4096_288_1_8_1024_float_bfloat16_t_float", "custom_kernel_tf_glm5_fused_router_tg_331f012361__4096_288_2_8_1024_float_bfloat16_t_float", "custom_kernel_tf_glm5_fused_router_tg_331f012361__4096_288_3_8_1024_float_bfloat16_t_float", "custom_kernel_tf_glm5_fused_router_tg_331f012361__4096_288_4_8_1024_float_bfloat16_t_float", "custom_kernel_tf_glm5_fused_router_tg_331f012361__4096_288_5_4_1024_float_bfloat16_t_float", "custom_kernel_tf_glm5_fused_router_tg_331f012361__4096_288_6_4_1024_float_bfloat16_t_float", "custom_kernel_tf_glm5_fused_router_tg_331f012361__4096_288_7_4_1024_float_bfloat16_t_float", "custom_kernel_tf_glm5_fused_router_tg_331f012361__4096_288_8_4_1024_float_bfloat16_t_float", "custom_kernel_tf_glm5_fused_router_tg_331f012361__4096_288_9_4_1024_float_bfloat16_t_float", "custom_kernel_tf_glm5_fused_router_tg_331f012361__4096_288_10_4_1024_float_bfloat16_t_float", "custom_kernel_tf_glm5_fused_router_tg_331f012361__4096_288_11_4_1024_float_bfloat16_t_float", "custom_kernel_tf_glm5_fused_router_tg_331f012361__4096_288_12_4_1024_float_bfloat16_t_float", "custom_kernel_tf_glm5_fused_router_tg_331f012361__4096_288_13_4_1024_float_bfloat16_t_float", "custom_kernel_tf_glm5_fused_router_tg_331f012361__4096_288_14_4_1024_float_bfloat16_t_float", "custom_kernel_tf_glm5_fused_router_tg_331f012361__4096_288_15_4_1024_float_bfloat16_t_float", "custom_kernel_tf_glm5_fused_router_tg_331f012361__4096_288_16_4_1024_float_bfloat16_t_float" }, .source = @embedFile("router.metal") },
    .{ .key = "moe_route", .functions = &.{"custom_kernel_tf_glm5_fused_moe_route_f1ea09c9f4__288_8_16_512_float_float_floatc_int32_t_float_int32_t_int32_t_int32_t"}, .source = @embedFile("moe_route.metal") },
    moeGateup("moe_gateup_1", "custom_kernel_tf_glm5_fused_moe_gateup_04bc93a358__4096_2048_4_8_16_128_1_4_16_8_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_int32_t_int32_t_int32_t_floatc_bfloat16_t", "<4096, 2048, 4, 8, 16, 128, 1, 4, 16, 8>"),
    moeDown("moe_down_1", "custom_kernel_tf_glm5_fused_moe_down_d50fa183fa__2048_4096_4_8_16_128_1_4_16_8_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_int32_t_int32_t_int32_t_bfloat16_t", "<2048, 4096, 4, 8, 16, 128, 1, 4, 16, 8, bfloat16_t>"),
    moeGateup("moe_gateup_2", "custom_kernel_tf_glm5_fused_moe_gateup_04bc93a358__4096_2048_4_8_16_128_2_4_16_8_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_int32_t_int32_t_int32_t_floatc_bfloat16_t", "<4096, 2048, 4, 8, 16, 128, 2, 4, 16, 8>"),
    moeDown("moe_down_2", "custom_kernel_tf_glm5_fused_moe_down_d50fa183fa__2048_4096_4_8_16_128_2_4_16_8_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_int32_t_int32_t_int32_t_bfloat16_t", "<2048, 4096, 4, 8, 16, 128, 2, 4, 16, 8, bfloat16_t>"),
    moeGateup("moe_gateup_2h", "custom_kernel_tf_glm5_fused_moe_gateup_04bc93a358__4096_1024_4_8_16_128_2_4_16_8_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_int32_t_int32_t_int32_t_floatc_bfloat16_t", "<4096, 1024, 4, 8, 16, 128, 2, 4, 16, 8>"),
    moeDown("moe_down_2h", "custom_kernel_tf_glm5_fused_moe_down_partial_53f9b53e4a__1024_4096_4_8_16_128_2_4_16_8_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_int32_t_int32_t_int32_t_float", "<1024, 4096, 4, 8, 16, 128, 2, 4, 16, 8, float>"),
    .{ .key = "moe_combine", .functions = &.{"custom_kernel_tf_glm5_fused_moe_combine_split_101a658555__4096_8_bfloat16_t_bfloat16_t_float_bfloat16_t"}, .source = @embedFile("moe_combine.metal") },
    .{ .key = "sparse_attention", .functions = &.{"custom_kernel_tf_glm5_indexed_sparse_attention_ad9e57bce4__512_2051_64_bfloat16_t_bfloat16_t_int32_t_floatc_int32_tc_bfloat16_t"}, .source = @embedFile("sparse_attention.metal") ++ "\ntemplate [[host_name(\"custom_kernel_tf_glm5_indexed_sparse_attention_ad9e57bce4__512_2051_64_bfloat16_t_bfloat16_t_int32_t_floatc_int32_tc_bfloat16_t\")]] [[kernel]] decltype(custom_kernel_tf_glm5_indexed_sparse_attention_ad9e57bce4__512_2051_64_bfloat16_t_bfloat16_t_int32_t_floatc_int32_tc_bfloat16_t<512, 2051, 64>) custom_kernel_tf_glm5_indexed_sparse_attention_ad9e57bce4__512_2051_64_bfloat16_t_bfloat16_t_int32_t_floatc_int32_tc_bfloat16_t<512, 2051, 64>;\n" },
    .{ .key = "sparse_attention_tp", .functions = &.{"custom_kernel_tf_glm5_indexed_sparse_attention_ad9e57bce4__512_2051_32_bfloat16_t_bfloat16_t_int32_t_floatc_int32_tc_bfloat16_t"}, .source = @embedFile("sparse_attention.metal") ++ "\ntemplate [[host_name(\"custom_kernel_tf_glm5_indexed_sparse_attention_ad9e57bce4__512_2051_32_bfloat16_t_bfloat16_t_int32_t_floatc_int32_tc_bfloat16_t\")]] [[kernel]] decltype(custom_kernel_tf_glm5_indexed_sparse_attention_ad9e57bce4__512_2051_64_bfloat16_t_bfloat16_t_int32_t_floatc_int32_tc_bfloat16_t<512, 2051, 32>) custom_kernel_tf_glm5_indexed_sparse_attention_ad9e57bce4__512_2051_64_bfloat16_t_bfloat16_t_int32_t_floatc_int32_tc_bfloat16_t<512, 2051, 32>;\n" },
};
