//! Host checks for the shared explicit-rounding RMS norm helper and DFlash2 norm macros (#2251).
const std = @import("std");
const sources = @import("kernel_sources");
const ink_exl3 = @import("inkling2_exl3_sources");

const include_line = "#include \"../core/rms_norm.metal\"";

fn checkRms(src: []const u8, expected_use: []const u8) !void {
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, "inline float tf_rms_inv("));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, "inline bfloat tf_rms_scale("));
    try std.testing.expect(std.mem.indexOf(u8, src, expected_use) != null);
    try std.testing.expect(std.mem.indexOf(u8, src, include_line) == null);
}

test "rms norm host: families inline core/rms_norm.metal with explicit rounding modes and df_norm anchors" {
    try checkRms(sources.minimax_m3_glue, "tf_rms_norm_row<TF_RMS_GEMMA_ONE_PLUS>(x, w, width, eps, out, t, n, part);");
    try checkRms(sources.minimax_m3_dspark, "tf_rms_norm_row<TF_RMS_GEMMA_ONE_PLUS>(");
    try checkRms(sources.spark25_glue, "tf_rms_norm_row_sum<TF_RMS_FP32_MUL>(x, w, a.width, a.eps, out, sum, t, n, part);");
    try checkRms(sources.ricursive_glue, "return tf_rms_inv(sum, a.width, a.eps, t, n, part);");

    // Verify df_norm macro adoption and preserved threadgroup / contract control anchors.
    const ink = ink_exl3.inkling2_dflash2;
    try std.testing.expect(std.mem.indexOf(u8, ink, "TF_DF_NORM_EX(df_norm, TF_DF_ATTR_256)") != null);
    try std.testing.expect(std.mem.indexOf(u8, ink, "TF_DF_NORM16_EX(df_norm, TF_DF_ATTR_256)") != null);
    try std.testing.expect(std.mem.indexOf(u8, ink, "max_total_threads_per_threadgroup(256)") != null);

    for ([_][]const u8{ sources.minimax_m3_dflash2, sources.ricursive_dflash2, ink }) |df| {
        try std.testing.expect(std.mem.indexOf(u8, df, "precise::rsqrt(total / float(width) + eps)") != null);
        try std.testing.expect(std.mem.indexOf(u8, df, "bfloat(float(w[i]) * float(bfloat(float(x[i]) * inv)))") != null);
    }
}
