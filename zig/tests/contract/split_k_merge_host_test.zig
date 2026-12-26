//! Host checks for the shared split-K attention merge helper in Qwen3.5 and Gemma 4 Metal sources.
const std = @import("std");
const sources = @import("kernel_sources");

const include_line = "#include \"../core/split_k_merge.metal\"";

fn qwenMergeSource() ?[]const u8 {
    for (sources.qwen35.all) |k| {
        if (std.mem.eql(u8, k.key, "attn_merge")) return k.source;
    }
    return null;
}

test "split-k merge host: Qwen3.5 and Gemma 4 inline tf_split_k_merge and keep their contracts" {
    const qwen = qwenMergeSource() orelse return error.MissingQwenMerge;
    const gemma = sources.gemma4_glue;

    try std.testing.expect(std.mem.indexOf(u8, qwen, "template <int HeadDim>") != null);
    try std.testing.expect(std.mem.indexOf(u8, qwen, "inline void tf_split_k_merge(") != null);
    try std.testing.expect(std.mem.indexOf(u8, qwen, "tf_split_k_merge<D>(PM, PL, PO, size_t(base), NCH,") != null);
    try std.testing.expect(std.mem.indexOf(u8, qwen, include_line) == null);
    try std.testing.expect(std.mem.indexOf(u8, qwen, "custom_kernel_qwen35_attn_merge_float_float_float_int32_t_bfloat16_t") != null);
    try std.testing.expect(std.mem.indexOf(u8, qwen, "dims[1], NCH = dims[3]") != null);

    try std.testing.expect(std.mem.indexOf(u8, gemma, "template <int HeadDim>") != null);
    try std.testing.expect(std.mem.indexOf(u8, gemma, "inline void tf_split_k_merge(") != null);
    try std.testing.expect(std.mem.indexOf(u8, gemma, "tf_split_k_merge<DH>(PM, PL, PO, base, NCH, out, lane);") != null);
    try std.testing.expect(std.mem.indexOf(u8, gemma, include_line) == null);
    try std.testing.expect(std.mem.indexOf(u8, gemma, "kernel void gemma_attention_merge(") != null);
    try std.testing.expect(std.mem.indexOf(u8, gemma, "META[1], R = META[3]") != null);
    try std.testing.expect(std.mem.indexOf(u8, gemma, "gemma_row_sums(out, DH, XS + qh * (DH / 64) * xst, xst, r, lane, 32);") != null);

    // Ensure the raw guard and arithmetic remain identical in the inlined helper.
    try std.testing.expect(std.mem.indexOf(u8, qwen, "PL[base + c] > 0.0f ? metal::exp(PM[base + c] - top) : 0.0f;") != null);
    try std.testing.expect(std.mem.indexOf(u8, qwen, "lsum = fma(PL[base + c], e, lsum);") != null);
    try std.testing.expect(std.mem.indexOf(u8, gemma, "PL[base + c] > 0.0f ? metal::exp(PM[base + c] - top) : 0.0f;") != null);
    try std.testing.expect(std.mem.indexOf(u8, gemma, "bfloat(acc[i] / lsum);") != null);
}
