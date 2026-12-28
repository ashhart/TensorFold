//! Host checks for the shared NaN-quieting round-to-even BF16 helper across EXL3 and Loop4-HC Metal sources.
const std = @import("std");
const sources = @import("kernel_sources");
const loop4hc = @import("qwen4_loop4hc");

const include_local = "#include \"bf16_round.metal\"";
const include_rel = "#include \"../core/bf16_round.metal\"";
const sig = "inline ushort tf_round_bf16(float x)";
const nan_line = "if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16u) | 0x40u);";
const tie_line = "return ushort((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);";

fn checkSource(src: []const u8) !void {
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, sig));
    try std.testing.expect(std.mem.indexOf(u8, src, nan_line) != null);
    try std.testing.expect(std.mem.indexOf(u8, src, tie_line) != null);
    try std.testing.expect(std.mem.indexOf(u8, src, include_local) == null);
    try std.testing.expect(std.mem.indexOf(u8, src, include_rel) == null);
    try std.testing.expect(std.mem.indexOf(u8, src, "tf_dec_round_bf16") == null);
    try std.testing.expect(std.mem.indexOf(u8, src, "tf_fast_round_bf16") == null);
    try std.testing.expect(std.mem.indexOf(u8, src, "bf16_bits(") == null);
}

test "bf16 round host: EXL3 fast, EXL3 decode, and Loop4-HC inline tf_round_bf16 cleanly" {
    try checkSource(sources.core_exl3_fast);
    try checkSource(sources.core_exl3_fast_decode);
    try checkSource(loop4hc.family.metal_loop4hc.source());
}
