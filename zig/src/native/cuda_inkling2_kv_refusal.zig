//! TF_INK2_CUDA_KV (default bf16): Inkling 2 Mini's FP8 and mixed KV layouts stay host contracts for now.
const std = @import("std");

pub const name = "TF_INK2_CUDA_KV";
pub const refused_fp8 = "TF_INK2_CUDA_KV=fp8: no CUDA Inkling 2 Mini path keeps FP8 KV caches yet; unset it or set bf16";
pub const refused_mixed = "TF_INK2_CUDA_KV=mixed: no CUDA Inkling 2 Mini path keeps mixed FP8 and BF16 KV caches yet; unset it or set bf16";

/// The refusal for fp8 or mixed; unset or bf16 serves as before (startup already refused any other text).
pub fn refusal() !?[]const u8 {
    return refusalFor(try @import("sys").environment.read(?u32, name, null));
}

/// What the switch's word index refuses: every CUDA open alike, since no CUDA path reads a narrowed Inkling cache yet.
pub fn refusalFor(word: ?u32) ?[]const u8 {
    return switch (word orelse 0) {
        0 => null,
        1 => refused_fp8,
        else => refused_mixed,
    };
}

test "Inkling 2 CUDA KV: unset and bf16 pass, fp8 and mixed refuse by name" {
    try std.testing.expect(refusalFor(null) == null);
    try std.testing.expect(refusalFor(0) == null);
    try std.testing.expectEqualStrings(refused_fp8, refusalFor(1).?);
    try std.testing.expectEqualStrings(refused_mixed, refusalFor(2).?);
}
