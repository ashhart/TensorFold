//! Unit tests for diffusion image serving environment rules.
const std = @import("std");
const e = @import("environment.zig");
const t = std.testing;

test "environment: diffusion precision switches default to bf16 and refuse invalid words" {
    for ([_][:0]const u8{ "TF_IDEOGRAM46_PRECISION", "TF_QWEN_IMAGE_PRECISION" }) |name| {
        try t.expectEqual(@as(usize, 0), try e.value(usize, name, null, 0));
        try t.expectEqual(@as(usize, 0), try e.value(usize, name, "   ", 0));
        try t.expectEqual(@as(usize, 0), try e.value(usize, name, "bf16", 0));
        try t.expectEqual(@as(usize, 1), try e.value(usize, name, "nvfp4-sel", 0));
        try t.expectEqual(@as(usize, 2), try e.value(usize, name, "nvfp4-hybrid", 0));
        try t.expectEqual(@as(usize, 3), try e.value(usize, name, " nvfp4 ", 0));
        try t.expectError(error.InvalidEnvironment, e.value(usize, name, "fp8", 0));
    }
}

test "environment: Qwen-Image LoRA path and scale validate cleanly" {
    try t.expect(try e.path("TF_QWEN_IMAGE_LORA", null) == null);
    try t.expect(try e.path("TF_QWEN_IMAGE_LORA", " \t") == null);
    try t.expectEqualStrings("lora.safetensors", (try e.path("TF_QWEN_IMAGE_LORA", " lora.safetensors ")).?);
    try t.expectError(error.InvalidEnvironment, e.path("TF_QWEN_IMAGE_LORA", "bad\npath"));

    try t.expectEqual(@as(f32, 1.0), try e.value(f32, "TF_QWEN_IMAGE_LORA_SCALE", null, 1.0));
    try t.expectEqual(@as(f32, 0.75), try e.value(f32, "TF_QWEN_IMAGE_LORA_SCALE", "0.75", 1.0));
    try t.expectEqual(@as(f32, -0.5), try e.value(f32, "TF_QWEN_IMAGE_LORA_SCALE", "-0.5", 1.0));
    try t.expectError(error.InvalidEnvironment, e.value(f32, "TF_QWEN_IMAGE_LORA_SCALE", "nan", 1.0));
    try t.expectError(error.InvalidEnvironment, e.value(f32, "TF_QWEN_IMAGE_LORA_SCALE", "turbo", 1.0));
}
