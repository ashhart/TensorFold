//! Diffusion image serving environment rules registered with platform/environment.zig.
const environment = @import("environment.zig");
const Rule = environment.Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_IDEOGRAM46_PRECISION", .scope = .cuda, .kind = .word, .trim = " \t\r\n", .words = &.{ "bf16", "nvfp4-sel", "nvfp4-hybrid", "nvfp4" }, .forms = "bf16 (default), nvfp4-sel, nvfp4-hybrid or nvfp4" },
    .{ .name = "TF_QWEN_IMAGE_PRECISION", .scope = .cuda, .kind = .word, .trim = " \t\r\n", .words = &.{ "bf16", "nvfp4-sel", "nvfp4-hybrid", "nvfp4" }, .forms = "bf16 (default), nvfp4-sel, nvfp4-hybrid or nvfp4" },
    .{ .name = "TF_QWEN_IMAGE_LORA", .scope = .cuda, .kind = .path, .trim = " \t\r\n", .forms = "a safetensors file path for a Qwen-Image-2.1 LoRA without control characters" },
    .{ .name = "TF_QWEN_IMAGE_LORA_SCALE", .scope = .cuda, .kind = .signed_real, .trim = " \t\r\n", .forms = "a finite real LoRA scale factor (default 1.0)" },
};

test {
    _ = @import("environment_diffusion_test.zig");
}
