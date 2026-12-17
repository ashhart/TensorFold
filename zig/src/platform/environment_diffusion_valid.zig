/// Valid environment cases for CUDA diffusion image serving, kept outside pinned environment_test.zig.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_IDEOGRAM46_PRECISION", .raw = "nvfp4", .n = 3 },
            .{ .name = "TF_QWEN_IMAGE_PRECISION", .raw = "nvfp4-hybrid", .n = 2 },
            .{ .name = "TF_QWEN_IMAGE_LORA", .raw = "lora.safetensors", .n = 0 },
            .{ .name = "TF_QWEN_IMAGE_LORA_SCALE", .raw = "0.75", .n = @bitCast(@as(f64, 0.75)) },
        };
    };
}
