//! The refusal when no native backend serves a model_type: Python 0.6.6 is named only for the types it serves.
const std = @import("std");
const builtin = @import("builtin");

/// The model types the Python engine 0.6.6 serves, as its own refusal lists them.
pub const python_066 = [_][]const u8{
    "deepseek_v4",
    "gemma4",
    "gemma4_text",
    "glm5_next",
    "nemotron_h",
    "prism_hadamard_qwen35",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen3_8_flash_next",
    "qwen4_exp",
};

/// Whether the Python engine 0.6.6 serves `model_type`.
pub fn pythonServes(model_type: []const u8) bool {
    for (python_066) |t| if (std.mem.eql(u8, t, model_type)) return true;
    return false;
}

/// Whether `model_type` is DeepSeek-V4.1, served by the dedicated `tensorfold-dsv41` binary.
pub fn isDeepSeekV41(model_type: []const u8) bool {
    return std.mem.eql(u8, model_type, "deepseek_v41");
}

/// What `open` says on `os_tag` when no built-in native backend serves `model_type`.
pub fn messageForOs(a: std.mem.Allocator, model_type: []const u8, os_tag: std.Target.Os.Tag) ![]const u8 {
    if (isDeepSeekV41(model_type)) {
        return switch (os_tag) {
            .macos => a.dupe(u8, "deepseek_v41 checkpoints are served by tensorfold-dsv41 (not this tensorfold build). Official macOS releases (`packaging/install.sh` or Homebrew) install tensorfold-dsv41 beside tensorfold for automatic handoff; or build from source on macOS Metal with `zig build dsv41-metal-serve`, then run: TF_EXPERIMENTAL=deepseek tensorfold-dsv41 serve <MODEL_DIR> --parallel 1 --context 32768 --prompt-cache-gib 1. See https://github.com/ashhart/TensorFold/blob/main/docs/recipes/deepseek-v41-metal.md (Linux CUDA: docs/recipes/deepseek-v41-cuda.md)"),
            .linux => a.dupe(u8, "deepseek_v41 checkpoints are served by tensorfold-dsv41 (not this tensorfold build). Official Linux CUDA releases (`packaging/install.sh` when bundled) install tensorfold-dsv41 beside tensorfold for automatic handoff; or build from source on Linux CUDA with `zig build dsv41-serve` (macOS Metal: `zig build dsv41-metal-serve`), then run: TF_EXPERIMENTAL=deepseek tensorfold-dsv41 serve <MODEL_DIR> --parallel 1 --context 32768 --prompt-cache-gib 1. See https://github.com/ashhart/TensorFold/blob/main/docs/recipes/deepseek-v41-cuda.md (macOS Metal: docs/recipes/deepseek-v41-metal.md)"),
            else => a.dupe(u8, "deepseek_v41 checkpoints are served by tensorfold-dsv41 on macOS Metal (`zig build dsv41-metal-serve`) or Linux CUDA (`zig build dsv41-serve`). Run: TF_EXPERIMENTAL=deepseek tensorfold-dsv41 serve <MODEL_DIR> --parallel 1 --context 32768 --prompt-cache-gib 1. See https://github.com/ashhart/TensorFold/blob/main/docs/recipes/deepseek-v41-metal.md and https://github.com/ashhart/TensorFold/blob/main/docs/recipes/deepseek-v41-cuda.md"),
        };
    }
    if (pythonServes(model_type)) return std.fmt.allocPrint(a, "the native engine has no backend for {s} checkpoints yet; the Python engine 0.6.6 may serve them: python -m pip install git+https://github.com/ashhart/TensorFold.git@v0.6.6", .{model_type});
    return std.fmt.allocPrint(a, "no TensorFold release serves {s} checkpoints yet. To run one, write a recipe with the recipe book (https://github.com/ashhart/TensorFold/blob/main/docs/recipes/README.md), and read the runbook first (https://github.com/ashhart/TensorFold/blob/main/RUNBOOK.md)", .{model_type});
}

/// What `open` says when no native backend serves `model_type`.
pub fn message(a: std.mem.Allocator, model_type: []const u8) ![]const u8 {
    return messageForOs(a, model_type, builtin.os.tag);
}

test "no backend: every model type 0.6.6 serves still gets its install hint, word for word" {
    const a = std.testing.allocator;
    for (python_066) |t| {
        const got = try message(a, t);
        defer a.free(got);
        const want = try std.fmt.allocPrint(a, "the native engine has no backend for {s} checkpoints yet; the Python engine 0.6.6 may serve them: python -m pip install git+https://github.com/ashhart/TensorFold.git@v0.6.6", .{t});
        defer a.free(want);
        try std.testing.expectEqualStrings(want, got);
    }
}

test "no backend: hy_v4_flash, which 0.6.6 also refuses, is pointed at the recipe book and runbook, not at 0.6.6" {
    const a = std.testing.allocator;
    const got = try message(a, "hy_v4_flash");
    defer a.free(got);
    try std.testing.expect(std.mem.startsWith(u8, got, "no TensorFold release serves hy_v4_flash checkpoints yet."));
    try std.testing.expect(std.mem.indexOf(u8, got, "0.6.6") == null);
    try std.testing.expect(std.mem.indexOf(u8, got, "pip install") == null);
    try std.testing.expect(std.mem.indexOf(u8, got, "docs/recipes/README.md") != null);
    try std.testing.expect(std.mem.indexOf(u8, got, "RUNBOOK.md") != null);
}

test "no backend: deepseek_v41 points to tensorfold-dsv41 and recipes, never says no release serves it" {
    const a = std.testing.allocator;
    for ([_]std.Target.Os.Tag{ .macos, .linux, .windows }) |os_tag| {
        const got = try messageForOs(a, "deepseek_v41", os_tag);
        defer a.free(got);
        try std.testing.expect(std.mem.indexOf(u8, got, "no TensorFold release serves") == null);
        try std.testing.expect(std.mem.indexOf(u8, got, "0.6.6") == null);
        try std.testing.expect(std.mem.indexOf(u8, got, "tensorfold-dsv41") != null);
        try std.testing.expect(std.mem.indexOf(u8, got, "--parallel 1 --context 32768 --prompt-cache-gib 1") != null);
        try std.testing.expect(std.mem.indexOf(u8, got, "docs/recipes/deepseek-v41-metal.md") != null);
        try std.testing.expect(std.mem.indexOf(u8, got, "docs/recipes/deepseek-v41-cuda.md") != null);
        if (os_tag == .macos) try std.testing.expect(std.mem.indexOf(u8, got, "zig build dsv41-metal-serve") != null);
        if (os_tag == .linux) try std.testing.expect(std.mem.indexOf(u8, got, "zig build dsv41-serve") != null);
    }
}
