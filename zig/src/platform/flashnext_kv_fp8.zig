//! TF_FLASHNEXT_KV_FP8 (off by default): Flash Next qwen4_moe e4m3 KV cache foundation, dormant until kernel wiring.
const std = @import("std");
const environment = @import("environment.zig");

pub const env_name: [:0]const u8 = "TF_FLASHNEXT_KV_FP8";
pub const refused_cuda = "TF_FLASHNEXT_KV_FP8=1: Flash Next qwen4_moe e4m3 attention KV cache kernels are not wired yet; unset it or set 0";
pub const refused_non_qwen4 = "TF_FLASHNEXT_KV_FP8=1: Flash Next e4m3 attention KV cache targets qwen4_moe CUDA only; unset it or set 0";

pub fn isQwen4MoeType(model_type: []const u8) bool {
    return std.mem.eql(u8, model_type, "qwen4_moe") or std.mem.eql(u8, model_type, "qwen4_moe_text");
}

pub fn enabled() environment.Error!bool {
    return environment.read(bool, "TF_FLASHNEXT_KV_FP8", false);
}

pub fn parse(raw: ?[]const u8) environment.Error!bool {
    return environment.value(bool, "TF_FLASHNEXT_KV_FP8", raw, false);
}

/// Refusal for `model_type` when `TF_FLASHNEXT_KV_FP8=1`; unset or 0 changes nothing.
pub fn cudaRefusal(model_type: []const u8) environment.Error!?[]const u8 {
    return cudaRefusalFor(try enabled(), model_type);
}

pub fn cudaRefusalFor(on: bool, model_type: []const u8) ?[]const u8 {
    if (!on) return null;
    return if (isQwen4MoeType(model_type)) refused_cuda else refused_non_qwen4;
}

/// Direct CUDA CLI refusal before any checkpoint or driver opens.
pub fn cliRefusal() environment.Error!?[]const u8 {
    return if (try enabled()) refused_cuda else null;
}

pub fn unavailable(comptime backend: []const u8) []const u8 {
    return env_name ++ "=1: Flash Next on " ++ backend ++ " has no e4m3 attention KV cache; unset it or set 0";
}

/// Non-CUDA backend refusal helper returning a static diagnostic when enabled or malformed.
pub fn refusal(comptime backend: []const u8) ?[]const u8 {
    const on = enabled() catch return env_name ++ ": expected 0 or 1 (default 0)";
    return if (on) unavailable(backend) else null;
}

/// Checks `TF_FLASHNEXT_KV_FP8` before route, checkpoint or device work on non-CUDA openers.
pub fn refused(comptime backend: []const u8, problem: *[]const u8) bool {
    if (refusal(backend)) |why| {
        problem.* = why;
        return true;
    }
    return false;
}

/// Non-CUDA direct loader guard returning InvalidEnvironment when enabled.
pub fn refuse(comptime backend: []const u8) environment.Error!void {
    if (!try enabled()) return;
    if (!@import("builtin").is_test) std.log.err("{s}", .{unavailable(backend)});
    return error.InvalidEnvironment;
}

test "TF_FLASHNEXT_KV_FP8 defaults off and refuses qwen4_moe and other targets by name" {
    try std.testing.expect(!try parse(null));
    try std.testing.expect(!try parse("0"));
    try std.testing.expect(try parse("1"));
    for ([_][]const u8{ "", " ", "\t", " 1", "1 ", "2", "true", "fp8" }) |bad|
        try std.testing.expectError(error.InvalidEnvironment, parse(bad));
    try std.testing.expect(cudaRefusalFor(false, "qwen4_moe") == null);
    try std.testing.expect(cudaRefusalFor(false, "qwen4_exp") == null);
    try std.testing.expectEqualStrings(refused_cuda, cudaRefusalFor(true, "qwen4_moe").?);
    try std.testing.expectEqualStrings(refused_cuda, cudaRefusalFor(true, "qwen4_moe_text").?);
    try std.testing.expectEqualStrings(refused_non_qwen4, cudaRefusalFor(true, "qwen4_exp").?);
    try std.testing.expectEqualStrings(refused_non_qwen4, cudaRefusalFor(true, "qwen3_5").?);
}
