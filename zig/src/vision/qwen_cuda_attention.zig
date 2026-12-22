//! Strict opt-in attention kernel selection for Qwen CUDA vision towers (default: bit-exact scalar).
const std = @import("std");
const cuda = @import("cuda");
const environment = @import("sys").environment;

pub const Launch = struct {
    function: cuda.Function,
    threads: u32,
};

pub fn tcEnabled() !bool {
    return environment.read(bool, "TF_QWEN_VISION_TC_ATTN", false);
}

pub fn resolve(d: *const cuda.Driver, mod: cuda.Module, hd: usize) !Launch {
    const enabled = try tcEnabled();
    if (hd == 72) return .{ .function = try mod.function("tf_qv_attention72"), .threads = 64 };
    if (hd != 64) return error.UnsupportedQwenVision;
    if (enabled and (try d.currentCapability()) >= 80) {
        return .{ .function = try mod.function("tf_qv_attention64_tc"), .threads = 128 };
    }
    return .{ .function = try mod.function("tf_qv_attention64"), .threads = 64 };
}

test "qwen vision attention: TF_QWEN_VISION_TC_ATTN strict flag validation and propagation" {
    const e = environment;
    try std.testing.expectEqual(@as(?u64, 0), try e.parse("TF_QWEN_VISION_TC_ATTN", "0"));
    try std.testing.expectEqual(@as(?u64, 1), try e.parse("TF_QWEN_VISION_TC_ATTN", "1"));
    for ([_][]const u8{ "", " ", "true", "false", "2", "-1", " 1", "1 " }) |bad| {
        try std.testing.expectError(error.InvalidEnvironment, e.parse("TF_QWEN_VISION_TC_ATTN", bad));
    }
    try std.testing.expect(@typeInfo(@typeInfo(@TypeOf(tcEnabled)).@"fn".return_type.?) == .error_union);
}
