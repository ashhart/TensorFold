//! The TF_QWEN4_LAZY_MAPS rule and its valid-value rows, separate from the main environment table.
pub fn rules(comptime Rule: type) [1]Rule {
    return .{
        .{ .name = "TF_QWEN4_LAZY_MAPS", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0, on iOS 1; 1 maps each Qwen4 checkpoint tensor on its first use instead of every shard whole)" },
    };
}

pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_QWEN4_LAZY_MAPS", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_LAZY_MAPS", .raw = "1", .n = 1 },
    };
}
