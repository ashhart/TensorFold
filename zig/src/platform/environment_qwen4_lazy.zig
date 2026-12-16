//! Qwen4 loading and prompt window switches.
pub fn rules(comptime Rule: type) @TypeOf(Rules(Rule).all) {
    return Rules(Rule).all;
}

fn Rules(comptime Rule: type) type {
    return struct {
        const all = [_]Rule{
            .{ .name = "TF_QWEN4_PLE_POPULATE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0, 1 prefaults mapped FP8 PLE at Linux CUDA wide prompt load with read-ahead)" },
            .{ .name = "TF_QWEN4_WIDE_PREFILL", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0, 1 enables native Qwen4 block-FP8 prompt kernels)" },
            .{ .name = "TF_QWEN4_LAZY_MAPS", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0, on iOS 1; 1 maps each Qwen4 checkpoint tensor on its first use instead of every shard whole)" },
        };
    };
}

pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_QWEN4_PLE_POPULATE", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_PLE_POPULATE", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_WIDE_PREFILL", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_WIDE_PREFILL", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_LAZY_MAPS", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_LAZY_MAPS", .raw = "1", .n = 1 },
    };
}
