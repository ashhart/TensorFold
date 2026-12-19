//! The TF_QWEN4_LAZY_MAPS rule and its valid-value rows, then TF_QWEN4_PLE_HOST_MIB's, apart from the main table.
pub fn rules(comptime Rule: type) @TypeOf(Rules(Rule).all ++ ple_host.rules(Rule)) {
    return Rules(Rule).all ++ ple_host.rules(Rule);
}

const ple_host = @import("environment_qwen4_ple_host.zig");

fn Rules(comptime Rule: type) type {
    return struct {
        const all = [_]Rule{
            .{ .name = "TF_QWEN4_WIDE_PREFILL", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0, 1 enables native Qwen4 block-FP8 prompt kernels)" },
            .{ .name = "TF_QWEN4_LAZY_MAPS", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0, on iOS 1; 1 maps each Qwen4 checkpoint tensor on its first use instead of every shard whole)" },
            .{ .name = "TF_QWEN4_KV_PAGES", .scope = .cuda, .kind = .size, .min = 0, .max = 2147483647, .blank_default = true, .forms = "0 (off) or a page size in tokens (default 0; must be a multiple of the model's indexer ratio and no greater than its context)" },
        };
    };
}

pub fn cases(comptime Case: type) []const Case {
    return &([_]Case{
        .{ .name = "TF_QWEN4_WIDE_PREFILL", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_WIDE_PREFILL", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_LAZY_MAPS", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_LAZY_MAPS", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_KV_PAGES", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_KV_PAGES", .raw = "256", .n = 256 },
    } ++ ple_host.cases(Case));
}
