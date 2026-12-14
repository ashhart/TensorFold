//! Valid-value rows for TF_STAGE_* pipeline ring settings, kept outside environment_valid_cases.zig.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_STAGE_RANK", .raw = "0", .n = 0 },
        .{ .name = "TF_STAGE_RANK", .raw = "63", .n = 63 },
        .{ .name = "TF_STAGE_WORLD", .raw = "2", .n = 2 },
        .{ .name = "TF_STAGE_WORLD", .raw = "64", .n = 64 },
        .{ .name = "TF_STAGE_PEERS", .raw = "127.0.0.1:7100,stage-b.example:65535", .n = 2 },
        .{ .name = "TF_STAGE_SECRET_FILE", .raw = "/run/tf/stage-secret", .n = 0 },
        .{ .name = "TF_STAGE_TIMEOUT_S", .raw = "600", .n = 600 },
        .{ .name = "TF_STAGE_LAYOUT", .raw = "0:32,32:64", .n = 2 },
    };
}
