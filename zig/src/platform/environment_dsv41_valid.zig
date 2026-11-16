//! Valid forms for DeepSeek-V4.1 Metal solo-chunk widening, concatenated into environment_valid_cases.zig.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_DSV41_CHUNK_SOLO", .raw = "0", .n = 0 },
        .{ .name = "TF_DSV41_CHUNK_SOLO", .raw = "4096", .n = 4096 },
        .{ .name = "TF_DSV41_CHUNK_SOLO", .raw = "8192", .n = 8192 },
    };
}
