//! Valid-value rows for the TF_WO_* weight-only kernel switches, kept outside environment_valid_cases.zig.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_WO_BF16_FAST", .raw = "0", .n = 0 },
            .{ .name = "TF_WO_BF16_FAST", .raw = "1", .n = 1 },
            .{ .name = "TF_WO_BF16_TILED", .raw = "0", .n = 0 },
            .{ .name = "TF_WO_BF16_TILED", .raw = "1", .n = 1 },
            .{ .name = "TF_WO_BF16_SG", .raw = "0", .n = 0 },
            .{ .name = "TF_WO_BF16_SG", .raw = "1", .n = 1 },
            .{ .name = "TF_WO_MLX8_FAST", .raw = "0", .n = 0 },
            .{ .name = "TF_WO_MLX8_FAST", .raw = "1", .n = 1 },
            .{ .name = "TF_WO_MLX8_TILED", .raw = "0", .n = 0 },
            .{ .name = "TF_WO_MLX8_TILED", .raw = "1", .n = 1 },
            .{ .name = "TF_WO_MLX8_SG", .raw = "0", .n = 0 },
            .{ .name = "TF_WO_MLX8_SG", .raw = "1", .n = 1 },
            .{ .name = "TF_WO_MLX8_SG64", .raw = "0", .n = 0 },
            .{ .name = "TF_WO_MLX8_SG64", .raw = "1", .n = 1 },
            .{ .name = "TF_WO_MLX8_DEEPK_4R", .raw = "0", .n = 0 },
            .{ .name = "TF_WO_MLX8_DEEPK_4R", .raw = "1", .n = 1 },
            .{ .name = "TF_WO_SPLIT", .raw = "0", .n = 0 },
            .{ .name = "TF_WO_SPLIT", .raw = "1", .n = 1 },
        };
    };
}
