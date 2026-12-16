//! Valid parse cases for Path B's Qwen 4B decode options and audit.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_Q27_PATH_AUDIT", .raw = "0", .n = 0 },
            .{ .name = "TF_Q27_PATH_AUDIT", .raw = "1", .n = 1 },
            .{ .name = "TF_Q27_PATH_B", .raw = "0", .n = 0 },
            .{ .name = "TF_Q27_PATH_B", .raw = "1", .n = 1 },
            .{ .name = "TF_Q27_PATH_B", .raw = "2", .n = 2 },
            .{ .name = "TF_Q27_PATH_B", .raw = "3", .n = 3 },
            .{ .name = "TF_Q27_PATH_BOUND", .raw = "0", .n = 0 },
            .{ .name = "TF_Q27_PATH_BOUND", .raw = "1", .n = 1 },
            .{ .name = "TF_Q27_PATH_ROWS", .raw = "0", .n = 0 },
            .{ .name = "TF_Q27_PATH_ROWS", .raw = "1", .n = 1 },
            .{ .name = "TF_Q27_PATH_ROWS", .raw = "2", .n = 2 },
            .{ .name = "TF_Q27_PATH_ROWS", .raw = "3", .n = 3 },
            .{ .name = "TF_Q27_PATH_SHARE", .raw = "0", .n = 0 },
            .{ .name = "TF_Q27_PATH_SHARE", .raw = "8", .n = 8 },
            .{ .name = "TF_Q27_PATH_SHARE", .raw = "64", .n = 64 },
        } ++ @import("environment_kv_sched_guard_valid.zig").cases(Case);
    };
}
