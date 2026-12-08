//! Validated TF_DENSE_ROWS_COLS environment cases (split out for the 600-line cap).
pub fn cases(comptime Case: type) []const Case {
    return &[_]Case{
        .{ .name = "TF_DENSE_ROWS_COLS", .raw = "0", .n = 0 },
        .{ .name = "TF_DENSE_ROWS_COLS", .raw = "1", .n = 1 },
    };
}
