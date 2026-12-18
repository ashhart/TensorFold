//! Valid parse cases for Qwen27 Metal inline sums and draft matmul twins environment settings.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_Q27_INLINE_SUMS", .raw = "0", .n = 0 },
            .{ .name = "TF_Q27_INLINE_SUMS", .raw = "1", .n = 1 },
            .{ .name = "TF_Q27_DRAFT_TWINS", .raw = "0", .n = 0 },
            .{ .name = "TF_Q27_DRAFT_TWINS", .raw = "1", .n = 1 },
        };
    };
}
