//! Valid parse cases for Step-5 Metal shared verify environment setting.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_STEP5_VERIFY_SHARED", .raw = "0", .n = 0 },
            .{ .name = "TF_STEP5_VERIFY_SHARED", .raw = "1", .n = 1 },
        };
    };
}
