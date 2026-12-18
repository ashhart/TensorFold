//! Valid forms for the opt-in EXL3 small-row Metal selector.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}
fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_EXL3_METAL_SMALL_M", .raw = "0", .n = 0 },
            .{ .name = "TF_EXL3_METAL_SMALL_M", .raw = "1", .n = 1 },
        };
    };
}
