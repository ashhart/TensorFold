//! Valid forms for DeepSeek-V4.1 Metal solo-chunk widening, included through the family validation cases.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_DSV41_CHUNK_SOLO", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_CHUNK_SOLO", .raw = "4096", .n = 4096 },
            .{ .name = "TF_DSV41_CHUNK_SOLO", .raw = "8192", .n = 8192 },
        };
    };
}
