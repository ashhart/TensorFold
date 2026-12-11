//! Accepted deep-prefill environment fixtures.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_FLASHNEXT_EXL3_PREFILL", .raw = "0", .n = 0 },
            .{ .name = "TF_FLASHNEXT_EXL3_PREFILL_ROWS", .raw = "16385", .n = 16385 },
            .{ .name = "TF_FLASHNEXT_EXL3_PREFILL_REDUCED_BRANCH", .raw = "1", .n = 1 },
            .{ .name = "TF_FLASHNEXT_EXL3_PREFILL_TWO_CHUNK", .raw = "1", .n = 1 },
            .{ .name = "TF_FLASHNEXT_EXL3_PREFILL_RING", .raw = "0", .n = 0 },
            .{ .name = "TF_FLASHNEXT_EXL3_PREFILL_RING_AHEAD", .raw = "3", .n = 3 },
            .{ .name = "TF_FLASHNEXT_EXL3_PREFILL_OVERLAP", .raw = "0", .n = 0 },
            .{ .name = "TF_FLASHNEXT_PROFILE", .raw = "1", .n = 1 },
        };
    };
}
