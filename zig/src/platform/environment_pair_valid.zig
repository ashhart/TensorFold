//! Valid parse cases for the pair's trace settings.
const std = @import("std");

pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_Q27_PAIR_TRACE", .raw = "true", .n = 1 },
            .{ .name = "TF_Q27_PAIR_TRACE", .raw = "0", .n = 0 },
            .{ .name = "TF_Q27_PAIR_TRACE_EVERY", .raw = "256", .n = 256 },
            .{ .name = "TF_Q27_PAIR_TRACE_EVERY", .raw = "1", .n = 1 },
            .{ .name = "TF_Q27_PAIR_TRACE_EVERY", .raw = "4294967295", .n = std.math.maxInt(u32) },
        };
    };
}
