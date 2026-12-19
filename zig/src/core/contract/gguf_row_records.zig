//! GGUF row launches reserve their 64 threads in source; no measured compiler limits are inferred.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;
pub const records = blk: {
    var out: [12]M = undefined;
    var i: usize = 0;
    for ([_]u8{ 2, 3, 4, 5, 6, 8 }) |bits| for (.{ "", "_strided" }) |style| {
        out[i] = .{ .name = std.fmt.comptimePrint("gguf row projection tf_gguf_row_projection{s}_q{d}", .{ style, bits }), .threads = 64, .tg_memory = 0, .reserved = 64 };
        i += 1;
    };
    break :blk out;
};

test "GGUF row launch declarations cover all new symbols and fit every Apple family" {
    try std.testing.expectEqual(@as(usize, 12), records.len);
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
