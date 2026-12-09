//! Host checks for `-Dgpu=<name>` target parsing in zig/build/product_gpu.zig.
const std = @import("std");
const product_gpu = @import("build/product_gpu.zig");

test "product parseGpu: thor maps to sm_110, spark maps to sm_121, sm_120/121 stay intact" {
    try std.testing.expectEqualStrings("110", product_gpu.parse("thor").?.cuda);
    try std.testing.expectEqualStrings("110", product_gpu.parse("sm_110").?.cuda);
    try std.testing.expectEqualStrings("121", product_gpu.parse("spark").?.cuda);
    try std.testing.expectEqualStrings("120", product_gpu.parse("sm_120").?.cuda);
    try std.testing.expectEqualStrings("121", product_gpu.parse("sm_121").?.cuda);
    try std.testing.expectEqualStrings("gfx1201", product_gpu.parse("gfx1201").?.hip);
    try std.testing.expect(product_gpu.parse("unknown_gpu") == null);
}
