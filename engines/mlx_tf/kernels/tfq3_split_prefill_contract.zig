const std = @import("std");
const source = @embedFile("tfq3_split_prefill.metal");

pub fn check() !void {
    try std.testing.expect(std.mem.indexOf(u8, source, "threadgroup float tg_acc[16 * 128]") == null);
    try std.testing.expect(std.mem.indexOf(u8, source, "float acc[16]") != null);
}

test "TFQ3 prefill keeps accumulation under the threadgroup-memory cliff" {
    try check();
}
