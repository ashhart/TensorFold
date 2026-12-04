//! Declaration parsing and metadata-only admission independently of any device backend.
const std = @import("std");
const t = std.testing;
const signs = @import("tfq3_row_signs.zig");

test "TFQ3 row signs: zero, ABSOLUTE and malformed declaration bytes" {
    var bytes: [40]u8 = @splat(0);
    try t.expectEqual(signs.Encoding.unmarked, try signs.fromTables(&bytes));
    std.mem.writeInt(u32, bytes[32..36], signs.magic, .little);
    try t.expectError(error.InvalidTfq3RowSigns, signs.fromTables(&bytes));
    std.mem.writeInt(u32, bytes[36..40], 1, .little);
    try t.expectEqual(signs.Encoding.absolute, try signs.fromTables(&bytes));
    bytes[36] = 2;
    try t.expectError(error.InvalidTfq3RowSigns, signs.fromTables(&bytes));
    bytes[32] ^= 1;
    try t.expectError(error.InvalidTfq3RowSigns, signs.fromTables(&bytes));
    try t.expectError(error.InvalidTfq3RowSigns, signs.fromTables(bytes[0..39]));
}

test "TFQ3 row signs: GLM-only policy and named re-encoding remedy" {
    try signs.checkGlmNonMoe(.unmarked, "lm_head", 8192, 128, 4);
    try signs.checkGlmNonMoe(.unmarked, "lm_head", 16384, 128, 4);
    try t.expectError(error.AmbiguousTfq3RowSigns, signs.checkGlmNonMoe(.unmarked, "lm_head", 16512, 128, 4));
    try signs.checkGlmNonMoe(.absolute, "lm_head", 16512, 128, 4);
    var out: std.Io.Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    try signs.describe(&out.writer, "lm_head", 16512, 128);
    for ([_][]const u8{ "GLM TFQ3 nonmoe", "lm_head", "16512x128", "16384", "TFQ converter", "TRS1", "no ABSOLUTE", "re-encode from original weights" }) |text| try t.expect(std.mem.indexOf(u8, out.written(), text) != null);
}
