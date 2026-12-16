const std = @import("std");
const io = @import("gguf_io.zig");

test "FX115 declared EOF refusal leaves buffered prefix and destination untouched" {
    var file = io.RawFile{ .size = 2 };
    var buffered = [_]u8{ 7, 9, 0, 0 };
    var reader = io.BufferedReader{ .file = &file, .buf = &buffered, .len = 2 };
    var output: [4]u8 = @splat(0xA5);
    try std.testing.expectError(error.UnexpectedEof, reader.readBytes(&output));
    try std.testing.expectEqualSlices(u8, &.{ 0xA5, 0xA5, 0xA5, 0xA5 }, &output);
    try std.testing.expectEqual(@as(usize, 0), reader.pos);
    try std.testing.expectEqual(@as(usize, 2), reader.len);
    try std.testing.expectEqual(@as(u64, 0), reader.file_pos);
    try std.testing.expectEqual(@as(u64, 2), reader.remainingFile());
}

test "FX115 successful buffered bytes and empty reads retain exact behavior" {
    var file = io.RawFile{ .size = 4 };
    var buffered = [_]u8{ 3, 5, 7, 11 };
    var reader = io.BufferedReader{ .file = &file, .buf = &buffered, .len = 4 };
    var output: [4]u8 = undefined;
    try reader.readBytes(output[0..1]);
    try reader.readBytes(output[1..]);
    try std.testing.expectEqualSlices(u8, &buffered, &output);
    try std.testing.expectEqual(@as(u64, 4), reader.currentOffset());
    try reader.readBytes(output[0..0]);
    try std.testing.expectEqual(@as(u64, 4), reader.currentOffset());
}
