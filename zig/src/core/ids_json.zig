//! A token list as Python's json.dumps writes it, "[1, 2, 3]": the text every engine's token SHA is taken over.
const std = @import("std");

/// The caller owns the text.
pub fn write(gpa: std.mem.Allocator, ids: []const u32) ![]u8 {
    const min_bytes = std.math.mul(usize, ids.len, 3) catch return error.OutOfMemory;
    var out = try std.Io.Writer.Allocating.initCapacity(gpa, @max(2, min_bytes));
    defer out.deinit();
    writeTo(&out.writer, ids) catch return error.OutOfMemory;
    return out.toOwnedSlice();
}

fn writeTo(out: *std.Io.Writer, ids: []const u32) std.Io.Writer.Error!void {
    try out.writeByte('[');
    for (ids, 0..) |id, i| try writeId(out, id, i != 0);
    try out.writeByte(']');
}

fn writeId(out: *std.Io.Writer, id: u32, separated: bool) std.Io.Writer.Error!void {
    var digits: [12]u8 = undefined; // Ten decimal digits and two separator bytes.
    var i: usize = digits.len;
    var rest = id;
    while (rest >= 100) : (rest /= 100) {
        i -= 2;
        digits[i..][0..2].* = std.fmt.digits2(@intCast(rest % 100));
    }
    if (rest < 10) {
        i -= 1;
        digits[i] = '0' + @as(u8, @intCast(rest));
    } else {
        i -= 2;
        digits[i..][0..2].* = std.fmt.digits2(@intCast(rest));
    }
    if (separated) {
        i -= 2;
        digits[i..][0..2].* = ", ".*;
    }
    try out.writeAll(digits[i..]);
}

test "matches json.dumps" {
    const text = try write(std.testing.allocator, &.{ 1, 22, 333 });
    defer std.testing.allocator.free(text);
    try std.testing.expectEqualStrings("[1, 22, 333]", text);
}

test "empty lists and decimal boundaries preserve the wire bytes" {
    const a = std.testing.allocator;
    const empty = try write(a, &.{});
    defer a.free(empty);
    try std.testing.expectEqualStrings("[]", empty);

    const text = try write(a, &.{ 0, 9, 10, 99, 100, 999999999, 1000000000, std.math.maxInt(u32) });
    defer a.free(text);
    try std.testing.expectEqualStrings("[0, 9, 10, 99, 100, 999999999, 1000000000, 4294967295]", text);
}
