//! The actual GPU-shared scalar header must match the independent Zig definition at every state and width.
const std = @import("std");
const T = @import("exlr8_codec.zig").Trellis;
extern fn tf_exlr8_v4_host_value(book: c_uint, state: c_uint, odd: bool) f32;
extern fn tf_exlr8_v4_host_tile(tag: c_uint, bytes: [*]const u8, out: [*]f32) void;

test "EXLR8 GPU decoder: shared source equals all codebook states and all66 width/codebook tile combinations" {
    if (comptime @hasDecl(T, "gpuTag")) try parity() else return error.MissingExlr8GpuCodebooks;
}
fn parity() !void {
    inline for (std.meta.tags(T.Book)) |book| {
        for (0..book.states()) |s| for (0..if (book.pair()) @as(usize, 2) else 1) |odd| {
            const state: u32 = @intCast(s);
            try std.testing.expectEqual(@as(u32, @bitCast(book.value(state, odd != 0))), @as(u32, @bitCast(tf_exlr8_v4_host_value(@backingInt(book), state, odd != 0))));
        };
        for (1..13) |h| {
            const t = T.init(@intCast(h), book) catch continue;
            var bytes: [192]u8 = undefined;
            for (&bytes, 0..) |*b, i| b.* = @truncate(37 * i + 11);
            var want: [256]f32 = undefined;
            var got: [256]f32 = undefined;
            try t.decode(bytes[0..t.tileBytes()], &want, 16);
            tf_exlr8_v4_host_tile(t.gpuTag(), &bytes, &got);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&want), std.mem.sliceAsBytes(&got));
        }
    }
    for ([_]u8{ 2, 3, 4 }) |k| try std.testing.expectEqual(@as(u32, k), (try T.init(2 * k, .mcg)).gpuTag());
}
