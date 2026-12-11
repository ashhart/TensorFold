//! Small specification-built in-memory containers for reader and corruption-control tests.
const std = @import("std");
const meta = @import("exlr8_metadata.zig");
pub const Item = struct { name: []const u8, dtype: []const u8, shape: []const usize, bytes: []const u8 };
pub fn view(a: std.mem.Allocator, metadata: anytype, items: []const Item) !meta.View {
    const md = try std.json.Stringify.valueAlloc(a, metadata, .{});
    var header: std.ArrayList(u8) = .empty;
    try header.print(a, "{{\"__metadata__\":{s}", .{md});
    var size: usize = 0;
    for (items) |item| {
        const name = try std.json.Stringify.valueAlloc(a, item.name, .{});
        const desc = try std.json.Stringify.valueAlloc(a, .{ .dtype = item.dtype, .shape = item.shape, .data_offsets = .{ size, size + item.bytes.len } }, .{});
        try header.print(a, ",{s}:{s}", .{ name, desc });
        size += item.bytes.len;
    }
    try header.append(a, '}');
    const memory = try a.alloc(u8, 8 + header.items.len + size);
    std.mem.writeInt(u64, memory[0..8], header.items.len, .little);
    @memcpy(memory[8..][0..header.items.len], header.items);
    var at = 8 + header.items.len;
    for (items) |item| {
        @memcpy(memory[at..][0..item.bytes.len], item.bytes);
        at += item.bytes.len;
    }
    return meta.View.parse(a, memory);
}
pub fn record(a: std.mem.Allocator, fields: [8]i64) ![]u8 {
    const bytes = try a.alloc(u8, 64);
    for (fields, 0..) |v, i| std.mem.writeInt(i64, bytes[8 * i ..][0..8], v, .little);
    return bytes;
}
