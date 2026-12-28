//! Lessons accept text, not chat message parts or image buffers that their token-only examples cannot carry.
const std = @import("std");
const json = @import("json");

pub const Refused = error{ ImagesNotSupported, TextRequired, TooLarge };

pub fn message(e: Refused) []const u8 {
    return switch (e) {
        error.ImagesNotSupported => "Living Weights lessons take text only: images and message parts cannot be learned",
        error.TextRequired => "text is required",
        error.TooLarge => "lessons are limited to 64 KiB and 64 nonempty lines",
    };
}

pub fn read(body: json.Value) Refused![]const u8 {
    for ([_][]const u8{ "images", "image", "image_url", "input_image", "messages", "content" }) |key| {
        if (body.field(key)) |v| if (v != .null and (v.items() == null or v.items().?.len > 0))
            return error.ImagesNotSupported;
    }
    const text = body.field("text") orelse return error.TextRequired;
    if (text.items() != null) return error.ImagesNotSupported;
    const value = text.str() orelse return error.TextRequired;
    if (value.len > 64 << 10) return error.TooLarge;
    var lines = std.mem.splitScalar(u8, value, '\n');
    var count: usize = 0;
    while (lines.next()) |line| {
        if (std.mem.trim(u8, line, " \t\r").len == 0) continue;
        count += 1;
        if (count > 64) return error.TooLarge;
    }
    return value;
}

test "slide input: media-bearing lessons refuse before any model or learner call" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{
        "{\"text\":\"a fact\",\"images\":[{}]}",
        "{\"text\":\"a fact\",\"image_url\":\"data:image/png;base64,AA==\"}",
        "{\"text\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"x\"}}]}",
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\"}]}]}",
    }) |raw| {
        const body = (try json.parse(a, raw)).ok;
        try std.testing.expectError(error.ImagesNotSupported, read(body));
    }
    const text = (try json.parse(a, "{\"text\":\"an image of a bridge\",\"images\":[],\"source\":\"chat\"}")).ok;
    try std.testing.expectEqualStrings("an image of a bridge", try read(text));
    try std.testing.expectError(error.TextRequired, read((try json.parse(a, "{}")).ok));
}

test "slide input: bounded bytes and nonempty lesson lines" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const obj = try json.newObject(a);
    const bytes = try a.alloc(u8, (64 << 10) + 1);
    @memset(bytes, 'a');
    try obj.put(a, "text", .{ .string = bytes[0 .. 64 << 10] });
    _ = try read(.{ .object = obj });
    try obj.put(a, "text", .{ .string = bytes });
    try std.testing.expectError(error.TooLarge, read(.{ .object = obj }));
    const lines = try a.alloc(u8, 65 * 5);
    for (0..65) |i| @memcpy(lines[i * 5 ..][0..5], "fact\n");
    try obj.put(a, "text", .{ .string = lines });
    try std.testing.expectError(error.TooLarge, read(.{ .object = obj }));
    try obj.put(a, "text", .{ .string = lines[0 .. 64 * 5] });
    _ = try read(.{ .object = obj });
}
