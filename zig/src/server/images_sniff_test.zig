const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const images = @import("images.zig");

test "formats from their first bytes" {
    try std.testing.expectEqual(images.Format.png, images.sniff("\x89PNG\r\n\x1a\nrest"));
    try std.testing.expectEqual(images.Format.jpeg, images.sniff("\xff\xd8\xff\xe0"));
    try std.testing.expectEqual(images.Format.gif, images.sniff("GIF89a..."));
    try std.testing.expectEqual(images.Format.webp, images.sniff("RIFF\x10\x00\x00\x00WEBPVP8 "));
    try std.testing.expectEqual(images.Format.other, images.sniff("\x00\x00\x00\x18ftypheic"));
}

fn dataUrl(a: std.mem.Allocator, mime: []const u8, raw: []const u8) ![]const u8 {
    const enc = try a.alloc(u8, std.base64.standard.Encoder.calcSize(raw.len));
    _ = std.base64.standard.Encoder.encode(enc, raw);
    return std.fmt.allocPrint(a, "data:{s};base64,{s}", .{ mime, enc });
}

test "security: strict aggregate pixel budget accounts for GIF, BMP and TIFF headers" {
    const env_name = "TENSORFOLD_HTTP_STRICT_INPUT_LIMITS";
    const saved = if (std.c.getenv(env_name)) |v| try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        _ = if (saved) |v| @import("sys").env.setenv(env_name, v, 1) else @import("sys").env.unsetenv(env_name);
        if (saved) |v| std.testing.allocator.free(v);
    }
    _ = @import("sys").env.setenv(env_name, "1", 1);

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // Three 4096x3072 images (12.58 MP each -> 37.75 MP > 32 MiPixels default aggregate cap).
    var gif_hdr = [_]u8{ 'G', 'I', 'F', '8', '9', 'a', 0, 0, 0, 0, 0, 0, 0 };
    std.mem.writeInt(u16, gif_hdr[6..8], 4096, .little);
    std.mem.writeInt(u16, gif_hdr[8..10], 3072, .little);
    var bmp_hdr: [54]u8 = @splat(0);
    bmp_hdr[0] = 'B';
    bmp_hdr[1] = 'M';
    std.mem.writeInt(u32, bmp_hdr[14..18], 40, .little);
    std.mem.writeInt(u32, bmp_hdr[18..22], 4096, .little);
    std.mem.writeInt(u32, bmp_hdr[22..26], 3072, .little);
    var tiff_hdr: [38]u8 = @splat(0);
    @memcpy(tiff_hdr[0..4], "II\x2a\x00");
    std.mem.writeInt(u32, tiff_hdr[4..8], 8, .little);
    std.mem.writeInt(u16, tiff_hdr[8..10], 2, .little);
    std.mem.writeInt(u16, tiff_hdr[10..12], 256, .little);
    std.mem.writeInt(u16, tiff_hdr[12..14], 4, .little);
    std.mem.writeInt(u32, tiff_hdr[14..18], 1, .little);
    std.mem.writeInt(u32, tiff_hdr[18..22], 4096, .little);
    std.mem.writeInt(u16, tiff_hdr[22..24], 257, .little);
    std.mem.writeInt(u16, tiff_hdr[24..26], 4, .little);
    std.mem.writeInt(u32, tiff_hdr[26..30], 1, .little);
    std.mem.writeInt(u32, tiff_hdr[30..34], 3072, .little);

    const u_gif = try dataUrl(a, "image/gif", &gif_hdr);
    const u_bmp = try dataUrl(a, "image/bmp", &bmp_hdr);
    const u_tiff = try dataUrl(a, "image/tiff", &tiff_hdr);
    const body = try std.fmt.allocPrint(a, "[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{s}\"}}}},{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{s}\"}}}},{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{s}\"}}}}]}}]", .{ u_gif, u_bmp, u_tiff });
    const msgs = (try json.parseText(a, body)).ok;
    const Stub = struct {
        fn prepare(_: *anyopaque, al: std.mem.Allocator, _: []const u8, _: u32) anyerror!api.PreparedImage {
            return .{ .pixels = try al.alloc(f32, 0), .gh = 1, .gw = 1, .tokens = 1, .hash = 1 };
        }
    };
    var dummy: u8 = 0;
    const v: api.Vision = .{ .ctx = &dummy, .prepare = Stub.prepare, .image_token = 9, .image_tokens = 64, .max_images = 4 };
    var cx: errors.Cx = .{ .a = a };
    try std.testing.expectError(error.Refused, images.expandWithLimits(v, null, images.MarkText.text(), &cx, msgs, &[_]u32{ 9, 9, 9 }, 0, .{}, null));
    try std.testing.expectEqualStrings("the request's images exceed 32 MiPixels decoded", cx.message);
}

test "data URLs decode; remote URLs are refused" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var cx: errors.Cx = .{ .a = arena.allocator() };
    try std.testing.expectEqualStrings("hi!", try images.dataBytes(&cx, "data:image/png;base64,aGkh"));
    try std.testing.expectEqualStrings("a b", try images.dataBytes(&cx, "data:text/plain,a%20b"));
    try std.testing.expectError(error.Refused, images.dataBytes(&cx, "data:image/png;base64,***"));
    // without --vision-urls an https URL is refused with the flag's name; other schemes always
    const never: std.Io.Timestamp = .{ .nanoseconds = 0 };
    try std.testing.expectError(error.Refused, images.sourceBytes(&cx, null, "https://example.com/x.png", .{}, 0, never));
    try std.testing.expectEqualStrings("image URLs are off on this server; send the image as a data URL, or start the server with --vision-urls", cx.message);
    for ([_][]const u8{ "http://example.com/x.png", "ftp://example.com/x.png", "HTTPS://example.com/x.png", "file:///etc/passwd" }) |u| {
        try std.testing.expectError(error.Refused, images.sourceBytes(&cx, null, u, .{}, 0, never));
        try std.testing.expectEqualStrings("images require data URLs or public HTTPS URLs", cx.message);
    }
    // chat's limits keep images.py's words: 3 bytes past the 2 left of the request's 20 MB
    try std.testing.expectError(error.Refused, images.sourceBytes(&cx, null, "data:,abc", .{}, images.max_request_bytes - 2, never));
    try std.testing.expectEqualStrings("the request's images exceed 20 MB encoded", cx.message);
    // a route with its own limits is told which limit it crossed
    try std.testing.expectError(error.Refused, images.sourceBytes(&cx, null, "data:,abc", .{ .each = 2, .total = 32 << 20 }, 0, never));
    try std.testing.expectEqualStrings("image is empty or exceeds the encoded byte limit of 2 bytes", cx.message);
}
