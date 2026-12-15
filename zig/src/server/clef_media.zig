//! Clef puts image and video markers before the state, outside all user-provided text.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const images = @import("images.zig");
const Server = @import("server.zig").Server;

pub fn prepare(srv: *const Server, cx: *errors.Cx, body: json.Value) errors.Refused!?images.Expanded {
    const vision = srv.info.vision orelse return null;
    const a = cx.a;
    var parts: std.ArrayList(json.Value) = .empty;
    var ids: std.ArrayList(u32) = .empty;
    for ([_][]const u8{ "images", "videos" }, 0..) |key, kind| {
        const values = body.get(key) orelse continue;
        if (values == .null) continue;
        if (values != .array) return cx.fail(.request, "{s} must be a list of data URLs", .{key});
        if (values.array.len == 0) continue;
        const video = kind == 1;
        if (vision.markers.len < 3 or vision.markers[1] != vision.image_token) return cx.refuse("Clef requires Qwen vision markers");
        if (video and vision.video == null) return cx.refuse("this engine does not accept videos");
        const limit = if (video) vision.video.?.max_videos else vision.max_images;
        if (values.array.len > limit) return cx.fail(.request, "at most {d} {s} per record", .{ limit, key });
        const part_type = if (video) "video_url" else "image_url";
        const token = if (video) vision.video.?.video_token else vision.image_token;
        for (values.array) |value| {
            if (value != .string or !std.mem.startsWith(u8, value.string, "data:"))
                return cx.fail(.request, "{s} must contain inline data URLs", .{key});
            const url = try json.newObject(a);
            try url.put(a, "url", value);
            const part = try json.newObject(a);
            try part.put(a, "type", .{ .string = part_type });
            try part.put(a, part_type, .{ .object = url });
            try parts.append(a, .{ .object = part });
            try ids.appendSlice(a, &.{ vision.markers[0], token, vision.markers[2] });
        }
    }
    if (parts.items.len == 0) return null;
    const user = try json.newObject(a);
    try user.put(a, "content", .{ .array = parts.items });
    var messages = [_]json.Value{.{ .object = user }};
    return images.expandWithLimits(vision, null, srv.text, cx, .{ .array = &messages }, ids.items, 0, srv.imageLimits(null), srv.imageCache());
}

pub fn shift(a: std.mem.Allocator, media: ?images.Expanded, offset: u32) ![]const api.Image {
    const expanded = media orelse return &.{};
    const out = try a.dupe(api.Image, expanded.images);
    for (out) |*img| img.at += offset;
    return out;
}
