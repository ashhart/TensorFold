//! Place image rows and their cache words, including still frames in a labelled clip.
const std = @import("std");
const api = @import("engine_api");
const errors = @import("errors.zig");
const Text = @import("model_text.zig").Text;
const image_key = @import("image_key.zig");
const Cx = errors.Cx;

/// Appends one image's rows, its engine entry and its cache words; `named`: the word before them is its marker's.
pub fn placeImage(a: std.mem.Allocator, ids: *std.ArrayList(u32), key: *std.ArrayList(u32), imgs: *std.ArrayList(api.Image), token: u32, img: api.PreparedImage, named: bool) !void {
    if (named) key.items[key.items.len - 1] = image_key.open(img.hash);
    try imgs.append(a, .{ .pixels = img.pixels, .gh = img.gh, .gw = img.gw, .at = @intCast(ids.items.len), .tokens = img.tokens, .content_size = img.content_size, .hash = img.hash });
    for (0..img.tokens) |j| {
        try ids.append(a, token);
        try key.append(a, image_key.row(img.hash, j));
    }
}

pub fn placeClip(cx: *Cx, text: Text, ids: *std.ArrayList(u32), key: *std.ArrayList(u32), imgs: *std.ArrayList(api.Image), token: u32, clip: api.PreparedVideo) errors.Refused!void {
    try appendLabel(cx, text, ids, key, "\nVideo start:");
    for (clip.groups, clip.labels) |frame, label| {
        try appendLabel(cx, text, ids, key, label);
        try placeImage(cx.a, ids, key, imgs, token, frame, false);
    }
    try appendLabel(cx, text, ids, key, "\nEnd of video.\n");
}

fn appendLabel(cx: *Cx, text: Text, ids: *std.ArrayList(u32), key: *std.ArrayList(u32), label: []const u8) errors.Refused!void {
    const words = text.encodePlain(cx.a, label) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else cx.fail(.server, "the tokenizer could not encode a video group's label", .{});
    try ids.appendSlice(cx.a, words);
    try key.appendSlice(cx.a, words);
}
