//! Video clip expansion for families with an outer open/close and inter-group separator token.
const std = @import("std");
const api = @import("engine_api");
const errors = @import("errors.zig");
const image_key = @import("image_key.zig");
const model_text = @import("model_text.zig");

/// Appends `group_open`, each labeled group separated by `sep`, and `group_close`.
pub fn append(
    a: std.mem.Allocator,
    cx: anytype,
    text: model_text.Text,
    v: api.Vision,
    o: api.VideoOffer,
    clip: api.PreparedVideo,
    sep: u32,
    out_ids: *std.ArrayList(u32),
    key: *std.ArrayList(u32),
    imgs: *std.ArrayList(api.Image),
) errors.Refused!void {
    try out_ids.append(a, o.group_open);
    try key.append(a, o.group_open);
    const token = o.time_first orelse v.image_token;
    for (clip.groups, 0..) |g, gi| {
        if (clip.labels.len > gi) {
            const words = text.encodePlain(a, clip.labels[gi]) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else cx.fail(.server, "the tokenizer could not encode a video group's label", .{});
            try out_ids.appendSlice(a, words);
            try key.appendSlice(a, words);
        }
        try imgs.append(a, .{ .pixels = g.pixels, .gh = g.gh, .gw = g.gw, .at = @intCast(out_ids.items.len), .tokens = g.tokens, .content_size = g.content_size, .hash = g.hash });
        for (0..g.tokens) |j| {
            try out_ids.append(a, token);
            try key.append(a, image_key.row(g.hash, j));
        }
        try out_ids.append(a, if (gi + 1 < clip.groups.len) sep else o.group_close);
        try key.append(a, image_key.close(g.hash));
    }
}
