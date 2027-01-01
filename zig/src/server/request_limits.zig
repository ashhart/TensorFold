//! A request's limits as the server enforces them, read from the fields its refusals read: /v1/models and the banner.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const Value = json.Value;
const Allocator = std.mem.Allocator;

pub const Limits = struct {
    images: ?u32, // images.zig's refusal: info.vision.max_images (--vision-max-images); null: no image input
    videos: ?u32, // images.zig's refusal: info.vision.video.max_videos; null: no video input
    context_window: u32, // chat.zig's refusal: info.context_window, prompt plus reply tokens; 0: unknown, not checked
    default_output_tokens: i64, // a request without max_tokens (--max-tokens): a default, not a limit
    tool_choice_required: bool, // checkFeatures: tool_choice "required" or a named function needs .structures
    video_gen: ?api.VideoInfo = null, // /v1/videos bounds when serving a video generation engine

    pub fn of(info: api.Info, default_max_tokens: i64, video_available: bool) Limits {
        const v = info.vision;
        const video = if (video_available and v != null) v.?.video else null;
        return .{
            .images = if (v) |x| x.max_images else null,
            .videos = if (video) |o| o.max_videos else null,
            .context_window = info.context_window,
            .default_output_tokens = default_max_tokens,
            .tool_choice_required = info.capability(.structures),
            .video_gen = info.video,
        };
    }

    /// The most reply tokens a request may ask: the window less the shortest prompt, one token; null when unknown.
    pub fn outputTokens(l: Limits) ?u32 {
        return if (l.context_window > 0) l.context_window - 1 else null;
    }

    /// The limits as /v1/models lists them in each entry's capabilities; tools are always accepted.
    pub fn value(l: Limits, a: Allocator) Allocator.Error!Value {
        const o = try json.newObject(a);
        try o.put(a, "max_images_per_request", try optional(a, l.images));
        try o.put(a, "max_videos_per_request", try optional(a, l.videos));
        try o.put(a, "context_window", try optional(a, if (l.context_window > 0) l.context_window else null));
        try o.put(a, "max_output_tokens", try optional(a, l.outputTokens()));
        try o.put(a, "default_output_tokens", try json.intValue(a, l.default_output_tokens));
        try o.put(a, "tools", .{ .bool = true });
        try o.put(a, "tool_choice_required", .{ .bool = l.tool_choice_required });
        if (l.video_gen) |vg| {
            const v = try json.newObject(a);
            try v.put(a, "max_width", try json.intValue(a, vg.max_width));
            try v.put(a, "max_height", try json.intValue(a, vg.max_height));
            try v.put(a, "side_align", try json.intValue(a, vg.side_align));
            try v.put(a, "min_frames", try json.intValue(a, vg.min_frames));
            try v.put(a, "max_frames", try json.intValue(a, vg.max_frames));
            try v.put(a, "frame_stride", try json.intValue(a, vg.frame_stride));
            try v.put(a, "frame_offset", try json.intValue(a, vg.frame_offset));
            try v.put(a, "min_fps", .{ .float = vg.min_fps });
            try v.put(a, "max_fps", .{ .float = vg.max_fps });
            try v.put(a, "max_pixel_frames", try json.intValue(a, vg.max_pixel_frames));
            try v.put(a, "max_prompt_tokens", try json.intValue(a, vg.max_prompt_tokens));
            try v.put(a, "max_negative_tokens", try json.intValue(a, vg.max_negative_tokens));
            try v.put(a, "image_to_video", .{ .bool = vg.image_to_video });
            try v.put(a, "loras", .{ .bool = vg.loras });
            try v.put(a, "progress", .{ .bool = vg.progress });
            try o.put(a, "video", .{ .object = v });
        }
        return .{ .object = o };
    }

    /// The banner's line, once at startup.
    pub fn format(l: Limits, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.writeAll("request limits: images ");
        try count(w, l.images);
        try w.writeAll(", videos ");
        try count(w, l.videos);
        try w.writeAll("; context ");
        if (l.context_window > 0) try w.print("{d} tokens", .{l.context_window}) else try w.writeAll("unknown (not checked)");
        try w.writeAll("; reply at most ");
        if (l.outputTokens()) |n| try w.print("{d} tokens", .{n}) else try w.writeAll("unchecked");
        try w.print(" ({d} without max_tokens); tools accepted, tool_choice \"required\" {s}", .{ l.default_output_tokens, if (l.tool_choice_required) "too" else "refused" });
    }
};

fn optional(a: Allocator, n: ?u32) Allocator.Error!Value {
    return if (n) |x| try json.intValue(a, x) else .null;
}

fn count(w: *std.Io.Writer, n: ?u32) std.Io.Writer.Error!void {
    if (n) |x| try w.print("{d} per request", .{x}) else try w.writeAll("none");
}

test "request limits: a window's reply limit leaves the one-token prompt, and an unknown window lists none" {
    const l: Limits = .of(.{ .context_window = 64 }, 16, false);
    try std.testing.expectEqual(@as(?u32, 63), l.outputTokens());
    try std.testing.expectEqual(@as(?u32, null), l.images);
    try std.testing.expectEqual(@as(?u32, null), Limits.of(.{}, 16, false).outputTokens());
    var buf: [256]u8 = undefined;
    const line = try std.fmt.bufPrint(&buf, "{f}", .{l});
    try std.testing.expectEqualStrings("request limits: images none, videos none; context 64 tokens; reply at most 63 tokens (16 without max_tokens); tools accepted, tool_choice \"required\" refused", line);
}
