//! Video input: video_url parts bounded as 0.6.6's vision/videos.py, decoded by libtfvideo, prepared by the family.
const std = @import("std");
const api = @import("engine_api");
const errors = @import("errors.zig");
const json = @import("json");
const images = @import("images.zig");
const media_fetch = @import("media_fetch.zig");
const Cx = errors.Cx;

/// videos.py's VideoLimits.
pub const max_videos = 2;
pub const max_bytes = 16 << 20;
pub const max_total_bytes = 20 << 20;
pub const max_side = 8192;
pub const max_seconds = 3600;
pub const timeout_s = 20;
pub const total_s = 120;
pub const bounded_missing = "this server takes no DeepSeek video input without the bounded libtfvideo decoder; " ++
    "rebuild libtfvideo with zig build video";

/// A request's videos' shared budgets: bytes left and the downloads' deadline.
pub const Budget = struct {
    used: usize = 0,
    deadline: std.Io.Timestamp,
};

/// Whether `ids[at]` is the template's group_open or group_close around a video token that the groups replace.
pub fn replacedMarker(offer: api.VideoOffer, ids: []const u32, at: usize) bool {
    if (offer.as_images or !offer.groups_replace_markers) return false;
    if (ids[at] == offer.group_open) return at + 1 < ids.len and ids[at + 1] == offer.video_token;
    return ids[at] == offer.group_close and at > 0 and ids[at - 1] == offer.video_token;
}

/// A video part's bytes: a data URL's, or with --vision-urls (`fetch`) a public HTTPS URL's.
fn bytesOf(cx: *Cx, fetch: ?images.Fetch, url: []const u8, b: *Budget) errors.Refused![]const u8 {
    const limit = @min(max_bytes, max_total_bytes - b.used);
    if (limit == 0) return cx.refuse("video request exceeds the total byte or time limit");
    const bytes = if (std.ascii.startsWithIgnoreCase(url, "data:"))
        try images.dataBytesOf(cx, url, limit, "video")
    else blk: {
        if (!std.mem.startsWith(u8, url, "https://")) return cx.refuse("videos require data URLs or public HTTPS URLs");
        const f = fetch orelse return cx.refuse("video URLs are off on this server; " ++
            "send the video as a data URL, or start the server with --vision-urls");
        if (url.len > media_fetch.max_url_chars) return cx.refuse("video URL is too long");
        var failure: media_fetch.Failure = .{};
        break :blk f.get(
            f.ctx,
            cx.a,
            f.io,
            url,
            limit,
            media_fetch.within(f.io, b.deadline, timeout_s),
            &media_fetch.video_media,
            &failure,
        ) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Media => return cx.refuse(failure.text),
        };
    };
    if (bytes.len == 0) return cx.refuse("video is empty or exceeds the encoded byte limit");
    b.used += bytes.len;
    return bytes;
}

/// libtfvideo's frames into the engine's sink.
const Decoder = struct {
    v: api.tfvideo.Video,

    const Into = struct {
        sink: api.FrameSink,
        pub fn take(s: Into, k: usize, rgb: []const u8, w: u32, h: u32, stride: usize) anyerror!void {
            try s.sink.take(s.sink.ctx, k, rgb, w, h, stride);
        }
    };

    fn decode(ctx: *anyopaque, indices: []const u32, sink: api.FrameSink) anyerror!void {
        const d: *Decoder = @ptrCast(@alignCast(ctx));
        try d.v.frames(indices, Into{ .sink = sink });
    }

    fn open(cx: *Cx, fetch: ?images.Fetch, url: []const u8, i: usize, b: *Budget, as_images: bool) errors.Refused!Decoder {
        if (as_images and !std.ascii.startsWithIgnoreCase(url, "data:"))
            return cx.refuse("this model's videos require inline data URLs");
        const bytes = try bytesOf(cx, fetch, url, b);
        const opened = if (as_images) api.tfvideo.Video.openBounded(bytes, api.tfvideo.sequence_limits) else api.tfvideo.Video.open(bytes);
        // without libtfvideo this server takes no video: the request's refusal (400), as a model without video gets
        const d: Decoder = .{ .v = opened catch |e| return switch (e) {
            error.NoLibrary => cx.refuse(try std.fmt.allocPrint(
                cx.a,
                "video {d}: this server takes no video input: {s}",
                .{ i + 1, @import("sys").optional_libraries.spec(.video).message },
            )),
            error.NoBoundedDecoder => cx.refuse(bounded_missing),
            error.VideoWorkLimit, error.VideoTiming => mapPrepareError(cx, i, e),
            error.NoStream => cx.refuse(try std.fmt.allocPrint(cx.a, "video {d}: the video has no video stream", .{i + 1})),
            error.OutOfMemory => error.OutOfMemory,
            else => invalidVideo(cx, i),
        } };
        errdefer d.v.close();
        const info = d.v.info;
        if (info.width <= 0 or info.height <= 0 or info.width > max_side or info.height > max_side)
            return cx.refuse(try std.fmt.allocPrint(
                cx.a,
                "video {d}: video dimensions are missing or exceed the pixel limit",
                .{i + 1},
            ));
        if (as_images) return d; // openBounded reads presentation times, not the optional header rate
        if (!timingOk(info.frames, info.rate_num, info.rate_den))
            return cx.refuse(try std.fmt.allocPrint(
                cx.a,
                "video {d}: the video's frame count or rate is missing or out of range",
                .{i + 1},
            ));
        const length = @as(f64, @floatFromInt(info.frames)) * @as(f64, @floatFromInt(info.rate_den)) /
            @as(f64, @floatFromInt(info.rate_num));
        if (length > max_seconds) return cx.refuse(try std.fmt.allocPrint(
            cx.a,
            "video {d}: videos are limited to {d} minutes",
            .{ i + 1, max_seconds / 60 },
        ));
        return d;
    }

    fn source(d: *Decoder) api.VideoSource {
        const info = d.v.info;
        return .{
            .frames = @intCast(info.frames),
            .rate_num = @intCast(@max(0, info.rate_num)),
            .rate_den = @intCast(@max(0, info.rate_den)),
            .times = d.v.times,
            .width = @intCast(info.width),
            .height = @intCast(info.height),
            .ctx = d,
            .decode = Decoder.decode,
        };
    }
};

fn mapPrepareError(cx: *Cx, i: usize, e: anyerror) errors.Refused {
    return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.VideoTooShort => cx.refuse(try std.fmt.allocPrint(
            cx.a,
            "video {d} is too short: sampled at 2 frames a second it gives no frame; send at least half a second",
            .{i + 1},
        )),
        error.VideoTiming => cx.refuse(try std.fmt.allocPrint(cx.a, "video {d}: frame presentation times are missing or inconsistent", .{i + 1})),
        error.VideoWorkLimit => cx.refuse(try std.fmt.allocPrint(cx.a, "video {d} exceeds the short clip's decode work or pixel limits", .{i + 1})),
        error.VideoTooLarge => cx.refuse(try std.fmt.allocPrint(
            cx.a,
            "video {d}: the visual-token budget (--vision-video-tokens) is too small for its frames",
            .{i + 1},
        )),
        else => invalidVideo(cx, i),
    };
}

fn invalidVideo(cx: *Cx, i: usize) errors.Refused {
    return cx.refuse(try std.fmt.allocPrint(
        cx.a,
        "video {d}: the video's bytes are invalid or unsupported; use MP4 or WebM (H.264, HEVC, VP8, VP9 or MPEG-4)",
        .{i + 1},
    ));
}

/// Video `i` (0-based) of the request at `url`, prepared within `max_tokens` tokens.
pub fn prepare(
    cx: *Cx,
    offer: api.VideoOffer,
    ctx: *anyopaque,
    fetch: ?images.Fetch,
    url: []const u8,
    i: usize,
    max_tokens: u32,
    b: *Budget,
) errors.Refused!api.PreparedVideo {
    var d = try Decoder.open(cx, fetch, url, i, b, offer.as_images);
    defer d.v.close();
    const clip = offer.prepare(ctx, cx.a, d.source(), max_tokens, offer.max_frames) catch |e| return mapPrepareError(cx, i, e);
    if (offer.as_images) {
        if (clip.groups.len == 0 or clip.groups.len > offer.max_frames or clip.labels.len != clip.groups.len or clip.times.len != clip.groups.len)
            return cx.refuse("the video processor did not return its sampled frames and labels");
        var tokens_left = max_tokens;
        for (clip.groups) |g| {
            if (g.tokens == 0 or g.tokens > tokens_left) return mapPrepareError(cx, i, error.VideoTooLarge);
            tokens_left -= g.tokens;
        }
    }
    return clip;
}

/// Video `i` (0-based) at `url`, prepared for a multimodal embedding engine.
pub fn prepareEmbedding(
    cx: *Cx,
    media: api.EmbeddingMedia,
    fetch: ?images.Fetch,
    url: []const u8,
    i: usize,
    b: *Budget,
) errors.Refused!api.PreparedEmbeddingVideo {
    const prep = media.prepare_video orelse return cx.refuse("video embeddings are not supported by this model");
    var d = try Decoder.open(cx, fetch, url, i, b, false);
    defer d.v.close();
    return prep(media.ctx, cx.a, d.source()) catch |e| {
        if (media.explain) |words| if (words(e)) |w| return cx.refuse(try std.fmt.allocPrint(cx.a, "video {d}: {s}", .{ i + 1, w }));
        return mapPrepareError(cx, i, e);
    };
}

/// A count and rate every family's sampler can hold: the decoder and the samplers index frames in 32 bits.
fn timingOk(frames: i64, rate_num: i64, rate_den: i64) bool {
    return frames > 0 and frames <= std.math.maxInt(i32) and rate_num > 0 and rate_den > 0;
}

test "video timing: a frame count the container declares past 32 bits, or no count or rate, is refused" {
    try std.testing.expect(timingOk(1, 30, 1) and timingOk(std.math.maxInt(i32), 30000, 1001));
    try std.testing.expect(!timingOk(@as(i64, std.math.maxInt(i32)) + 1, 30, 1) and !timingOk(std.math.maxInt(i64), 1, 1));
    try std.testing.expect(!timingOk(0, 30, 1) and !timingOk(-1, 30, 1) and !timingOk(10, 0, 1) and !timingOk(10, 30, 0));
}

test "video bytes: data URLs within the limits; URLs only with --vision-urls" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    var b: Budget = .{ .deadline = .{ .nanoseconds = 0 } };
    try std.testing.expectEqualStrings("abc", try bytesOf(&cx, null, "data:video/mp4;base64,YWJj", &b));
    try std.testing.expectEqual(@as(usize, 3), b.used);
    try std.testing.expectError(error.Refused, bytesOf(&cx, null, "https://example.com/a.mp4", &b));
    try std.testing.expectEqualStrings(
        "video URLs are off on this server; send the video as a data URL, or start the server with --vision-urls",
        cx.message,
    );
    try std.testing.expectError(error.Refused, bytesOf(&cx, null, "http://example.com/a.mp4", &b));
    try std.testing.expectEqualStrings("videos require data URLs or public HTTPS URLs", cx.message);
    b.used = max_total_bytes;
    try std.testing.expectError(error.Refused, bytesOf(&cx, null, "data:video/mp4;base64,YWJj", &b));
    try std.testing.expectEqualStrings("video request exceeds the total byte or time limit", cx.message);
}

/// A frame group's time as the processor writes it: Python's f"{t:.1f} seconds" (one decimal, an exact tie to even).
pub fn seconds(buf: []u8, t: f64) ![]const u8 {
    // t * 10 exactly from the double's bits, rounded once, ties to even (no 128-bit floats: no compiler-rt is linked)
    const bits: u64 = @bitCast(@abs(t));
    const biased: i32 = @intCast(bits >> 52);
    const m: u64 = (bits & ((@as(u64, 1) << 52) - 1)) | (if (biased == 0) 0 else @as(u64, 1) << 52);
    const e: i32 = (if (biased == 0) 1 else biased) - 1075;
    const x = m * 10; // under 2^57
    var r: u64 = 0;
    if (e >= 0) {
        r = x << @intCast(@min(e, 6)); // times past 2^56 seconds are not times
    } else if (e > -64) {
        const s: u6 = @intCast(-e);
        const q = x >> s;
        const rem = x & ((@as(u64, 1) << s) - 1);
        const half = @as(u64, 1) << (s - 1);
        r = q + @intFromBool(rem > half or (rem == half and q & 1 == 1));
    }
    return std.fmt.bufPrint(buf, "{d}.{d} seconds", .{ r / 10, r % 10 });
}

test "group times as Python's f\"{t:.1f} seconds\"" {
    var buf: [32]u8 = undefined;
    try std.testing.expectEqualStrings("0.2 seconds", try seconds(&buf, 0.25));
    try std.testing.expectEqualStrings("0.8 seconds", try seconds(&buf, 0.75));
    try std.testing.expectEqualStrings("149.3 seconds", try seconds(&buf, 149.3));
    // the double's exact value decides, as Python's: 0.15 is below a half, 1.25 an exact tie
    const cases = [_]struct { f64, []const u8 }{
        .{ 0.05, "0.1" },
        .{ 0.15, "0.1" },
        .{ 0.35, "0.3" },
        .{ 0.45, "0.5" },
        .{ 1.25, "1.2" },
        .{ 0.95, "0.9" },
        .{ 9.95, "9.9" },
        .{ 99.95, "100.0" },
        .{ 0.0, "0.0" },
        .{ 3599.95, "3599.9" },
    };
    for (cases) |c| {
        var want: [32]u8 = undefined;
        try std.testing.expectEqualStrings(
            try std.fmt.bufPrint(&want, "{s} seconds", .{c[1]}),
            try seconds(&buf, c[0]),
        );
    }
}

fn noPrepare(_: *anyopaque, _: std.mem.Allocator, _: []const u8, _: u32) anyerror!api.PreparedImage {
    return error.Unused;
}

fn noVideo(_: *anyopaque, _: std.mem.Allocator, _: api.VideoSource, _: u32, _: u32) anyerror!api.PreparedVideo {
    return error.Unused;
}

test "the groups replace the template's markers around a video token only when the offer says so" {
    var offer: api.VideoOffer = .{ .prepare = noVideo, .video_token = 8, .group_open = 6, .group_close = 7, .video_tokens = 64, .max_videos = 1, .max_frames = 256, .groups_replace_markers = true };
    // the markers around the video token go; a picture's markers and markers standing alone stay
    const ids = [_]u32{ 6, 8, 7, 6, 9, 7, 7, 6 };
    const want = [_]bool{ true, false, true, false, false, false, false, false };
    for (want, 0..) |w, i| try std.testing.expectEqual(w, replacedMarker(offer, &ids, i));
    offer.groups_replace_markers = false; // the default: every other host keeps the template's markers
    for (0..ids.len) |i| try std.testing.expect(!replacedMarker(offer, &ids, i));
}

test "a request's videos are limited by the engine's offer, not by a constant" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    var dummy: u8 = 0;
    const offer: api.VideoOffer = .{ .prepare = noVideo, .video_token = 8, .group_open = 6, .group_close = 7, .video_tokens = 64, .max_videos = 1, .max_frames = 256 };
    const v: api.Vision = .{ .ctx = &dummy, .prepare = noPrepare, .image_token = 9, .image_tokens = 64, .max_images = 4, .video = offer };
    const two = switch (try json.parseText(a,
        \\[{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,YQ=="}},
        \\  {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,YQ=="}}]}]
    )) {
        .ok => |m| m,
        .err => return error.TestUnexpectedResult,
    };
    try std.testing.expectError(error.Refused, images.expand(v, null, images.MarkText.text(), &cx, two, &[_]u32{ 8, 8 }, 0));
    try std.testing.expectEqualStrings("a request supports at most 1 videos", cx.message);
}

test "a template that writes no image placeholder is named as the cause, a miscount keeps its counts" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var dummy: u8 = 0;
    const v: api.Vision = .{ .ctx = &dummy, .prepare = noPrepare, .image_token = 9, .image_tokens = 64, .max_images = 4 };
    const two = switch (try json.parseText(a,
        \\[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}},
        \\  {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}}, {"type": "text", "text": "x"}]}]
    )) {
        .ok => |m| m,
        .err => return error.TestUnexpectedResult,
    };
    var cx: Cx = .{ .a = a };
    try std.testing.expectError(error.Refused, images.expand(v, null, images.MarkText.text(), &cx, two, &[_]u32{ 1, 2 }, 0));
    try std.testing.expectEqualStrings("the chat template wrote no image placeholder for 2 image parts; a template that turns media parts into text has no image path: serve with --chat-template naming one that writes the image token", cx.message);
    cx = .{ .a = a };
    try std.testing.expectError(error.Refused, images.expand(v, null, images.MarkText.text(), &cx, two, &[_]u32{ 1, 9 }, 0));
    try std.testing.expectEqualStrings("the chat template wrote 1 image placeholders for 2 image parts", cx.message);
}
