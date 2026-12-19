//! Image input (--vision): image_url parts to the engine's tower input, the prompt's placeholders to image tokens.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const messages_mod = @import("messages.zig");
const model_text = @import("model_text.zig");
const media_fetch = @import("media_fetch.zig");
const videos = @import("videos.zig");
const image_key = @import("image_key.zig");
const image_pieces = @import("image_pieces.zig");
const Value = json.Value;
const Cx = errors.Cx;

/// images.py's limits: an image's and a request's encoded bytes, and the visual tokens of a low-detail image.
pub const max_image_bytes = 10 << 20;
pub const max_request_bytes = 20 << 20;
pub const max_request_pixels: u64 = 32 << 20;
const low_detail_tokens = 256;

/// A request's encoded image bytes: each image's and all of them together; the defaults are chat's.
pub const ByteLimits = struct {
    each: usize = max_image_bytes,
    total: usize = max_request_bytes,

    /// Chat's own limits, whose refusals keep images.py's words; a route with its own limits gets refusals naming them.
    pub fn isChat(l: ByteLimits) bool {
        return l.each == max_image_bytes and l.total == max_request_bytes;
    }
};

/// Encoded byte and decoded pixel ceilings for image admission on one request.
pub const ImageLimits = struct {
    bytes: ByteLimits = .{},
    picture: @import("core").picture.Limits = .{},
    side_set: bool = false,
    pixels_set: bool = false,
    request_pixels: u64 = max_request_pixels,

    pub fn scopedLimits(l: ImageLimits) @import("sys").picture_limits.Limits {
        return @import("vision_limits_cli.zig").scopedImageLimits(l);
    }
    pub fn resolvedFor(l: ImageLimits, defaults: api.PictureLimits) ImageLimits {
        return @import("vision_limits_cli.zig").resolveImageLimits(l, defaults);
    }
};
pub const dataUrlByteLen = @import("vision_limits_cli.zig").dataUrlByteLen;

pub const Expanded = struct {
    ids: []const u32,
    history_len: usize,
    images: []const api.Image,
    cache_key: []const u32, // one compact word per model row; the core also checks exact Image metadata
    frames: []const ?api.Size = &.{}, // one per image part, in part order: the size its tower input was resized to
};

/// `bytes` as refusals name it: whole MiB as "{d} MB", otherwise exact "{d} bytes".
pub fn formatBytes(a: std.mem.Allocator, bytes: usize) error{OutOfMemory}![]const u8 {
    const mb = 1 << 20;
    if (bytes % mb == 0) return std.fmt.allocPrint(a, "{d} MB", .{bytes / mb});
    return std.fmt.allocPrint(a, "{d} bytes", .{bytes});
}

const Part = struct { video: bool = false, url: []const u8, low: bool = false };

/// The image and video parts of normalized `messages`, in the order the template meets them.
fn parts(cx: *Cx, messages: Value, image_type: []const u8) errors.Refused![]const Part {
    var out: std.ArrayList(Part) = .empty;
    if (messages != .array) return out.items;
    for (messages.array) |m| {
        const content = m.get("content") orelse continue;
        if (content != .array) continue;
        for (content.array) |p| {
            const kind = p.get("type") orelse continue;
            if (kind != .string) continue;
            if (std.mem.eql(u8, kind.string, "image_url") or std.mem.eql(u8, kind.string, image_type)) {
                const iu = p.get("image_url").?;
                const detail = iu.get("detail");
                try out.append(cx.a, .{ .url = iu.get("url").?.string, .low = detail != null and std.mem.eql(u8, detail.?.string, "low") });
            } else if (std.mem.eql(u8, kind.string, "video_url")) {
                try out.append(cx.a, .{ .video = true, .url = p.get("video_url").?.get("url").?.string });
            }
        }
    }
    return out.items;
}

/// --vision-urls: how a public HTTPS image's bytes are fetched (media_fetch.zig, or a test's fixtures).
pub const Fetch = struct {
    ctx: ?*anyopaque = null,
    io: std.Io,
    get: *const fn (ctx: ?*anyopaque, a: std.mem.Allocator, io: std.Io, url: []const u8, max_bytes: usize, deadline: std.Io.Timestamp, media: []const []const u8, f: *media_fetch.Failure) media_fetch.Error![]const u8,

    /// The network, as media_fetch checks it.
    pub fn network(io: std.Io) Fetch {
        return .{ .io = io, .get = struct {
            fn get(_: ?*anyopaque, a: std.mem.Allocator, i: std.Io, url: []const u8, max_bytes: usize, deadline: std.Io.Timestamp, media: []const []const u8, f: *media_fetch.Failure) media_fetch.Error![]const u8 {
                return (try media_fetch.fetch(a, i, url, max_bytes, deadline, media, f)).data;
            }
        }.get };
    }
};

/// An image part's bytes within `limits`, `used` already taken: a data URL's, or with --vision-urls an HTTPS URL's.
pub fn sourceBytes(cx: *Cx, fetch: ?Fetch, url: []const u8, limits: ByteLimits, used: usize, deadline: std.Io.Timestamp) errors.Refused![]const u8 {
    const limit = @min(limits.each, limits.total -| used);
    if (std.ascii.startsWithIgnoreCase(url, "data:")) {
        if (limits.isChat()) { // images.py's words: the image's own cap, then the request's 20 MB
            const bytes = try dataBytes(cx, url);
            if (bytes.len > limit) return cx.refuse("the request's images exceed 20 MB encoded");
            return bytes;
        }
        return dataBytesOf(cx, url, limit, "image") catch |e| {
            // a size refusal names the limit in use
            if (e != error.Refused or !std.mem.endsWith(u8, cx.message, "the encoded byte limit")) return e;
            return cx.refuse(try std.fmt.allocPrint(cx.a, "{s} of {s}", .{ cx.message, try formatBytes(cx.a, limit) }));
        };
    }
    if (!std.mem.startsWith(u8, url, "https://")) return cx.refuse("images require data URLs or public HTTPS URLs");
    const f = fetch orelse return cx.refuse("image URLs are off on this server; send the image as a data URL, or start the server with --vision-urls");
    if (url.len > media_fetch.max_url_chars) return cx.refuse("image URL is too long");
    var failure: media_fetch.Failure = .{};
    const bytes = f.get(f.ctx, cx.a, f.io, url, limit, media_fetch.within(f.io, deadline, media_fetch.timeout_s), &media_fetch.image_media, &failure) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Media => {
            if (!limits.isChat() and std.mem.eql(u8, failure.text, "image response exceeds the encoded byte limit"))
                return cx.refuse(try std.fmt.allocPrint(cx.a, "{s} of {s}", .{ failure.text, try formatBytes(cx.a, limit) }));
            return cx.refuse(failure.text);
        },
    };
    if (bytes.len == 0) return cx.refuse("image is empty or exceeds the encoded byte limit");
    return bytes;
}

/// A data URL's bytes (base64 or percent-encoded).
pub fn dataBytes(cx: *Cx, url: []const u8) errors.Refused![]const u8 {
    return dataBytesOf(cx, url, max_image_bytes, "image");
}

/// A data URL's bytes, at most `max` of them; `noun` names the medium in the refusals.
pub fn dataBytesOf(cx: *Cx, url: []const u8, max: usize, comptime noun: []const u8) errors.Refused![]const u8 {
    if (!std.ascii.startsWithIgnoreCase(url, "data:")) return cx.refuse("invalid " ++ noun ++ " data URL");
    const comma = std.mem.indexOfScalar(u8, url, ',') orelse return cx.refuse("invalid " ++ noun ++ " data URL");
    const header = url[5..comma];
    const payload = url[comma + 1 ..];
    if (header.len > 256) return cx.refuse("invalid " ++ noun ++ " data URL");
    var it = std.mem.splitScalar(u8, header, ';');
    _ = it.next();
    const enc = it.next();
    if (it.next() != null or (enc != null and !std.ascii.eqlIgnoreCase(enc.?, "base64"))) return cx.refuse(noun ++ " data URL supports only optional base64 encoding");
    if (enc != null) {
        if (payload.len > 4 * ((max + 2) / 3)) return cx.refuse(noun ++ " data URL exceeds the encoded byte limit");
        const d = std.base64.standard.Decoder;
        const n = d.calcSizeForSlice(payload) catch return cx.refuse("invalid " ++ noun ++ " data URL encoding");
        if (n == 0 or n > max) return cx.refuse(noun ++ " is empty or exceeds the encoded byte limit");
        const out = try cx.a.alloc(u8, n);
        d.decode(out, payload) catch return cx.refuse("invalid " ++ noun ++ " data URL encoding");
        return out;
    }
    if (!@import("resource_limits").enabled() and payload.len > max * 3) return cx.refuse(noun ++ " data URL exceeds the encoded byte limit");
    var decoded: usize = 0;
    var i: usize = 0;
    while (i < payload.len) : (i += 1) {
        if (payload[i] == '%' and i + 2 < payload.len) {
            _ = std.fmt.parseInt(u8, payload[i + 1 .. i + 3], 16) catch return cx.refuse("invalid " ++ noun ++ " data URL encoding");
            i += 2;
        }
        if (decoded >= max) return cx.refuse(noun ++ " is empty or exceeds the encoded byte limit");
        decoded += 1;
    }
    if (decoded == 0) return cx.refuse(noun ++ " is empty or exceeds the encoded byte limit");
    const out = try cx.a.alloc(u8, decoded);
    var at: usize = 0;
    i = 0;
    while (i < payload.len) : (i += 1) {
        if (payload[i] == '%' and i + 2 < payload.len) {
            out[at] = std.fmt.parseInt(u8, payload[i + 1 .. i + 3], 16) catch unreachable;
            i += 2;
        } else out[at] = payload[i];
        at += 1;
    }
    return out;
}

pub const Format = enum { png, jpeg, gif, webp, bmp, tiff, other };

/// The image's format from its first bytes, before any decoder sees it.
pub fn sniff(bytes: []const u8) Format {
    if (std.mem.startsWith(u8, bytes, "\x89PNG\r\n\x1a\n")) return .png;
    if (std.mem.startsWith(u8, bytes, "\xff\xd8\xff")) return .jpeg;
    if (std.mem.startsWith(u8, bytes, "GIF87a") or std.mem.startsWith(u8, bytes, "GIF89a")) return .gif;
    if (bytes.len >= 12 and std.mem.eql(u8, bytes[0..4], "RIFF") and std.mem.eql(u8, bytes[8..12], "WEBP")) return .webp;
    if (std.mem.startsWith(u8, bytes, "BM")) return .bmp;
    if (std.mem.startsWith(u8, bytes, "II\x2a\x00") or std.mem.startsWith(u8, bytes, "MM\x00\x2a")) return .tiff;
    return .other;
}

/// Map an image preprocessor failure into a HTTP 400/500 refusal for 0-based image `i`.
pub fn refusalFor(cx: *Cx, explain: ?*const fn (anyerror) ?[]const u8, i: usize, each: usize, err: anyerror) errors.Refused {
    return refusalForLimits(cx, explain, i, .{ .bytes = .{ .each = each } }, err);
}

/// Map an image preprocessor failure into a HTTP 400/500 refusal naming the active `limits`.
pub fn refusalForLimits(cx: *Cx, explain: ?*const fn (anyerror) ?[]const u8, i: usize, limits: ImageLimits, err: anyerror) errors.Refused {
    if (explain) |words| if (words(err)) |w| return cx.refuse(try std.fmt.allocPrint(cx.a, "image {d}: {s}", .{ i + 1, w }));
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.Oversized => cx.refuse(try std.fmt.allocPrint(cx.a, "image {d} exceeds the limits: {s} encoded, {d} pixels a side, {s}", .{ i + 1, try formatBytes(cx.a, limits.bytes.each), limits.picture.side, try @import("vision_limits_cli.zig").formatPixels(cx.a, limits.picture.pixels) })),
        error.Animated => cx.refuse(try std.fmt.allocPrint(cx.a, "image {d}: animated and multipage images are unsupported; send a single frame", .{i + 1})),
        error.ImageTooSmall => cx.refuse(try std.fmt.allocPrint(cx.a, "image {d}: the visual-token budget is too small for an image", .{i + 1})),
        else => cx.refuse(try std.fmt.allocPrint(cx.a, "image {d} could not be decoded; send PNG, JPEG, WebP, GIF, BMP or TIFF", .{i + 1})),
    };
}

/// The prompt with image placeholders expanded to tokens and video ones to frame groups, its images and cache ids.
pub fn expand(vision: ?api.Vision, fetch: ?Fetch, text: model_text.Text, cx: *Cx, messages: Value, ids: []const u32, history_len: usize) errors.Refused!?Expanded {
    return expandWith(vision, fetch, text, cx, messages, ids, history_len, .{}, null);
}

/// `expand` with the request's own encoded-byte limits in place of chat's, and --vision-image-cache-mib's cache.
pub fn expandWith(vision: ?api.Vision, fetch: ?Fetch, text: model_text.Text, cx: *Cx, messages: Value, ids: []const u32, history_len: usize, limits: ByteLimits, cache: ?@import("image_cache.zig").Use) errors.Refused!?Expanded {
    return expandWithLimits(vision, fetch, text, cx, messages, ids, history_len, .{ .bytes = limits }, cache);
}

/// `expand` with explicit encoded-byte and decoded-pixel limits, plus --vision-image-cache-mib's cache.
pub fn expandWithLimits(vision: ?api.Vision, fetch: ?Fetch, text: model_text.Text, cx: *Cx, messages: Value, ids: []const u32, history_len: usize, limits: ImageLimits, cache: ?@import("image_cache.zig").Use) errors.Refused!?Expanded {
    const v = vision orelse return null;
    const ps = try parts(cx, messages, v.part_type);
    var n_images: usize = 0;
    for (ps) |p| n_images += @intFromBool(!p.video);
    const n_videos = ps.len - n_images;
    const video_token: ?u32 = if (v.video) |o| o.video_token else null;
    // the template's placeholders alone, one per part (request text cannot match a marker)
    var marks: usize = 0;
    var video_marks: usize = 0;
    for (ids) |t| {
        marks += @intFromBool(t == v.image_token);
        video_marks += @intFromBool(video_token != null and t == video_token.?);
    }
    // none at all: the template has no image path (it swaps media parts for text), a configuration problem
    if (marks == 0 and n_images > 0) return cx.fail(.server, "the chat template wrote no image placeholder for {d} image part{s}; a template that turns media parts into text has no image path: serve with --chat-template naming one that writes the image token", .{ n_images, if (n_images == 1) "" else "s" });
    if (marks != n_images) return cx.fail(.server, "the chat template wrote {d} image placeholders for {d} image parts", .{ marks, n_images });
    if (video_marks != n_videos) return cx.fail(.server, "the chat template wrote {d} video placeholders for {d} video parts", .{ video_marks, n_videos });
    if (ps.len == 0) return null;
    if (n_images > v.max_images) return cx.refuse(try std.fmt.allocPrint(cx.a, "a request may hold at most {d} images (--vision-max-images); it has {d}", .{ v.max_images, n_images }));
    if (v.video) |o| if (n_videos > o.max_videos) return cx.refuse(try std.fmt.allocPrint(cx.a, "a request supports at most {d} videos", .{o.max_videos}));
    // the tokens one image takes: --vision-image-share request splits by this request's count, fixed by the image limit
    const budget: u32 = if (n_images == 0) 0 else switch (v.image_share) {
        .request => v.image_tokens / @as(u32, @intCast(n_images)),
        .fixed => v.image_tokens / v.max_images,
    };
    if (n_images > 0 and budget < 1) return switch (v.image_share) {
        .request => cx.refuse("the image count exceeds the visual-token budget"),
        .fixed => cx.refuse(try std.fmt.allocPrint(cx.a, "image 1: the visual-token budget (--vision-image-tokens {d}) leaves no share for {d} images (--vision-max-images)", .{ v.image_tokens, v.max_images })),
    };
    const prepared = try cx.a.alloc(api.PreparedImage, n_images);
    const frames = try cx.a.alloc(?api.Size, n_images);
    const clips = try cx.a.alloc(api.PreparedVideo, n_videos);
    const effective = limits.resolvedFor(v.default_picture_limits);
    var bytes_total: usize = 0;
    var pixels_total: u64 = 0;
    // every URL's download inside one request's seconds (images.py total_timeout_seconds, videos.py's)
    const deadline: std.Io.Timestamp = if (fetch) |f| std.Io.Clock.awake.now(f.io).addDuration(.fromSeconds(media_fetch.total_s)) else .{ .nanoseconds = 0 };
    var video_budget: videos.Budget = .{ .deadline = if (fetch) |f| std.Io.Clock.awake.now(f.io).addDuration(.fromSeconds(videos.total_s)) else .{ .nanoseconds = 0 } };
    var ii: usize = 0;
    var vi: usize = 0;
    for (ps) |p| {
        if (p.video) {
            const o = v.video.?;
            clips[vi] = try videos.prepare(cx, o, v.ctx, fetch, p.url, vi, o.video_tokens / @as(u32, @intCast(n_videos)), &video_budget);
            vi += 1;
            continue;
        }
        const i = ii;
        ii += 1;
        const bytes = try sourceBytes(cx, fetch, p.url, limits.bytes, bytes_total, deadline);
        bytes_total += bytes.len;
        switch (sniff(bytes)) { // the Python frontend's formats (images.py)
            .png, .jpeg, .webp, .gif, .bmp, .tiff => {},
            .other => return cx.refuse(try std.fmt.allocPrint(cx.a, "image {d} is not PNG, JPEG, WebP, GIF, BMP or TIFF; send one of those", .{i + 1})),
        }
        if (@import("resource_limits").enabled()) {
            if (@import("ocr/size.zig").of(bytes)) |wh| {
                const pixels = @as(u64, wh[0]) * wh[1];
                if (pixels > effective.request_pixels - pixels_total) return cx.refuse(try std.fmt.allocPrint(cx.a, "the request's images exceed {s} decoded", .{try @import("vision_limits_cli.zig").formatRequestPixels(cx.a, effective.request_pixels)}));
                pixels_total += pixels;
            }
        }
        const cap = if (p.low) @min(budget, low_detail_tokens) else budget;
        const limit_scope = @import("sys").picture_limits.enter(@import("vision_limits_cli.zig").scopeOf(effective));
        defer limit_scope.deinit();
        prepared[i] = @import("image_cache.zig").prepare(cache, v, cx.a, bytes, cap) catch |e| return refusalForLimits(cx, v.explain, i, effective, e);
        if (prepared[i].tokens == 0 or prepared[i].tokens > cap) return cx.refuse("the image processor exceeded the per-image visual-token budget");
        frames[i] = prepared[i].frame;
    }
    var out_ids: std.ArrayList(u32) = .empty;
    var key: std.ArrayList(u32) = .empty;
    var imgs: std.ArrayList(api.Image) = .empty;
    var hist = history_len;
    var k: usize = 0;
    var kv: usize = 0;
    var close: ?u32 = null; // the cache word an image gives the marker right after its rows
    for (ids, 0..) |t, src| {
        const before = out_ids.items.len;
        const after = close;
        close = null;
        if (v.video) |o| if (videos.replacedMarker(o, ids, src)) { // the groups bring their own markers
            close = after;
            if (src < history_len) hist -= 1;
            continue;
        };
        if (t == v.image_token and prepared[k].pieces.len > 0) {
            try image_pieces.place(cx.a, &out_ids, &key, &imgs, t, prepared[k]);
            k += 1;
        } else if (t == v.image_token) {
            const img = prepared[k];
            k += 1;
            if (v.wrap) |w| try both(cx.a, &out_ids, &key, w[0]);
            try placeImage(cx.a, &out_ids, &key, &imgs, t, img, v.wrap != null or (src > 0 and image_key.isMarker(v, ids[src - 1])));
            if (v.wrap) |w| { // the server's own wrapper closes the image: its word carries the identity's other half
                try out_ids.append(cx.a, w[1]);
                try key.append(cx.a, image_key.close(img.hash));
            } else close = image_key.close(img.hash);
        } else if (video_token != null and t == video_token.?) {
            const o = v.video.?;
            const clip = clips[kv];
            kv += 1;
            if (o.group_separator) |sep| {
                try both(cx.a, &out_ids, &key, o.group_open);
                for (clip.groups, 0..) |g, gi| {
                    if (clip.labels.len > gi) {
                        const words = text.encodePlain(cx.a, clip.labels[gi]) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else cx.fail(.server, "the tokenizer could not encode a video group's label", .{});
                        try out_ids.appendSlice(cx.a, words);
                        try key.appendSlice(cx.a, words);
                    }
                    try placeImage(cx.a, &out_ids, &key, &imgs, o.time_first orelse v.image_token, g, false);
                    try out_ids.append(cx.a, if (gi + 1 < clip.groups.len) sep else o.group_close);
                    try key.append(cx.a, image_key.close(g.hash));
                }
            } else for (clip.groups, clip.times, 0..) |g, secs, gi| {
                if (clip.labels.len > gi) { // the family's own words before the group, its time among them
                    const words = text.encodePlain(cx.a, clip.labels[gi]) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else cx.fail(.server, "the tokenizer could not encode a video group's label", .{});
                    try out_ids.appendSlice(cx.a, words);
                    try key.appendSlice(cx.a, words);
                }
                if (clip.labels.len == 0 and o.time_first != null) try appendTime(cx, text, &out_ids, &key, secs, true);
                try out_ids.append(cx.a, o.group_open);
                try key.append(cx.a, o.group_open);
                try placeImage(cx.a, &out_ids, &key, &imgs, o.time_first orelse v.image_token, g, true);
                try out_ids.append(cx.a, o.group_close);
                try key.append(cx.a, image_key.close(g.hash));
                if (clip.labels.len > 0) continue;
                if (o.time_first == null) try appendTime(cx, text, &out_ids, &key, secs, false);
            }
        } else {
            try out_ids.append(cx.a, t);
            try key.append(cx.a, if (after != null and image_key.isMarker(v, t)) after.? else t);
        }
        if (src < history_len) hist += out_ids.items.len - before - 1;
    }
    return .{ .ids = out_ids.items, .history_len = hist, .images = imgs.items, .cache_key = key.items, .frames = frames };
}

/// A video group's time as text at the end of `ids`; Qwen's "<X.Y seconds>" when `angle`.
fn appendTime(cx: *Cx, text: model_text.Text, ids: *std.ArrayList(u32), key: *std.ArrayList(u32), secs: f64, angle: bool) errors.Refused!void {
    var buf: [64]u8 = undefined;
    var wrapped: [66]u8 = undefined;
    const words = videos.seconds(&buf, secs) catch unreachable; // a time within the hour's limit
    const shown = if (angle) std.fmt.bufPrint(&wrapped, "<{s}>", .{words}) catch unreachable else words;
    const time = text.encodePlain(cx.a, shown) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else cx.fail(.server, "the tokenizer could not encode a video group's time", .{});
    try ids.appendSlice(cx.a, time);
    try key.appendSlice(cx.a, time);
}

/// Appends a token to the prompt and its cache key alike.
pub fn both(a: std.mem.Allocator, ids: *std.ArrayList(u32), key: *std.ArrayList(u32), t: u32) !void {
    try ids.append(a, t);
    try key.append(a, t);
}

/// Appends one image's rows, its engine entry and its cache words; `named`: the word before them is its marker's.
fn placeImage(a: std.mem.Allocator, ids: *std.ArrayList(u32), key: *std.ArrayList(u32), imgs: *std.ArrayList(api.Image), token: u32, img: api.PreparedImage, named: bool) !void {
    if (named) key.items[key.items.len - 1] = image_key.open(img.hash);
    try imgs.append(a, .{ .pixels = img.pixels, .gh = img.gh, .gw = img.gw, .at = @intCast(ids.items.len), .tokens = img.tokens, .content_size = img.content_size, .hash = img.hash });
    for (0..img.tokens) |j| {
        try ids.append(a, token);
        try key.append(a, image_key.row(img.hash, j));
    }
}

test "data URLs decode; remote URLs are refused" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    try std.testing.expectEqualStrings("hi!", try dataBytes(&cx, "data:image/png;base64,aGkh"));
    try std.testing.expectEqualStrings("a b", try dataBytes(&cx, "data:text/plain,a%20b"));
    try std.testing.expectError(error.Refused, dataBytes(&cx, "data:image/png;base64,***"));
    // without --vision-urls an https URL is refused with the flag's name; other schemes always
    const never: std.Io.Timestamp = .{ .nanoseconds = 0 };
    try std.testing.expectError(error.Refused, sourceBytes(&cx, null, "https://example.com/x.png", .{}, 0, never));
    try std.testing.expectEqualStrings("image URLs are off on this server; send the image as a data URL, or start the server with --vision-urls", cx.message);
    for ([_][]const u8{ "http://example.com/x.png", "ftp://example.com/x.png", "HTTPS://example.com/x.png", "file:///etc/passwd" }) |u| {
        try std.testing.expectError(error.Refused, sourceBytes(&cx, null, u, .{}, 0, never));
        try std.testing.expectEqualStrings("images require data URLs or public HTTPS URLs", cx.message);
    }
    // chat's limits keep images.py's words: 3 bytes past the 2 left of the request's 20 MB
    try std.testing.expectError(error.Refused, sourceBytes(&cx, null, "data:,abc", .{}, max_request_bytes - 2, never));
    try std.testing.expectEqualStrings("the request's images exceed 20 MB encoded", cx.message);
    // a route with its own limits is told which limit it crossed
    try std.testing.expectError(error.Refused, sourceBytes(&cx, null, "data:,abc", .{ .each = 2, .total = 32 << 20 }, 0, never));
    try std.testing.expectEqualStrings("image is empty or exceeds the encoded byte limit of 2 bytes", cx.message);
}

fn fakePrepare(ctx: *anyopaque, a: std.mem.Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
    _ = ctx;
    _ = max_tokens;
    const tokens: u32 = @intCast(bytes.len - 3); // the test's images: a JPEG's first bytes, then one token a byte
    return .{ .pixels = try a.alloc(f32, 0), .gh = 2, .gw = 2 * tokens, .tokens = tokens, .content_size = .{ 16, 16 }, .hash = bytes[3] };
}

test "placeholders expand to each image's tokens, the history and cache key with them" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    var dummy: u8 = 0;
    const v: api.Vision = .{ .ctx = &dummy, .prepare = fakePrepare, .image_token = 9, .image_tokens = 64, .max_images = 4 };
    const text =
        \\[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,%FF%D8%FFab"}}, {"type": "text", "text": "x"}]},
        \\ {"role": "assistant", "content": "y"},
        \\ {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,%FF%D8%FFcde"}}]}]
    ;
    const msgs = switch (try json.parseText(a, text)) {
        .ok => |m| m,
        .err => return error.TestUnexpectedResult,
    };
    const ids = [_]u32{ 1, 9, 2, 3, 9, 4 };
    const x = (try expand(v, null, MarkText.text(), &cx, msgs, &ids, 4)).?;
    try std.testing.expectEqualSlices(u32, &.{ 1, 9, 9, 2, 3, 9, 9, 9, 4 }, x.ids);
    try std.testing.expectEqual(@as(usize, 5), x.history_len); // the first image is in the history, the second not
    try std.testing.expectEqual(@as(u32, 1), x.images[0].at);
    try std.testing.expectEqual(@as(u32, 5), x.images[1].at);
    try std.testing.expectEqualDeep(@as(?[2]u32, .{ 16, 16 }), x.images[0].content_size);
    try std.testing.expectEqualDeep(@as(?[2]u32, .{ 16, 16 }), x.images[1].content_size);
    try std.testing.expect(x.cache_key[1] >= 0x8000_0000 and x.cache_key[1] != x.cache_key[2]);
    try std.testing.expectEqual(@as(u32, 2), x.cache_key[3]);
    // a placeholder the images do not account for is refused
    try std.testing.expectError(error.Refused, expand(v, null, MarkText.text(), &cx, msgs, &[_]u32{ 9, 9, 9 }, 0));
    _ = messages_mod;
}

test "a picture between the template's markers keeps them when video groups replace a video's markers" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    var dummy: u8 = 0;
    const qwen: api.VideoOffer = .{ .prepare = fakeVideo, .video_token = 8, .group_open = 6, .group_close = 7, .video_tokens = 64, .max_videos = 2, .max_frames = 256, .groups_replace_markers = true };
    var v: api.Vision = .{ .ctx = &dummy, .prepare = fakePrepare, .image_token = 9, .image_tokens = 64, .max_images = 4, .video = qwen };
    const msgs = switch (try json.parseText(a,
        \\[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,%FF%D8%FFab"}}, {"type": "text", "text": "x"}]}]
    )) {
        .ok => |m| m,
        .err => return error.TestUnexpectedResult,
    };
    const on = (try expand(v, null, MarkText.text(), &cx, msgs, &[_]u32{ 1, 6, 9, 7, 2 }, 0)).?;
    v.video.?.groups_replace_markers = false;
    const off = (try expand(v, null, MarkText.text(), &cx, msgs, &[_]u32{ 1, 6, 9, 7, 2 }, 0)).?;
    try std.testing.expectEqualSlices(u32, &.{ 1, 6, 9, 9, 7, 2 }, on.ids);
    try std.testing.expectEqualSlices(u32, off.ids, on.ids);
    try std.testing.expectEqualSlices(u32, off.cache_key, on.cache_key);
}

test "a wrapped image: the server writes the wrapper around each image's rows, in the history count too" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    var dummy: u8 = 0;
    const v: api.Vision = .{ .ctx = &dummy, .prepare = fakePrepare, .image_token = 9, .wrap = .{ 7, 8 }, .image_tokens = 64, .max_images = 4 };
    const text =
        \\[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,%FF%D8%FFab"}}]},
        \\ {"role": "assistant", "content": "y"},
        \\ {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,%FF%D8%FFc"}}]}]
    ;
    const msgs = switch (try json.parseText(a, text)) {
        .ok => |m| m,
        .err => return error.TestUnexpectedResult,
    };
    const x = (try expand(v, null, MarkText.text(), &cx, msgs, &[_]u32{ 1, 9, 2, 9, 3 }, 3)).?;
    try std.testing.expectEqualSlices(u32, &.{ 1, 7, 9, 9, 8, 2, 7, 9, 8, 3 }, x.ids);
    try std.testing.expectEqual(@as(usize, 6), x.history_len); // the first image and its wrapper are history
    try std.testing.expectEqual(@as(u32, 2), x.images[0].at);
    try std.testing.expectEqual(@as(u32, 7), x.images[1].at);
    try std.testing.expectEqual(image_key.open('a'), x.cache_key[1]); // the wrapper's words carry the image's identity
    try std.testing.expectEqual(image_key.close('a'), x.cache_key[4]);
    try std.testing.expect(x.cache_key[2] >= 0x8000_0000);
}

fn noLibrary(_: *anyopaque, _: std.mem.Allocator, _: []const u8, _: u32) anyerror!api.PreparedImage {
    return error.NoJpegLibrary;
}

fn libraryWords(err: anyerror) ?[]const u8 {
    return if (err == error.NoJpegLibrary) "JPEG images need the decoder library" else null;
}

test "a prepare error the engine words is refused in the engine's words, others in the server's" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    var dummy: u8 = 0;
    const msgs = switch (try json.parseText(a,
        \\[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,%FF%D8%FFab"}}]}]
    )) {
        .ok => |m| m,
        .err => return error.TestUnexpectedResult,
    };
    const worded: api.Vision = .{ .ctx = &dummy, .prepare = noLibrary, .image_token = 9, .image_tokens = 64, .max_images = 4, .explain = libraryWords };
    try std.testing.expectError(error.Refused, expand(worded, null, MarkText.text(), &cx, msgs, &[_]u32{9}, 0));
    try std.testing.expectEqualStrings("image 1: JPEG images need the decoder library", cx.message);
    var plain = worded;
    plain.explain = null;
    try std.testing.expectError(error.Refused, expand(plain, null, MarkText.text(), &cx, msgs, &[_]u32{9}, 0));
    try std.testing.expectEqualStrings("image 1 could not be decoded; send PNG, JPEG, WebP, GIF, BMP or TIFF", cx.message);
}

test "--vision-urls: an https part's bytes come from the fetch, within what the request has left" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    var dummy: u8 = 0;
    const v: api.Vision = .{ .ctx = &dummy, .prepare = fakePrepare, .image_token = 9, .image_tokens = 64, .max_images = 4 };
    const Pages = struct {
        var limits: [4]usize = undefined;
        var n: usize = 0;
        fn get(_: ?*anyopaque, al: std.mem.Allocator, _: std.Io, url: []const u8, max_bytes: usize, _: std.Io.Timestamp, _: []const []const u8, f: *media_fetch.Failure) media_fetch.Error![]const u8 {
            limits[n] = max_bytes;
            n += 1;
            if (std.mem.eql(u8, url, "https://e.com/a.jpg")) return al.dupe(u8, "\xff\xd8\xffxyz");
            f.text = "image download returned HTTP 404";
            return error.Media;
        }
    };
    const fetch: Fetch = .{ .io = std.testing.io, .get = Pages.get };
    const text =
        \\[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,%FF%D8%FFab"}},
        \\  {"type": "image_url", "image_url": {"url": "https://e.com/a.jpg"}}]}]
    ;
    const msgs = switch (try json.parseText(a, text)) {
        .ok => |m| m,
        .err => return error.TestUnexpectedResult,
    };
    const x = (try expand(v, fetch, MarkText.text(), &cx, msgs, &[_]u32{ 1, 9, 9, 2 }, 0)).?;
    try std.testing.expectEqualSlices(u32, &.{ 1, 9, 9, 9, 9, 9, 2 }, x.ids); // 2 tokens, then the fetched image's 3
    try std.testing.expectEqual(@as(u32, 3), x.images[1].at);
    try std.testing.expectEqual(@as(usize, max_image_bytes), Pages.limits[0]); // 5 bytes used of 20 MB: 10 MB left
    // the fetch's refusal is the request's; without the fetch the URL is refused by the flag's name
    const missing = switch (try json.parseText(a, "[{\"role\": \"user\", \"content\": [{\"type\": \"image_url\", \"image_url\": {\"url\": \"https://e.com/gone.png\"}}]}]")) {
        .ok => |m| m,
        .err => return error.TestUnexpectedResult,
    };
    try std.testing.expectError(error.Refused, expand(v, fetch, MarkText.text(), &cx, missing, &[_]u32{9}, 0));
    try std.testing.expectEqualStrings("image download returned HTTP 404", cx.message);
    try std.testing.expectError(error.Refused, expand(v, null, MarkText.text(), &cx, missing, &[_]u32{9}, 0));
    try std.testing.expectEqualStrings("image URLs are off on this server; send the image as a data URL, or start the server with --vision-urls", cx.message);
}

pub const MarkText = @import("mark_text.zig").MarkText;

test {
    _ = @import("images_sniff_test.zig");
}
fn fakeVideo(ctx: *anyopaque, a: std.mem.Allocator, src: api.VideoSource, max_tokens: u32, max_frames: u32) anyerror!api.PreparedVideo {
    _ = ctx;
    _ = max_frames;
    _ = max_tokens;
    // the test's videos: one group a 10 frames, 2 tokens a group, each group 0.5 s after the last
    const n: usize = @intCast(src.frames / 10);
    const groups = try a.alloc(api.PreparedImage, n);
    const times = try a.alloc(f64, n);
    for (groups, times, 0..) |*g, *t, i| {
        g.* = .{ .pixels = try a.alloc(f32, 0), .gh = 2, .gw = 4, .tokens = 2, .hash = 100 + i };
        t.* = @as(f64, @floatFromInt(i)) * 0.5;
    }
    return .{ .groups = groups, .times = times };
}

test "video parts: counted from the request, refused past two, and the template's placeholders checked" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    var dummy: u8 = 0;
    const offer: api.VideoOffer = .{ .prepare = fakeVideo, .video_token = 8, .group_open = 6, .group_close = 7, .video_tokens = 64, .max_videos = 2, .max_frames = 256 };
    const v: api.Vision = .{ .ctx = &dummy, .prepare = fakePrepare, .image_token = 9, .image_tokens = 64, .max_images = 4, .video = offer };
    const three = switch (try json.parseText(a,
        \\[{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,YQ=="}},
        \\  {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,YQ=="}},
        \\  {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,YQ=="}}]}]
    )) {
        .ok => |m| m,
        .err => return error.TestUnexpectedResult,
    };
    try std.testing.expectError(error.Refused, expand(v, null, MarkText.text(), &cx, three, &[_]u32{ 8, 8, 8 }, 0));
    try std.testing.expectEqualStrings("a request supports at most 2 videos", cx.message);
    // a template that wrote fewer video placeholders than the request has parts is the server's fault
    try std.testing.expectError(error.Refused, expand(v, null, MarkText.text(), &cx, three, &[_]u32{8}, 0));
    try std.testing.expectEqual(errors.Kind.server, cx.kind);
}
