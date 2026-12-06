//! Embedding input forms flatten into bounded sequences without inventing a model's tokenizer or task prefixes.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const images = @import("images.zig");
const videos = @import("videos.zig");
const media_fetch = @import("media_fetch.zig");
const Text = @import("model_text.zig").Text;
const Cx = errors.Cx;
const Value = json.Value;
pub const Format = enum { float, base64 };

pub const Parsed = struct {
    tokens: []const u32,
    ends: []const u32,
    items: []const api.EmbeddingItem = &.{},
    count: usize = 0,
    prompt_tokens: usize = 0,
    full_dimensions: u32,
    dimensions: u32,
    format: Format,
};

pub fn parse(cx: *Cx, text: Text, cap: api.EmbeddingInfo, context: u32, body: Value) errors.Refused!Parsed {
    return parseWithMedia(cx, text, cap, context, body, null, null);
}

pub const MediaLimits = struct {
    max_images: u32 = 4,
    images: images.ByteLimits = .{},
};

pub fn parseWithMedia(
    cx: *Cx,
    text: Text,
    cap: api.EmbeddingInfo,
    context: u32,
    body: Value,
    media: ?api.EmbeddingMedia,
    fetch: ?images.Fetch,
) errors.Refused!Parsed {
    return parseWithMediaLimits(cx, text, cap, context, body, media, fetch, .{});
}

pub fn parseWithMediaLimits(
    cx: *Cx,
    text: Text,
    cap: api.EmbeddingInfo,
    context: u32,
    body: Value,
    media: ?api.EmbeddingMedia,
    fetch: ?images.Fetch,
    media_limits: MediaLimits,
) errors.Refused!Parsed {
    if (body != .object) return cx.refuse("request body must be an object");
    for ([_][]const u8{ "images", "image_url", "audio", "input_audio", "video", "video_url" }) |key|
        if (body.field(key) != null) return cx.refuse(if (cap.multimodal)
            "multimodal embedding inputs belong inside input"
        else
            "embedding inputs support text only");
    var format: Format = .float;
    if (body.field("encoding_format")) |value| {
        if (value != .string) return cx.refuse("encoding_format must be float or base64");
        format = std.meta.stringToEnum(Format, value.string) orelse
            return cx.refuse("encoding_format must be float or base64");
    }
    var requested: ?u32 = null;
    if (body.field("dimensions")) |value| {
        if (value != .int) return cx.refuse("dimensions must be a positive integer");
        requested = std.fmt.parseInt(u32, value.int, 10) catch
            return cx.refuse("dimensions must be a positive integer");
        if (requested.? == 0) return cx.refuse("dimensions must be a positive integer");
    }
    const dimensions = cap.dimension(requested) catch |err| return cx.refuse(if (err == error.MrlNotDeclared)
        "this model does not declare MRL dimensions"
    else
        "dimensions is not supported by this model");
    const input = body.get("input") orelse return cx.refuse("input is required");
    if (input == .object or (input == .array and hasObjectItem(input.array))) {
        if (!cap.multimodal) return cx.refuse("embedding inputs support text only");
        const m = media orelse return cx.fail(.server, "multimodal embedding engine exposes no media helper", .{});
        const list = if (input == .object) (&input)[0..1] else input.array;
        return parseMultimodal(cx, text, cap, context, list, m, fetch, media_limits, dimensions, format);
    }
    var tokens: std.ArrayList(u32) = .empty;
    errdefer tokens.deinit(cx.a);
    var ends: std.ArrayList(u32) = .empty;
    errdefer ends.deinit(cx.a);
    if (input == .string) {
        try sequence(cx, text, cap, context, input, &tokens, &ends);
    } else if (input == .array and input.array.len > 0) {
        const first = input.array[0];
        if (first == .int) {
            try sequence(cx, text, cap, context, input, &tokens, &ends);
        } else if (first == .string or first == .array) {
            if (input.array.len > cap.max_inputs) return cx.refuse("too many embedding inputs");
            for (input.array, 0..) |item, i| {
                if (@as(std.meta.Tag(Value), item) != @as(std.meta.Tag(Value), first))
                    return cx.refuse("embedding input forms cannot be mixed");
                if (item == .string and blank(item.string))
                    return cx.fail(.request, "embedding input at index {d} must not be empty or whitespace only", .{i});
                try sequence(cx, text, cap, context, item, &tokens, &ends);
            }
        } else return cx.refuse("input must contain strings or token IDs");
    } else return cx.refuse("input must be nonempty text, token IDs, or a batch of either");
    const ids = try tokens.toOwnedSlice(cx.a);
    errdefer cx.a.free(ids);
    const out_ends = try ends.toOwnedSlice(cx.a);
    return .{
        .tokens = ids,
        .ends = out_ends,
        .count = out_ends.len,
        .prompt_tokens = ids.len,
        .full_dimensions = cap.dimensions,
        .dimensions = dimensions,
        .format = format,
    };
}

fn hasObjectItem(items: []const Value) bool {
    for (items) |item| if (item == .object) return true;
    return false;
}

fn parseMultimodal(
    cx: *Cx,
    text: Text,
    cap: api.EmbeddingInfo,
    context: u32,
    raw_items: []const Value,
    media: api.EmbeddingMedia,
    fetch: ?images.Fetch,
    media_limits: MediaLimits,
    dimensions: u32,
    format: Format,
) errors.Refused!Parsed {
    if (raw_items.len == 0) return cx.refuse("input must not be empty");
    if (raw_items.len > cap.max_inputs) return cx.refuse("too many embedding inputs");
    var tokens: std.ArrayList(u32) = .empty;
    errdefer tokens.deinit(cx.a);
    var items = try cx.a.alloc(api.EmbeddingItem, raw_items.len);
    var prompt_tokens: usize = 0;
    var img_used: usize = 0;
    var img_idx: usize = 0;
    var vid_idx: usize = 0;
    const deadline: std.Io.Timestamp = if (fetch) |f|
        std.Io.Clock.awake.now(f.io).addDuration(.fromSeconds(media_fetch.total_s))
    else
        .{ .nanoseconds = 0 };
    var vid_budget: videos.Budget = .{
        .deadline = if (fetch) |f|
            std.Io.Clock.awake.now(f.io).addDuration(.fromSeconds(videos.total_s))
        else
            .{ .nanoseconds = 0 },
    };
    const limits: images.ByteLimits = media_limits.images;
    for (raw_items, 0..) |entry, i| {
        items[i] = try parseMultimodalItem(
            cx,
            text,
            cap,
            context,
            entry,
            i,
            media,
            fetch,
            media_limits.max_images,
            limits,
            &img_used,
            deadline,
            &vid_budget,
            &img_idx,
            &vid_idx,
            &tokens,
            &prompt_tokens,
        );
    }
    const ids = try tokens.toOwnedSlice(cx.a);
    return .{
        .tokens = ids,
        .ends = &.{},
        .items = items,
        .count = items.len,
        .prompt_tokens = prompt_tokens,
        .full_dimensions = cap.dimensions,
        .dimensions = dimensions,
        .format = format,
    };
}

fn parseMultimodalItem(
    cx: *Cx,
    text: Text,
    cap: api.EmbeddingInfo,
    context: u32,
    raw: Value,
    i: usize,
    media: api.EmbeddingMedia,
    fetch: ?images.Fetch,
    max_images: u32,
    limits: images.ByteLimits,
    img_used: *usize,
    deadline: std.Io.Timestamp,
    vid_budget: *videos.Budget,
    img_idx: *usize,
    vid_idx: *usize,
    tokens: *std.ArrayList(u32),
    prompt_tokens: *usize,
) errors.Refused!api.EmbeddingItem {
    if (raw == .string) {
        if (blank(raw.string))
            return cx.fail(.request, "embedding input at index {d} must not be empty or whitespace only", .{i});
        return encodeTextSpan(cx, text, cap, context, raw.string, tokens, prompt_tokens);
    }
    if (raw != .object) return cx.refuse("each multimodal embedding input must be a string or object");
    const part = blk: {
        if (raw.get("content")) |c| {
            if (c != .array or c.array.len != 1 or c.array[0] != .object)
                return cx.refuse("each embedding input must contain a single text, image_url, or video_url item");
            break :blk c.array[0];
        }
        break :blk raw;
    };
    const kind = part.get("type") orelse return cx.refuse("multimodal embedding item requires type");
    if (kind != .string) return cx.refuse("multimodal embedding item type must be a string");
    if (std.mem.eql(u8, kind.string, "text")) {
        const s = part.get("text") orelse return cx.refuse("text embedding item requires text");
        if (s != .string or blank(s.string))
            return cx.fail(.request, "embedding input at index {d} must not be empty or whitespace only", .{i});
        return encodeTextSpan(cx, text, cap, context, s.string, tokens, prompt_tokens);
    }
    if (std.mem.eql(u8, kind.string, "image_url") or std.mem.eql(u8, kind.string, "image")) {
        if (img_idx.* >= max_images) {
            return cx.refuse(try std.fmt.allocPrint(cx.a, "a request may hold at most {d} images (--vision-max-images)", .{max_images}));
        }
        const url = try extractMediaUrl(cx, part, kind.string, "image");
        const idx = img_idx.*;
        img_idx.* += 1;
        const bytes = try images.sourceBytes(cx, fetch, url, limits, img_used.*, deadline);
        img_used.* += bytes.len;
        switch (images.sniff(bytes)) {
            .png, .jpeg, .webp => {},
            .gif, .other => return cx.refuse(try std.fmt.allocPrint(
                cx.a,
                "image {d} is not PNG, JPEG or WebP; send one of those",
                .{idx + 1},
            )),
        }
        const img = media.prepare_image(media.ctx, cx.a, bytes) catch |e|
            return images.refusalFor(cx, media.explain, idx, limits.each, e);
        prompt_tokens.* += img.tokens;
        return .{ .image = .{ .pixels = img.pixels, .gh = img.gh, .gw = img.gw } };
    }
    if (std.mem.eql(u8, kind.string, "video_url") or std.mem.eql(u8, kind.string, "video")) {
        if (vid_idx.* >= videos.max_videos)
            return cx.refuse(try std.fmt.allocPrint(cx.a, "a request supports at most {d} videos", .{videos.max_videos}));
        const url = try extractMediaUrl(cx, part, kind.string, "video");
        const idx = vid_idx.*;
        vid_idx.* += 1;
        const vid = try videos.prepareEmbedding(cx, media, fetch, url, idx, vid_budget);
        prompt_tokens.* += vid.tokens;
        return .{ .video = .{ .pixels = vid.pixels, .frames = vid.frames, .gh = vid.gh, .gw = vid.gw } };
    }
    return cx.refuse("unsupported multimodal embedding item type");
}

fn encodeTextSpan(
    cx: *Cx,
    text: Text,
    cap: api.EmbeddingInfo,
    context: u32,
    s: []const u8,
    tokens: *std.ArrayList(u32),
    prompt_tokens: *usize,
) errors.Refused!api.EmbeddingItem {
    const start = tokens.items.len;
    const ids = text.encode(cx.a, s, true) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.Template => cx.refuse("the tokenizer cannot encode this embedding input"),
    };
    defer cx.a.free(ids);
    try fits(cx, context, ids.len);
    for (ids) |id| try token(cx, cap, id, tokens);
    const end = tokens.items.len;
    if (end == start) return cx.refuse("embedding input must contain tokens");
    prompt_tokens.* += end - start;
    return .{ .text = .{ .start = @intCast(start), .end = @intCast(end) } };
}

fn extractMediaUrl(cx: *Cx, part: Value, key: []const u8, comptime noun: []const u8) errors.Refused![]const u8 {
    const field = part.get(key) orelse part.get(noun ++ "_url") orelse
        return cx.refuse(noun ++ " embedding item requires " ++ noun ++ "_url");
    if (field == .string) return field.string;
    if (field == .object) {
        const u = field.get("url") orelse return cx.refuse(noun ++ "_url must contain url");
        if (u == .string) return u.string;
    }
    return cx.refuse(noun ++ "_url must be a URL string or object with url");
}

fn sequence(cx: *Cx, text: Text, cap: api.EmbeddingInfo, context: u32, input: Value, tokens: *std.ArrayList(u32), ends: *std.ArrayList(u32)) errors.Refused!void {
    if (ends.items.len >= cap.max_inputs) return cx.refuse("too many embedding inputs");
    const at = tokens.items.len;
    if (input == .string) {
        if (blank(input.string)) return cx.refuse("embedding text must not be empty or whitespace only");
        const ids = text.encode(cx.a, input.string, true) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.Template => cx.refuse("the tokenizer cannot encode this embedding input"),
        };
        defer cx.a.free(ids);
        try fits(cx, context, ids.len);
        for (ids) |id| try token(cx, cap, id, tokens);
    } else if (input == .array) {
        try fits(cx, context, input.array.len);
        for (input.array) |item| {
            if (item != .int) return cx.refuse("token IDs must be integers");
            const id = std.fmt.parseInt(u32, item.int, 10) catch return cx.refuse("token ID is outside the vocabulary");
            try token(cx, cap, id, tokens);
        }
    } else return cx.refuse("each embedding input must be text or token IDs");
    const count = tokens.items.len - at;
    if (count == 0) return cx.refuse("embedding input must contain tokens");
    try ends.append(cx.a, @intCast(tokens.items.len));
}

/// One input longer than the context is refused as such, before the batch's own limit.
fn fits(cx: *Cx, context: u32, count: usize) errors.Refused!void {
    if (context > 0 and count > context) return cx.fail(.context_length, "the input ({d} tokens) is longer than the model's context length ({d} tokens)", .{ count, context });
}

/// Empty or whitespace only, by Python's str.isspace (as SGLang strips): nothing to embed; invalid UTF-8 is not blank.
fn blank(s: []const u8) bool {
    const view = std.unicode.Utf8View.init(s) catch return false;
    var it = view.iterator();
    while (it.nextCodepoint()) |c| if (!space(c)) return false;
    return true;
}

fn space(c: u21) bool {
    return switch (c) {
        0x09...0x0d, 0x1c...0x20, 0xa0, 0x1680, 0x2000...0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000, 0x85 => true,
        else => false,
    };
}

fn token(cx: *Cx, cap: api.EmbeddingInfo, id: u32, tokens: *std.ArrayList(u32)) errors.Refused!void {
    if (id >= cap.vocabulary) return cx.refuse("token ID is outside the vocabulary");
    // the input's own length was checked before: here only the whole batch can pass the admitted tokens
    if (tokens.items.len >= cap.max_batch_tokens) return cx.fail(.request, "the embedding batch exceeds the admitted {d} tokens", .{cap.max_batch_tokens});
    try tokens.append(cx.a, id);
}
