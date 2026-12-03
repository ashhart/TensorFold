//! Embedding wire forms, limits and MRL encoding use independent fixtures rather than an admitted model.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const request = @import("embedding_request.zig");
const response = @import("embedding_response.zig");
const errors = @import("errors.zig");
const text = @import("model_text.zig");
const t = std.testing;
const cap: api.EmbeddingInfo = .{ .dimensions = 3, .vocabulary = 256, .max_batch_tokens = 8, .max_inputs = 4, .mrl_dimensions = &.{ 1, 2 } };

pub const ByteText = struct {
    pub fn model() text.Text {
        return .{ .ctx = undefined, .vtable = &.{ .encode = encode, .decode = decode, .token_id = tokenId, .token_string = tokenString, .vocab_size = vocab, .eos_ids = eos, .render = render, .template_source = source } };
    }
    fn encode(_: *anyopaque, a: std.mem.Allocator, input: []const u8, _: bool) text.Error![]u32 {
        const ids = try a.alloc(u32, input.len);
        for (ids, input) |*id, b| id.* = b;
        return ids;
    }
    fn decode(_: *anyopaque, a: std.mem.Allocator, _: []const u32) ![]u8 {
        return a.dupe(u8, "");
    }
    fn tokenId(_: *anyopaque, _: []const u8) ?u32 {
        return null;
    }
    fn tokenString(_: *anyopaque, a: std.mem.Allocator, _: u32) ![]u8 {
        return a.dupe(u8, "");
    }
    fn vocab(_: *anyopaque) u32 {
        return 256;
    }
    fn eos(_: *anyopaque) []const u32 {
        return &.{};
    }
    fn render(_: *anyopaque, _: std.mem.Allocator, _: json.Value, _: text.RenderOptions, _: *[]const u8) text.Error!text.Rendered {
        return error.Template;
    }
    fn source(_: *anyopaque) []const u8 {
        return "";
    }
};

fn parse(cx: *errors.Cx, body: []const u8, info: api.EmbeddingInfo) !request.Parsed {
    return request.parse(cx, ByteText.model(), info, 4, (try json.parse(cx.a, body)).ok);
}

test "embeddings protocol: strings and token batches retain exact sequence boundaries and usage" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var cx: errors.Cx = .{ .a = arena.allocator() };
    for ([_][]const u8{ "{\"input\":\"abc\"}", "{\"input\":[97,98,99]}" }) |body| {
        const got = try parse(&cx, body, cap);
        try t.expectEqualSlices(u32, &.{ 97, 98, 99 }, got.tokens);
        try t.expectEqualSlices(u32, &.{3}, got.ends);
        try t.expectEqual(@as(u32, 3), got.dimensions);
    }
    for ([_][]const u8{ "{\"input\":[\"a\",\"bc\"]}", "{\"input\":[[97],[98,99]]}" }) |body| {
        const got = try parse(&cx, body, cap);
        try t.expectEqualSlices(u32, &.{ 97, 98, 99 }, got.tokens);
        try t.expectEqualSlices(u32, &.{ 1, 3 }, got.ends);
    }
}

test "embeddings protocol: invalid forms limits media and undeclared MRL refuse" {
    const bad = [_][]const u8{
        "{}",                                        "{\"input\":null}",                              "{\"input\":\"\"}",                 "{\"input\":[]}",                        "{\"input\":[[]]}",
        "{\"input\":[true]}",                        "{\"input\":[1.0]}",                             "{\"input\":[-1]}",                 "{\"input\":[256]}",                     "{\"input\":[4294967296]}",
        "{\"input\":[\"a\",1]}",                     "{\"input\":[[1],\"a\"]}",                       "{\"input\":\"abcde\"}",            "{\"input\":[[1,2,3,4],[5,6,7,8],[9]]}", "{\"input\":[\"a\",\"b\",\"c\",\"d\",\"e\"]}",
        "{\"input\":[1],\"images\":[\"x\"]}",        "{\"input\":[1],\"dimensions\":0}",              "{\"input\":[1],\"dimensions\":4}", "{\"input\":[1],\"dimensions\":true}",   "{\"input\":[1],\"dimensions\":1.0}",
        "{\"input\":[1],\"dimensions\":4294967296}", "{\"input\":[1],\"encoding_format\":\"bytes\"}",
    };
    for (bad) |body| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        var cx: errors.Cx = .{ .a = arena.allocator() };
        try t.expectError(error.Refused, parse(&cx, body, cap));
    }
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var cx: errors.Cx = .{ .a = arena.allocator() };
    var plain = cap;
    plain.mrl_dimensions = &.{};
    try t.expectError(error.Refused, parse(&cx, "{\"input\":[1],\"dimensions\":3}", plain));
}

test "embeddings protocol: float and little-endian base64 preserve MRL rows and full-width strides" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var cx: errors.Cx = .{ .a = arena.allocator() };
    var got: [2][4]f32 = undefined;
    for ([_][]const u8{ "float", "base64" }, 0..) |format, kind| {
        const body = try std.fmt.allocPrint(cx.a, "{{\"input\":[[3,4],[5,12]],\"dimensions\":2,\"encoding_format\":\"{s}\"}}", .{format});
        const parsed = try parse(&cx, body, cap);
        var vectors = [_]f32{ 3, 4, 12, 5, 12, 0 };
        const value = try response.encode(&cx, "embedding-test", parsed, &vectors);
        try t.expectEqualStrings("4", value.get("usage").?.get("prompt_tokens").?.int);
        try t.expectEqualStrings("embedding-test", value.get("model").?.string);
        for (value.get("data").?.array, 0..) |row, i| {
            const embedding = row.get("embedding").?;
            if (kind == 0) {
                for (embedding.array, 0..) |number, j| got[kind][i * 2 + j] = @floatCast(number.float);
            } else {
                const decoder = std.base64.standard.Decoder;
                var bytes: [8]u8 = undefined;
                try t.expectEqual(@as(usize, 8), try decoder.calcSizeForSlice(embedding.string));
                try decoder.decode(&bytes, embedding.string);
                for (0..2) |j| got[kind][i * 2 + j] = @bitCast(std.mem.readInt(u32, bytes[j * 4 ..][0..4], .little));
            }
        }
    }
    try t.expectEqualSlices(f32, &.{ 0.6, 0.8, 5.0 / 13.0, 12.0 / 13.0 }, &got[0]);
    try t.expectEqualSlices(u8, std.mem.asBytes(&got[0]), std.mem.asBytes(&got[1]));
    const parsed = try parse(&cx, "{\"input\":[1],\"dimensions\":2}", cap);
    var zero = [_]f32{ 0, 0, 1 };
    try t.expectError(error.Refused, response.encode(&cx, "m", parsed, &zero));
    var nan = [_]f32{ 3, 4, std.math.nan(f32) };
    try t.expectError(error.Refused, response.encode(&cx, "m", parsed, &nan));
}

test "embeddings protocol: whitespace-only text is refused with its index; an over-long input names its length" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var cx: errors.Cx = .{ .a = arena.allocator() };
    try t.expectError(error.Refused, parse(&cx, "{\"input\":\" \\t\\n\"}", cap));
    try t.expectEqualStrings("embedding text must not be empty or whitespace only", cx.message);
    try t.expectError(error.Refused, parse(&cx, "{\"input\":[\"a\",\"  \"]}", cap));
    try t.expectEqualStrings("embedding input at index 1 must not be empty or whitespace only", cx.message);
    // the context is 4 tokens here: a 5-token input names itself, not the batch
    try t.expectError(error.Refused, parse(&cx, "{\"input\":\"abcde\"}", cap));
    try t.expectEqual(errors.Kind.context_length, cx.kind);
    try t.expectEqualStrings("the input (5 tokens) is longer than the model's context length (4 tokens)", cx.message);
    try t.expectError(error.Refused, parse(&cx, "{\"input\":[1,2,3,4,5]}", cap));
    try t.expectEqual(errors.Kind.context_length, cx.kind);
    // past both the context (4) and the batch (8): the input's own length is what is refused, counted whole
    try t.expectError(error.Refused, parse(&cx, "{\"input\":\"abcdefghi\"}", cap));
    try t.expectEqualStrings("the input (9 tokens) is longer than the model's context length (4 tokens)", cx.message);
    try t.expectError(error.Refused, parse(&cx, "{\"input\":[1,2,3,4,5,6,7,8,9]}", cap));
    try t.expectEqualStrings("the input (9 tokens) is longer than the model's context length (4 tokens)", cx.message);
    // Unicode spaces are spaces, as Python's strip() takes them; a letter among them is text
    try t.expectError(error.Refused, parse(&cx, "{\"input\":\"\\u00a0\\u2003\\u3000\"}", cap));
    try t.expectError(error.Refused, parse(&cx, "{\"input\":[\"a\",\"\\u2003\"]}", cap));
    try t.expectEqualStrings("embedding input at index 1 must not be empty or whitespace only", cx.message);
    _ = try parse(&cx, "{\"input\":\"\\u00a0a\"}", cap);
    // inputs within the context that together pass the batch's 8 tokens
    try t.expectError(error.Refused, parse(&cx, "{\"input\":[\"abcd\",\"efgh\",\"i\"]}", cap));
    try t.expectEqualStrings("the embedding batch exceeds the admitted 8 tokens", cx.message);
    const full = try parse(&cx, "{\"input\":[\"abcd\",\"efgh\"]}", cap);
    try t.expectEqual(@as(usize, 8), full.tokens.len);
}

const FakeMedia = struct {
    fn prepareImage(_: *anyopaque, a: std.mem.Allocator, bytes: []const u8) anyerror!api.PreparedImage {
        return .{
            .pixels = try a.dupe(f32, &.{ 1, 2, 3, 4 }),
            .gh = 2,
            .gw = 2,
            .tokens = 1,
            .hash = bytes.len,
        };
    }

    fn media() api.EmbeddingMedia {
        return .{ .ctx = @ptrFromInt(8), .prepare_image = prepareImage, .prepare_video = null };
    }
};

test "embeddings protocol: multimodal requests accept text, image_url and mixed batches" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var cx: errors.Cx = .{ .a = arena.allocator() };
    var mm = cap;
    mm.multimodal = true;
    mm.mrl_dimensions = &.{};
    mm.max_batch_tokens = 16;
    const png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==";
    const single_img = "{\"input\":{\"type\":\"image_url\",\"image_url\":{\"url\":\"" ++ png ++ "\"}}}";
    const parsed_img = try request.parseWithMedia(&cx, ByteText.model(), mm, 4, (try json.parse(cx.a, single_img)).ok, FakeMedia.media(), null);
    try t.expectEqual(@as(usize, 0), parsed_img.tokens.len);
    try t.expectEqual(@as(usize, 1), parsed_img.items.len);
    try t.expectEqual(@as(usize, 1), parsed_img.count);
    try t.expectEqual(@as(usize, 1), parsed_img.prompt_tokens);
    try t.expect(parsed_img.items[0] == .image);
    try t.expectEqual(@as(u32, 2), parsed_img.items[0].image.gh);

    const mixed = "{\"input\":[\"hi\",{\"type\":\"image_url\",\"image_url\":{\"url\":\"" ++ png ++ "\"}},{\"type\":\"text\",\"text\":\"ok\"}]}";
    const parsed_mix = try request.parseWithMedia(&cx, ByteText.model(), mm, 4, (try json.parse(cx.a, mixed)).ok, FakeMedia.media(), null);
    try t.expectEqualSlices(u32, &.{ 'h', 'i', 'o', 'k' }, parsed_mix.tokens);
    try t.expectEqual(@as(usize, 3), parsed_mix.items.len);
    try t.expectEqual(@as(usize, 5), parsed_mix.prompt_tokens);
    try t.expect(parsed_mix.items[0] == .text and parsed_mix.items[0].text.start == 0 and parsed_mix.items[0].text.end == 2);
    try t.expect(parsed_mix.items[1] == .image);
    try t.expect(parsed_mix.items[2] == .text and parsed_mix.items[2].text.start == 2 and parsed_mix.items[2].text.end == 4);

    // Refuses image object on text-only capability and video object when prepare_video is null.
    try t.expectError(error.Refused, request.parseWithMedia(&cx, ByteText.model(), cap, 4, (try json.parse(cx.a, single_img)).ok, null, null));
    const vid = "{\"input\":{\"type\":\"video_url\",\"video_url\":{\"url\":\"data:video/mp4;base64,AAAA\"}}}";
    try t.expectError(error.Refused, request.parseWithMedia(&cx, ByteText.model(), mm, 4, (try json.parse(cx.a, vid)).ok, FakeMedia.media(), null));
    try t.expectEqualStrings("video embeddings are not supported by this model", cx.message);
}

test "embeddings protocol: media URLs enforce vision fetch limits and multimodal usage requires prompt_tokens" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var cx: errors.Cx = .{ .a = arena.allocator() };
    var mm = cap;
    mm.multimodal = true;
    mm.mrl_dimensions = &.{};
    mm.max_batch_tokens = 64;
    const png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==";

    // Plain http:// and remote https:// (without --vision-urls fetch) are refused.
    const http_img = "{\"input\":{\"type\":\"image_url\",\"image_url\":{\"url\":\"http://example.com/a.png\"}}}";
    try t.expectError(error.Refused, request.parseWithMedia(&cx, ByteText.model(), mm, 4, (try json.parse(cx.a, http_img)).ok, FakeMedia.media(), null));
    try t.expectEqualStrings("images require data URLs or public HTTPS URLs", cx.message);

    const https_img = "{\"input\":{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://example.com/a.png\"}}}";
    try t.expectError(error.Refused, request.parseWithMedia(&cx, ByteText.model(), mm, 4, (try json.parse(cx.a, https_img)).ok, FakeMedia.media(), null));
    try t.expect(std.mem.indexOf(u8, cx.message, "--vision-urls") != null);

    // Custom tight ByteLimits enforces pre-decode data: URL size cap.
    const tight: request.MediaLimits = .{ .max_images = 1, .images = .{ .each = 8, .total = 8 } };
    const single_img = "{\"input\":{\"type\":\"image_url\",\"image_url\":{\"url\":\"" ++ png ++ "\"}}}";
    try t.expectError(error.Refused, request.parseWithMediaLimits(&cx, ByteText.model(), mm, 4, (try json.parse(cx.a, single_img)).ok, FakeMedia.media(), null, tight));

    // max_images limit enforced.
    const two_imgs = "{\"input\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"" ++ png ++ "\"}},{\"type\":\"image_url\",\"image_url\":{\"url\":\"" ++ png ++ "\"}}]}";
    try t.expectError(error.Refused, request.parseWithMediaLimits(&cx, ByteText.model(), mm, 4, (try json.parse(cx.a, two_imgs)).ok, FakeMedia.media(), null, .{ .max_images = 1 }));
    try t.expectEqualStrings("a request may hold at most 1 images (--vision-max-images)", cx.message);

    // Multimodal response fails closed if prompt_tokens == 0, and reports explicit prompt_tokens when present.
    var one_item = [_]api.EmbeddingItem{.{ .image = .{ .pixels = &.{}, .gh = 2, .gw = 2 } }};
    var out_vec = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const missing_usage: request.Parsed = .{ .tokens = &.{}, .ends = &.{}, .items = &one_item, .count = 1, .prompt_tokens = 0, .full_dimensions = 4, .dimensions = 4, .format = .float };
    try t.expectError(error.Refused, response.encode(&cx, "m", missing_usage, &out_vec));
    try t.expectEqualStrings("multimodal embedding request is missing prompt_tokens", cx.message);

    const valid_usage: request.Parsed = .{ .tokens = &.{}, .ends = &.{}, .items = &one_item, .count = 1, .prompt_tokens = 3, .full_dimensions = 4, .dimensions = 4, .format = .float };
    const encoded = try response.encode(&cx, "m", valid_usage, &out_vec);
    try t.expectEqualStrings("3", encoded.object.get("usage").?.object.get("prompt_tokens").?.int);

    var two_items = [_]api.EmbeddingItem{ one_item[0], one_item[0] };
    var two_vecs = [_]f32{ 1, 0, 0, 0, 1, 0, 0, 0 };
    const two_parsed: request.Parsed = .{ .tokens = &.{}, .ends = &.{}, .items = &two_items, .count = 2, .prompt_tokens = 99, .full_dimensions = 4, .dimensions = 4, .format = .float };
    const from_engine = try response.encodeWithTokens(&cx, "m", two_parsed, &two_vecs, &.{ 5, 7 });
    try t.expectEqualStrings("12", from_engine.object.get("usage").?.object.get("prompt_tokens").?.int);
    try t.expectEqualStrings("12", from_engine.object.get("usage").?.object.get("total_tokens").?.int);

    const unset_fallback = try response.encodeWithTokens(&cx, "m", two_parsed, &two_vecs, &.{ response.unset_tokens, response.unset_tokens });
    try t.expectEqualStrings("99", unset_fallback.object.get("usage").?.object.get("prompt_tokens").?.int);

    try t.expectError(error.Refused, response.encodeWithTokens(&cx, "m", two_parsed, &two_vecs, &.{ 0, 0 }));
    try t.expectEqual(errors.Kind.server, cx.kind);
    try t.expectEqualStrings("embedding engine returned partial token usage at index 0", cx.message);

    try t.expectError(error.Refused, response.encodeWithTokens(&cx, "m", two_parsed, &two_vecs, &.{ 5, response.unset_tokens }));
    try t.expectEqual(errors.Kind.server, cx.kind);
    try t.expectEqualStrings("embedding engine returned partial token usage at index 1", cx.message);

    try t.expectError(error.Refused, response.encodeWithTokens(&cx, "m", two_parsed, &two_vecs, &.{ 5, 0 }));
    try t.expectEqual(errors.Kind.server, cx.kind);
    try t.expectEqualStrings("embedding engine returned partial token usage at index 1", cx.message);

    var empty_items = [_]api.EmbeddingItem{ one_item[0], .{ .text = .{ .start = 4, .end = 4 } } };
    const with_empty: request.Parsed = .{ .tokens = &.{}, .ends = &.{}, .items = &empty_items, .count = 2, .prompt_tokens = 99, .full_dimensions = 4, .dimensions = 4, .format = .float };
    try t.expectError(error.Refused, response.encodeWithTokens(&cx, "m", with_empty, &two_vecs, &.{ 5, 0 }));
    try t.expectEqual(errors.Kind.request, cx.kind);
    try t.expectEqualStrings("embedding input at index 1 has zero tokens", cx.message);

    try t.expectError(error.Refused, response.encodeWithTokens(&cx, "m", two_parsed, &two_vecs, &.{5}));
}
