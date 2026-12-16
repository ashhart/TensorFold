//! Server image-limit admission, dynamic refusals, cache isolation and OCR override tests (#7873).
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const picture = @import("core").picture;
const errors = @import("errors.zig");
const http_body = @import("http_body.zig");
const image_cache = @import("image_cache.zig");
const images = @import("images.zig");
const model_text = @import("model_text.zig");
const Server = @import("server.zig").Server;
const TestText = @import("stream_preflight_test.zig").TestText;
const vision_limits_cli = @import("vision_limits_cli.zig");
const Cx = errors.Cx;
const t = std.testing;

/// Builds a PNG signature + CRC-valid IHDR header declaring `width` x `height` pixels.
fn pngHeader(width: u32, height: u32) [33]u8 {
    var buf = [_]u8{
        0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n',
        0,    0,   0,   13,  'I',  'H',  'D',  'R',
        0,    0,   0,   0,   0,    0,    0,    0,
        8,    2,   0,   0,   0,    0,    0,    0,
        0,
    };
    std.mem.writeInt(u32, buf[16..20], width, .big);
    std.mem.writeInt(u32, buf[20..24], height, .big);
    std.mem.writeInt(u32, buf[29..33], std.hash.Crc32.hash(buf[12..29]), .big);
    return buf;
}

fn pngDataUrl(a: std.mem.Allocator, width: u32, height: u32) ![]const u8 {
    const raw = pngHeader(width, height);
    var encoded: [std.base64.standard.Encoder.calcSize(33)]u8 = undefined;
    _ = std.base64.standard.Encoder.encode(&encoded, &raw);
    return std.fmt.allocPrint(a, "data:image/png;base64,{s}", .{encoded});
}

fn imageMessages(a: std.mem.Allocator, urls: []const []const u8) !json.Value {
    var buf: std.ArrayList(u8) = .empty;
    try buf.appendSlice(a, "[{\"role\":\"user\",\"content\":[");
    for (urls, 0..) |url, i| {
        if (i > 0) try buf.append(a, ',');
        try buf.appendSlice(a, "{\"type\":\"image_url\",\"image_url\":{\"url\":\"");
        try buf.appendSlice(a, url);
        try buf.appendSlice(a, "\"}}");
    }
    try buf.appendSlice(a, "]}]");
    return switch (try json.parseText(a, buf.items)) {
        .ok => |v| v,
        .err => error.TestUnexpectedResult,
    };
}

const FitsCounter = struct {
    calls: u32 = 0,
    use_decode: bool = false,

    fn prepare(ctx: *anyopaque, a: std.mem.Allocator, bytes: []const u8, _: u32) anyerror!api.PreparedImage {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        self.calls += 1;
        if (self.use_decode) {
            var rgb = try picture.decode(t.io, a, bytes);
            rgb.deinit(a);
        } else if (@import("ocr/size.zig").of(bytes)) |wh| {
            try picture.effectiveLimits().fits(wh[0], wh[1]);
        }
        return .{ .pixels = try a.alloc(f32, 0), .gh = 1, .gw = 1, .tokens = 1, .hash = self.calls };
    }

    fn vision(self: *@This()) api.Vision {
        return .{ .ctx = self, .prepare = prepare, .image_token = 9, .image_tokens = 64, .max_images = 4 };
    }
};

const StrictEnv = struct {
    saved: ?[:0]u8,
    fn set(val: ?[:0]const u8) !StrictEnv {
        const name = "TENSORFOLD_HTTP_STRICT_INPUT_LIMITS";
        const prev = if (std.c.getenv(name)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
        _ = if (val) |v| @import("sys").env.setenv(name, v, 1) else @import("sys").env.unsetenv(name);
        return .{ .saved = prev };
    }
    fn deinit(s: StrictEnv) void {
        const name = "TENSORFOLD_HTTP_STRICT_INPUT_LIMITS";
        _ = if (s.saved) |v| @import("sys").env.setenv(name, v, 1) else @import("sys").env.unsetenv(name);
        if (s.saved) |v| t.allocator.free(v);
    }
};

const DummyEngine = struct {
    vision: ?api.Vision = null,
    audio: ?api.AudioOffer = null,
    pictures: bool = false,

    fn engine(s: *@This()) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = undefined, .cancel = undefined, .status = undefined, .memory = undefined } };
    }

    fn info(ctx: *anyopaque) api.Info {
        const s: *@This() = @ptrCast(@alignCast(ctx));
        return .{ .context_window = 4096, .vision = s.vision, .audio = s.audio, .pictures = s.pictures };
    }
};

test "a marker the text spells stays text: only the template's markers are image tokens (#511)" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const conversation =
        \\[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,ab"}}, {"type": "text", "text": "what is <|image|>?"}]},
        \\ {"role": "tool", "content": "source: x = '<|image|>'"}]
    ;
    const msgs = switch (try json.parseText(a, conversation)) {
        .ok => |m| m,
        .err => return error.TestUnexpectedResult,
    };
    var rendered: std.ArrayList(u8) = .empty;
    try rendered.appendSlice(a, "<|image|>");
    try rendered.appendSlice(a, msgs.array[0].get("content").?.array[1].get("text").?.string);
    try rendered.appendSlice(a, msgs.array[1].get("content").?.string);
    const prompt_text = model_text.Rendered{ .text = rendered.items, .spans = &.{.{ 9, rendered.items.len }} };
    var problem: []const u8 = "";
    const ids = try prompt_text.encode(images.MarkText.text(), a, &problem);
    var marks: usize = 0;
    for (ids) |tok| marks += @intFromBool(tok == 9);
    try t.expectEqual(@as(usize, 1), marks);
    try t.expectEqualSlices(u32, try images.MarkText.encode(undefined, a, "<|image|>what is ", false), ids[0..9]);
    try t.expectEqual(@as(u32, '<' + 100), ids[9]);
    const plain_text = "no markers here";
    try t.expectEqualSlices(u32, try images.MarkText.encode(undefined, a, plain_text, false), try (model_text.Rendered{ .text = plain_text, .spans = &.{.{ 0, plain_text.len }} }).encode(images.MarkText.text(), a, &problem));
}

test "vision image limits: #7873 4576x3900 repro refuses at default and succeeds when pixels are raised" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const url = try pngDataUrl(a, 4576, 3900);
    const msgs = try imageMessages(a, &.{url});
    const ids = [_]u32{ 1, 9, 2 };
    var cx: Cx = .{ .a = a };

    var real_dec: FitsCounter = .{ .use_decode = true };
    try t.expectError(error.Refused, images.expandWithLimits(real_dec.vision(), null, images.MarkText.text(), &cx, msgs, &ids, 0, .{}, null));
    try t.expectEqualStrings("image 1 exceeds the limits: 10 MB encoded, 8192 pixels a side, 16 megapixels", cx.message);

    var checker: FitsCounter = .{};
    try t.expectError(error.Refused, images.expandWithLimits(checker.vision(), null, images.MarkText.text(), &cx, msgs, &ids, 0, .{}, null));
    try t.expectEqualStrings("image 1 exceeds the limits: 10 MB encoded, 8192 pixels a side, 16 megapixels", cx.message);

    const raised_dec = (vision_limits_cli.Limits{ .max_pixels = 20_000_000 }).imageLimits(null);
    const x1 = (try images.expandWithLimits(checker.vision(), null, images.MarkText.text(), &cx, msgs, &ids, 0, raised_dec, null)).?;
    try t.expectEqual(@as(usize, 1), x1.images.len);

    const raised_mip = (vision_limits_cli.Limits{ .max_pixels = 32 << 20 }).imageLimits(null);
    const x2 = (try images.expandWithLimits(checker.vision(), null, images.MarkText.text(), &cx, msgs, &ids, 0, raised_mip, null)).?;
    try t.expectEqual(@as(usize, 1), x2.images.len);
}

test "vision image limits: dynamic refusal messages report the effective side, pixel and byte ceilings" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    const url = try pngDataUrl(a, 5000, 5000);
    const msgs = try imageMessages(a, &.{url});
    const ids = [_]u32{ 1, 9, 2 };
    var checker: FitsCounter = .{};

    const custom_dec = (vision_limits_cli.Limits{ .max_side = 4096, .max_pixels = 20_000_000, .max_image_bytes = 25 << 20 }).imageLimits(null);
    try t.expectError(error.Refused, images.expandWithLimits(checker.vision(), null, images.MarkText.text(), &cx, msgs, &ids, 0, custom_dec, null));
    try t.expectEqualStrings("image 1 exceeds the limits: 25 MB encoded, 4096 pixels a side, 20000000 pixels", cx.message);

    const big_mip = try pngDataUrl(a, 8000, 5000);
    const mip_msgs = try imageMessages(a, &.{big_mip});
    const custom_mip = (vision_limits_cli.Limits{ .max_side = 16384, .max_pixels = 32 << 20, .max_image_bytes = 15 << 20 }).imageLimits(null);
    try t.expectError(error.Refused, images.expandWithLimits(checker.vision(), null, images.MarkText.text(), &cx, mip_msgs, &ids, 0, custom_mip, null));
    try t.expectEqualStrings("image 1 exceeds the limits: 15 MB encoded, 16384 pixels a side, 32 megapixels", cx.message);

    const over_512 = try a.alloc(u8, 600);
    @memset(over_512, 'a');
    @memcpy(over_512[0..3], "\xff\xd8\xff");
    const enc = try a.alloc(u8, std.base64.standard.Encoder.calcSize(over_512.len));
    _ = std.base64.standard.Encoder.encode(enc, over_512);
    const small_url = try std.fmt.allocPrint(a, "data:image/jpeg;base64,{s}", .{enc});
    const small_msgs = try imageMessages(a, &.{small_url});
    const small_lim = (vision_limits_cli.Limits{ .max_image_bytes = 512 }).imageLimits(null);
    try t.expectError(error.Refused, images.expandWithLimits(checker.vision(), null, images.MarkText.text(), &cx, small_msgs, &ids, 0, small_lim, null));
    try t.expectEqualStrings("image data URL exceeds the encoded byte limit of 512 bytes", cx.message);
}

test "vision image limits: raised encoded bytes auto-scale request total and HTTP body limit" {
    const strict_env = try StrictEnv.set(null);
    defer strict_env.deinit();

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    const raw = try a.alloc(u8, 11 << 20);
    @memset(raw, 'a');
    @memcpy(raw[0..3], "\xff\xd8\xff");
    const enc = try a.alloc(u8, std.base64.standard.Encoder.calcSize(raw.len));
    _ = std.base64.standard.Encoder.encode(enc, raw);
    const url = try std.fmt.allocPrint(a, "data:image/jpeg;base64,{s}", .{enc});
    var checker: FitsCounter = .{};

    const one = try imageMessages(a, &.{url});
    try t.expectError(error.Refused, images.expandWithLimits(checker.vision(), null, images.MarkText.text(), &cx, one, &[_]u32{ 1, 9, 2 }, 0, .{}, null));
    try t.expectEqualStrings("image data URL exceeds the encoded byte limit", cx.message);

    const raised = (vision_limits_cli.Limits{ .max_image_bytes = 12 << 20 }).imageLimits(null);
    try t.expectEqual(@as(usize, 12 << 20), raised.bytes.each);
    try t.expectEqual(@as(usize, 24 << 20), raised.bytes.total);
    _ = (try images.expandWithLimits(checker.vision(), null, images.MarkText.text(), &cx, one, &[_]u32{ 1, 9, 2 }, 0, raised, null)).?;

    const two = try imageMessages(a, &.{ url, url });
    const x2 = (try images.expandWithLimits(checker.vision(), null, images.MarkText.text(), &cx, two, &[_]u32{ 1, 9, 9, 2 }, 0, raised, null)).?;
    try t.expectEqual(@as(usize, 2), x2.images.len);

    const three = try imageMessages(a, &.{ url, url, url });
    try t.expectError(error.Refused, images.expandWithLimits(checker.vision(), null, images.MarkText.text(), &cx, three, &[_]u32{ 1, 9, 9, 9, 2 }, 0, raised, null));
    try t.expectEqualStrings("image data URL exceeds the encoded byte limit of 2 MB", cx.message);

    var text: TestText = .{};
    var eng_plain: DummyEngine = .{};
    const srv_plain = try Server.init(t.allocator, t.io, eng_plain.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .vision_limits = .{ .max_image_bytes = 25 << 20 } }, null);
    defer srv_plain.deinit();
    try t.expectEqual(http_body.limit, srv_plain.requestBodyLimit(http_body.limit));

    var vis_vtable = text.text().vtable.*;
    vis_vtable.added = struct {
        fn f(_: *anyopaque, id: u32) bool {
            return id == 9;
        }
    }.f;
    const vis_text: model_text.Text = .{ .ctx = text.text().ctx, .vtable = &vis_vtable };

    var eng_vis: DummyEngine = .{ .vision = checker.vision() };
    const srv_def = try Server.init(t.allocator, t.io, eng_vis.engine(), vis_text, .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
    defer srv_def.deinit();
    try t.expectEqual(http_body.limit, srv_def.requestBodyLimit(http_body.limit));

    const srv_big = try Server.init(t.allocator, t.io, eng_vis.engine(), vis_text, .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .vision_limits = .{ .max_image_bytes = 25 << 20 } }, null);
    defer srv_big.deinit();
    try t.expect(srv_big.requestBodyLimit(http_body.limit) > http_body.limit);
}

test "HTTP limits: strict per-request pixel ceiling keeps 32 MiPixels default and scales when raised" {
    const strict_env = try StrictEnv.set("1");
    defer strict_env.deinit();

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    var checker: FitsCounter = .{};

    const u16m = try pngDataUrl(a, 8192, 2048);
    const m3_def = try imageMessages(a, &.{ u16m, u16m, u16m });
    const x2 = (try images.expandWithLimits(checker.vision(), null, images.MarkText.text(), &cx, try imageMessages(a, &.{ u16m, u16m }), &[_]u32{ 9, 9 }, 0, .{}, null)).?;
    try t.expectEqual(@as(usize, 2), x2.images.len);
    try t.expectError(error.Refused, images.expandWithLimits(checker.vision(), null, images.MarkText.text(), &cx, m3_def, &[_]u32{ 9, 9, 9 }, 0, .{}, null));
    try t.expectEqualStrings("the request's images exceed 32 MiPixels decoded", cx.message);

    const a4 = try pngDataUrl(a, 4960, 7016);
    const lim_40m = (vision_limits_cli.Limits{ .max_pixels = 40_000_000 }).imageLimits(null);
    const x_a4 = (try images.expandWithLimits(checker.vision(), null, images.MarkText.text(), &cx, try imageMessages(a, &.{ a4, a4 }), &[_]u32{ 9, 9 }, 0, lim_40m, null)).?;
    try t.expectEqual(@as(usize, 2), x_a4.images.len);
    try t.expectError(error.Refused, images.expandWithLimits(checker.vision(), null, images.MarkText.text(), &cx, try imageMessages(a, &.{ a4, a4, a4 }), &[_]u32{ 9, 9, 9 }, 0, lim_40m, null));
    try t.expectEqualStrings("the request's images exceed 80000000 pixels decoded", cx.message);

    const u32m = try pngDataUrl(a, 8192, 4096);
    const lim_32mip = (vision_limits_cli.Limits{ .max_pixels = 32 << 20 }).imageLimits(null);
    try t.expectError(error.Refused, images.expandWithLimits(checker.vision(), null, images.MarkText.text(), &cx, try imageMessages(a, &.{ u32m, u32m, u32m }), &[_]u32{ 9, 9, 9 }, 0, lim_32mip, null));
    try t.expectEqualStrings("the request's images exceed 64 MiPixels decoded", cx.message);
}

test "prepared-image cache: entries cached under looser limits never bypass tighter picture limits" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cache = try image_cache.Cache.create(t.allocator, t.io, 1 << 20);
    defer cache.destroy();
    const use: image_cache.Use = .{ .cache = cache, .model = "/m/a" };

    const url = try pngDataUrl(a, 4576, 3900);
    const msgs = try imageMessages(a, &.{url});
    const ids = [_]u32{ 1, 9, 2 };
    var cx: Cx = .{ .a = a };
    var checker: FitsCounter = .{};

    const loose = (vision_limits_cli.Limits{ .max_pixels = 20_000_000 }).imageLimits(null);
    _ = (try images.expandWithLimits(checker.vision(), null, images.MarkText.text(), &cx, msgs, &ids, 0, loose, use)).?;
    try t.expectEqual(@as(u32, 1), checker.calls);

    try t.expectError(error.Refused, images.expandWithLimits(checker.vision(), null, images.MarkText.text(), &cx, msgs, &ids, 0, .{}, use));
    try t.expectEqual(@as(u32, 2), checker.calls);
    try t.expectEqualStrings("image 1 exceeds the limits: 10 MB encoded, 8192 pixels a side, 16 megapixels", cx.message);

    _ = (try images.expandWithLimits(checker.vision(), null, images.MarkText.text(), &cx, msgs, &ids, 0, loose, use)).?;
    try t.expectEqual(@as(u32, 2), checker.calls);
}

test "prepared-image cache: unscoped, implicit default and explicit default with identical numbers stay distinct" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cache = try image_cache.Cache.create(t.allocator, t.io, 1 << 20);
    defer cache.destroy();
    const pl = @import("sys").picture_limits;
    var checker: FitsCounter = .{};
    const bytes = pngHeader(64, 64);

    try t.expectEqual(@as(?pl.Limits, null), pl.current());
    _ = try cache.prepare(checker.vision(), a, "/m/glm", &bytes, 64);
    try t.expectEqual(@as(u32, 1), checker.calls);
    _ = try cache.prepare(checker.vision(), a, "/m/glm", &bytes, 64);
    try t.expectEqual(@as(u32, 1), checker.calls);

    {
        const imp = pl.enter(.{ .side = 8192, .pixels = 16 << 20, .side_set = false, .pixels_set = false });
        defer imp.deinit();
        _ = try cache.prepare(checker.vision(), a, "/m/glm", &bytes, 64);
        try t.expectEqual(@as(u32, 2), checker.calls);
        _ = try cache.prepare(checker.vision(), a, "/m/glm", &bytes, 64);
        try t.expectEqual(@as(u32, 2), checker.calls);
    }
    {
        const exp_px = pl.enter(.{ .side = 8192, .pixels = 16 << 20, .side_set = false, .pixels_set = true });
        defer exp_px.deinit();
        _ = try cache.prepare(checker.vision(), a, "/m/glm", &bytes, 64);
        try t.expectEqual(@as(u32, 3), checker.calls);
    }
    {
        const exp_both = pl.enter(.{ .side = 8192, .pixels = 16 << 20, .side_set = true, .pixels_set = true });
        defer exp_both.deinit();
        _ = try cache.prepare(checker.vision(), a, "/m/glm", &bytes, 64);
        try t.expectEqual(@as(u32, 4), checker.calls);
    }
    try t.expectEqual(@as(usize, 4), cache.entries.items.len);
}

test "vision image limits: GLM-OCR chat resolves family 32 MiP default across unset, side-only, explicit and raised" {
    const strict_env = try StrictEnv.set(null);
    defer strict_env.deinit();
    const GlmOffer = struct {
        calls: u32 = 0,
        fn prepare(ctx: *anyopaque, a: std.mem.Allocator, bytes: []const u8, _: u32) anyerror!api.PreparedImage {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.calls += 1;
            const lim = picture.effectiveLimitsWithDefaults(.{ .pixels = 32 << 20 });
            if (@import("ocr/size.zig").of(bytes)) |wh| try lim.fits(wh[0], wh[1]);
            return .{ .pixels = try a.alloc(f32, 0), .gh = 1, .gw = 1, .tokens = 1, .hash = self.calls };
        }
        fn vision(self: *@This()) api.Vision {
            return .{ .ctx = self, .prepare = prepare, .image_token = 9, .image_tokens = 64, .max_images = 4, .default_picture_limits = .{ .pixels = 32 << 20 } };
        }
    };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cache = try image_cache.Cache.create(t.allocator, t.io, 1 << 20);
    defer cache.destroy();
    const use: image_cache.Use = .{ .cache = cache, .model = "/m/glm" };
    var glm: GlmOffer = .{};
    var cx: Cx = .{ .a = a };
    const ids = [_]u32{ 1, 9, 2 };

    const m_scan = try imageMessages(a, &.{try pngDataUrl(a, 4576, 3900)});
    const m_a4 = try imageMessages(a, &.{try pngDataUrl(a, 4960, 7016)});
    const m_huge = try imageMessages(a, &.{try pngDataUrl(a, 7000, 7000)});

    // Unset: 4576x3900 fits 32 MiP and caches; 4960x7016 refuses reporting 32 megapixels
    _ = (try images.expandWithLimits(glm.vision(), null, images.MarkText.text(), &cx, m_scan, &ids, 0, .{}, use)).?;
    try t.expectEqual(@as(u32, 1), glm.calls);
    try t.expectError(error.Refused, images.expandWithLimits(glm.vision(), null, images.MarkText.text(), &cx, m_a4, &ids, 0, .{}, use));
    try t.expectEqualStrings("image 1 exceeds the limits: 10 MB encoded, 8192 pixels a side, 32 megapixels", cx.message);

    // Side-only --vision-max-side 4096: refusal reports 4096 pixels a side, 32 megapixels
    const side_only = (vision_limits_cli.Limits{ .max_side = 4096, .side_set = true }).imageLimits(null);
    try t.expectError(error.Refused, images.expandWithLimits(glm.vision(), null, images.MarkText.text(), &cx, m_scan, &ids, 0, side_only, use));
    try t.expectEqualStrings("image 1 exceeds the limits: 10 MB encoded, 4096 pixels a side, 32 megapixels", cx.message);

    // Explicit --vision-max-pixels 16777216: misses unset 32 MiP cache entry and refuses reporting 16 megapixels
    const exp_16m = (vision_limits_cli.Limits{ .max_pixels = 16 << 20, .pixels_set = true }).imageLimits(null);
    try t.expectError(error.Refused, images.expandWithLimits(glm.vision(), null, images.MarkText.text(), &cx, m_scan, &ids, 0, exp_16m, use));
    try t.expectEqualStrings("image 1 exceeds the limits: 10 MB encoded, 8192 pixels a side, 16 megapixels", cx.message);

    // Raised --vision-max-pixels 40000000: admits 4960x7016 and refuses 7000x7000 reporting 40000000 pixels
    const hi_40m = (vision_limits_cli.Limits{ .max_pixels = 40_000_000, .pixels_set = true }).imageLimits(null);
    _ = (try images.expandWithLimits(glm.vision(), null, images.MarkText.text(), &cx, m_a4, &ids, 0, hi_40m, use)).?;
    try t.expectError(error.Refused, images.expandWithLimits(glm.vision(), null, images.MarkText.text(), &cx, m_huge, &ids, 0, hi_40m, use));
    try t.expectEqualStrings("image 1 exceeds the limits: 10 MB encoded, 8192 pixels a side, 40000000 pixels", cx.message);
}

test "HTTP limits: strict GLM-OCR multi-image aggregate keeps 32 MiP default until --vision-max-pixels is set" {
    const strict_env = try StrictEnv.set("1");
    defer strict_env.deinit();

    const GlmOffer = struct {
        fn prepare(_: *anyopaque, a: std.mem.Allocator, bytes: []const u8, _: u32) anyerror!api.PreparedImage {
            const lim = picture.effectiveLimitsWithDefaults(.{ .pixels = 32 << 20 });
            if (@import("ocr/size.zig").of(bytes)) |wh| try lim.fits(wh[0], wh[1]);
            return .{ .pixels = try a.alloc(f32, 0), .gh = 1, .gw = 1, .tokens = 1, .hash = 1 };
        }
        fn vision(self: *@This()) api.Vision {
            return .{ .ctx = self, .prepare = prepare, .image_token = 9, .image_tokens = 64, .max_images = 4, .default_picture_limits = .{ .pixels = 32 << 20 } };
        }
    };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var glm: GlmOffer = .{};
    var cx: Cx = .{ .a = a };
    const u_scan = try pngDataUrl(a, 4576, 3900);
    const u_16m = try pngDataUrl(a, 8192, 2048);
    const u_a4 = try pngDataUrl(a, 4960, 7016);
    const m2_scan = try imageMessages(a, &.{ u_scan, u_scan });

    // Unset and side-only keep the 32 MiP strict request total (refusing 2 x 17.8 MP = 35.7 MP)
    _ = (try images.expandWithLimits(glm.vision(), null, images.MarkText.text(), &cx, try imageMessages(a, &.{u_scan}), &[_]u32{9}, 0, .{}, null)).?;
    try t.expectError(error.Refused, images.expandWithLimits(glm.vision(), null, images.MarkText.text(), &cx, m2_scan, &[_]u32{ 9, 9 }, 0, .{}, null));
    try t.expectEqualStrings("the request's images exceed 32 MiPixels decoded", cx.message);
    const side_only = (vision_limits_cli.Limits{ .max_side = 16384, .side_set = true }).imageLimits(null);
    try t.expectError(error.Refused, images.expandWithLimits(glm.vision(), null, images.MarkText.text(), &cx, m2_scan, &[_]u32{ 9, 9 }, 0, side_only, null));
    try t.expectEqualStrings("the request's images exceed 32 MiPixels decoded", cx.message);

    // Explicit 16777216 keeps 32 MiP total; raised 40000000 scales to 80,000,000 total (admitting 2 x 34.8 MP)
    const exp_16m = (vision_limits_cli.Limits{ .max_pixels = 16 << 20, .pixels_set = true }).imageLimits(null);
    _ = (try images.expandWithLimits(glm.vision(), null, images.MarkText.text(), &cx, try imageMessages(a, &.{ u_16m, u_16m }), &[_]u32{ 9, 9 }, 0, exp_16m, null)).?;
    try t.expectError(error.Refused, images.expandWithLimits(glm.vision(), null, images.MarkText.text(), &cx, try imageMessages(a, &.{ u_16m, u_16m, u_16m }), &[_]u32{ 9, 9, 9 }, 0, exp_16m, null));
    try t.expectEqualStrings("the request's images exceed 32 MiPixels decoded", cx.message);
    const hi_40m = (vision_limits_cli.Limits{ .max_pixels = 40_000_000, .pixels_set = true }).imageLimits(null);
    const x2 = (try images.expandWithLimits(glm.vision(), null, images.MarkText.text(), &cx, try imageMessages(a, &.{ u_a4, u_a4 }), &[_]u32{ 9, 9 }, 0, hi_40m, null)).?;
    try t.expectEqual(@as(usize, 2), x2.images.len);
    try t.expectError(error.Refused, images.expandWithLimits(glm.vision(), null, images.MarkText.text(), &cx, try imageMessages(a, &.{ u_a4, u_a4, u_a4 }), &[_]u32{ 9, 9, 9 }, 0, hi_40m, null));
    try t.expectEqualStrings("the request's images exceed 80000000 pixels decoded", cx.message);
}

test "vision image limits: OCR byte override stays intact while server decoded limits apply" {
    var text: TestText = .{};
    var eng: DummyEngine = .{};
    const srv = try Server.init(t.allocator, t.io, eng.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
        .vision_limits = .{ .max_side = 16384, .max_pixels = 40_000_000, .max_image_bytes = 2 << 20 },
    }, null);
    defer srv.deinit();

    const chat_lim = srv.imageLimits(null);
    try t.expectEqual(@as(usize, 2 << 20), chat_lim.bytes.each);
    try t.expectEqual(@as(usize, 20 << 20), chat_lim.bytes.total);
    try t.expectEqual(@as(u64, 16384), chat_lim.picture.side);
    try t.expectEqual(@as(u64, 40_000_000), chat_lim.picture.pixels);
    try t.expectEqual(@as(u64, 80_000_000), chat_lim.request_pixels);

    const ocr_lim = srv.imageLimits(.{ .each = http_body.limit, .total = http_body.limit });
    try t.expectEqual(http_body.limit, ocr_lim.bytes.each);
    try t.expectEqual(http_body.limit, ocr_lim.bytes.total);
    try t.expectEqual(@as(u64, 16384), ocr_lim.picture.side);
    try t.expectEqual(@as(u64, 40_000_000), ocr_lim.picture.pixels);
    try t.expectEqual(@as(u64, 80_000_000), ocr_lim.request_pixels);
}

test "HTTP limits: strict JSON rejects over-1 MiB inline strings while strict URL fetch admits raised images" {
    const strict_env = try StrictEnv.set("1");
    defer strict_env.deinit();

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const big_str = try a.alloc(u8, (1 << 20) + 16);
    @memset(big_str, 'a');
    const json_doc = try std.fmt.allocPrint(a, "{{\"s\":\"{s}\"}}", .{big_str});
    try t.expect((try json.parseText(a, json_doc)) == .err);

    const media_fetch = @import("media_fetch.zig");
    const Stub = struct {
        size: usize,
        fn get(ctx: ?*anyopaque, al: std.mem.Allocator, _: std.Io, _: []const u8, max_bytes: usize, _: std.Io.Timestamp, _: []const []const u8, f: *media_fetch.Failure) media_fetch.Error![]const u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            if (self.size > max_bytes) {
                f.text = "image response exceeds the encoded byte limit";
                return error.Media;
            }
            const out = try al.alloc(u8, self.size);
            @memset(out, 'x');
            @memcpy(out[0..3], "\xff\xd8\xff");
            return out;
        }
    };
    var stub: Stub = .{ .size = 11 << 20 };
    const fetch: images.Fetch = .{ .ctx = &stub, .io = t.io, .get = Stub.get };
    const msgs = try imageMessages(a, &.{"https://example.com/big.jpg"});
    var cx: Cx = .{ .a = a };
    var checker: FitsCounter = .{};

    // default strict URL fetch keeps legacy refusal wording
    try t.expectError(error.Refused, images.expandWithLimits(checker.vision(), fetch, images.MarkText.text(), &cx, msgs, &[_]u32{9}, 0, .{}, null));
    try t.expectEqualStrings("image response exceeds the encoded byte limit", cx.message);

    // custom tighter URL fetch reports exact non-integral byte allowance
    const odd_lim = (vision_limits_cli.Limits{ .max_image_bytes = (1 << 20) + 1 }).imageLimits(null);
    try t.expectError(error.Refused, images.expandWithLimits(checker.vision(), fetch, images.MarkText.text(), &cx, msgs, &[_]u32{9}, 0, odd_lim, null));
    try t.expectEqualStrings("image response exceeds the encoded byte limit of 1048577 bytes", cx.message);

    // raised byte limit allows 11 MiB image over HTTPS under strict mode
    const raised = (vision_limits_cli.Limits{ .max_image_bytes = 12 << 20 }).imageLimits(null);
    const expanded = (try images.expandWithLimits(checker.vision(), fetch, images.MarkText.text(), &cx, msgs, &[_]u32{9}, 0, raised, null)).?;
    try t.expectEqual(@as(usize, 1), expanded.images.len);
}

test "vision image limits: non-integral bytes format exact, scope restores on failure, and audio/pictures ceilings hold" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try t.expectEqualStrings("10 MB", try images.formatBytes(a, 10 << 20));
    try t.expectEqualStrings("1048577 bytes", try images.formatBytes(a, (1 << 20) + 1));

    var conn = try @import("http_conn.zig").Conn.init(t.allocator, 0, "fixture");
    defer conn.deinit();
    var hdrs = [_]@import("http_conn.zig").Header{.{ .name = "Content-Length", .value = "2000000" }};
    conn.headers = &hdrs;
    const odd_body = try http_body.read(&conn, a, (1 << 20) + 1);
    try t.expectEqualStrings("request body exceeds the 1048577 bytes limit", odd_body.refused);

    // scope restoration after failing prepare callback (both unscoped and nested outer scope)
    const pl = @import("sys").picture_limits;
    try t.expectEqual(@as(?pl.Limits, null), pl.current());
    const msgs = try imageMessages(a, &.{try pngDataUrl(a, 5000, 5000)});
    var cx: Cx = .{ .a = a };
    var checker: FitsCounter = .{};
    try t.expectError(error.Refused, images.expandWithLimits(checker.vision(), null, images.MarkText.text(), &cx, msgs, &[_]u32{9}, 0, .{}, null));
    try t.expectEqual(@as(?pl.Limits, null), pl.current());
    {
        const outer = pl.enter(.{ .side = 4096, .pixels = 1_000_000, .side_set = true, .pixels_set = true });
        defer outer.deinit();
        try t.expectError(error.Refused, images.expandWithLimits(checker.vision(), null, images.MarkText.text(), &cx, msgs, &[_]u32{9}, 0, .{}, null));
        try t.expectEqual(pl.Limits{ .side = 4096, .pixels = 1_000_000, .side_set = true, .pixels_set = true }, pl.current().?);
    }
    try t.expectEqual(@as(?pl.Limits, null), pl.current());

    // audio-only, mixed audio+vision, and .pictures (LFM2) body ceilings
    const audio = @import("audio.zig");
    var text: TestText = .{};
    var vt = text.text().vtable.*;
    vt.added = struct {
        fn f(_: *anyopaque, id: u32) bool {
            return id == 9;
        }
    }.f;
    vt.token_id = struct {
        fn f(_: *anyopaque, s: []const u8) ?u32 {
            return if (std.mem.eql(u8, s, "<|audio|>")) 10 else null;
        }
    }.f;
    const media_text: model_text.Text = .{ .ctx = text.text().ctx, .vtable = &vt };
    var dummy: u8 = 0;
    const audio_offer: api.AudioOffer = .{ .ctx = &dummy, .prepare = undefined, .locator = "<|audio|>", .audio_tokens = 1024, .max_audios = 2 };

    var eng_aud: DummyEngine = .{ .audio = audio_offer };
    const srv_aud = try Server.init(t.allocator, t.io, eng_aud.engine(), media_text, .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .vision_limits = .{ .max_image_bytes = 64 << 20 } }, null);
    defer srv_aud.deinit();
    try t.expectEqual(http_body.limit, srv_aud.requestBodyLimit(http_body.limit));
    try t.expectEqual(audio.body_limit, srv_aud.requestBodyLimit(audio.bodyLimit(srv_aud.info)));

    var eng_mix: DummyEngine = .{ .vision = checker.vision(), .audio = audio_offer };
    const srv_mix = try Server.init(t.allocator, t.io, eng_mix.engine(), media_text, .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .vision_limits = .{ .max_image_bytes = 25 << 20 } }, null);
    defer srv_mix.deinit();
    try t.expect(srv_mix.requestBodyLimit(http_body.limit) > http_body.limit and srv_mix.requestBodyLimit(http_body.limit) < audio.body_limit);
    try t.expectEqual(audio.body_limit, srv_mix.requestBodyLimit(audio.bodyLimit(srv_mix.info)));

    const srv_mix_max = try Server.init(t.allocator, t.io, eng_mix.engine(), media_text, .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .vision_limits = .{ .max_image_bytes = 64 << 20 } }, null);
    defer srv_mix_max.deinit();
    try t.expect(srv_mix_max.requestBodyLimit(audio.bodyLimit(srv_mix_max.info)) > audio.body_limit);

    var eng_pic: DummyEngine = .{ .pictures = true };
    const srv_pic = try Server.init(t.allocator, t.io, eng_pic.engine(), media_text, .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .vision_limits = .{ .max_image_bytes = 25 << 20 } }, null);
    defer srv_pic.deinit();
    try t.expectEqual(http_body.limit, srv_pic.requestBodyLimit(http_body.limit));
    try t.expect(srv_pic.picturesBodyLimit(http_body.limit) > http_body.limit);
    try t.expectEqual(http_body.limit, srv_mix.picturesBodyLimit(http_body.limit));
    try t.expectEqual(http_body.limit, srv_aud.picturesBodyLimit(http_body.limit));
}
