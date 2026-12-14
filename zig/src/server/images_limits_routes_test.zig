//! Route tests for vision image limits: System One, warm prefill, Anthropic count_tokens, PDF+image and HTTP.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const picture = @import("core").picture;
const anthropic = @import("anthropic.zig");
const chat = @import("chat.zig");
const errors = @import("errors.zig");
const http = @import("http_conn.zig");
const images = @import("images.zig");
const messages = @import("messages.zig");
const model_text = @import("model_text.zig");
const ollama = @import("ollama.zig");
const openai = @import("openai.zig");
const pdf = @import("pdf.zig");
const Server = @import("server.zig").Server;
const systemone = @import("systemone.zig");
const vision_limits_cli = @import("vision_limits_cli.zig");
const warm = @import("warm.zig");
const harness = @import("ocr/harness_test.zig");
const Cx = errors.Cx;
const t = std.testing;

fn dataUrl(a: std.mem.Allocator, mime: []const u8, bytes: []const u8) ![]const u8 {
    const b64 = try a.alloc(u8, std.base64.standard.Encoder.calcSize(bytes.len));
    _ = std.base64.standard.Encoder.encode(b64, bytes);
    return std.fmt.allocPrint(a, "data:{s};base64,{s}", .{ mime, b64 });
}

test "vision image limits: System One threads byte/pixel limits into Decision and restores picture_limits" {
    const pl = @import("sys").picture_limits;
    const Decider = struct {
        seen_each: usize = 0,
        seen_total: usize = 0,
        seen_req_px: u64 = 0,
        seen_scope: ?pl.Limits = null,
        refuse: bool = false,

        fn engine(s: *@This()) api.Engine {
            return .{ .ctx = s, .vtable = &.{ .info = info, .submit = undefined, .cancel = undefined, .status = undefined, .memory = undefined, .score = score, .decide = decide } };
        }
        fn info(_: *anyopaque) api.Info {
            return .{ .context_window = 4096, .decides = true, .pictures = true };
        }
        fn score(_: *anyopaque, _: []const u32, _: []const u32, _: []f64, _: bool) error{Failed}!f64 {
            return 0;
        }
        fn decide(ctx: *anyopaque, d: *api.Decision) error{ Failed, Refused }!void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            s.seen_each = d.max_image_bytes;
            s.seen_total = d.max_request_bytes;
            s.seen_req_px = d.max_request_pixels;
            s.seen_scope = pl.current();
            if (s.refuse) {
                d.problem = "refused in decide";
                return error.Refused;
            }
            @memset(d.logits, 0);
            d.read = d.trunk.len;
        }
    };

    const WordText = struct {
        fn text() model_text.Text {
            return .{ .ctx = undefined, .vtable = &.{ .encode = encode, .decode = decode, .token_id = tokenId, .token_string = tokenString, .vocab_size = vocabSize, .eos_ids = eos, .render = render, .template_source = empty } };
        }
        fn encode(_: *anyopaque, a: std.mem.Allocator, s: []const u8, _: bool) model_text.Error![]u32 {
            if (std.mem.eql(u8, s, "yes")) return a.dupe(u32, &.{1});
            if (std.mem.eql(u8, s, "no")) return a.dupe(u32, &.{2});
            return a.dupe(u32, &.{ 3, 4 });
        }
        fn decode(_: *anyopaque, a: std.mem.Allocator, _: []const u32) std.mem.Allocator.Error![]u8 {
            return a.dupe(u8, "");
        }
        fn tokenId(_: *anyopaque, _: []const u8) ?u32 {
            return null;
        }
        fn tokenString(_: *anyopaque, a: std.mem.Allocator, _: u32) std.mem.Allocator.Error![]u8 {
            return a.dupe(u8, "");
        }
        fn vocabSize(_: *anyopaque) u32 {
            return 32;
        }
        fn eos(_: *anyopaque) []const u32 {
            return &.{};
        }
        fn render(_: *anyopaque, a: std.mem.Allocator, _: json.Value, _: model_text.RenderOptions, _: *[]const u8) model_text.Error!model_text.Rendered {
            return .{ .text = try a.dupe(u8, "") };
        }
        fn empty(_: *anyopaque) []const u8 {
            return "";
        }
    };

    var dec: Decider = .{};
    const srv = try Server.init(t.allocator, t.io, dec.engine(), WordText.text(), .{
        .served_name = "d1",
        .model_ids = &.{"d1"},
        .enable_thinking = false,
        .use_drafts = false,
        .vision_limits = .{ .max_side = 16384, .max_pixels = 20_000_000, .max_image_bytes = 25 << 20, .side_set = true, .pixels_set = true, .image_bytes_set = true },
    }, null);
    defer srv.deinit();

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const body = (try json.parseText(a, "{\"state\":\"x\",\"images\":[\"data:image/png;base64,AA==\"],\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"i\"}}}")).ok;
    var cx: Cx = .{ .a = a };
    _ = try systemone.reply(srv, &cx, body);
    try t.expectEqual(@as(usize, 25 << 20), dec.seen_each);
    try t.expectEqual(@as(usize, 50 << 20), dec.seen_total);
    try t.expectEqual(@as(u64, 40_000_000), dec.seen_req_px);
    try t.expectEqual(pl.Limits{ .side = 16384, .pixels = 20_000_000, .side_set = true, .pixels_set = true }, dec.seen_scope.?);
    try t.expectEqual(@as(?pl.Limits, null), pl.current());

    dec.refuse = true;
    try t.expectError(error.Refused, systemone.reply(srv, &cx, body));
    try t.expectEqual(@as(?pl.Limits, null), pl.current());
}

test "vision image limits: warm background prefill honors raised server limits and submits expanded images" {
    const WarmEngine = struct {
        submitted: u32 = 0,
        images_seen: usize = 0,

        fn engine(s: *@This()) api.Engine {
            return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
        }
        fn info(ctx: *anyopaque) api.Info {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            return .{ .context_window = 4096, .warm_turns = true, .vision = .{ .ctx = s, .prepare = prepare, .image_token = '#', .image_tokens = 64, .max_images = 4 } };
        }
        fn prepare(_: *anyopaque, a: std.mem.Allocator, bytes: []const u8, _: u32) anyerror!api.PreparedImage {
            var rgb = try picture.decode(t.io, a, bytes);
            defer rgb.deinit(a);
            return .{ .pixels = try a.alloc(f32, 0), .gh = 1, .gw = 1, .tokens = 2, .hash = 11 };
        }
        fn submit(ctx: *anyopaque, id: api.Id, req: *const api.Request, sink: api.Sink) api.SubmitError!void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            s.submitted += 1;
            s.images_seen = req.images.len;
            sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .stop } });
        }
        fn cancel(_: *anyopaque, _: api.Id) void {}
        fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
            out.* = .{};
        }
        fn memory(_: *anyopaque, _: bool) ?api.Memory {
            return null;
        }
    };

    const WarmText = struct {
        const vt: model_text.Text.VTable = blk: {
            var v = harness.text().vtable.*;
            v.render = render;
            break :blk v;
        };
        fn text() model_text.Text {
            return .{ .ctx = undefined, .vtable = &vt };
        }
        fn render(_: *anyopaque, a: std.mem.Allocator, msgs: json.Value, _: model_text.RenderOptions, _: *[]const u8) model_text.Error!model_text.Rendered {
            const content = msgs.array[msgs.array.len - 1].get("content").?;
            const tail = if (content == .string) content.string else "";
            return .{ .text = try std.fmt.allocPrint(a, "a#b{s}", .{tail}) };
        }
    };

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const scan = try picture.test_png.solid(a, 4576, 3900);
    const url = try dataUrl(a, "image/png", scan);
    const msgs_text = try std.fmt.allocPrint(a, "[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{s}\"}}}}]}}]", .{url});
    const msgs = (try json.parseText(a, msgs_text)).ok;
    const reply_msg = (try json.parseText(a, "{\"role\":\"assistant\",\"content\":\"done\"}")).ok;
    const empty_obj = (try json.parseText(a, "{}")).ok;
    const input: chat.Input = .{ .messages = msgs, .fields = empty_obj };

    var eng: WarmEngine = .{};
    const srv_def = try Server.init(t.allocator, t.io, eng.engine(), WarmText.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
    defer srv_def.deinit();
    warm.reply(srv_def, input, reply_msg, null, false, null, 4, false);
    try t.expectEqual(@as(u32, 0), eng.submitted);

    const srv_hi = try Server.init(t.allocator, t.io, eng.engine(), WarmText.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .vision_limits = .{ .max_pixels = 20_000_000, .pixels_set = true } }, null);
    defer srv_hi.deinit();
    warm.reply(srv_hi, input, reply_msg, null, false, null, 4, false);
    try t.expectEqual(@as(u32, 1), eng.submitted);
    try t.expectEqual(@as(usize, 1), eng.images_seen);
}

test "vision image limits: Anthropic count_tokens stays placeholder-only while /v1/messages enforces limits" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const scan = try picture.test_png.solid(a, 4576, 3900);
    const b64 = try a.alloc(u8, std.base64.standard.Encoder.calcSize(scan.len));
    _ = std.base64.standard.Encoder.encode(b64, scan);
    const body_b64 = try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"max_tokens\":8,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image\",\"source\":{{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":\"{s}\"}}}}]}}]}}", .{b64});
    const body_url = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"source\":{\"type\":\"url\",\"url\":\"https://example.com/a.png\"}}]}]}";

    const CountEngine = struct {
        prepare_calls: u32 = 0,
        fn engine(s: *@This()) api.Engine {
            return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
        }
        fn info(ctx: *anyopaque) api.Info {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            return .{ .context_window = 4096, .vision = .{ .ctx = s, .prepare = prepare, .image_token = '#', .image_tokens = 64, .max_images = 4 } };
        }
        fn prepare(ctx: *anyopaque, al: std.mem.Allocator, bytes: []const u8, _: u32) anyerror!api.PreparedImage {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            s.prepare_calls += 1;
            var rgb = try picture.decode(t.io, al, bytes);
            defer rgb.deinit(al);
            return .{ .pixels = try al.alloc(f32, 0), .gh = 1, .gw = 1, .tokens = 5, .hash = 3 };
        }
        fn submit(_: *anyopaque, id: api.Id, _: *const api.Request, sink: api.Sink) api.SubmitError!void {
            sink.event(sink.ctx, id, &.{ .prefilled = 0 });
            sink.event(sink.ctx, id, &.{ .tokens = &.{ 'O', 'K' } });
            sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .stop } });
        }
        fn cancel(_: *anyopaque, _: api.Id) void {}
        fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
            out.* = .{};
        }
        fn memory(_: *anyopaque, _: bool) ?api.Memory {
            return null;
        }
    };
    var eng: CountEngine = .{};

    // count_tokens preserves placeholder-only counting (3 tokens for "a#b") with zero decode or fetch work
    const srv_def = try Server.init(t.allocator, t.io, eng.engine(), harness.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
    defer srv_def.deinit();
    var w_cnt: harness.Wire = .{ .a = a };
    anthropic.post(srv_def, try harness.request(a, &w_cnt, "/v1/messages/count_tokens", "application/json", body_b64), a);
    try t.expectEqual(@as(u16, 200), w_cnt.status());
    try t.expectEqual(@as(?i64, 3), (try w_cnt.parsed()).get("input_tokens").?.int64());
    var w_url: harness.Wire = .{ .a = a };
    anthropic.post(srv_def, try harness.request(a, &w_url, "/v1/messages/count_tokens", "application/json", body_url), a);
    try t.expectEqual(@as(u16, 200), w_url.status());
    try t.expectEqual(@as(?i64, 3), (try w_url.parsed()).get("input_tokens").?.int64());
    try t.expectEqual(@as(u32, 0), eng.prepare_calls);

    // /v1/messages generation enforces default and raised image limits through prepare
    var w1: harness.Wire = .{ .a = a };
    anthropic.post(srv_def, try harness.request(a, &w1, "/v1/messages", "application/json", body_b64), a);
    try t.expectEqual(@as(u16, 400), w1.status());
    try t.expectEqual(@as(u32, 1), eng.prepare_calls);

    const srv_hi = try Server.init(t.allocator, t.io, eng.engine(), harness.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .vision_limits = .{ .max_pixels = 20_000_000, .pixels_set = true } }, null);
    defer srv_hi.deinit();
    var w2: harness.Wire = .{ .a = a };
    anthropic.post(srv_hi, try harness.request(a, &w2, "/v1/messages", "application/json", body_b64), a);
    try t.expectEqual(@as(u16, 200), w2.status());
    try t.expectEqual(@as(u32, 2), eng.prepare_calls);
}

test "vision image limits: mixed PDF and direct-image accounting handles both orders and zero-alloc sizing" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // 12 MiB base64 data URL counted with zero allocation
    const raw_12m = try a.alloc(u8, 12 << 20);
    @memset(raw_12m, 0);
    const url_12m = try dataUrl(a, "image/jpeg", raw_12m);
    try t.expectEqual(@as(?usize, null), vision_limits_cli.dataUrlByteLen(url_12m, 10 << 20));
    try t.expectEqual(@as(?usize, 12 << 20), vision_limits_cli.dataUrlByteLen(url_12m, 25 << 20));

    const inner = try json.newObject(a);
    try inner.put(a, "url", .{ .string = url_12m });
    const part_12m_obj = try json.newObject(a);
    try part_12m_obj.put(a, "type", .{ .string = "image_url" });
    try part_12m_obj.put(a, "image_url", .{ .object = inner });
    const part_12m: json.Value = .{ .object = part_12m_obj };

    const raw_9m = raw_12m[0 .. 9 << 20];
    const url_9m = try dataUrl(a, "image/jpeg", raw_9m);
    const inner9 = try json.newObject(a);
    try inner9.put(a, "url", .{ .string = url_9m });
    const part_9m_obj = try json.newObject(a);
    try part_9m_obj.put(a, "type", .{ .string = "image_url" });
    try part_9m_obj.put(a, "image_url", .{ .object = inner9 });
    const part_9m: json.Value = .{ .object = part_9m_obj };

    // Order 1: PDF page first, then direct images — default 20 MB refuses, raised 50 MB accepts
    var cx: Cx = .{ .a = a };
    var b_def: pdf.Budget = .{};
    b_def.add(400 * 400, 3 << 20);
    try pdf.noteImagePart(&cx, part_9m, 4, .{}, &b_def);
    try t.expectError(error.Refused, pdf.noteImagePart(&cx, part_9m, 4, .{}, &b_def));
    try t.expectEqualStrings("the request's images exceed 20 MB encoded", cx.message);

    const raised_bytes = (vision_limits_cli.Limits{ .max_image_bytes = 25 << 20 }).byteLimits();
    var b_hi: pdf.Budget = .{};
    b_hi.add(400 * 400, 3 << 20);
    try pdf.noteImagePart(&cx, part_12m, 4, raised_bytes, &b_hi);
    try pdf.noteImagePart(&cx, part_12m, 4, raised_bytes, &b_hi);
    try t.expectEqual(@as(usize, 27 << 20), b_hi.encoded_bytes);

    // Order 2: direct images first, then PDF checkPage — respects configured 50 MB total and 10 MB PDF page cap
    var b_pre: pdf.Budget = .{};
    try pdf.noteImagePart(&cx, part_12m, 4, raised_bytes, &b_pre);
    try pdf.noteImagePart(&cx, part_12m, 4, raised_bytes, &b_pre);
    try t.expectEqual(@as(usize, 24 << 20), b_pre.encoded_bytes);
    const caps_hi = pdf.chatCapsWithBytes(4, raised_bytes.total);
    try pdf.checkPage(&cx, caps_hi, &b_pre, 400 * 400, 1 << 20);
    try t.expectError(error.Refused, pdf.checkPage(&cx, caps_hi, &b_pre, 400 * 400, (10 << 20) + 1));
    try t.expectEqualStrings("rendered PDF page exceeds the 10 MB image byte limit", cx.message);
    try t.expectError(error.Refused, pdf.checkPage(&cx, pdf.chatCaps(4), &b_pre, 400 * 400, 1));
    try t.expectEqualStrings("the request's images exceed 20 MB encoded", cx.message);

    // Malformed and non-canonical base64 images are skipped in both orders so images.zig reports invalid encoding
    for ([_][]const u8{ "data:image/png;base64,!!!!", "data:image/png;base64,    ", "data:image/png;base64,==AA", "data:image/png;base64,A=AA", "data:image/png;base64,====", "data:image/png;base64,TR==", "data:image/png;base64,TWF=" }) |bad_url| {
        const bi = try json.newObject(a);
        try bi.put(a, "url", .{ .string = bad_url });
        const bp = try json.newObject(a);
        try bp.put(a, "type", .{ .string = "image_url" });
        try bp.put(a, "image_url", .{ .object = bi });
        var b_after: pdf.Budget = .{};
        b_after.add(400 * 400, images.max_request_bytes - 1);
        try pdf.noteImagePart(&cx, .{ .object = bp }, 4, .{}, &b_after);
        try t.expectEqual(images.max_request_bytes - 1, b_after.encoded_bytes);
        var b_before: pdf.Budget = .{};
        try pdf.noteImagePart(&cx, .{ .object = bp }, 4, .{}, &b_before);
        try t.expectEqual(@as(usize, 0), b_before.encoded_bytes);
        b_before.add(400 * 400, images.max_request_bytes - 1);
        try pdf.checkPage(&cx, pdf.chatCaps(4), &b_before, 400 * 400, 1);
        try t.expectError(error.Refused, images.dataBytes(&cx, bad_url));
        try t.expectEqualStrings("invalid image data URL encoding", cx.message);
    }
    _ = messages;
}

test "vision image limits: real compressed 4576x3900 PNG end-to-end through patches processor and HTTP chat" {
    const RealEngine = struct {
        seen_tokens: u32 = 0,
        fn engine(s: *@This()) api.Engine {
            return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
        }
        fn info(ctx: *anyopaque) api.Info {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            return .{ .context_window = 4096, .vision = .{ .ctx = s, .prepare = prepare, .image_token = '#', .image_tokens = 256, .max_images = 4 } };
        }
        fn prepare(ctx: *anyopaque, al: std.mem.Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            const cfg: picture.patches.Patches = .{ .patch = 16, .temporal = 2, .merge = 2, .min_pixels = 65536, .max_pixels = 16 << 20, .rescale = 1.0 / 255.0, .mean = .{ 0.5, 0.5, 0.5 }, .std = .{ 0.5, 0.5, 0.5 } };
            const p = try picture.patches.prepare(t.io, al, bytes, cfg, max_tokens);
            s.seen_tokens = p.tokens;
            return .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .tokens = p.tokens, .hash = p.hash };
        }
        fn submit(_: *anyopaque, id: api.Id, _: *const api.Request, sink: api.Sink) api.SubmitError!void {
            sink.event(sink.ctx, id, &.{ .prefilled = 0 });
            sink.event(sink.ctx, id, &.{ .tokens = &.{ 'O', 'K' } });
            sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .stop } });
        }
        fn cancel(_: *anyopaque, _: api.Id) void {}
        fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
            out.* = .{};
        }
        fn memory(_: *anyopaque, _: bool) ?api.Memory {
            return null;
        }
    };

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const scan = try picture.test_png.solid(a, 4576, 3900);
    const url = try dataUrl(a, "image/png", scan);
    const body = try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"stream\":false,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{s}\"}}}}]}}]}}", .{url});
    var eng: RealEngine = .{};

    const srv_def = try Server.init(t.allocator, t.io, eng.engine(), harness.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
    defer srv_def.deinit();
    var w1: harness.Wire = .{ .a = a };
    const c1 = try harness.request(a, &w1, "/v1/chat/completions", "application/json", body);
    openai.post(srv_def, c1, a, true);
    try t.expectEqual(@as(u16, 400), w1.status());

    const srv_hi = try Server.init(t.allocator, t.io, eng.engine(), harness.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .vision_limits = .{ .max_pixels = 20_000_000, .pixels_set = true } }, null);
    defer srv_hi.deinit();
    var w2: harness.Wire = .{ .a = a };
    const c2 = try harness.request(a, &w2, "/v1/chat/completions", "application/json", body);
    openai.post(srv_hi, c2, a, true);
    try t.expectEqual(@as(u16, 200), w2.status());
    try t.expect(eng.seen_tokens > 0 and eng.seen_tokens <= 256);
    _ = http;
}

test "vision image limits: /api/generate and /v1/completions admit over-32 MiB image messages and keep audio-only defaults" {
    const strict_name = "TENSORFOLD_HTTP_STRICT_INPUT_LIMITS";
    const saved = if (std.c.getenv(strict_name)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        _ = if (saved) |v| @import("sys").env.setenv(strict_name, v, 1) else @import("sys").env.unsetenv(strict_name);
        if (saved) |v| t.allocator.free(v);
    }
    _ = @import("sys").env.unsetenv(strict_name);

    const StreamBody = struct {
        data: []const u8,
        pos: usize = 0,
        fn now(_: *anyopaque) i64 {
            return 0;
        }
        fn read(ctx: *anyopaque, dst: []u8, _: i32) http.IoError!usize {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            const n = @min(dst.len, s.data.len - s.pos);
            @memcpy(dst[0..n], s.data[s.pos..][0..n]);
            s.pos += n;
            return n;
        }
        fn makeConn(a: std.mem.Allocator, wire: *harness.Wire, src: *@This(), path: []const u8, cl: usize) !*http.Conn {
            const conn = try harness.request(a, wire, path, "application/json", "");
            conn.read_hooks = .{ .ctx = src, .now = now, .read = read };
            conn.headers[0].value = try std.fmt.allocPrint(a, "{d}", .{cl});
            return conn;
        }
    };
    const BigEngine = struct {
        audio: ?api.AudioOffer = null,
        vision_on: bool = true,
        prepared: u32 = 0,
        submitted: u32 = 0,
        fn engine(s: *@This()) api.Engine {
            return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
        }
        fn info(ctx: *anyopaque) api.Info {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            const vis: api.Vision = .{ .ctx = s, .prepare = prepare, .image_token = '#', .image_tokens = 64, .max_images = 4 };
            return .{ .context_window = 4096, .vision = if (s.vision_on) vis else null, .audio = s.audio };
        }
        fn prepare(ctx: *anyopaque, al: std.mem.Allocator, _: []const u8, _: u32) anyerror!api.PreparedImage {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            s.prepared += 1;
            return .{ .pixels = try al.alloc(f32, 0), .gh = 1, .gw = 1, .tokens = 1, .hash = s.prepared };
        }
        fn submit(ctx: *anyopaque, id: api.Id, _: *const api.Request, sink: api.Sink) api.SubmitError!void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            s.submitted += 1;
            sink.event(sink.ctx, id, &.{ .prefilled = 0 });
            sink.event(sink.ctx, id, &.{ .tokens = &.{ 'O', 'K' } });
            sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .stop } });
        }
        fn cancel(_: *anyopaque, _: api.Id) void {}
        fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
            out.* = .{};
        }
        fn memory(_: *anyopaque, _: bool) ?api.Memory {
            return null;
        }
    };

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = try a.alloc(u8, 25 << 20);
    @memset(raw, 'a');
    @memcpy(raw[0..3], "\xff\xd8\xff");
    const url = try dataUrl(a, "image/jpeg", raw);
    const body = try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"stream\":false,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{s}\"}}}}]}}]}}", .{url});
    try t.expect(body.len > @import("http_body.zig").limit);

    var eng: BigEngine = .{};
    const srv_def = try Server.init(t.allocator, t.io, eng.engine(), harness.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
    defer srv_def.deinit();
    var s_def1: StreamBody = .{ .data = body };
    var w_def1: harness.Wire = .{ .a = a };
    ollama.generate(srv_def, try StreamBody.makeConn(a, &w_def1, &s_def1, "/api/generate", body.len), a);
    try t.expectEqual(@as(u16, 400), w_def1.status());
    var s_def2: StreamBody = .{ .data = body };
    var w_def2: harness.Wire = .{ .a = a };
    openai.post(srv_def, try StreamBody.makeConn(a, &w_def2, &s_def2, "/v1/completions", body.len), a, false);
    try t.expectEqual(@as(u16, 400), w_def2.status());

    const srv_hi = try Server.init(t.allocator, t.io, eng.engine(), harness.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .vision_limits = .{ .max_image_bytes = 25 << 20, .image_bytes_set = true } }, null);
    defer srv_hi.deinit();
    var s_hi1: StreamBody = .{ .data = body };
    var w_hi1: harness.Wire = .{ .a = a };
    ollama.generate(srv_hi, try StreamBody.makeConn(a, &w_hi1, &s_hi1, "/api/generate", body.len), a);
    try t.expectEqual(@as(u16, 200), w_hi1.status());
    try t.expect(std.mem.indexOf(u8, w_hi1.bytes.items, "\"done\":true") != null);
    var s_hi2: StreamBody = .{ .data = body };
    var w_hi2: harness.Wire = .{ .a = a };
    openai.post(srv_hi, try StreamBody.makeConn(a, &w_hi2, &s_hi2, "/v1/completions", body.len), a, false);
    try t.expectEqual(@as(u16, 200), w_hi2.status());
    try t.expectEqual(@as(u32, 2), eng.prepared);
    try t.expectEqual(@as(u32, 2), eng.submitted);

    // Audio-only engine keeps 32 MiB on /api/generate and 160 MiB on /v1/completions even if vision_limits is raised
    var aud_vt = harness.text().vtable.*;
    aud_vt.token_id = struct {
        fn f(_: *anyopaque, s: []const u8) ?u32 {
            return if (std.mem.eql(u8, s, "<|audio|>")) 10 else null;
        }
    }.f;
    const aud_text: model_text.Text = .{ .ctx = undefined, .vtable = &aud_vt };
    var dummy: u8 = 0;
    var aud_eng: BigEngine = .{ .vision_on = false, .audio = .{ .ctx = &dummy, .prepare = undefined, .locator = "<|audio|>", .audio_tokens = 1024, .max_audios = 2 } };
    const srv_aud = try Server.init(t.allocator, t.io, aud_eng.engine(), aud_text, .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .vision_limits = .{ .max_image_bytes = 64 << 20, .image_bytes_set = true } }, null);
    defer srv_aud.deinit();
    var s_aud1: StreamBody = .{ .data = "" };
    var w_aud1: harness.Wire = .{ .a = a };
    ollama.generate(srv_aud, try StreamBody.makeConn(a, &w_aud1, &s_aud1, "/api/generate", @import("http_body.zig").limit + 1), a);
    try t.expectEqual(@as(u16, 400), w_aud1.status());
    try t.expect(std.mem.indexOf(u8, w_aud1.bytes.items, "32 MiB") != null);
    var s_aud2: StreamBody = .{ .data = "" };
    var w_aud2: harness.Wire = .{ .a = a };
    openai.post(srv_aud, try StreamBody.makeConn(a, &w_aud2, &s_aud2, "/v1/completions", @import("audio.zig").body_limit + 1), a, false);
    try t.expectEqual(@as(u16, 400), w_aud2.status());
    try t.expect(std.mem.indexOf(u8, w_aud2.bytes.items, "160 MiB") != null);
}

test "vision image limits: GLM-OCR chat explains model 16384-px output bound distinctly under raised side limit" {
    const glm_proc = @import("glm_ocr_processor");
    const RealGlm = struct {
        fn prepare(_: *anyopaque, a: std.mem.Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
            var p = try glm_proc.prepare(t.io, a, bytes, @min(max_tokens, 6144));
            defer p.deinit(a);
            return .{ .pixels = try a.alloc(f32, 0), .gh = @intCast(p.geometry.h / 14), .gw = @intCast(p.geometry.w / 14), .tokens = @intCast(p.geometry.tokens()), .hash = p.hash };
        }
        fn vision(self: *@This()) api.Vision {
            return .{
                .ctx = self,
                .prepare = prepare,
                .image_token = 9,
                .image_tokens = 6144,
                .max_images = 4,
                .explain = glm_proc.explain,
                .default_picture_limits = .{ .side = glm_proc.input_limits.side, .pixels = glm_proc.input_limits.pixels },
            };
        }
    };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var glm: RealGlm = .{};
    var cx: Cx = .{ .a = a };
    const ids = [_]u32{ 1, 9, 2 };
    const raised_side = (vision_limits_cli.Limits{ .max_side = 20000, .side_set = true }).imageLimits(null);

    const wide_png = try picture.test_png.solid(a, 17920, 112);
    const wide_url = try dataUrl(a, "image/png", wide_png);
    const wide_msgs = (try json.parseText(a, try std.fmt.allocPrint(a, "[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{s}\"}}}}]}}]", .{wide_url}))).ok;
    try t.expectError(error.Refused, images.expandWithLimits(glm.vision(), null, images.MarkText.text(), &cx, wide_msgs, &ids, 0, raised_side, null));
    try t.expectEqualStrings("image 1: image exceeds GLM-OCR's 16384-pixel model output limit", cx.message);

    const over_png = try picture.test_png.solid(a, 20001, 112);
    const over_url = try dataUrl(a, "image/png", over_png);
    const over_msgs = (try json.parseText(a, try std.fmt.allocPrint(a, "[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{s}\"}}}}]}}]", .{over_url}))).ok;
    try t.expectError(error.Refused, images.expandWithLimits(glm.vision(), null, images.MarkText.text(), &cx, over_msgs, &ids, 0, raised_side, null));
    try t.expectEqualStrings("image 1 exceeds the limits: 10 MB encoded, 20000 pixels a side, 32 megapixels", cx.message);
}
