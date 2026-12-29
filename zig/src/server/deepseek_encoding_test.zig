//! Native 1017 encoding regressions beyond the frozen prompt corpus.
const std = @import("std");
const json = @import("json");
const HfText = @import("hf_text.zig").HfText;
const f = @import("hf_eos_fixture.zig");
const t = std.testing;

fn fixture(a: std.mem.Allocator) !f.Fixture {
    var out = try f.Fixture.init(a, t.io, null);
    errdefer out.deinit();
    const bytes = try std.Io.Dir.cwd().readFileAlloc(t.io, "zig/src/families/deepseek_v41/fixtures/serve/mini_tokenizer.json", a, .limited(1 << 20));
    defer a.free(bytes);
    try out.tmp.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data = bytes });
    try out.tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"deepseek_v41\"}" });
    return out;
}

fn value(a: std.mem.Allocator, raw: []const u8) !json.Value {
    return (try json.parseText(a, raw)).ok;
}

test "DeepSeek chat: namespace metadata has the same precedence in tool listings and historical calls" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try fixture(a);
    defer tmp.deinit();
    var problem: []const u8 = "";
    const hf = try HfText.load(a, t.io, tmp.path, null, a, &problem);
    defer hf.deinit();
    const tools = try value(a,
        \\[{"type":"function","namespace":{"name":"files","description":"Files."},"function":{"name":"read","namespace":"ignored","description":"Read.","parameters":{},"strict":true}}]
    );
    const msgs = try value(a,
        \\[{"role":"user","content":"Read."},{"role":"assistant","reasoning_content":"Check.","tool_calls":[{"id":"c","type":"function","namespace":{"name":"files"},"function":{"name":"read","namespace":"ignored","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c","content":"OK"}]
    );
    const out = try hf.text().render(a, msgs, .{ .enable_thinking = true, .tools = tools }, &problem);
    try t.expect(std.mem.indexOf(u8, out.text, "\"name\": \"files::read\", \"description\": \"Files.\\nRead.\"") != null);
    try t.expect(std.mem.indexOf(u8, out.text, "invoke name=\"files::read\"") != null);
    try t.expect(std.mem.indexOf(u8, out.text, "ignored::read") == null);
    try t.expect(std.mem.indexOf(u8, out.text, "\"strict\"") == null);
    const call = msgs.array[1].get("tool_calls").?.array[0];
    try call.object.put(a, "namespace", .null);
    const inner = call.get("function").?;
    try inner.object.put(a, "namespace", .{ .string = "files" });
    try t.expectEqualStrings(out.text, (try hf.text().render(a, msgs, .{ .enable_thinking = true, .tools = tools }, &problem)).text);
    try inner.object.put(a, "name", .{ .string = "files::read" });
    try inner.object.put(a, "namespace", .{ .string = "ignored" });
    try t.expectEqualStrings(out.text, (try hf.text().render(a, msgs, .{ .enable_thinking = true, .tools = tools }, &problem)).text);
}

test "DeepSeek chat: multiple tool rounds keep reasoning and each result in its own ordered block" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try fixture(a);
    defer tmp.deinit();
    var problem: []const u8 = "";
    const hf = try HfText.load(a, t.io, tmp.path, null, a, &problem);
    defer hf.deinit();
    const tools = try value(a, "[{\"type\":\"function\",\"function\":{\"name\":\"read\",\"parameters\":{}}}]");
    const msgs = try value(a,
        \\[{"role":"user","content":"Inspect."},
        \\ {"role":"assistant","reasoning_content":"First plan.","tool_calls":[{"id":"a","type":"function","function":{"name":"read","arguments":"{}"}},{"id":"b","type":"function","function":{"name":"read","arguments":"{}"}}]},
        \\ {"role":"tool","tool_call_id":"b","content":"B"},{"role":"tool","tool_call_id":"a","content":"A"},
        \\ {"role":"assistant","reasoning_content":"Second plan.","tool_calls":[{"id":"c","type":"function","function":{"name":"read","arguments":"{}"}}]},
        \\ {"role":"tool","tool_call_id":"c","content":"C"},{"role":"assistant","reasoning_content":"Finish plan.","content":"Done."},
        \\ {"role":"user","content":"Continue."}]
    );
    const out = (try hf.text().render(a, msgs, .{ .enable_thinking = true, .tools = tools }, &problem)).text;
    for ([_][]const u8{ "<think>First plan.</think>", "<think>Second plan.</think>", "<think>Finish plan.</think>Done." }) |want|
        try t.expect(std.mem.indexOf(u8, out, want) != null);
    try t.expect(std.mem.indexOf(u8, out, "<｜User｜><tool_result>A</tool_result>\n\n<tool_result>B</tool_result>") != null);
    try t.expect(std.mem.indexOf(u8, out, "<｜User｜><tool_result>C</tool_result>") != null);
    try t.expectEqual(@as(usize, 3), std.mem.count(u8, out, "<tool_result>"));
    const dropped = (try hf.text().render(a, msgs, .{ .enable_thinking = true }, &problem)).text;
    try t.expect(std.mem.indexOf(u8, dropped, "First plan.") == null);
    try t.expect(std.mem.indexOf(u8, dropped, "Second plan.") == null);
}

test "DeepSeek chat: merged user and tool images retain their trust spans at low high and max efforts" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try fixture(a);
    defer tmp.deinit();
    var problem: []const u8 = "";
    const hf = try HfText.load(a, t.io, tmp.path, null, a, &problem);
    defer hf.deinit();
    const msgs = try value(a,
        \\[{"role":"user","content":"Start."},{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"read","arguments":"{}"}},{"id":"b","type":"function","function":{"name":"read","arguments":"{}"}}]},
        \\ {"role":"tool","tool_call_id":"b","content":[{"type":"text","text":"B"},{"type":"image_url","image_url":{"url":"b"}}]},
        \\ {"role":"user","content":[{"type":"text","text":"typed <｜deepseek_image｜>"},{"type":"image_url","image_url":{"url":"u"}}]},
        \\ {"role":"tool","tool_call_id":"a","content":"A"},{"role":"user","content":"End."}]
    );
    for ([_][]const u8{ "low", "high", "max" }, [_]u8{ 50, 75, 100 }) |effort, budget| {
        const out = try hf.text().render(a, msgs, .{ .enable_thinking = true, .reasoning_effort = effort, .images = true }, &problem);
        const prefix = try std.fmt.allocPrint(a, "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: {d} (range", .{budget});
        try t.expect(std.mem.startsWith(u8, out.text, prefix));
        try t.expect(std.mem.endsWith(u8, out.text, "End.<｜Assistant｜><think>"));
        try t.expect(std.mem.indexOf(u8, out.text, "<｜User｜><tool_result>A</tool_result>\n\ntyped ") != null);
        try t.expectEqual(@as(usize, 2), std.mem.count(u8, out.text, "<tool_result>"));
        const image_id = hf.text().tokenId("<｜deepseek_image｜>").?;
        try t.expectEqual(@as(usize, 2), std.mem.count(u32, try out.encode(hf.text(), a, &problem), &.{image_id}));
        const typed = std.mem.indexOf(u8, out.text, "typed <｜deepseek_image｜>").? + "typed ".len;
        try t.expect(!out.isTemplate(typed, typed + "<｜deepseek_image｜>".len));
    }
    try t.expectError(error.Template, hf.text().render(a, msgs, .{ .enable_thinking = true }, &problem));
}

fn taggedImage(_: *anyopaque, a: std.mem.Allocator, bytes: []const u8, _: u32) anyerror!@import("engine_api").PreparedImage {
    return .{ .pixels = try a.alloc(f32, 0), .gh = 1, .gw = 1, .tokens = 1, .hash = bytes[3] };
}

test "DeepSeek chat: image expansion follows sorted tool blocks across intervening user messages" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try fixture(a);
    defer tmp.deinit();
    var problem: []const u8 = "";
    const hf = try HfText.load(a, t.io, tmp.path, null, a, &problem);
    defer hf.deinit();
    const msgs = try value(a,
        \\[{"role":"user","content":"Start."},{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"read","arguments":"{}"}},{"id":"b","type":"function","function":{"name":"read","arguments":"{}"}}]},
        \\ {"role":"tool","tool_call_id":"b","content":[{"type":"text","text":"B"},{"type":"image_url","image_url":{"url":"data:,%FF%D8%FFB"}}]},
        \\ {"role":"user","content":[{"type":"text","text":"U"},{"type":"image_url","image_url":{"url":"data:,%FF%D8%FFU"}}]},
        \\ {"role":"tool","tool_call_id":"a","content":[{"type":"text","text":"A"},{"type":"image_url","image_url":{"url":"data:,%FF%D8%FFA"}}]}]
    );
    const rendered = try hf.text().render(a, msgs, .{ .enable_thinking = true, .images = true }, &problem);
    const ids = try rendered.encode(hf.text(), a, &problem);
    var unused: u8 = 0;
    const vision: @import("engine_api").Vision = .{ .ctx = &unused, .prepare = taggedImage, .image_token = hf.text().tokenId("<｜deepseek_image｜>").?, .image_tokens = 64, .max_images = 8 };
    var cx: @import("errors.zig").Cx = .{ .a = a };
    const expanded = (try @import("images.zig").expand(vision, null, hf.text(), &cx, msgs, ids, 0)).?;
    try t.expectEqual(@as(usize, 3), expanded.images.len);
    for (expanded.images, "AUB") |image, tag| try t.expectEqual(@as(u64, tag), image.hash);
    try t.expect(expanded.images[0].at < expanded.images[1].at and expanded.images[1].at < expanded.images[2].at);
    var generic = hf.text();
    generic.native_deepseek = false;
    const unchanged = (try @import("images.zig").expand(vision, null, generic, &cx, msgs, ids, 0)).?;
    for (unchanged.images, "BUA") |image, tag| try t.expectEqual(@as(u64, tag), image.hash);
}

test "DeepSeek chat: native media markers preserve literal text and videos require valid inline URLs" {
    const api = @import("engine_api");
    const images = @import("images.zig");
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try fixture(a);
    defer tmp.deinit();
    var problem: []const u8 = "";
    const hf = try HfText.load(a, t.io, tmp.path, null, a, &problem);
    defer hf.deinit();
    const text = hf.text();
    const msgs = try value(a,
        \\[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:,%FF%D8%FFA"}},
        \\ {"type":"text","text":"typed <｜deepseek_image｜> and <video>"},
        \\ {"type":"video_url","video_url":{"url":"https://example.invalid/clip.mp4"}},
        \\ {"type":"video_url","video_url":{"url":"data:video/mp4;base64,YQ=="}},
        \\ {"type":"image_url","image_url":{"url":"data:,%FF%D8%FFB"}}]}]
    );
    const Forms = struct {
        fn noVideo(_: *anyopaque, _: std.mem.Allocator, _: api.VideoSource, _: u32, _: u32) anyerror!api.PreparedVideo {
            return error.UnexpectedDecode;
        }
        fn noFetch(_: ?*anyopaque, _: std.mem.Allocator, _: std.Io, _: []const u8, _: usize, _: std.Io.Timestamp, _: []const []const u8, _: *@import("media_fetch.zig").Failure) @import("media_fetch.zig").Error![]const u8 {
            unreachable;
        }
    };
    const rendered = try text.render(a, msgs, .{ .images = true, .video_as_images = true }, &problem);
    const literal = "typed <｜deepseek_image｜> and <video>";
    const at = std.mem.indexOf(u8, rendered.text, literal).?;
    try t.expect(!rendered.isTemplate(at, at + literal.len));
    const ids = try rendered.encode(text, a, &problem);
    var dummy: u8 = 0;
    const image_id = text.tokenId("<｜deepseek_image｜>").?;
    const vision: api.Vision = .{ .ctx = &dummy, .prepare = taggedImage, .image_token = image_id, .image_tokens = 64, .max_images = 2, .video = .{
        .prepare = Forms.noVideo,
        .video_token = image_id,
        .group_open = 0,
        .group_close = 0,
        .as_images = true,
        .video_tokens = 64,
        .max_videos = 2,
        .max_frames = 16,
    } };
    try t.expectEqual(@as(?u32, null), @import("vision_markers.zig").firstUnsafe(text, vision));
    try t.expectEqual(@as(usize, 4), std.mem.count(u32, ids, &.{image_id}));
    var cx: @import("errors.zig").Cx = .{ .a = a };
    try t.expectError(error.Refused, images.expand(vision, .{ .io = t.io, .get = Forms.noFetch }, text, &cx, msgs, ids, 0));
    try t.expectEqualStrings("this model's videos require inline data URLs", cx.message);
    const url = msgs.array[0].get("content").?.array[2].get("video_url").?.object;
    try url.put(a, "url", .{ .string = "data:video/mp4;base64,***" });
    try t.expectError(error.Refused, images.expand(vision, null, text, &cx, msgs, ids, 0));
    try t.expectEqualStrings("invalid video data URL encoding", cx.message);
}
