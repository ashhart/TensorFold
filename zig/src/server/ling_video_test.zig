//! Ling 3.2's video parts through the chat route: video_url and plain video parts reach the template as type video.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const messages = @import("messages.zig");
const images = @import("images.zig");
const HfText = @import("hf_text.zig").HfText;
const Fixture = @import("hf_eos_fixture.zig").Fixture;
const Cx = @import("errors.zig").Cx;
const t = std.testing;

/// Ling's render_content, as the checkpoint's chat_template.jinja writes it, around each message's content.
const template =
    \\{%- macro render_content(content) %}
    \\    {%- for item in content %}
    \\        {%- set item_type = item.type if item.type is defined else '' %}
    \\        {%- if item_type == 'image' or (not item_type and ('image' in item or 'image_url' in item)) %}
    \\            {{- '<|vision_start|><|image_pad|><|vision_end|>' }}
    \\        {%- elif item_type == 'video' or (not item_type and 'video' in item) %}
    \\            {{- '<|video_start|><|video_pad|><|video_end|>' }}
    \\        {%- elif item_type == 'text' or (not item_type and 'text' in item) %}
    \\            {{- item.text }}
    \\        {%- else %}
    \\            {{- raise_exception('Unexpected item type in content list: each item must have type image/video/text.') }}
    \\        {%- endif %}
    \\    {%- endfor %}
    \\{%- endmacro %}
    \\{%- for m in messages %}{{ render_content(m.content) }}{%- endfor %}
;
const tokenizer =
    \\{"model":{"type":"BPE","vocab":{"H":0,"<|image_pad|>":9,"<|vision_start|>":10,"<|vision_end|>":11,
    \\ "<|video_start|>":12,"<|video_pad|>":13,"<|video_end|>":14,"<|endoftext|>":127901,"<|im_end|>":127906},"merges":[]},"decoder":{"type":"Fuse"},"added_tokens":[
    \\ {"id":9,"content":"<|image_pad|>","special":true},{"id":10,"content":"<|vision_start|>","special":true},
    \\ {"id":11,"content":"<|vision_end|>","special":true},{"id":12,"content":"<|video_start|>","special":true},
    \\ {"id":13,"content":"<|video_pad|>","special":true},{"id":14,"content":"<|video_end|>","special":true},
    \\ {"id":127901,"content":"<|endoftext|>","special":true},{"id":127906,"content":"<|im_end|>","special":true}]}
;
const request =
    \\[{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,YQ=="}},
    \\  {"type": "video", "video": "data:video/mp4;base64,YQ=="}, {"type": "text", "text": "H"}]}]
;

fn noImage(_: *anyopaque, _: std.mem.Allocator, _: []const u8, _: u32) anyerror!api.PreparedImage {
    return error.UnexpectedImageDecode;
}
fn noVideo(_: *anyopaque, _: std.mem.Allocator, _: api.VideoSource, _: u32, _: u32) anyerror!api.PreparedVideo {
    return error.UnexpectedVideoDecode;
}

/// Ling's offer as the server sees it, with room for one video so two stop before any decode.
fn lingVision(ctx: *anyopaque, part_type: []const u8) api.Vision {
    return .{ .ctx = ctx, .prepare = noImage, .image_token = 9, .markers = &.{ 10, 9, 11 }, .part_type = "image", .image_tokens = 64, .max_images = 4, .video = .{ .prepare = noVideo, .video_token = 13, .group_open = 12, .group_close = 14, .markers = &.{ 12, 13, 14 }, .part_type = part_type, .video_tokens = 64, .max_videos = 1, .max_frames = 8 } };
}

test "Ling video: video_url and plain video parts render as Ling's video placeholders" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f = try Fixture.init(t.allocator, t.io, null);
    defer f.deinit();
    try f.tmp.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data = tokenizer });
    try f.tmp.dir.writeFile(t.io, .{ .sub_path = "chat_template.jinja", .data = template });
    var problem: []const u8 = "";
    const hf = try HfText.load(a, t.io, f.path, null, a, &problem);
    const text = hf.text();
    var dummy: u8 = 0;
    const v = lingVision(&dummy, "video");
    var cx: Cx = .{ .a = a };
    const normal = try messages.normalizeWith(&cx, (try json.parse(a, request)).ok, "", false, messages.Media.of(v));
    for (normal.array[0].get("content").?.array[0..2]) |part| {
        try t.expectEqualStrings("video", part.strField("type").?);
        try t.expectEqualStrings("data:video/mp4;base64,YQ==", part.get("video_url").?.get("url").?.string);
    }
    const rendered = try text.render(a, normal, .{ .add_generation_prompt = false }, &problem);
    try t.expectEqualStrings("<|video_start|><|video_pad|><|video_end|><|video_start|><|video_pad|><|video_end|>H", rendered.text);
    // both parts are counted against the template's two placeholders, so the one-video limit is what refuses
    const ids = try rendered.encode(text, a, &problem);
    try t.expectEqualSlices(u32, &.{ 12, 13, 14, 12, 13, 14, 0 }, ids);
    try t.expectError(error.Refused, images.expand(v, null, text, &cx, normal, ids, 0));
    try t.expectEqualStrings("a request supports at most 1 videos", cx.message);
}

test "Ling video: a family whose template reads video_url keeps it and refuses a plain video part" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var dummy: u8 = 0;
    const media = messages.Media.of(lingVision(&dummy, "video_url"));
    var cx: Cx = .{ .a = a };
    const one =
        \\[{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,YQ=="}}]}]
    ;
    const normal = try messages.normalizeWith(&cx, (try json.parse(a, one)).ok, "", false, media);
    try t.expectEqualStrings("video_url", normal.array[0].get("content").?.array[0].strField("type").?);
    const plain =
        \\[{"role": "user", "content": [{"type": "video", "video": "data:video/mp4;base64,YQ=="}]}]
    ;
    try t.expectError(error.Refused, messages.normalizeWith(&cx, (try json.parse(a, plain)).ok, "", false, media));
}
