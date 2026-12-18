//! Literal audio prefixes through the actual template, request provenance and server prompt encoder.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const f = @import("control_tokens_fixture.zig");
const HfText = @import("hf_text.zig").HfText;
const errors = @import("errors.zig");
const prompt = @import("prompt.zig");
const Server = @import("server.zig").Server;
const Script = struct {
    fn engine(s: *@This()) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 32768 };
    }
    fn submit(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {}
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
    fn prepare(_: *anyopaque, _: std.mem.Allocator, _: []const u8, _: u32) anyerror!api.PreparedAudio {
        return error.UnexpectedDecode;
    }
};
const source = "{% for m in messages %}{% set parts = m.content.split('<|im_start|>\\n') %}{{ parts[-1] }}{% for p in parts[:-1] %}<|im_start|>{% endfor %}{% endfor %}";

test "media prefix: literal audio prefixes remain text beside zero, one and two real clips" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fixture = try f.Fixture.init(a, 0);
    defer fixture.deinit();
    try fixture.tmp.dir.writeFile(std.testing.io, .{ .sub_path = "chat_template.jinja", .data = source });
    var problem: []const u8 = "";
    const hf = try HfText.load(a, std.testing.io, fixture.path, null, a, &problem);
    defer hf.deinit();
    var script: Script = .{};
    const srv = try Server.init(a, std.testing.io, script.engine(), hf.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
    defer srv.deinit();
    const marker = hf.text().tokenId("<|im_start|>").?;
    srv.info.audio = .{ .ctx = &script, .prepare = Script.prepare, .audio_token = marker, .locator = "<|im_start|>", .audio_tokens = 64, .max_audios = 4 };
    for ([_][]const u8{ "<|im_start|>\nquoted", "___0000000000000000___<|im_start|>\nquoted", "<|im_start|>\n<|im_start|>\nquoted" }) |literal_text| for (0..3) |n| {
        var parts: std.ArrayList(json.Value) = .empty;
        const text = try json.newObject(a);
        try text.put(a, "type", .{ .string = "text" });
        try text.put(a, "text", .{ .string = literal_text });
        try parts.append(a, .{ .object = text });
        for (0..n) |_| {
            const clip = (try json.parseText(a, "{\"type\":\"audio_url\",\"audio_url\":{\"url\":\"data:audio/wav,a\"}}")).ok;
            try parts.append(a, clip);
        }
        const m = try json.newObject(a);
        try m.put(a, "role", .{ .string = "user" });
        try m.put(a, "content", if (n == 0) .{ .string = literal_text } else .{ .array = parts.items });
        var msgs = [_]json.Value{.{ .object = m }};
        var cx: errors.Cx = .{ .a = a };
        const ids = try prompt.renderIds(srv, &cx, .{ .array = &msgs }, &.{}, false, null, false);
        try std.testing.expectEqual(n, std.mem.count(u32, ids, &.{marker}));
        const literal = try hf.text().encodePlain(a, literal_text);
        try std.testing.expectEqualSlices(u32, literal, ids[0..literal.len]);
    };
}

test "media prefix: restoring literals preserves complete request spans and release segment boundaries" {
    const mt = @import("model_text.zig");
    const literal = @import("audio_literal.zig");
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const view: literal.View = .{ .messages = .null, .locator = "<|audio|>", .marker = "___escape___" };
    const r: mt.Rendered = .{ .text = "T___escape___xS", .spans = &.{.{ 1, 14 }}, .segments = &.{ .{ .end = 1, .allow_special = true }, .{ .end = 14, .allow_special = false }, .{ .end = 15, .allow_special = true } } };
    const restored = try view.restore(a, r);
    try t.expectEqualStrings("T<|audio|>xS", restored.text);
    try t.expectEqualDeep(@as(mt.Span, .{ 1, 11 }), restored.spans[0]);
    try t.expectEqual(@as(usize, 11), restored.segments[1].end);
    try t.expectEqual(@as(usize, 12), restored.segments[2].end);
    try t.expect(!restored.segments[1].allow_special);
    try t.expect(!restored.isTemplate(1, 10));
    var untrusted = r;
    untrusted.spans = &.{};
    try t.expectError(error.Template, view.restore(a, untrusted));
    var split = r;
    split.segments = &.{ .{ .end = 3, .allow_special = false }, .{ .end = 15, .allow_special = false } };
    try t.expectError(error.Template, view.restore(a, split));
}
