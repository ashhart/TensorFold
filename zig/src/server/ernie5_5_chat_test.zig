//! ERNIE 5.5's built-in template against the release's encoding_ernie.py, each chat's text byte for byte.
const std = @import("std");
const template = @import("template");
const chat = @import("ernie5_5_chat");
const t = std.testing;

const Case = struct {
    name: []const u8,
    messages: std.json.Value,
    tools: std.json.Value,
    enable_thinking: bool,
    reasoning_effort: ?[]const u8,
    add_generation_prompt: bool,
    text: []const u8,
};

test "ERNIE 5.5 chat: the built-in template renders each chat as the release's encoder does" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const doc = try std.json.parseFromSliceLeaky(struct { reference: []const u8, cases: []const Case }, a, chat.cases, .{});
    try t.expect(doc.cases.len >= 16);
    var compiled = try template.compile(a, chat.source, null);
    defer compiled.deinit();
    for (doc.cases) |c| {
        var context: std.json.ObjectMap = .empty;
        try context.put(a, "enable_thinking", .{ .bool = c.enable_thinking });
        if (c.reasoning_effort) |e| try context.put(a, "reasoning_effort", .{ .string = e });
        var diag: template.Diag = .{};
        const out = template.renderProvenanceGlobals(a, &compiled, c.messages, c.tools, .{ .object = context }, .null, c.add_generation_prompt, &diag) catch |e| {
            std.debug.print("{s}: {s} ({s})\n", .{ c.name, @errorName(e), diag.msg });
            return e;
        };
        t.expectEqualStrings(c.text, out.s) catch |e| {
            std.debug.print("case: {s}\n", .{c.name});
            return e;
        };
    }
}

test "ERNIE 5.5 chat: an effort past the release's three is refused, thinking off ignores it" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var compiled = try template.compile(a, chat.source, null);
    defer compiled.deinit();
    const messages = try std.json.parseFromSliceLeaky(std.json.Value, a, "[{\"role\":\"user\",\"content\":\"x\"}]", .{});
    var on: std.json.ObjectMap = .empty;
    try on.put(a, "enable_thinking", .{ .bool = true });
    try on.put(a, "reasoning_effort", .{ .string = "max" });
    var diag: template.Diag = .{};
    try t.expectError(error.TemplateFailed, template.renderProvenanceGlobals(a, &compiled, messages, .null, .{ .object = on }, .null, true, &diag));
    try t.expect(diag.raised);
    var off: std.json.ObjectMap = .empty;
    try off.put(a, "enable_thinking", .{ .bool = false });
    try off.put(a, "reasoning_effort", .{ .string = "max" });
    const out = try template.renderProvenanceGlobals(a, &compiled, messages, .null, .{ .object = off }, .null, true, null);
    try t.expect(std.mem.endsWith(u8, out.s, "<ernie:think></ernie:think>"));
}

const Mini = struct {
    user: []const u8,
    system: ?[]const u8 = null,
    thinking: bool = true,
    effort: ?[]const u8 = null,
    text: []const u8,
    spans: []const [2]usize,
    ids: []const u32,
};

fn turn(a: std.mem.Allocator, role: []const u8, content: []const u8) !std.json.Value {
    var m: std.json.ObjectMap = .empty;
    try m.put(a, "role", .{ .string = role });
    try m.put(a, "content", .{ .string = content });
    return .{ .object = m };
}

test "ERNIE 5.5 chat: rendered and encoded with request spans, each chat gives the release tokenizer's ids" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const doc = try std.json.parseFromSliceLeaky(struct { chat: []const Mini }, a, chat.mini_cases, .{ .ignore_unknown_fields = true });
    try t.expect(doc.chat.len >= 20);
    const tok = try @import("tokenizer").parse(a, chat.mini_tokenizer);
    var compiled = try template.compile(a, chat.source, null);
    defer compiled.deinit();
    for (doc.chat) |c| {
        var list: std.json.Array = .init(a);
        if (c.system) |s| try list.append(try turn(a, "system", s));
        try list.append(try turn(a, "user", c.user));
        var context: std.json.ObjectMap = .empty;
        try context.put(a, "enable_thinking", .{ .bool = c.thinking });
        if (c.effort) |e| try context.put(a, "reasoning_effort", .{ .string = e });
        const out = try template.renderProvenanceGlobals(a, &compiled, .{ .array = list }, .null, .{ .object = context }, .null, true, null);
        try t.expectEqualStrings(c.text, out.s);
        try t.expectEqualSlices(u32, c.ids, try tok.encodeMasked(a, out.s, out.spans));
    }
}

test "ERNIE 5.5 chat: the release tokenizer's think and call tokens read as the server's spellings" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const marks = @import("hf_marks.zig");
    const tok = try @import("tokenizer").parse(a, chat.mini_tokenizer);
    try t.expect(marks.ernieActive(&tok));
    try t.expectEqual(@as(?u32, 20), tok.specialTokenId(marks.spelled(&tok, "</think>")));
    try t.expectEqual(@as(?u32, 17), tok.specialTokenId(marks.spelled(&tok, "<tool_call>")));
    const raw = try tok.decode(a, &.{ 19, 20, 17, 18 }, false);
    try t.expectEqualStrings("<think></think><tool_call></tool_call>", try marks.mapped(&tok, a, raw));
    const levels = try @import("fields.zig").effortLevels(a, chat.source);
    try t.expectEqual(@as(usize, 3), levels.len);
}

test "ERNIE 5.5 chat: only a tokenizer with ERNIE's marker tokens turns its tool-call reading on" {
    const HfText = @import("hf_text.zig").HfText;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try tmp.dir.writeFile(t.io, .{ .sub_path = "chat_template.jinja", .data = "{{ messages[0].content }}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"llama\"}" });
    var problem: []const u8 = "";
    const plain = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"H\":0},\"merges\":[]},\"added_tokens\":[]}";
    for ([_][]const u8{ plain, chat.mini_tokenizer }, [_]bool{ false, true }) |tokenizer_json, ernie| {
        try tmp.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data = tokenizer_json });
        const text = try HfText.load(t.allocator, t.io, dir, null, a, &problem);
        defer text.deinit();
        try t.expectEqual(ernie, text.text().native_ernie);
    }
}
