//! Inkling 2 reply handling follows any compiled template: a tool_use-only Instruct keeps it, a bare Base does not.
const std = @import("std");
const json = @import("json");
const HfText = @import("hf_text.zig").HfText;
const h = @import("inkling2_chat_test.zig");
const inkling = @import("tool_grammar_inkling.zig");
const chat_inkling2 = @import("chat_inkling2.zig");
const t = std.testing;

const required = h.lookup ++ ",\"tool_choice\":\"required\",\"return_token_ids\":true";
const eos: u32 = 2; // the fixture's end of sampling (generation_config.json)
const args = "{\"name\":\"lookup\",\"args\":{\"q\":\"Paris\"}}";
const call = inkling.open ++ "lookup" ++ inkling.invoke ++ args ++ inkling.end;

test "Inkling 2 reply: an Instruct checkpoint with only a named tool_use template keeps native reply handling" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fx = try h.Fixture.init(a, "tool_only");
    defer fx.deinit();
    var problem: []const u8 = "";
    const messages = (try json.parse(a, "[{\"role\":\"user\",\"content\":\"H\"}]")).ok;
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\"}}]")).ok;
    {
        const hf = try HfText.load(a, t.io, fx.path, null, a, &problem);
        defer hf.deinit();
        try t.expect(hf.text().native_inkling2);
        try t.expectError(error.Template, hf.text().render(a, messages, .{}, &problem));
        const rendered = try hf.text().render(a, messages, .{ .tools = tools }, &problem);
        try t.expect(std.mem.indexOf(u8, rendered.text, "lookup") != null);
        const srv = .{ .text = hf.text() };
        const end_id = hf.text().tokenId(inkling.end) orelse return error.TestUnexpectedResult;
        try t.expectEqualSlices(u32, &.{ eos, end_id }, try chat_inkling2.grammarEnds(&srv, a, &.{eos}));
        try t.expect(chat_inkling2.callEnd(&srv, true, .{ .kind = .structural_tag, .field = "tool_choice" }));
    }
    const reply = try std.mem.concat(a, u32, &.{ try h.encodeReply(a, call), &.{eos} });
    for ([_]usize{ 0, 1, 3, 256 }) |stride| {
        const want = try h.ask(a, "release", reply, required, stride > 0, @max(stride, 1));
        const got = try h.ask(a, "tool_only", reply, required, stride > 0, @max(stride, 1));
        try t.expectEqualStrings("lookup", got.names);
        try t.expectEqualStrings("{\"q\":\"Paris\"}", got.arguments);
        try t.expectEqualStrings("tool_calls", got.finish);
        try t.expectEqualStrings(want.token_ids, got.token_ids);
        try t.expectEqualStrings(want.content, got.content);
        try t.expectEqual(want.eos_len, got.eos_len);
    }
    const fixture = "zig/src/families/inkling2/fixtures/release_tokenizer_config.json";
    const plain = try std.Io.Dir.cwd().readFileAlloc(t.io, fixture, a, .limited(1 << 20));
    try fx.tmp.dir.writeFile(t.io, .{ .sub_path = "tokenizer_config.json", .data = plain });
    for ([_][]const u8{ "inkling2_loop", "inkling2_loop_text" }) |kind| {
        const shape = "{{\"model_type\":\"{s}\",\"architectures\":[\"Inkling2LoopForCausalLM\"]}}";
        const config = try std.fmt.allocPrint(a, shape, .{kind});
        try fx.tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = config });
        const base = try HfText.load(a, t.io, fx.path, null, a, &problem);
        defer base.deinit();
        try t.expect(!base.text().native_inkling2);
        try t.expectError(error.Template, base.text().render(a, messages, .{ .tools = tools }, &problem));
        const srv = .{ .text = base.text() };
        try t.expectEqualSlices(u32, &.{eos}, try chat_inkling2.grammarEnds(&srv, a, &.{eos}));
        try t.expect(!chat_inkling2.callEnd(&srv, true, .{ .kind = .structural_tag, .field = "tool_choice" }));
        try t.expect(std.mem.indexOf(u8, problem, "no chat template") != null);
    }
}
