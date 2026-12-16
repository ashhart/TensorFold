//! An Inkling 2 checkpoint keeps its native reply blocks when --chat-template replaces its template.
const std = @import("std");
const json = @import("json");
const HfText = @import("hf_text.zig").HfText;
const t = std.testing;

test "an Inkling 2 checkpoint keeps its native reply blocks under --chat-template" {
    const gpa = t.allocator;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data =
        \\{"model":{"type":"BPE","vocab":{"H":0},"merges":[]},"added_tokens":[]}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "chat_template.jinja", .data = "own{{ messages[0].content }}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "override.jinja", .data = "override{{ messages[0].content }}" });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const path = try std.fmt.allocPrint(a, "{s}/override.jinja", .{dir});
    const messages = (try json.parse(a, "[{\"role\":\"user\",\"content\":\"H\"}]")).ok;
    var problem: []const u8 = "";
    for ([_][]const u8{ "inkling2", "inkling2_loop" }) |kind| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\"}}", .{kind}) });
        const own = try HfText.load(gpa, io, dir, null, a, &problem);
        defer own.deinit();
        try t.expect(own.text().native_inkling2);
        const overridden = try HfText.load(gpa, io, dir, path, a, &problem);
        defer overridden.deinit();
        try t.expect(overridden.text().native_inkling2);
        try t.expectEqualStrings("overrideH", (try overridden.text().render(a, messages, .{}, &problem)).text);
        try t.expectEqualStrings("the --chat-template file", overridden.renderer());
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"llama\"}" });
    const other = try HfText.load(gpa, io, dir, path, a, &problem);
    defer other.deinit();
    try t.expect(!other.text().native_inkling2);
}

test "Inkling 2 reply: Base checkpoint without chat template keeps raw EOS and refuses chat coercion" {
    const gpa = t.allocator;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data =
        \\{"model":{"type":"BPE","vocab":{"H":0,"<|endoftext|>":1,"<|end_message|>":2},"merges":[]},"added_tokens":[{"id":1,"content":"<|endoftext|>","special":true},{"id":2,"content":"<|end_message|>","special":true}]}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"eos_token\":\"<|endoftext|>\"}" });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const messages = (try json.parse(a, "[{\"role\":\"user\",\"content\":\"H\"}]")).ok;
    var problem: []const u8 = "";
    for ([_][]const u8{ "inkling2_loop", "inkling2_loop_text" }) |kind| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\",\"eos_token_id\":1}}", .{kind}) });
        const base = try HfText.load(gpa, io, dir, null, a, &problem);
        defer base.deinit();
        try t.expect(!base.text().native_inkling2);
        try t.expectEqualSlices(u32, &.{1}, base.text().eosIds());
        try t.expectError(error.Template, base.text().render(a, messages, .{}, &problem));
        try t.expect(std.mem.indexOf(u8, problem, "no chat template") != null);
        const ids = try base.text().encode(a, "H", false);
        try t.expectEqualSlices(u32, &.{0}, ids);
    }
}
