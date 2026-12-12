const std = @import("std");
const json = @import("json");
const HfText = @import("hf_text.zig").HfText;

test "Qwen4 tokenizer compatibility sidecar supplies the tokenizer and template only when the root tokenizer is absent" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(io, "tokenizer-compat", .default_dir);
    const tokenizer_json = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"H\":0},\"merges\":[]},\"added_tokens\":[]}";
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer-compat/tokenizer.json", .data = tokenizer_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer-compat/chat_template.jinja", .data = "compat{{ messages[0].content }}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "chat_template.jinja", .data = "root{{ messages[0].content }}" });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var problem: []const u8 = "";
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3_5\"}" });
    try std.testing.expectError(error.Load, HfText.load(gpa, io, dir, null, a, &problem));
    const config =
        \\{"model_type":"qwen4_moe","text_config":{"hidden_size":2048,"vocab_size":248320},
        \\ "quantization_config":{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION"}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"tokenizer_class\":\"Qwen4Tokenizer\"}" });
    const messages = (try json.parse(a, "[{\"role\":\"user\",\"content\":\"H\"}]")).ok;
    const compat = try HfText.load(gpa, io, dir, null, a, &problem);
    defer compat.deinit();
    try std.testing.expectEqualStrings("compatH", (try compat.text().render(a, messages, .{}, &problem)).text);
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = tokenizer_json });
    const root = try HfText.load(gpa, io, dir, null, a, &problem);
    defer root.deinit();
    try std.testing.expectEqualStrings("rootH", (try root.text().render(a, messages, .{}, &problem)).text);
}
