//! hf_text.zig gives a request's hidden_tools to the chat template.
const std = @import("std");
const json = @import("json");
const HfText = @import("hf_text.zig").HfText;

test "chat_template_kwargs.hidden_tools reaches the template and only the tool block changes" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data =
        \\{"model":{"type":"BPE","vocab":{"H":0},"merges":[]},"added_tokens":[]}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "chat_template.jinja", .data =
        \\{%- if tools -%}<tools>{%- for tool in tools -%}{%- if not (hidden_tools is defined and tool.function.name in hidden_tools) -%}[{{ tool.function.name }}]{%- endif -%}{%- endfor -%}</tools>{%- endif -%}{%- for m in messages -%}{{ m.content }}{%- endfor -%}
    });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var problem: []const u8 = "";
    const t = try HfText.load(gpa, io, dir, null, a, &problem);
    defer t.deinit();
    const messages = (try json.parse(a, "[{\"role\":\"user\",\"content\":\"u\"}]")).ok;
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"alpha\"}},{\"type\":\"function\",\"function\":{\"name\":\"beta\"}}]")).ok;
    const hidden = (try json.parse(a, "[\"beta\"]")).ok;
    try std.testing.expectEqualStrings("<tools>[alpha][beta]</tools>u", (try t.text().render(a, messages, .{ .tools = tools }, &problem)).text);
    try std.testing.expectEqualStrings("<tools>[alpha]</tools>u", (try t.text().render(a, messages, .{ .tools = tools, .hidden_tools = hidden }, &problem)).text);
}
