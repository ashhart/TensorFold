//! The call a reply's end token left open: where it starts and what closes it (split from tool_parse.zig).
const std = @import("std");
const json = @import("json");
const reply_code = @import("reply_code.zig");
const tool_dsml = @import("tool_dsml.zig");
const tool_params = @import("tool_params.zig");
const tool_json_close = @import("tool_json_close.zig");
const bounds = @import("tool_parse_bounds.zig");
const tool_parse = @import("tool_parse.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;
const strip = @import("reply_text.zig").pyStrip;
const findCI = tool_parse.findCI;

/// What closes the call ``text`` ends inside (the model's end token came before its ``
pub fn closeCall(a: Allocator, text: []const u8, tools: []const Value) Allocator.Error![]const u8 {
    return closeCallWithOptions(a, text, tools, false);
}

/// ``closeCall`` where TF_PASS_UNOFFERED_TOOLS=1 also closes a well-formed call to an unoffered tool.
pub fn closeCallWithOptions(a: Allocator, text: []const u8, tools: []const Value, pass_unoffered: bool) Allocator.Error![]const u8 {
    const start = openCall(text) orelse return "";
    const block = text[start + 11 ..];
    const tail = try argumentsClose(a, strip(block));
    const closed = try std.mem.concat(a, u8, &.{ "<tool_call>", block, tail, "</tool_call>" });
    // the strict reading: one whole call to an offered (or opted-in unoffered) tool, nothing but its markup
    if ((try tool_parse.parseWithOptions(a, closed, tools, 1, .{ .pass_unoffered = pass_unoffered })).calls == null) return "";
    return std.mem.concat(a, u8, &.{ tail, "</tool_call>" });
}

/// Where the reply's open call starts: the opener ``envelopes`` leaves without a closer, so one appended pairs with it.
pub fn openCall(text: []const u8) ?usize {
    var pos: usize = 0;
    var code: reply_code.Scanner = .{};
    var dsml = tool_dsml.findOpen(text, 0); // as in ``envelopes``
    return while (findCI(text, "<tool_call>", pos)) |s| {
        if (dsml != null and dsml.?.at < pos) dsml = tool_dsml.findOpen(text, pos);
        if (dsml) |outer| if (outer.at < s) {
            if (code.check(text, outer.at, true) == .skip) {
                pos = code.skip_end;
                continue;
            }
            pos = if (tool_dsml.named(text, outer, outer.at, true) == true) outer.at + outer.spelling.open.len else tool_dsml.blockEnd(text, outer) orelse return null;
            code.jumpTo(pos);
            continue;
        };
        if (code.check(text, s, true) == .skip) {
            pos = code.skip_end;
            continue;
        }
        const e = tool_json_close.find(text, s + 11);
        // a nearer opener claims the closer (or the tail when none): this opener is its text (#6031)
        if (bounds.openedBefore(text, s + 11, e orelse text.len, "<tool_call>", true, .json, &code)) |n| {
            pos = n;
            code.jumpTo(pos);
            continue;
        }
        pos = (e orelse break s) + 12;
        code.jumpTo(pos);
    } else null;
}

/// What a call's arguments lack to close: XML's ``
fn argumentsClose(a: Allocator, body: []const u8) Allocator.Error![]const u8 {
    if (std.ascii.startsWithIgnoreCase(body, "<function=")) return if (std.ascii.endsWithIgnoreCase(body, "</function>")) "" else "</function>";
    // GLM's value the end token left open closes as #285 closed it; the strict parse then decides
    if (std.mem.lastIndexOf(u8, body, "<arg_value>")) |v| {
        const closed = std.mem.lastIndexOf(u8, body, "</arg_value>");
        if (closed == null or closed.? < v) return "</arg_value>";
    }
    if (body.len == 0 or (body[0] != '{' and body[0] != '[')) return "";
    const closed = try tool_params.closedJson(a, body) orelse return "";
    return closed[body.len..];
}
