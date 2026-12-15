//! Whether a chat template reads tool results by position, judged from what it renders rather than from its text.
const std = @import("std");
const json = @import("json");
const model_text = @import("model_text.zig");

/// Two calls to different functions, then their results in call order; `swapped` gives each result the other's ID.
fn probe(comptime swapped: bool) []const u8 {
    const first, const second = if (swapped) .{ "call_probe_b", "call_probe_a" } else .{ "call_probe_a", "call_probe_b" };
    return "[{\"role\":\"user\",\"content\":\"probe\"},{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[" ++
        "{\"id\":\"call_probe_a\",\"type\":\"function\",\"function\":{\"name\":\"probe_first\",\"arguments\":{\"item\":\"a\"}}}," ++
        "{\"id\":\"call_probe_b\",\"type\":\"function\",\"function\":{\"name\":\"probe_second\",\"arguments\":{\"item\":\"b\"}}}]}," ++
        "{\"role\":\"tool\",\"tool_call_id\":\"" ++ first ++ "\",\"content\":\"result one\"}," ++
        "{\"role\":\"tool\",\"tool_call_id\":\"" ++ second ++ "\",\"content\":\"result two\"}]";
}

/// A real tool definition: a request that offers tools renders them as a nonempty list (an empty one renders as none).
const probe_tools = "[{\"type\":\"function\",\"function\":{\"name\":\"lookup_status\",\"description\":\"An item's status.\"," ++
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"item_id\":{\"type\":\"string\"}},\"required\":[\"item_id\"]}}}]";

/// Whether results reach the template by position in each mode a request renders: without tools, and with them.
pub const Modes = struct { without_tools: bool, with_tools: bool };

/// A mode is positional when swapping the results' tool_call_id leaves its render unchanged.
pub fn modes(gpa: std.mem.Allocator, text: model_text.Text) std.mem.Allocator.Error!Modes {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = switch (try json.parse(a, probe_tools)) {
        .ok => |v| v,
        else => unreachable,
    };
    var positional: [2]bool = undefined;
    for ([_]?json.Value{ null, tools }, &positional) |offered, *mode| {
        var rendered: [2][]const u8 = undefined;
        inline for (.{ false, true }, 0..) |swapped, i| {
            const messages = switch (try json.parse(a, probe(swapped))) {
                .ok => |v| v,
                else => unreachable,
            };
            var problem: []const u8 = "";
            const out = text.render(a, messages, .{ .tools = offered, .add_generation_prompt = false }, &problem) catch |e| switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return .{ .without_tools = true, .with_tools = true }, // safe: call order pairs each result
            };
            rendered[i] = out.text;
        }
        mode.* = std.mem.eql(u8, rendered[0], rendered[1]);
    }
    return .{ .without_tools = positional[0], .with_tools = positional[1] };
}
