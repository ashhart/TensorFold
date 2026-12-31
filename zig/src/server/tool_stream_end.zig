//! A streamed reply's end: the prose and the calls a max_tokens cut left (split from tool_stream.zig).
const std = @import("std");
const json = @import("json");
const ids = @import("ids.zig");
const reply_text = @import("reply_text.zig");
const tool_parse = @import("tool_parse.zig");
const tool_glm_cut = @import("tool_glm_cut.zig");
const tool_json_cut = @import("tool_json_cut.zig");
const tool_glm_stream = @import("tool_glm_stream.zig");
const Streamer = @import("tool_stream.zig").Streamer;
const Value = json.Value;
const Allocator = std.mem.Allocator;

/// ``reply_text.cutProse`` that keeps a closed envelope the tools reject, as finished prose does.
pub fn cutProse(a: Allocator, content: []const u8, tools: []const Value) Allocator.Error![]const u8 {
    return cutProseWithOptions(a, content, tools, false);
}

/// ``cutProse`` where TF_PASS_UNOFFERED_TOOLS=1 takes a closed envelope naming a plausible unoffered tool as a call.
pub fn cutProseWithOptions(a: Allocator, content: []const u8, tools: []const Value, pass_unoffered: bool) Allocator.Error![]const u8 {
    const start = tool_parse.openCall(content) orelse return reply_text.cutProse(a, content);
    const kept = reply_text.pyStrip((try tool_parse.parseWithOptions(a, content[0..start], tools, null, .{ .allow_bare = false, .pass_unoffered = pass_unoffered })).content);
    if (kept.len == 0) return "";
    const body = reply_text.pyStrip(content[0..start]);
    return std.mem.concat(a, u8, &.{ content[0 .. @intFromPtr(body.ptr) - @intFromPtr(content.ptr)], kept });
}

/// Streamed reply final prose: schema-aware ``cutProse`` for a cut call, else ``finishedProse``.
pub fn endProse(a: Allocator, content: []const u8, text: []const u8, tools: []const Value, reason: []const u8, single: bool) Allocator.Error![]const u8 {
    return endProseWithOptions(a, content, text, tools, reason, single, false);
}

/// ``endProse`` under the server's TF_PASS_UNOFFERED_TOOLS setting.
pub fn endProseWithOptions(a: Allocator, content: []const u8, text: []const u8, tools: []const Value, reason: []const u8, single: bool, pass_unoffered: bool) Allocator.Error![]const u8 {
    if (single) return reply_text.pyRstrip(try reply_text.finishedProse(a, content));
    const cut = std.mem.eql(u8, reason, "length") and (try cutCallsWithOptions(a, text, tools, pass_unoffered)) != null;
    return if (cut) cutProseWithOptions(a, content, tools, pass_unoffered) else reply_text.finishedProse(a, content);
}

/// A reply max_tokens cut inside a call: the calls its stream sent, the cut one included; null when none was left open.
pub fn cutCalls(a: Allocator, text: []const u8, tools: []const Value) Allocator.Error!?[]Value {
    return cutCallsWithOptions(a, text, tools, false);
}

/// ``cutCalls`` under the server's TF_PASS_UNOFFERED_TOOLS setting.
pub fn cutCallsWithOptions(a: Allocator, text: []const u8, tools: []const Value, pass_unoffered: bool) Allocator.Error!?[]Value {
    var s: Streamer = try .initWithOptions(a, tools, pass_unoffered);
    var deltas: std.ArrayList(Value) = .empty;
    try s.finishCut(text, &deltas);
    // Canonical JSON recovery reparses earlier calls and preserves null refusal.
    if (s.state == .glm and tool_glm_stream.isJsonStage(s.glm.stage)) return try tool_json_cut.cutCalls(a, text, tools);
    // GLM and JSON envelopes stream no call before they close
    if (!s.open()) return (try tool_glm_cut.cutCalls(a, text, tools)) orelse try tool_json_cut.cutCalls(a, text, tools);
    const Call = struct { id: []const u8 = "", name: []const u8 = "", args: std.ArrayList(u8) = .empty };
    const built = try a.alloc(Call, @intCast(s.index + 1));
    for (built) |*c| c.* = .{};
    for (deltas.items) |d| {
        const one = d.get("tool_calls").?.array[0];
        const c = &built[@intCast(one.get("index").?.int64().?)];
        if (one.strField("id")) |id| c.id = id;
        const f = one.get("function").?;
        if (f.strField("name")) |n| c.name = n;
        if (f.strField("arguments")) |piece| try c.args.appendSlice(a, piece);
    }
    const calls = try a.alloc(Value, built.len);
    for (built, calls) |*c, *slot| {
        const function = try json.newObject(a);
        try function.put(a, "name", .{ .string = c.name });
        try function.put(a, "arguments", .{ .string = c.args.items });
        const one = try json.newObject(a);
        try one.put(a, "id", .{ .string = if (c.id.len > 0) c.id else try ids.make(a, "call_", 24) });
        try one.put(a, "type", .{ .string = "function" });
        try one.put(a, "function", .{ .object = function });
        slot.* = .{ .object = one };
    }
    return calls;
}
