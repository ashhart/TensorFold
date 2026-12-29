//! Normalize request-owned Ollama messages before passing them to the OpenAI chat seam.
const std = @import("std");
const json = @import("json");
const Value = json.Value;
const Allocator = std.mem.Allocator;

pub fn normalize(a: Allocator, messages: []const Value) Allocator.Error!void {
    var calls: []const Value = &.{};
    for (messages) |m| {
        const role = m.strField("role") orelse "";
        if (std.mem.eql(u8, role, "assistant")) {
            const list = m.get("tool_calls") orelse .null;
            calls = if (list == .array) list.array else &.{};
            for (calls) |call| {
                if (call != .object) continue;
                // Leave explicit types and malformed arguments to the shared validator.
                if (call.get("type") == null) try call.object.put(a, "type", .{ .string = "function" });
                const func = call.get("function") orelse continue;
                const args = func.get("arguments") orelse continue;
                if (args == .object) {
                    const text = json.stringify(a, args, .{ .compact = true }) catch return error.OutOfMemory;
                    try func.object.put(a, "arguments", .{ .string = text });
                }
            }
        } else if (std.mem.eql(u8, role, "tool")) {
            if (m.get("tool_call_id") != null) continue;
            const name = m.strField("tool_name") orelse continue;
            if (uniqueCallId(calls, name)) |id| try m.object.put(a, "tool_call_id", .{ .string = id });
        } else calls = &.{};
    }
}

// A name alone cannot identify a result when the assistant called that tool twice.
fn uniqueCallId(calls: []const Value, name: []const u8) ?[]const u8 {
    var id: ?[]const u8 = null;
    for (calls) |call| {
        const func = call.get("function") orelse continue;
        if (!std.mem.eql(u8, name, func.strField("name") orelse continue)) continue;
        if (id != null) return null;
        id = call.strField("id") orelse return null;
    }
    return id;
}
