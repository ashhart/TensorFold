//! Deferred tools (``defer_loading``) and the ``tool_reference`` parts a tool result loads them with.
const std = @import("std");
const json = @import("json");
const errors = @import("errors.zig");
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;
const textPart = @import("messages.zig").textPart;

/// A template that names both fields renders them itself (GLM-5.3); any other gets the text form.
pub fn native(source: []const u8) bool {
    return std.mem.indexOf(u8, source, "tool_reference") != null and std.mem.indexOf(u8, source, "defer_loading") != null;
}

/// A tool's function object: an OpenAI ``{"function": {...}}`` entry's, or a bare spec.
fn function(tool: Value) ?Value {
    if (tool != .object) return null;
    const inner = tool.get("function") orelse return tool;
    return if (inner == .object) inner else null;
}

fn deferred(tool: Value) bool {
    const f = function(tool) orelse return false;
    const flag = f.get("defer_loading") orelse return false;
    return flag == .bool and flag.bool;
}

/// The tools a template that cannot read ``defer_loading`` lists: the deferred ones left out, none as null.
pub fn shown(a: Allocator, tools: ?Value) Allocator.Error!?Value {
    const list = tools orelse return null;
    if (list != .array) return tools;
    for (list.array) |tool| {
        if (deferred(tool)) break;
    } else return tools;
    var kept: std.ArrayList(Value) = .empty;
    for (list.array) |tool| if (!deferred(tool)) try kept.append(a, tool);
    return if (kept.items.len > 0) Value{ .array = kept.items } else null;
}

fn offered(a: Allocator, tools: ?Value) Allocator.Error!std.StringHashMapUnmanaged(Value) {
    var out: std.StringHashMapUnmanaged(Value) = .empty;
    errdefer out.deinit(a);
    const list = tools orelse return out;
    if (list != .array) return out;
    for (list.array) |tool| {
        const f = function(tool) orelse continue;
        const n = f.strField("name") orelse continue;
        const entry = try out.getOrPut(a, n);
        if (!entry.found_existing) entry.value_ptr.* = f;
    }
    return out;
}

/// A referenced tool as text: its name, description and parameters as a template's ``tojson`` writes them.
fn spelled(a: Allocator, f: Value) Allocator.Error![]const u8 {
    const o = try json.newObject(a);
    for ([_][]const u8{ "name", "description", "parameters" }) |key| if (f.get(key)) |v| try o.put(a, key, v);
    return json.stringify(a, .{ .object = o }, .{ .ascii = false });
}

fn hasReference(content: Value) bool {
    if (content != .array) return false;
    for (content.array) |part| if (part.typeIs("tool_reference")) return true;
    return false;
}

/// Every ``tool_reference`` checked against all offered tools; a template that can't read one gets its spec as text.
pub fn resolve(cx: *Cx, messages: Value, tools: ?Value, template_reads: bool) errors.Refused!Value {
    if (messages != .array) return messages;
    for (messages.array) |m| {
        if (m.get("content")) |c| if (hasReference(c)) break;
    } else return messages;
    const a = cx.a;
    var specs = try offered(a, tools);
    defer specs.deinit(a);
    var cache: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer cache.deinit(a);
    var expanded: usize = 0;
    var references: usize = 0;
    const out = try a.dupe(Value, messages.array);
    for (out) |*slot| {
        const content = slot.get("content") orelse continue;
        if (!hasReference(content)) continue;
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        defer seen.deinit(a);
        var count: usize = 0;
        var parts: std.ArrayList(Value) = .empty;
        var texts: std.ArrayList([]const u8) = .empty;
        for (content.array) |part| {
            if (!part.typeIs("tool_reference")) {
                try parts.append(a, part);
                if (part.typeIs("text")) if (part.get("text")) |t| if (t == .string) try texts.append(a, t.string);
                continue;
            }
            count += 1;
            references += 1;
            if (count > @import("messages.zig").max_tool_references or references > @import("messages.zig").max_request_tool_references) return cx.refuse("too many tool references (64 per message, 1024 per request)");
            const n = part.get("name") orelse Value.null;
            if (n != .string or n.string.len == 0) return cx.refuse("a tool_reference part must name a tool");
            const name = n.string;
            const unique = try seen.getOrPut(a, name);
            if (unique.found_existing) continue;
            const f = specs.get(name) orelse return cx.fail(.request, "Tool reference '{s}' not found in available tools", .{name});
            const cached = try cache.getOrPut(a, name);
            if (!cached.found_existing) cached.value_ptr.* = if (template_reads)
                try json.stringify(a, f, .{ .ascii = false })
            else
                try spelled(a, f);
            const text = cached.value_ptr.*;
            if (text.len >= 8 << 20 or expanded > (8 << 20) - text.len - 1)
                return cx.refuse("expanded tool references exceed 8 MiB");
            expanded += text.len + 1;
            if (template_reads) {
                try parts.append(a, part);
                continue;
            }
            try parts.append(a, try textPart(a, text));
            try texts.append(a, text);
        }
        const copy = try json.copyObject(a, slot.object);
        const all_text = texts.items.len == parts.items.len;
        try copy.put(a, "content", if (!template_reads and all_text) .{ .string = try std.mem.join(a, "\n", texts.items) } else .{ .array = parts.items });
        slot.* = .{ .object = copy };
    }
    return .{ .array = out };
}
