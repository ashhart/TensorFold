//! Hide literal audio prefixes from template parsing, then restore their bytes as ordinary request text.
const std = @import("std");
const json = @import("json");
const mt = @import("model_text.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;

pub const View = struct {
    messages: Value,
    locator: []const u8,
    marker: ?[]const u8 = null,

    pub fn restore(v: View, a: Allocator, rendered: mt.Rendered) !mt.Rendered {
        const marker = v.marker orelse return rendered;
        if (std.mem.indexOf(u8, rendered.text, marker) == null) return rendered;
        var from: usize = 0;
        while (std.mem.indexOfPos(u8, rendered.text, from, marker)) |at| {
            var plain = false;
            for (rendered.spans) |p| if (p[0] <= at and p[1] >= at + marker.len) {
                plain = true;
                break;
            };
            if (!plain) return error.Template;
            from = at + marker.len;
        }
        const spans = try a.alloc(mt.Span, rendered.spans.len);
        for (rendered.spans, spans) |p, *out| out.* = .{ try position(rendered.text, marker, v.locator.len, p[0]), try position(rendered.text, marker, v.locator.len, p[1]) };
        const segments = try a.alloc(mt.Segment, rendered.segments.len);
        for (rendered.segments, segments) |p, *out| out.* = .{ .end = try position(rendered.text, marker, v.locator.len, p.end), .allow_special = p.allow_special };
        return .{ .text = try std.mem.replaceOwned(u8, a, rendered.text, marker, v.locator), .spans = spans, .segments = segments };
    }
};

fn position(text: []const u8, marker: []const u8, size: usize, pos: usize) error{Template}!usize {
    var from: usize = 0;
    var result = pos;
    while (std.mem.indexOfPos(u8, text, from, marker)) |at| {
        if (pos <= at) break;
        if (pos < at + marker.len) return error.Template;
        result = result - marker.len + size;
        from = at + marker.len;
    }
    return result;
}

fn contains(v: Value, needle: []const u8) bool {
    return switch (v) {
        .string => |s| std.mem.indexOf(u8, s, needle) != null,
        .array => |list| blk: {
            for (list) |item| if (contains(item, needle)) break :blk true;
            break :blk false;
        },
        .object => |o| blk: {
            for (o.keys(), o.values()) |key, item| if (std.mem.indexOf(u8, key, needle) != null or contains(item, needle)) break :blk true;
            break :blk false;
        },
        else => false,
    };
}

fn replace(a: Allocator, content: Value, locator: []const u8, marker: []const u8) !Value {
    if (content == .string) return .{ .string = try std.mem.replaceOwned(u8, a, content.string, locator, marker) };
    if (content != .array) return content;
    const parts = try a.dupe(Value, content.array);
    for (parts) |*p| if (p.typeIs("text")) {
        const text = p.get("text") orelse continue;
        const o = try json.copyObject(a, p.object);
        try o.put(a, "text", try replace(a, text, locator, marker));
        p.* = .{ .object = o };
    };
    return .{ .array = parts };
}

pub fn prepare(a: Allocator, messages: Value, locator: []const u8, text: mt.Text, options: mt.RenderOptions) !View {
    var out: View = .{ .messages = messages, .locator = locator };
    if (locator.len == 0 or messages != .array or !contains(messages, locator)) return out;
    var used: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer used.deinit(a);
    for ([_]Value{ messages, options.tools orelse .null, options.tool_choice orelse .null, options.response_format orelse .null, options.hidden_tools orelse .null }) |v| try collect(a, &used, v);
    try scan(a, &used, text.templateSource());
    if (text.templateParts()) |parts| for (parts) |part| try scan(a, &used, part);
    var serial: u64 = 0;
    while (used.contains(serial)) : (serial += 1) {}
    const marker = try std.fmt.allocPrint(a, "___{d:0>16}___", .{serial});
    const list = try a.dupe(Value, messages.array);
    for (list) |*m| {
        const content = m.get("content") orelse continue;
        const o = try json.copyObject(a, m.object);
        try o.put(a, "content", try replace(a, content, locator, marker));
        m.* = .{ .object = o };
    }
    out.messages = .{ .array = list };
    out.marker = marker;
    return out;
}

fn scan(a: Allocator, used: *std.AutoHashMapUnmanaged(u64, void), s: []const u8) Allocator.Error!void {
    var at: usize = 0;
    while (std.mem.indexOfPos(u8, s, at, "___")) |i| {
        at = i + 1;
        if (s.len - i < 22 or !std.mem.eql(u8, s[i + 19 .. i + 22], "___")) continue;
        const number = s[i + 3 .. i + 19];
        var valid = true;
        for (number) |c| {
            if (!std.ascii.isDigit(c)) {
                valid = false;
                break;
            }
        }
        if (valid) {
            try used.put(a, std.fmt.parseInt(u64, number, 10) catch unreachable, {});
        }
    }
}

fn collect(a: Allocator, used: *std.AutoHashMapUnmanaged(u64, void), v: Value) Allocator.Error!void {
    switch (v) {
        .string => |s| try scan(a, used, s),
        .array => |list| for (list) |item| {
            try collect(a, used, item);
        },
        .object => |o| for (o.keys(), o.values()) |key, item| {
            try scan(a, used, key);
            try collect(a, used, item);
        },
        else => {},
    }
}
