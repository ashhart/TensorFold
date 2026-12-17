//! Shared validation helpers for pipeline_registry.zig.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// A component name from a hub file, printable and short enough to name in a refusal.
pub fn shownName(a: Allocator, name: []const u8) ![]const u8 {
    if (name.len == 0) return a.dupe(u8, "<empty>");
    if (name.len > 64) return a.dupe(u8, "<over 64 bytes>");
    for (name) |ch| if (ch < 0x20 or ch >= 0x7f) return a.dupe(u8, "<unprintable>");
    return a.dupe(u8, name);
}

pub fn safeName(name: []const u8) bool {
    if (name.len == 0 or name.len > 128) return false;
    if (name[0] == '.' or name[0] == ' ' or name[name.len - 1] == '.' or name[name.len - 1] == ' ') return false;
    if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return false;
    for (name) |ch| {
        if (ch <= 0x20 or ch >= 0x7f) return false;
        if (ch == '/' or ch == '\\' or ch == ':') return false;
    }
    return true;
}

pub fn componentPair(value: std.json.Value) bool {
    if (value != .array or value.array.items.len != 2) return false;
    for (value.array.items) |item| if (item != .string or item.string.len == 0) return false;
    return true;
}

pub fn optionalPair(value: std.json.Value) bool {
    if (componentPair(value)) return true;
    if (value != .array or value.array.items.len != 2) return false;
    return value.array.items[0] == .null and value.array.items[1] == .null;
}

pub fn scalar(value: std.json.Value) bool {
    return switch (value) {
        .bool, .integer, .float, .number_string, .string => true,
        else => false,
    };
}
