//! Kimi XTML's JSON literals and tool-result ordering, adapted from Moonshot AI's K3.1 release encoding_k3.py.

// Copyright (c) 2026 Moonshot AI; release license: LICENSES/Kimi-K3.1-Pro.txt.
const std = @import("std");
const json = @import("json");
const V = json.Value;
const A = std.mem.Allocator;

pub fn fieldIs(v: V, key: []const u8, want: []const u8) bool {
    return std.mem.eql(u8, v.strField(key) orelse return false, want);
}

pub const Argument = struct { key: []const u8, kind: []const u8, text: []const u8 };
pub const Arguments = struct { items: []const Argument = &.{}, raw: ?[]const u8 = null };

pub fn sorted(a: A, v: V) error{OutOfMemory}!V {
    if (v == .array) {
        const out = try a.alloc(V, v.array.len);
        for (v.array, out) |item, *dest| dest.* = try sorted(a, item);
        return .{ .array = out };
    }
    if (v != .object) return v;
    const keys = try a.dupe([]const u8, v.object.keys());
    std.mem.sort([]const u8, keys, {}, struct {
        fn less(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.less);
    const out = try json.newObject(a);
    try out.ensureTotalCapacity(a, keys.len);
    for (keys) |key| out.putAssumeCapacity(key, try sorted(a, v.object.get(key).?));
    return .{ .object = out };
}

pub fn kind(v: V) []const u8 {
    return switch (v) {
        .bool => "boolean",
        .null => "null",
        .int, .float => "number",
        .string => "string",
        .object => "object",
        .array => "array",
    };
}

pub fn text(a: A, v: V) ![]const u8 {
    return if (v == .string) v.string else json.stringify(a, v, .{ .ascii = false });
}

const simd_lanes = 16;
const SimdVec = @Vector(simd_lanes, u8);

fn space(s: []const u8, at: *usize) void {
    var i = at.*;
    while (i < s.len) : (i += 1) {
        const c = s[i];
        if (c != ' ' and c != '\t' and c != '\r' and c != '\n') break;
    }
    at.* = i;
}

fn findQuoteOrSlash(s: []const u8, start: usize) ?usize {
    var i = start;
    while (s.len - i >= simd_lanes) : (i += simd_lanes) {
        const blk: SimdVec = s[i..][0..simd_lanes].*;
        const hit = (blk == @as(SimdVec, @splat('"'))) | (blk == @as(SimdVec, @splat('\\')));
        const bits: u16 = @bitCast(hit);
        if (bits != 0) return i + @ctz(bits);
    }
    while (i < s.len) : (i += 1) {
        if (s[i] == '"' or s[i] == '\\') return i;
    }
    return null;
}

fn hasControlByte(s: []const u8) bool {
    var i: usize = 0;
    while (s.len - i >= simd_lanes) : (i += simd_lanes) {
        const blk: SimdVec = s[i..][0..simd_lanes].*;
        const bits: u16 = @bitCast(blk < @as(SimdVec, @splat(0x20)));
        if (bits != 0) return true;
    }
    for (s[i..]) |c| if (c < 0x20) return true;
    return false;
}

/// One raw JSON value's end; its original non-string bytes must survive argument rendering.
fn valueEnd(s: []const u8, start: usize) ?usize {
    var at = start;
    var depth: usize = 0;
    var quoted = false;
    while (at < s.len) : (at += 1) {
        if (quoted) {
            const next = findQuoteOrSlash(s, at) orelse return null;
            at = next;
            if (s[at] == '\\') {
                at += 1;
                if (at >= s.len) return null;
            } else {
                quoted = false;
                if (depth == 0) return at + 1;
            }
            continue;
        }
        switch (s[at]) {
            '"' => quoted = true,
            '{', '[' => depth += 1,
            '}', ']' => {
                if (depth == 0) break;
                depth -= 1;
                if (depth == 0) return at + 1;
            },
            ',', ' ', '\t', '\r', '\n' => if (depth == 0) {
                break;
            },
            else => {},
        }
    }
    return if (quoted or depth != 0 or at == start) null else at;
}

/// Python's JSONDecoder(strict=False) permits literal control bytes in strings.
fn decode(a: A, s: []const u8) !?V {
    var text_in = s;
    var escaped: std.ArrayList(u8) = .empty;
    if (hasControlByte(s)) {
        const hex = "0123456789abcdef";
        var quoted = false;
        var slash = false;
        var copy_from: usize = 0;
        for (s, 0..) |c, i| {
            if (quoted and !slash and c < 32) {
                if (escaped.capacity == 0) try escaped.ensureTotalCapacity(a, s.len + 16);
                if (i > copy_from) try escaped.appendSlice(a, s[copy_from..i]);
                try escaped.appendSlice(a, &.{ '\\', 'u', '0', '0', hex[c >> 4], hex[c & 15] });
                copy_from = i + 1;
            }
            if (c == '"' and !slash) quoted = !quoted;
            slash = quoted and c == '\\' and !slash;
        }
        if (copy_from > 0) {
            if (copy_from < s.len) try escaped.appendSlice(a, s[copy_from..]);
            text_in = escaped.items;
        }
    }
    return switch (try json.parse(a, text_in)) {
        .ok => |v| v,
        .err => null,
    };
}

fn objectArgs(a: A, s: []const u8) !?[]const Argument {
    var at: usize = 0;
    space(s, &at);
    if (at >= s.len or s[at] != '{') return null;
    at += 1;
    space(s, &at);
    var out: std.ArrayList(Argument) = .empty;
    if (at < s.len and s[at] == '}') return out.items;
    while (at < s.len) {
        const key_end = valueEnd(s, at) orelse return null;
        const key = (try decode(a, s[at..key_end])) orelse return null;
        if (key != .string) return null;
        at = key_end;
        space(s, &at);
        if (at >= s.len or s[at] != ':') return null;
        at += 1;
        space(s, &at);
        const end = valueEnd(s, at) orelse return null;
        const v = (try decode(a, s[at..end])) orelse return null;
        try out.append(a, .{ .key = key.string, .kind = kind(v), .text = if (v == .string) v.string else s[at..end] });
        at = end;
        space(s, &at);
        if (at < s.len and s[at] == '}') return out.items;
        if (at >= s.len or s[at] != ',') return null;
        at += 1;
        space(s, &at);
    }
    return null;
}

pub fn arguments(a: A, v: V) !Arguments {
    if (v == .null) return .{};
    if (v == .string) {
        if (v.string.len == 0) return .{};
        return if (try objectArgs(a, v.string)) |items| .{ .items = items } else .{ .raw = v.string };
    }
    if (v != .object) return error.BadKimiArguments;
    const out = try a.alloc(Argument, v.object.count());
    for (v.object.keys(), v.object.values(), out) |key, item, *dest|
        dest.* = .{ .key = key, .kind = kind(item), .text = try text(a, item) };
    return .{ .items = out };
}

pub const Match = struct { position: usize, name: ?[]const u8 };

pub fn matched(calls: []const V, id: V) ?Match {
    if (id != .string) return null;
    for (calls, 0..) |call, i| {
        const key = call.strField("id") orelse continue;
        if (!std.mem.eql(u8, key, id.string)) continue;
        const function = call.get("function") orelse call;
        return .{ .position = i + 1, .name = function.strField("name") };
    }
    return null;
}

/// A fully matched run is ordered by call id; unmatched runs keep their original order and names.
pub fn orderResults(a: A, messages: []const V) ![]const V {
    var out: std.ArrayList(V) = .empty;
    try out.ensureTotalCapacity(a, messages.len);
    var index: std.StringHashMapUnmanaged(Match) = .empty;
    defer index.deinit(a);
    var at: usize = 0;
    while (at < messages.len) {
        const m = messages[at];
        if (fieldIs(m, "role", "assistant")) {
            index.clearRetainingCapacity();
            const calls = if (m.get("tool_calls")) |v| v.items() orelse &.{} else &.{};
            for (calls, 0..) |call, i| {
                const id = call.strField("id") orelse continue;
                const entry = try index.getOrPut(a, id);
                if (!entry.found_existing) entry.value_ptr.* = .{
                    .position = i + 1,
                    .name = (call.get("function") orelse call).strField("name"),
                };
            }
        }
        if (!fieldIs(m, "role", "tool")) {
            out.appendAssumeCapacity(m);
            at += 1;
            continue;
        }
        const start = at;
        const Ranked = struct {
            item: V,
            hit: Match,
            ordinal: usize,
            fn less(_: void, x: @This(), y: @This()) bool {
                return if (x.hit.position == y.hit.position) x.ordinal < y.ordinal else x.hit.position < y.hit.position;
            }
        };
        var run: std.ArrayList(Ranked) = .empty;
        defer run.deinit(a);
        var all = true;
        while (at < messages.len and fieldIs(messages[at], "role", "tool")) : (at += 1) {
            const id = messages[at].get("tool_call_id") orelse messages[at].get("id") orelse .null;
            const hit = if (id == .string) index.get(id.string) else null;
            if (hit) |h| try run.append(a, .{ .item = messages[at], .hit = h, .ordinal = at }) else all = false;
        }
        if (!all) {
            out.appendSliceAssumeCapacity(messages[start..at]);
            continue;
        }
        std.mem.sort(Ranked, run.items, {}, Ranked.less);
        for (run.items) |ranked| {
            const item = ranked.item;
            const hit = ranked.hit;
            var resolved = item;
            if (hit.name) |name| {
                resolved = .{ .object = try json.copyObject(a, item.object) };
                try resolved.object.put(a, "tool", .{ .string = name });
                if (resolved.has("name")) try resolved.object.put(a, "name", .{ .string = name });
            }
            out.appendAssumeCapacity(resolved);
        }
    }
    return out.items;
}
