//! Strict readers for Day-0 image configs: exact JSON types and bounds, a missing field apart from a malformed one.
const std = @import("std");

pub const Error = error{ BadConfig, MissingField, BadField };

/// The top-level object of a parsed config; any other JSON value is a malformed config.
pub fn object(v: std.json.Value) Error!std.json.ObjectMap {
    return if (v == .object) v.object else error.BadConfig;
}

/// A whole number within [min, max]; floats, strings, booleans and null are malformed.
pub fn int(o: std.json.ObjectMap, key: []const u8, min: u32, max: u32) Error!u32 {
    const v = o.get(key) orelse return error.MissingField;
    return intValue(v, min, max);
}

/// As int, with `default` when the key is absent or null.
pub fn intOr(o: std.json.ObjectMap, key: []const u8, default: u32, min: u32, max: u32) Error!u32 {
    const v = o.get(key) orelse return default;
    if (v == .null) return default;
    return intValue(v, min, max);
}

fn intValue(v: std.json.Value, min: u32, max: u32) Error!u32 {
    if (v != .integer or v.integer < min or v.integer > max) return error.BadField;
    return @intCast(v.integer);
}

/// A finite number (integer or float) strictly above `above` and at most `max`.
pub fn number(o: std.json.ObjectMap, key: []const u8, above: f64, max: f64) Error!f64 {
    const v = o.get(key) orelse return error.MissingField;
    return numberValue(v, above, max);
}

/// As number, with `default` when the key is absent or null.
pub fn numberOr(o: std.json.ObjectMap, key: []const u8, default: f64, above: f64, max: f64) Error!f64 {
    const v = o.get(key) orelse return default;
    if (v == .null) return default;
    return numberValue(v, above, max);
}

/// A JSON number as f64: integers convert exactly within 2^53; nothing else is a number.
pub fn numberValue(v: std.json.Value, above: f64, max: f64) Error!f64 {
    const x: f64 = switch (v) {
        .integer => |i| if (@abs(i) <= 1 << 53) @floatFromInt(i) else return error.BadField,
        .float => |f| f,
        else => return error.BadField,
    };
    if (!std.math.isFinite(x) or !(x > above) or x > max) return error.BadField;
    return x;
}

/// A boolean, `default` when absent or null.
pub fn flagOr(o: std.json.ObjectMap, key: []const u8, default: bool) Error!bool {
    const v = o.get(key) orelse return default;
    return switch (v) {
        .bool => |b| b,
        .null => default,
        else => error.BadField,
    };
}

/// A required boolean.
pub fn flag(o: std.json.ObjectMap, key: []const u8) Error!bool {
    const v = o.get(key) orelse return error.MissingField;
    return if (v == .bool) v.bool else error.BadField;
}

/// A non-empty string.
pub fn text(o: std.json.ObjectMap, key: []const u8) Error![]const u8 {
    const v = o.get(key) orelse return error.MissingField;
    if (v != .string or v.string.len == 0) return error.BadField;
    return v.string;
}

/// An array of whole numbers within [min, max], between 1 and out.len entries; returns the filled prefix of `out`.
pub fn ints(o: std.json.ObjectMap, key: []const u8, out: []u32, min: u32, max: u32) Error![]u32 {
    const v = o.get(key) orelse return error.MissingField;
    if (v != .array or v.array.items.len == 0 or v.array.items.len > out.len) return error.BadField;
    for (v.array.items, out[0..v.array.items.len]) |item, *slot| slot.* = try intValue(item, min, max);
    return out[0..v.array.items.len];
}

/// The config's `_class_name`, which must equal `want`, else `mismatch`.
pub fn class(o: std.json.ObjectMap, want: []const u8, comptime mismatch: anyerror) !void {
    const name = o.get("_class_name") orelse return error.BadConfig;
    if (name != .string) return error.BadConfig;
    if (!std.mem.eql(u8, name.string, want)) return mismatch;
}

test "Day-0 image fields: whole numbers, bounds and absence are told apart" {
    const t = std.testing;
    const doc = try std.json.parseFromSlice(std.json.Value, t.allocator,
        \\{"a": 4, "b": 4.0, "c": "4", "d": -1, "e": null, "f": [2, 4], "g": [], "i": true, "j": 9007199254740993}
    , .{});
    defer doc.deinit();
    const o = try object(doc.value);
    try t.expectEqual(@as(u32, 4), try int(o, "a", 1, 8));
    try t.expectError(error.BadField, int(o, "a", 5, 8));
    try t.expectError(error.BadField, int(o, "b", 1, 8));
    try t.expectError(error.BadField, int(o, "c", 1, 8));
    try t.expectError(error.BadField, int(o, "d", 0, 8));
    try t.expectError(error.MissingField, int(o, "z", 1, 8));
    try t.expectError(error.BadField, int(o, "e", 1, 8));
    try t.expectEqual(@as(u32, 3), try intOr(o, "e", 3, 1, 8));
    try t.expectEqual(@as(u32, 3), try intOr(o, "z", 3, 1, 8));
    try t.expectEqual(@as(f64, 4), try number(o, "b", 0, 8));
    try t.expectEqual(@as(f64, 4), try number(o, "a", 0, 8));
    try t.expectError(error.BadField, number(o, "a", 4, 8));
    try t.expectError(error.BadField, number(o, "c", 0, 8));
    try t.expectError(error.BadField, number(o, "j", 0, std.math.floatMax(f64)));
    try t.expectError(error.BadField, flagOr(o, "a", false));
    try t.expectEqual(true, try flagOr(o, "i", false));
    try t.expectEqual(false, try flagOr(o, "e", false));
    try t.expectEqual(true, try flag(o, "i"));
    try t.expectError(error.BadField, flag(o, "e"));
    try t.expectError(error.MissingField, flag(o, "z"));
    var out: [2]u32 = undefined;
    try t.expectEqualSlices(u32, &.{ 2, 4 }, try ints(o, "f", &out, 1, 8));
    try t.expectError(error.BadField, ints(o, "g", &out, 1, 8));
    var one: [1]u32 = undefined;
    try t.expectError(error.BadField, ints(o, "f", &one, 1, 8));
    try t.expectError(error.BadField, ints(o, "f", &out, 3, 8));
    try t.expectError(error.BadConfig, object(.{ .integer = 1 }));
}
