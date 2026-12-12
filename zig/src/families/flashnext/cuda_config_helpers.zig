//! Config.json value helpers shared by the Flash Next admission checks.
const std = @import("std");
const flashnext_geom = @import("cuda_shape.zig");

/// Settings the kernels fix, absent meaning the value they assume: a whole number, a float, a word or a flag.
pub const Fixed = struct { name: []const u8, value: union(enum) { int: i64, float: f64, word: []const u8, flag: bool } };

pub fn int(o: std.json.ObjectMap, name: []const u8) ?i64 {
    const v = o.get(name) orelse return null;
    return if (v == .integer) v.integer else null;
}

pub fn float(v: std.json.Value) ?f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

pub fn object(o: std.json.ObjectMap, name: []const u8) ?std.json.ObjectMap {
    const v = o.get(name) orelse return null;
    return if (v == .object) v.object else null;
}

/// A value present and not null.
pub fn given(o: std.json.ObjectMap, name: []const u8) ?std.json.Value {
    const v = o.get(name) orelse return null;
    return if (v == .null) null else v;
}

pub fn holds(v: std.json.Value, want: @FieldType(Fixed, "value")) bool {
    return switch (want) {
        .int => |i| v == .integer and v.integer == i,
        .float => |f| float(v) == f,
        .word => |w| v == .string and std.mem.eql(u8, v.string, w),
        .flag => |b| v == .bool and v.bool == b,
    };
}

pub fn parse(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !std.json.Parsed(std.json.Value) {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 24));
    defer gpa.free(bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{ .allocate = .alloc_always });
    if (parsed.value != .object) {
        parsed.deinit();
        return error.UnsupportedCheckpoint;
    }
    return parsed;
}

pub fn textOf(root: std.json.ObjectMap) std.json.ObjectMap {
    return if (root.get("text_config")) |v| (if (v == .object) v.object else root) else root;
}

/// Identify the compiled shape before native CUDA opens the device.
pub fn shapeIn(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !flashnext_geom.Shape {
    const parsed = try parse(gpa, io, dir);
    defer parsed.deinit();
    const text = textOf(parsed.value.object);
    return flashnext_geom.select(int(text, "hidden_size"), int(text, "num_hidden_layers"), int(text, "num_experts")) orelse
        error.UnsupportedFlashNextShape;
}
