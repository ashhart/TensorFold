//! Day-0 model detection: which dormant image family a checkpoint's model_index.json and transformer config name.
const std = @import("std");
const f = @import("fields.zig");
const flux = @import("flux3_klein.zig");
const qwen = @import("qwen_image_2_1.zig");
const scheduler = @import("scheduler.zig");

pub const Family = enum { flux3_klein, qwen_image_2_1 };

/// Nothing routes a checkpoint here: the serving registry still refuses both pipeline classes as unregistered.
pub const served = false;

pub const Entry = struct { family: Family, pipeline_class: []const u8, transformer_class: []const u8 };

pub const entries = [_]Entry{
    .{ .family = .flux3_klein, .pipeline_class = flux.pipeline_class, .transformer_class = flux.transformer_class },
    .{ .family = .qwen_image_2_1, .pipeline_class = qwen.pipeline_class, .transformer_class = qwen.transformer_class },
};

pub fn entry(family: Family) Entry {
    return entries[@backingInt(family)];
}

/// The family whose pipeline class is exactly `name` (case-sensitive), else null.
pub fn byPipeline(name: []const u8) ?Family {
    for (entries) |e| if (std.mem.eql(u8, e.pipeline_class, name)) return e.family;
    return null;
}

/// The family whose transformer class is exactly `name` (case-sensitive), else null.
pub fn byTransformer(name: []const u8) ?Family {
    for (entries) |e| if (std.mem.eql(u8, e.transformer_class, name)) return e.family;
    return null;
}

/// The family a model_index.json names, null for any other pipeline; its transformer and scheduler pairs must match.
pub fn index(gpa: std.mem.Allocator, text: []const u8) !?Family {
    const doc = std.json.parseFromSlice(std.json.Value, gpa, text, .{}) catch |e| return if (e == error.OutOfMemory) e else error.BadConfig;
    defer doc.deinit();
    const o = try f.object(doc.value);
    const family = byPipeline(f.text(o, "_class_name") catch return error.BadConfig) orelse return null;
    if (!std.mem.eql(u8, try pairClass(o, "transformer"), entry(family).transformer_class)) return error.ComponentMismatch;
    if (!std.mem.eql(u8, try pairClass(o, "scheduler"), scheduler.class)) return error.ComponentMismatch;
    return family;
}

/// A component entry's class: the second string of a [library, class] pair.
fn pairClass(o: std.json.ObjectMap, key: []const u8) ![]const u8 {
    const v = o.get(key) orelse return error.MissingComponent;
    if (v != .array or v.array.items.len != 2) return error.ComponentNotPair;
    for (v.array.items) |item| if (item != .string or item.string.len == 0) return error.ComponentNotPair;
    return v.array.items[1].string;
}

pub const Detected = union(Family) { flux3_klein: flux.Geometry, qwen_image_2_1: qwen.Geometry };

/// The whole contract: the index names a Day-0 family and its transformer config is a valid geometry of it.
pub fn detect(gpa: std.mem.Allocator, index_text: []const u8, transformer_text: []const u8) !?Detected {
    const family = try index(gpa, index_text) orelse return null;
    return switch (family) {
        .flux3_klein => .{ .flux3_klein = try flux.parse(gpa, transformer_text) },
        .qwen_image_2_1 => .{ .qwen_image_2_1 = try qwen.parse(gpa, transformer_text) },
    };
}
