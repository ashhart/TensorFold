//! Width-selected dense matrices and row ranges of large split matrices retain the full record shape.
const std = @import("std");
const d = @import("exlr8_dense.zig");
const meta = @import("exlr8_metadata.zig");
const profiles = @import("exlr8_profiles.zig");
pub fn selected(view: meta.View, arena: std.mem.Allocator, name: []const u8, document: profiles.Document, layer: usize) !d.Matrix {
    var buf: [512]u8 = undefined;
    if (view.get(try std.fmt.bufPrint(&buf, "{s}.record", .{name})) != null) {
        if (document.denseWidth(layer, name)) |_| return error.UnexpectedExlr8DenseWidth else |err| {
            if (err != error.MissingExlr8DenseWidth and err != error.MissingExlr8Metadata) return err;
        }
        return d.Matrix.fromView(view, arena, name);
    }
    const width = try document.denseWidth(layer, name);
    var width_name: [16]u8 = undefined;
    const target = try std.fmt.allocPrint(arena, "{s}.{s}", .{ name, try (meta.Store{ .trellis = width }).name(&width_name) });
    var shape: ?d.Record = null;
    var found = false;
    for (view.names.keys()) |key| {
        if (!std.mem.startsWith(u8, key, name) or key.len <= name.len + 2 or key[name.len] != '.' or
            !std.mem.endsWith(u8, key, ".record")) continue;
        const base = key[0 .. key.len - 7];
        const suffix = base[name.len + 1 ..];
        const store = meta.Store.named(suffix) catch continue;
        if (store != .trellis) return error.BadExlr8DenseWidth;
        const matrix = try d.Matrix.fromView(view, arena, base);
        if (matrix.record.format != .trellis or matrix.record.halfWidth() != store.trellis) return error.BadExlr8DenseWidth;
        if (shape) |r| {
            if (r.in != matrix.record.in or r.out != matrix.record.out or r.side != matrix.record.side or
                r.channels != matrix.record.channels) return error.Exlr8DenseWidthDisagreement;
        } else shape = matrix.record;
        if (std.mem.eql(u8, base, target)) found = true;
    }
    if (!found) return error.Exlr8DenseWidthNotStored;
    return d.Matrix.fromView(view, arena, target);
}
pub const Split = struct {
    full: d.Record,
    first: usize,
    end: usize,
    parts: usize,
    matrix: d.Matrix,
    pub fn fromView(view: meta.View, arena: std.mem.Allocator, name: []const u8) !Split {
        var buf: [512]u8 = undefined;
        const tensor = view.get(try std.fmt.bufPrint(&buf, "{s}.record", .{name})) orelse return error.MissingExlr8Tensor;
        const full = try @import("exlr8_descriptions.zig").parse(view, arena, name, tensor);
        var range = std.mem.splitScalar(u8, try meta.string(view.meta.get("rows")), '-');
        const first = std.fmt.parseInt(usize, range.next() orelse return error.BadExlr8Split, 10) catch return error.BadExlr8Split;
        const end = std.fmt.parseInt(usize, range.next() orelse return error.BadExlr8Split, 10) catch return error.BadExlr8Split;
        const parts = std.fmt.parseInt(usize, try meta.string(view.meta.get("parts")), 10) catch return error.BadExlr8Split;
        if (range.next() != null or first % 128 != 0 or first >= end or end > full.out or parts == 0) return error.BadExlr8Split;
        var partial = full;
        partial.out = end - first;
        if (full.side == .input and (full.format == .trellis or full.format == .int4 or full.format == .int8 or full.format == .fp8_b32))
            return error.Exlr8SplitNeedsRowMajorData;
        return .{ .full = full, .first = first, .end = end, .parts = parts, .matrix = try d.Matrix.fromRecord(view, arena, name, partial) };
    }
};
