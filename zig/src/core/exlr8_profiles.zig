//! Generic v2/v4 profile metadata; safetensors manifests retain their qheal and bundled-slice payloads.
const std = @import("std");
const meta = @import("exlr8_metadata.zig");
const T = @import("exlr8_codec.zig").Trellis;
const Value = std.json.Value;
pub const Proj = enum { gate, up, down };

pub const Document = struct {
    root: std.json.ObjectMap,
    name: []const u8,
    layers: std.json.ObjectMap,
    dense: ?std.json.ObjectMap,
    payload: ?meta.View = null,

    pub fn parse(arena: std.mem.Allocator, text: []const u8) !Document {
        const root = try meta.object(try std.json.parseFromSliceLeaky(Value, arena, text, .{}));
        const format = try meta.string(root.get("format"));
        const v4 = std.mem.eql(u8, format, "exlr8-v4-manifest");
        if (!v4 and !std.mem.eql(u8, format, "exlr8-v2-manifest")) return error.UnsupportedExlr8Manifest;
        if (root.get("requires")) |requirements| {
            try validateRequires(requirements);
        } else if (v4) return error.MissingExlr8Requirements;
        const d: Document = .{ .root = root, .name = try meta.string(root.get("name")), .layers = try meta.object(root.get("layers")), .dense = if (root.get("dense")) |value| try meta.object(value) else null };
        var layers = d.layers.iterator();
        while (layers.next()) |item| {
            _ = std.fmt.parseInt(u16, item.key_ptr.*, 10) catch return error.BadExlr8Layer;
            try validateLayer(try meta.object(item.value_ptr.*), !v4);
        }
        if (d.dense) |dense| {
            var iter = dense.iterator();
            while (iter.next()) |layer| {
                _ = std.fmt.parseInt(u16, layer.key_ptr.*, 10) catch return error.BadExlr8Layer;
                var matrices = (try meta.object(layer.value_ptr.*)).iterator();
                while (matrices.next()) |matrix| _ = try meta.width(matrix.value_ptr.*);
            }
        }
        return d;
    }
    pub fn fromView(arena: std.mem.Allocator, view: meta.View) !Document {
        if (!std.mem.eql(u8, try meta.string(view.meta.get("format")), "exlr8-v4-manifest"))
            return error.UnsupportedExlr8Manifest;
        var d = try parse(arena, try meta.string(view.meta.get("manifest")));
        if (view.meta.get("name")) |name| if (!std.mem.eql(u8, d.name, try meta.string(name)))
            return error.Exlr8ManifestIdentity;
        if (view.meta.get("set_id")) |set| if (d.root.get("set_id")) |wanted| {
            if (!std.mem.eql(u8, try meta.string(set), try meta.string(wanted))) return error.Exlr8ManifestIdentity;
        };
        _ = try @import("exlr8_qheal.zig").Overlay.init(view);
        d.payload = view;
        return d;
    }
    pub fn selected(d: Document, layer: usize, expert: ?usize, proj: Proj, unit: usize) !meta.Store {
        var buf: [32]u8 = undefined;
        const widths = try meta.object(d.layers.get(try std.fmt.bufPrint(&buf, "{d}", .{layer})));
        const object = if (expert == null) try meta.object(widths.get("shared")) else widths;
        const value = object.get(@tagName(proj)) orelse return error.MissingExlr8Projection;
        if (value != .array) return meta.Store.parse(value);
        if (expert) |e| {
            const row = try meta.array(value);
            if (e >= row.len) return error.BadExlr8Expert;
            return if (proj == .down) meta.Store.parse(row[e]) else at(row[e], unit);
        }
        return if (proj == .down) meta.Store.parse(value) else at(value, unit);
    }
    pub fn denseWidth(d: Document, layer: usize, name: []const u8) !u8 {
        var buf: [32]u8 = undefined;
        const dense = d.dense orelse return error.MissingExlr8DenseWidth;
        const widths = try meta.object(dense.get(try std.fmt.bufPrint(&buf, "{d}", .{layer})) orelse return error.MissingExlr8DenseWidth);
        return meta.width(widths.get(name) orelse return error.MissingExlr8DenseWidth);
    }
    fn at(value: Value, unit: usize) !meta.Store {
        const row = try meta.array(value);
        if (unit >= row.len) return error.BadExlr8Unit;
        return meta.Store.parse(row[unit]);
    }
};

fn checkRow(value: Value, count: ?usize) !usize {
    const row = try meta.array(value);
    if (row.len == 0 or (count != null and row.len != count.?)) return error.BadExlr8Widths;
    for (row) |item| _ = try meta.Store.parse(item);
    return row.len;
}
fn validateLayer(layer: std.json.ObjectMap, scalars: bool) !void {
    if (scalars and (layer.get("down") orelse return error.MissingExlr8Projection) != .array) {
        for ([_][]const u8{ "up", "down" }) |name| _ = try meta.Store.parse(layer.get(name) orelse return error.MissingExlr8Projection);
        if (layer.get("gate")) |value| _ = try meta.Store.parse(value);
        if (layer.get("shared")) |value| {
            const shared = try meta.object(value);
            for ([_][]const u8{ "up", "down" }) |name| _ = try meta.Store.parse(shared.get(name) orelse return error.MissingExlr8Projection);
            if (shared.get("gate")) |gate| _ = try meta.Store.parse(gate);
        }
        return;
    }
    const down = try meta.array(layer.get("down"));
    if (down.len == 0) return error.BadExlr8Widths;
    for (down) |value| _ = try meta.Store.parse(value);
    var units: ?usize = null;
    for ([_][]const u8{ "gate", "up" }) |name| {
        if (std.mem.eql(u8, name, "gate") and !layer.contains(name)) continue;
        const grid = try meta.array(layer.get(name));
        if (grid.len != down.len) return error.BadExlr8Widths;
        for (grid) |row| units = try checkRow(row, units);
    }
    if (layer.get("shared")) |value| {
        const shared = try meta.object(value);
        var shared_units: ?usize = null;
        for ([_][]const u8{ "up", "gate" }) |name| {
            if (std.mem.eql(u8, name, "gate") and !shared.contains(name)) continue;
            shared_units = try checkRow(shared.get(name) orelse return error.MissingExlr8Projection, shared_units);
        }
        _ = try meta.Store.parse(shared.get("down") orelse return error.MissingExlr8Projection);
    }
}

pub fn validateRequires(value: Value) !void {
    const requirements = try meta.object(value);
    var keys = requirements.iterator();
    while (keys.next()) |key| {
        for ([_][]const u8{ "trellis", "stores", "mixing" }) |known| {
            if (std.mem.eql(u8, key.key_ptr.*, known)) break;
        } else return error.UnsupportedExlr8Requirement;
    }
    var previous: []const u8 = "";
    for (try meta.array(requirements.get("trellis"))) |entry| {
        const text = try meta.string(entry);
        if (std.mem.order(u8, previous, text) != .lt) return error.BadExlr8Requirements;
        previous = text;
        var fields = std.mem.tokenizeScalar(u8, text, ' ');
        const width = fields.next() orelse return error.BadExlr8Requirements;
        const book = try T.Book.parse(fields.next() orelse return error.BadExlr8Requirements);
        if (fields.next() != null) return error.BadExlr8Requirements;
        _ = try T.parse(width, book);
    }
    previous = "";
    for (try meta.array(requirements.get("stores"))) |entry| {
        const text = try meta.string(entry);
        if (std.mem.order(u8, previous, text) != .lt) return error.BadExlr8Requirements;
        previous = text;
        if (try meta.Store.named(text) == .trellis) return error.BadExlr8Requirements;
    }
    const mixing = try meta.string(requirements.get("mixing"));
    for ([_][]const u8{ "none", "width", "expert" }) |known| {
        if (std.mem.eql(u8, mixing, known)) break;
    } else return error.UnsupportedExlr8Mixing;
}
