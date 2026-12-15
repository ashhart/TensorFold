//! An EXLR8 manifest: the width each routed expert-half (gate/up per 128 channels, down per expert) loads at.

const std = @import("std");
const Io = std.Io;
pub const File = @import("exlr8_profile_file.zig").File;
pub const Overlay = @import("exlr8_qheal.zig").Overlay;
pub const Document = @import("exlr8_profiles.zig").Document;
const ex = @import("exlr8_experts.zig");
const Layer = ex.Layer;

pub const experts = 256;
pub const halves = 16;
pub const layers = 79;

/// One MoE layer's widths, as the manifest's `layers[L]` gives them.
pub const LayerWidths = struct {
    gate: [experts][halves]u8,
    up: [experts][halves]u8,
    down: [experts]u8,
    shared_gate: [halves]u8,
    shared_up: [halves]u8,
    shared_down: u8,
};

pub const Manifest = struct {
    pub const format = "exlr8-v2-manifest";
    pub const max_bytes = 64 << 20;

    arena: std.heap.ArenaAllocator,
    name: []const u8,
    version: []const u8,
    set_id: []const u8,
    layers: [layers]?*LayerWidths,

    pub fn load(gpa: std.mem.Allocator, io: Io, path: []const u8) !Manifest {
        const text = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(max_bytes));
        defer gpa.free(text);
        return parse(gpa, text);
    }

    /// The pack's home manifest, or one derived from its experts indexes when the pack ships none.
    pub fn loadHome(gpa: std.mem.Allocator, io: Io, dir: []const u8, layer_count: usize) !Manifest {
        const path = try std.fmt.allocPrint(gpa, "{s}/manifests/exlr8-manifest-home.json", .{dir});
        defer gpa.free(path);
        return load(gpa, io, path) catch |e| switch (e) {
            error.FileNotFound => try derive(gpa, io, dir, layer_count),
            else => return e,
        };
    }

    /// Every expert-half of `dir`'s MoE layers at the one trellis width in 2..4 its index stores.
    pub fn derive(gpa: std.mem.Allocator, io: Io, dir: []const u8, layer_count: usize) !Manifest {
        var m: Manifest = .{ .arena = .init(gpa), .name = "", .version = "", .set_id = "", .layers = @splat(null) };
        errdefer m.arena.deinit();
        const a = m.arena.allocator();
        for (0..@min(layer_count, layers)) |n| {
            var layer = Layer.openIndex(a, io, dir, @intCast(n)) catch |e| switch (e) {
                error.FileNotFound => continue,
                else => return e,
            };
            defer layer.close(io);
            const w = try a.create(LayerWidths);
            const routed = try storedWidth(&layer, false);
            const shared = try storedWidth(&layer, true);
            for (0..experts) |e| {
                for (0..halves) |h| {
                    w.gate[e][h] = routed;
                    w.up[e][h] = routed;
                }
                w.down[e] = routed;
            }
            for (0..halves) |h| {
                w.shared_gate[h] = shared;
                w.shared_up[h] = shared;
            }
            w.shared_down = shared;
            m.layers[n] = w;
        }
        return m;
    }

    /// The one trellis width in 2..4 the layer's routed or shared experts store, or the named refusal.
    fn storedWidth(layer: *const Layer, shared: bool) !u8 {
        var found: u8 = 0;
        var count: usize = 0;
        for (2..5) |k| {
            const stored = if (shared) layer.shared_widths[2 * k] else layer.widths[2 * k];
            if (!stored) continue;
            count += 1;
            found = @intCast(k);
        }
        if (count == 0) return error.Exlr8ManifestWidthMissing;
        if (count > 1) return error.Exlr8ManifestAmbiguous;
        // the shared expert is index shape.experts, after the routed ones, at its own units
        const first = if (shared) layer.shape.experts else 0;
        const units = if (shared) layer.shared_units else layer.shape.units();
        for (first..first + @as(usize, if (shared) 1 else layer.shape.experts)) |e| for ([_]ex.Proj{ .gate, .up, .down }) |proj| for (0..units) |h| {
            _ = try layer.storeEntry(e, proj, h, .{ .trellis = 2 * found });
        };
        return found;
    }

    pub fn parse(gpa: std.mem.Allocator, text: []const u8) !Manifest {
        var m: Manifest = .{ .arena = .init(gpa), .name = "", .version = "", .set_id = "", .layers = @splat(null) };
        errdefer m.arena.deinit();
        const a = m.arena.allocator();
        const root = try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{});
        const o = if (root == .object) root.object else return error.BadExlr8Manifest;
        const declared = str(o.get("format")) orelse return error.BadExlr8Manifest;
        if (!std.mem.eql(u8, declared, format)) return error.UnsupportedExlr8ManifestFormat;
        m.name = try a.dupe(u8, str(o.get("name")) orelse return error.BadExlr8Manifest);
        m.version = try a.dupe(u8, str(o.get("version")) orelse "");
        m.set_id = try a.dupe(u8, str(o.get("set_id")) orelse "");
        const ls = o.get("layers") orelse return error.BadExlr8Manifest;
        if (ls != .object) return error.BadExlr8Manifest;
        var it = ls.object.iterator();
        while (it.next()) |kv| {
            const n = std.fmt.parseInt(usize, kv.key_ptr.*, 10) catch return error.BadExlr8Manifest;
            if (n >= layers or m.layers[n] != null or kv.value_ptr.* != .object) return error.BadExlr8Manifest;
            const w = try a.create(LayerWidths);
            const l = kv.value_ptr.object;
            try grid(l.get("gate"), &w.gate);
            try grid(l.get("up"), &w.up);
            try row(l.get("down"), &w.down);
            const s = l.get("shared") orelse return error.BadExlr8Manifest;
            if (s != .object) return error.BadExlr8Manifest;
            try row(s.object.get("gate"), &w.shared_gate);
            try row(s.object.get("up"), &w.shared_up);
            w.shared_down = try widthOf(s.object.get("down") orelse return error.BadExlr8Manifest);
            m.layers[n] = w;
        }
        return m;
    }

    pub fn deinit(m: *Manifest) void {
        m.arena.deinit();
        m.* = undefined;
    }

    /// The expert-half's width (expert 256 is the shared expert; down ignores h); null with no experts or out of range.
    pub fn width(m: *const Manifest, layer: usize, expert: usize, proj: enum { gate, up, down }, h: usize) ?u8 {
        if (layer >= layers or expert > experts or (proj != .down and h >= halves)) return null;
        const w = m.layers[layer] orelse return null;
        if (expert == experts) return switch (proj) {
            .gate => w.shared_gate[h],
            .up => w.shared_up[h],
            .down => w.shared_down,
        };
        return switch (proj) {
            .gate => w.gate[expert][h],
            .up => w.up[expert][h],
            .down => w.down[expert],
        };
    }
};

fn str(v: ?std.json.Value) ?[]const u8 {
    const x = v orelse return null;
    return if (x == .string) x.string else null;
}

fn widthOf(v: std.json.Value) !u8 {
    const k = if (v == .integer) v.integer else return error.BadExlr8Manifest;
    if (k < 2 or k > 4) return error.BadExlr8Manifest;
    return @intCast(k);
}

fn row(v: ?std.json.Value, out: []u8) !void {
    const x = v orelse return error.BadExlr8Manifest;
    if (x != .array or x.array.items.len != out.len) return error.BadExlr8Manifest;
    for (x.array.items, out) |item, *o| o.* = try widthOf(item);
}

fn grid(v: ?std.json.Value, out: *[experts][halves]u8) !void {
    const x = v orelse return error.BadExlr8Manifest;
    if (x != .array or x.array.items.len != experts) return error.BadExlr8Manifest;
    for (x.array.items, out) |item, *o| try row(item, o);
}

test "loadHome reads a shipped manifest, and derives one when the pack ships none" {
    const codec = @import("exlr8_codec.zig");
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    try fixture.layerShared(arena.allocator(), tmp.dir, 128, 128, 2, try codec.Trellis.init(8, .mcg), "4");
    const root = try tmp.dir.realPathFileAlloc(io, ".", arena.allocator());
    {
        var m = try Manifest.loadHome(gpa, io, root, 4);
        defer m.deinit();
        try std.testing.expectEqual(@as(?u8, 4), m.width(3, 0, .gate, 0));
        try std.testing.expectEqual(@as(?u8, 4), m.width(3, 1, .down, 15));
        try std.testing.expectEqual(@as(?u8, 4), m.width(3, 2, .up, 7));
        try std.testing.expectEqual(@as(?u8, null), m.width(0, 0, .gate, 0));
        try std.testing.expectEqual(@as(?u8, null), m.width(2, 0, .gate, 0));
    }
    try tmp.dir.createDirPath(io, "manifests");
    var shipped: std.ArrayList(u8) = .empty;
    defer shipped.deinit(gpa);
    try shipped.appendSlice(gpa, "{\"format\":\"exlr8-v2-manifest\",\"name\":\"shipped\",\"set_id\":\"s\",\"layers\":{\"3\":{\"gate\":[");
    for (0..experts) |e| try shipped.print(gpa, "{s}[{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d}]", .{ if (e == 0) "" else ",", 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3 });
    try shipped.appendSlice(gpa, "],\"up\":[");
    for (0..experts) |e| try shipped.appendSlice(gpa, if (e == 0) "[3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3]" else ",[3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3]");
    try shipped.appendSlice(gpa, "],\"down\":[");
    for (0..experts) |e| try shipped.print(gpa, "{s}{d}", .{ if (e == 0) "" else ",", @as(u8, 3) });
    try shipped.appendSlice(gpa, "],\"shared\":{\"gate\":[3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3],\"up\":[3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3],\"down\":3}}}}");
    try tmp.dir.writeFile(io, .{ .sub_path = "manifests/exlr8-manifest-home.json", .data = shipped.items });
    {
        var m = try Manifest.loadHome(gpa, io, root, 4);
        defer m.deinit();
        try std.testing.expectEqual(@as(?u8, 3), m.width(3, 0, .gate, 0));
        try std.testing.expectEqual(@as(?u8, 3), m.width(3, 2, .down, 15));
        try std.testing.expectEqual(@as(?u8, null), m.width(1, 0, .gate, 0));
    }
}

const fixture = @import("exlr8_layer_fixture.zig");

fn group(width_halves: u8, intermediate: usize, widths: []const u8) !fixture.Split.Group {
    return .{ .intermediate = intermediate, .trellis = try @import("exlr8_codec.zig").Trellis.init(width_halves, .mcg), .widths = widths };
}

/// The manifest `derive` makes from layer 3 written as `split`, in a fresh pack.
fn derived(split: fixture.Split) !Manifest {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    try fixture.layerSplit(arena.allocator(), tmp.dir, split);
    return Manifest.derive(std.testing.allocator, io, try tmp.dir.realPathFileAlloc(io, ".", arena.allocator()), 4);
}

test "derive refuses a mixed-width layer and a width outside 2..4 by name" {
    const mixed = try group(8, 128, "4,3");
    try std.testing.expectError(error.Exlr8ManifestAmbiguous, derived(.{ .hidden = 128, .experts = 2, .routed = mixed, .shared = mixed }));
    const wide = try group(8, 128, "6");
    try std.testing.expectError(error.Exlr8ManifestWidthMissing, derived(.{ .hidden = 128, .experts = 2, .routed = wide, .shared = wide }));
    const shared_mixed: fixture.Split = .{ .hidden = 128, .experts = 2, .routed = try group(8, 128, "4"), .shared = try group(8, 128, "4,2") };
    try std.testing.expectError(error.Exlr8ManifestAmbiguous, derived(shared_mixed));
}

test "derive refuses a pack whose index lost a routed or a shared expert-half" {
    const split: fixture.Split = .{ .hidden = 128, .experts = 2, .routed = try group(4, 256, "2"), .shared = try group(8, 512, "4") };
    {
        var m = try derived(split);
        defer m.deinit();
        try std.testing.expect(m.layers[3] != null and m.layers[0] == null and m.layers[2] == null);
    }
    var lost = split;
    for ([_]fixture.Split.Missing{ .{ .shared = false, .expert = 1, .proj = 2, .unit = 1 }, .{ .shared = false, .proj = 0, .unit = 0 }, .{ .shared = true, .proj = 0, .unit = 3 }, .{ .shared = true, .proj = 2, .unit = 0 } }) |m| {
        lost.missing = m;
        try std.testing.expectError(error.BadExlr8Offset, derived(lost));
    }
}

test "derive reads routed and shared experts at their own widths and units" {
    const cases = [_]struct { split: fixture.Split, routed: u8, shared: u8 }{
        .{ .split = .{ .hidden = 128, .experts = 2, .routed = try group(4, 256, "2"), .shared = try group(8, 512, "4") }, .routed = 2, .shared = 4 },
        .{ .split = .{ .hidden = 128, .experts = 2, .routed = try group(8, 512, "4"), .shared = try group(4, 128, "2") }, .routed = 4, .shared = 2 },
        .{ .split = .{ .hidden = 128, .experts = 2, .routed = try group(8, 128, "4"), .shared = try group(8, 512, "4") }, .routed = 4, .shared = 4 },
        .{ .split = .{ .hidden = 128, .experts = 3, .routed = try group(6, 384, "3"), .shared = try group(6, 128, "3") }, .routed = 3, .shared = 3 },
    };
    for (cases) |c| {
        var m = try derived(c.split);
        defer m.deinit();
        for (0..c.split.experts) |e| for (0..halves) |h| {
            try std.testing.expectEqual(@as(?u8, c.routed), m.width(3, e, .gate, h));
            try std.testing.expectEqual(@as(?u8, c.routed), m.width(3, e, .up, h));
        };
        try std.testing.expectEqual(@as(?u8, c.routed), m.width(3, c.split.experts - 1, .down, 0));
        for (0..halves) |h| try std.testing.expectEqual(@as(?u8, c.shared), m.width(3, experts, .gate, h));
        try std.testing.expectEqual(@as(?u8, c.shared), m.width(3, experts, .up, 15));
        try std.testing.expectEqual(@as(?u8, c.shared), m.width(3, experts, .down, 0));
        try std.testing.expect(m.layers[0] == null and m.layers[2] == null);
    }
}

test "a manifest's widths read back per expert-half, and a width the format cannot store is refused" {
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(std.testing.allocator);
    const gpa = std.testing.allocator;
    try text.appendSlice(gpa, "{\"format\":\"exlr8-v2-manifest\",\"name\":\"t\",\"set_id\":\"x\",\"layers\":{\"40\":{\"gate\":[");
    for (0..experts) |e| try text.print(gpa, "{s}[{d},3,3,3,3,3,3,3,3,3,3,3,3,3,3,4]", .{ if (e == 0) "" else ",", 2 + e % 3 });
    try text.appendSlice(gpa, "],\"up\":[");
    for (0..experts) |e| try text.appendSlice(gpa, if (e == 0) "[3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3]" else ",[3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3]");
    try text.appendSlice(gpa, "],\"down\":[");
    for (0..experts) |e| try text.print(gpa, "{s}{d}", .{ if (e == 0) "" else ",", 4 - e % 3 });
    try text.appendSlice(gpa, "],\"shared\":{\"gate\":[4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4],\"up\":[4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4],\"down\":3}}}}");
    var m = try Manifest.parse(gpa, text.items);
    defer m.deinit();
    try std.testing.expectEqual(@as(?u8, 3), m.width(40, 1, .gate, 0));
    try std.testing.expectEqual(@as(?u8, 4), m.width(40, 1, .gate, 15));
    try std.testing.expectEqual(@as(?u8, 3), m.width(40, 1, .down, 0));
    try std.testing.expectEqual(@as(?u8, 3), m.width(40, experts, .down, 0));
    try std.testing.expectEqual(@as(?u8, null), m.width(3, 0, .gate, 0));
    const bad = try std.mem.replaceOwned(u8, gpa, text.items, "\"down\":3}", "\"down\":5}");
    defer gpa.free(bad);
    try std.testing.expectError(error.BadExlr8Manifest, Manifest.parse(gpa, bad));
}

/// A manifest holding layer 40 alone, asked for layers, experts and halves its tables do not hold.
fn widthsOutsideTables() !void {
    var m: Manifest = .{ .arena = .init(std.testing.allocator), .name = "", .version = "", .set_id = "", .layers = @splat(null) };
    defer m.deinit();
    const w = try m.arena.allocator().create(LayerWidths);
    w.* = .{ .gate = @splat(@splat(3)), .up = @splat(@splat(3)), .down = @splat(3), .shared_gate = @splat(4), .shared_up = @splat(4), .shared_down = 4 };
    m.layers[40] = w;
    try std.testing.expectEqual(@as(?u8, 3), m.width(40, experts - 1, .up, halves - 1));
    try std.testing.expectEqual(@as(?u8, 3), m.width(40, experts - 1, .down, 0));
    try std.testing.expectEqual(@as(?u8, 4), m.width(40, experts, .gate, halves - 1));
    for ([_][3]usize{ .{ layers, 0, 0 }, .{ 95, 0, 0 }, .{ 40, experts + 1, 0 }, .{ 40, 65535, 0 }, .{ 40, 0, halves }, .{ 40, experts, halves } }) |q| {
        try std.testing.expectEqual(@as(?u8, null), m.width(q[0], q[1], .gate, q[2]));
        try std.testing.expectEqual(@as(?u8, null), m.width(q[0], q[1], .up, q[2]));
    }
    try std.testing.expectEqual(@as(?u8, null), m.width(layers, 0, .down, 0));
    try std.testing.expectEqual(@as(?u8, null), m.width(40, experts + 1, .down, 0));
}

// In a child: if width indexes its tables unchecked, a safe build panics and only this test fails
test "a layer, an expert or a half outside the manifest's tables has no width" {
    try std.testing.expectEqual(@import("sys").isolate.Outcome.passed, try @import("sys").isolate.run(widthsOutsideTables, .{}));
}
