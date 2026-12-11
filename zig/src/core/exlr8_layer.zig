//! Dynamic EXLR8 expert indices and immutable width/native files; legacy half APIs keep integer widths.
const std = @import("std");
const Io = std.Io;
const st = @import("safetensors.zig");
const meta = @import("exlr8_metadata.zig");
const ex = @import("exlr8_experts.zig");
const Native = @import("exlr8_native.zig").Native;
const Proj = ex.Proj;
pub const Unit = union(enum) { trellis: ex.Half, native: Native };

pub const Layer = struct {
    number: u16,
    index: st.File,
    arena: std.heap.ArenaAllocator,
    view: meta.View,
    shape: meta.Geometry,
    shared_units: usize,
    projections: usize = 3,
    files: [15]?st.File = @splat(null),
    views: [15]?meta.View = @splat(null),
    selections: [15][2][3]?meta.Selection = @splat(@splat(@splat(null))),
    widths: [15]bool = @splat(false),
    shared_widths: [15]bool = @splat(false),
    signs_in: []const i8 = &.{},
    signs_out: []const i8 = &.{},

    pub fn open(gpa: std.mem.Allocator, io: Io, root: []const u8, number: u16) !Layer {
        return openSelected(gpa, io, root, number, @splat(true));
    }
    /// Open only the requested width/native slots; the original entry point still requests every stored slot.
    pub fn openSelected(gpa: std.mem.Allocator, io: Io, root: []const u8, number: u16, wanted: [15]bool) !Layer {
        var l = try openIndex(gpa, io, root, number);
        errdefer l.close(io);
        for (1..15) |slot| if (wanted[slot] and (l.widths[slot] or l.shared_widths[slot])) {
            const store = storeAt(slot);
            var buf: [16]u8 = undefined;
            const path = try std.fmt.allocPrint(gpa, "{s}/experts/exlr8-layer-{d:0>3}.{s}.safetensors", .{ root, number, try store.name(&buf) });
            defer gpa.free(path);
            l.files[slot] = st.File.open(gpa, io, path) catch |e| if (e == error.FileNotFound) null else return e;
            if (l.files[slot]) |file| {
                const v = try meta.View.parse(l.arena.allocator(), file.map.memory);
                if (v.meta.get("layer")) |value| {
                    if ((std.fmt.parseInt(u16, try meta.string(value), 10) catch return error.BadExlr8Layer) != number) return error.BadExlr8Layer;
                }
                if (store == .trellis) if (v.meta.get("k")) |value| {
                    if (try meta.width(.{ .float = std.fmt.parseFloat(f64, try meta.string(value)) catch return error.BadExlr8Widths }) != store.trellis)
                        return error.BadExlr8Widths;
                };
                l.views[slot] = v;
                for (0..2) |group| {
                    if (!(if (group == 0) l.widths[slot] else l.shared_widths[slot])) continue;
                    for ([_]Proj{ .gate, .up, .down }, 0..) |p, i| {
                        if (l.projections == 2 and p == .gate) continue;
                        const name = try std.fmt.allocPrint(l.arena.allocator(), "{s}{s}.{s}", .{ if (group == 0) "" else "shared.", if (store == .trellis) "trellis" else try store.name(&buf), p.name() });
                        const units = if (group == 0) l.shape.units() else l.shared_units;
                        const experts = if (group == 0) l.shape.experts else 1;
                        const bytes = try store.unitBytes(l.shape.hidden);
                        var stride = bytes;
                        if (store == .trellis) if (v.meta.get("pad_halves")) |value| if (std.mem.eql(u8, try meta.string(value), "true")) {
                            stride = (std.math.add(usize, bytes, 65535) catch return error.BadExlr8Geometry) & ~@as(usize, 65535);
                        };
                        const expected = try std.math.mul(usize, try std.math.mul(usize, experts, units), stride);
                        if (store == .trellis) {
                            const s = try v.resolve(l.arena.allocator(), name, store.trellis, experts);
                            if (!s.tensor.is(.u8, &.{expected})) return error.BadExlr8Shape;
                            l.selections[slot][group][i] = s;
                        } else _ = try v.tensor(name, .u8, &.{expected});
                    }
                }
            }
        };
        return l;
    }
    pub fn openIndex(gpa: std.mem.Allocator, io: Io, root: []const u8, number: u16) !Layer {
        const path = try std.fmt.allocPrint(gpa, "{s}/experts/exlr8-layer-{d:0>3}.index.safetensors", .{ root, number });
        defer gpa.free(path);
        var index = try st.File.open(gpa, io, path);
        errdefer index.close(io);
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const v = try meta.View.parse(arena.allocator(), index.map.memory);
        const shape = try inferGeometry(v);
        var l: Layer = .{ .number = number, .index = index, .arena = arena, .view = v, .shape = shape, .shared_units = shape.units() };
        var has_index = false;
        for (v.names.keys(), v.names.values()) |name, tensor_entry| if (std.mem.endsWith(u8, name, ".index")) {
            if (tensor_entry.dtype != .i64 or tensor_entry.rank != 4 or (tensor_entry.shape[1] != 3 and tensor_entry.shape[1] != 2) or tensor_entry.shape[3] != 2)
                return error.BadExlr8Shape;
            if (has_index and tensor_entry.shape[1] != l.projections) return error.BadExlr8Shape;
            l.projections = tensor_entry.shape[1];
            if (std.mem.startsWith(u8, name, "shared.")) {
                if (tensor_entry.shape[0] != 1 or tensor_entry.shape[2] == 0) return error.BadExlr8Shape;
                l.shared_units = tensor_entry.shape[2];
            } else {
                if (tensor_entry.shape[0] != shape.experts or tensor_entry.shape[2] != shape.units()) return error.BadExlr8Geometry;
                has_index = true;
            }
        };
        if (!has_index) return error.MissingExlr8Index;
        l.shape.shared_intermediate = try std.math.mul(usize, l.shared_units, 128);
        try parseList(v, "widths", &l.widths, true);
        try parseList(v, "shared_widths", &l.shared_widths, true);
        try parseList(v, "stores", &l.widths, false);
        try parseList(v, "shared_stores", &l.shared_widths, false);
        for (1..13) |slot| if (l.widths[slot] or l.shared_widths[slot]) {
            l.signs_in = try signs(v, "signs.in", shape.hidden);
            l.signs_out = try signs(v, "signs.out", shape.hidden);
            break;
        };
        return l;
    }
    pub fn close(l: *Layer, io: Io) void {
        l.finish(io, false);
    }
    pub fn closeCopied(l: *Layer, io: Io) void {
        l.finish(io, true);
    }
    fn finish(l: *Layer, io: Io, copied: bool) void {
        for (&l.files) |*f| if (f.*) |*file| {
            if (copied) file.closeCopied(io) else file.close(io);
        };
        if (copied) l.index.closeCopied(io) else l.index.close(io);
        l.arena.deinit();
        l.* = undefined;
    }
    pub fn stored(l: *const Layer, expert: usize, k: u8) bool {
        if (k == 0 or k > 6 or expert > l.shape.experts) return false;
        return if (expert == l.shape.experts) l.shared_widths[2 * k] else l.widths[2 * k];
    }
    pub fn entry(l: *const Layer, expert: usize, proj: Proj, h: usize, k: u8) !ex.Entry {
        if (k == 0 or k > 6) return error.UnsupportedExlr8Width;
        return l.storeEntry(expert, proj, h, .{ .trellis = 2 * k });
    }
    pub fn storeEntry(l: *const Layer, expert: usize, proj: Proj, h: usize, store: meta.Store) !ex.Entry {
        const slot = try slotOf(store);
        if (expert > l.shape.experts) return error.BadExlr8Expert;
        const shared = expert == l.shape.experts;
        const units = if (shared) l.shared_units else l.shape.units();
        const experts = if (shared) 1 else l.shape.experts;
        if (h >= units) return error.BadExlr8Half;
        if (!(if (shared) l.shared_widths[slot] else l.widths[slot])) return error.WidthNotStored;
        var key: [16]u8 = undefined;
        var buf: [256]u8 = undefined;
        const prefix = try std.fmt.bufPrint(&buf, "{s}{s}", .{ if (shared) "shared." else "", try store.name(&key) });
        var tensor_name: [256]u8 = undefined;
        const index = try l.view.tensor(try std.fmt.bufPrint(&tensor_name, "{s}.index", .{prefix}), .i64, &.{ experts, l.projections, units, 2 });
        const e = if (shared) 0 else expert;
        const p = @backingInt(proj);
        const table_proj = if (l.projections == 2) (if (proj == .gate) return error.UnsupportedExlr8Gate else p - 1) else p;
        const at = (e * l.projections + table_proj) * units + h;
        const off = std.math.cast(usize, std.mem.readInt(i64, index.bytes[at * 16 ..][0..8], .little)) orelse return error.BadExlr8Offset;
        const bytes = std.math.cast(usize, std.mem.readInt(i64, index.bytes[at * 16 + 8 ..][0..8], .little)) orelse return error.BadExlr8Offset;
        if (bytes != try store.unitBytes(l.shape.hidden)) return error.BadExlr8Offset;
        const checksum_name = try std.fmt.bufPrint(&tensor_name, "{s}.checksum", .{prefix});
        const sums = try l.view.tensor(checksum_name, .u64, &.{ experts, l.projections, units });
        var en: ex.Entry = .{ .off = off, .len = bytes, .chan = &.{}, .block = &.{}, .checksum = std.mem.readInt(u64, sums.bytes[at * 8 ..][0..8], .little) };
        if (store == .trellis) {
            var name: [256]u8 = undefined;
            const channel = try l.view.tensor(try std.fmt.bufPrint(&name, "{s}.{s}.{s}", .{ prefix, proj.name(), if (proj == .down) "suh" else "svh" }), .f16, &.{ experts, units * 128 });
            const blocks = try l.view.tensor(try std.fmt.bufPrint(&name, "{s}.{s}.{s}", .{ prefix, proj.name(), if (proj == .down) "sv_block" else "su_block" }), .f16, &.{ experts, l.shape.hidden / 128 });
            en.chan = channel.bytes[(e * units + h) * 256 ..][0..256];
            en.block = blocks.bytes[e * l.shape.hidden / 64 ..][0 .. l.shape.hidden / 64];
            if (l.selections[slot][@intFromBool(shared)][p]) |s| {
                if (s.ids) |ids| en.codebook_id = ids[e];
            }
        }
        return en;
    }
    /// Resolve the profile, verify immutable bytes, then substitute eligible healed side vectors.
    pub fn selected(l: *const Layer, document: @import("exlr8_profiles.zig").Document, expert: usize, proj: Proj, h: usize) !Unit {
        const store = try document.selected(l.number, if (expert == l.shape.experts) null else expert, switch (proj) {
            .gate => .gate,
            .up => .up,
            .down => .down,
        }, h);
        var result = try l.unit(expert, proj, h, store);
        if (document.payload) |payload| if (result == .trellis) {
            const overlay = try @import("exlr8_qheal.zig").Overlay.init(payload);
            result.trellis = try overlay.half(l.view, l.number, expert, h, store, result.trellis);
        };
        return result;
    }
    pub fn half(l: *const Layer, expert: usize, proj: Proj, h: usize, k: u8) !ex.Half {
        if (k == 0 or k > 6) return error.UnsupportedExlr8Width;
        return (try l.unit(expert, proj, h, .{ .trellis = 2 * k })).trellis;
    }
    pub fn unit(l: *const Layer, expert: usize, proj: Proj, h: usize, store: meta.Store) !Unit {
        const en = try l.storeEntry(expert, proj, h, store);
        const slot = try slotOf(store);
        const file = l.files[slot] orelse return error.WidthFileMissing;
        if (en.off < file.data or en.off > file.map.memory.len or en.len > file.map.memory.len - en.off)
            return error.BadExlr8Offset;
        const data = file.map.memory[en.off..][0..en.len];
        const shared = expert == l.shape.experts;
        const e = if (shared) 0 else expert;
        if (store == .trellis) {
            const s = l.selections[slot][@intFromBool(shared)][@backingInt(proj)] orelse return error.MissingExlr8Codebook;
            const start = @intFromPtr(s.tensor.bytes.ptr) - @intFromPtr(file.map.memory.ptr);
            if (en.off < start or en.off - start > s.tensor.bytes.len or en.len > s.tensor.bytes.len - (en.off - start))
                return error.BadExlr8Offset;
            const t = try s.trellis(e);
            const half_: ex.Half = .{ .k = t.halves / 2, .half_width = t.halves, .book = t.book, .dims = l.shape.hidden, .proj = proj, .trellis = data, .chan = std.mem.bytesAsSlice(f16, en.chan), .block = std.mem.bytesAsSlice(f16, en.block), .signs = if (proj == .down) l.signs_out else l.signs_in, .checksum = en.checksum, .codebook_id = en.codebook_id };
            if (!half_.verify()) return error.Exlr8ChecksumMismatch;
            return .{ .trellis = half_ };
        }
        var key: [16]u8 = undefined;
        var name: [256]u8 = undefined;
        const tensor = (l.views[slot] orelse return error.WidthFileMissing).get(try std.fmt.bufPrint(&name, "{s}{s}.{s}", .{ if (shared) "shared." else "", try store.name(&key), proj.name() })) orelse return error.MissingExlr8Tensor;
        const start = @intFromPtr(tensor.bytes.ptr) - @intFromPtr(file.map.memory.ptr);
        if (en.off < start or en.off - start > tensor.bytes.len or en.len > tensor.bytes.len - (en.off - start))
            return error.BadExlr8Offset;
        const native: Native = .{ .store = store, .hidden = l.shape.hidden, .down = proj == .down, .bytes = data, .checksum = en.checksum };
        if (!native.verify()) return error.Exlr8ChecksumMismatch;
        return .{ .native = native };
    }
};

fn storeAt(slot: usize) meta.Store {
    return if (slot == 13) .mxfp4 else if (slot == 14) .fp8b32 else .{ .trellis = @intCast(slot) };
}
fn slotOf(store: meta.Store) !usize {
    return switch (store) {
        .trellis => |h| if (h > 0 and h <= 12) h else error.UnsupportedExlr8Width,
        .mxfp4 => 13,
        .fp8b32 => 14,
    };
}
fn parseList(v: meta.View, name: []const u8, out: *[15]bool, widths: bool) !void {
    const value = v.meta.get(name) orelse return;
    var iter = std.mem.tokenizeScalar(u8, try meta.string(value), ',');
    while (iter.next()) |part| {
        const text = std.mem.trim(u8, part, " ");
        const store: meta.Store = if (widths) .{ .trellis = try meta.width(.{ .float = std.fmt.parseFloat(f64, text) catch
            return error.BadExlr8Widths }) } else try meta.Store.named(text);
        out[try slotOf(store)] = true;
    }
}
fn signs(v: meta.View, name: []const u8, hidden: usize) ![]const i8 {
    const values = std.mem.bytesAsSlice(i8, (try v.tensor(name, .i8, &.{hidden})).bytes);
    for (values) |value| if (value != 1 and value != -1) return error.BadExlr8Signs;
    return values;
}
pub fn inferGeometry(v: meta.View) !meta.Geometry {
    var g = v.geometry;
    if (v.names.get("signs.in")) |entry| {
        if (entry.dtype != .i8 or entry.rank != 1) return error.BadExlr8Geometry;
        if (v.meta.contains("hidden_size") and entry.shape[0] != g.hidden) return error.BadExlr8Geometry;
        g.hidden = entry.shape[0];
    }
    for (v.names.keys(), v.names.values()) |name, entry| {
        if (!std.mem.endsWith(u8, name, ".index") or std.mem.startsWith(u8, name, "shared.")) continue;
        if (entry.rank != 4 or entry.shape[2] == 0) return error.BadExlr8Geometry;
        const intermediate = try std.math.mul(usize, entry.shape[2], 128);
        if (v.meta.contains("moe_intermediate_size") and intermediate != g.intermediate)
            return error.BadExlr8Geometry;
        if (v.meta.contains("n_routed_experts") and g.experts != entry.shape[0]) return error.BadExlr8Geometry;
        g.experts = entry.shape[0];
        g.intermediate = intermediate;
        break;
    }
    if (g.hidden == 0 or g.hidden % 128 != 0 or g.intermediate == 0 or g.intermediate % 128 != 0 or g.experts == 0)
        return error.BadExlr8Geometry;
    return g;
}
