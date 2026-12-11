//! Packed cyclic TP index slices, including native stores, mixed ids and pre-healed manifest bundles.
const std = @import("std");
const meta = @import("exlr8_metadata.zig");
const st = @import("safetensors.zig");
const ex = @import("exlr8_experts.zig");
const T = @import("exlr8_codec.zig").Trellis;
pub const Slice = struct {
    view: meta.View,
    store: meta.Store,
    tp: usize,
    rank: usize,
    unit_bytes: usize,
    arena: std.mem.Allocator,
    prehealed: bool = false,
    pub fn init(arena: std.mem.Allocator, view: meta.View, expected_set: ?[]const u8) !Slice {
        const format = try meta.string(view.meta.get("format"));
        if (!std.mem.eql(u8, format, "exlr8-v2-index-slice") and !std.mem.eql(u8, format, "exlr8-v4-index-slice")) return error.BadExlr8Slice;
        const store: meta.Store = if (view.meta.get("store")) |value| try meta.Store.named(try meta.string(value)) else .{ .trellis = try meta.width(.{ .float = std.fmt.parseFloat(f64, try meta.string(view.meta.get("k"))) catch return error.BadExlr8Slice }) };
        const tp = try number(view, "tp");
        const rank = try number(view, "rank");
        if (tp == 0 or rank >= tp) return error.BadExlr8Shard;
        const unit_bytes = try store.unitBytes(view.geometry.hidden);
        if (unit_bytes != try number(view, if (store == .trellis) "half_bytes" else "unit_bytes")) return error.BadExlr8Slice;
        if (expected_set) |wanted| if (!std.mem.eql(u8, wanted, try meta.string(view.meta.get("set_id")))) return error.Exlr8SliceIdentity;
        const s: Slice = .{ .view = view, .store = store, .tp = tp, .rank = rank, .unit_bytes = unit_bytes, .arena = arena };
        var found = false;
        for (view.names.keys()) |name| if (std.mem.endsWith(u8, name, ".units")) {
            if (name.len != 10 or name[0] != 'L') return error.BadExlr8Slice;
            const layer_id = std.fmt.parseInt(u16, name[1..4], 10) catch return error.BadExlr8Slice;
            _ = try s.layer(layer_id);
            found = true;
        };
        if (!found) return error.BadExlr8Slice;
        return s;
    }
    pub fn layer(s: Slice, layer_id: u16) !Layer {
        var geometry = s.view.geometry;
        if (s.view.meta.contains("layer_experts")) {
            if (try layerValue(try s.view.metadataJson(s.arena, "layer_experts"), layer_id)) |value| {
                if (value != .integer or value.integer <= 0) return error.BadExlr8Geometry;
                geometry.experts = std.math.cast(usize, value.integer) orelse return error.BadExlr8Geometry;
            }
        }
        const block_rows = try geometry.blockRows();
        var name: [64]u8 = undefined;
        const units = s.view.get(try std.fmt.bufPrint(&name, "L{d:0>3}.units", .{layer_id})) orelse return error.MissingExlr8Tensor;
        const n = units.dim(0);
        if (!units.is(.i16, &.{ n, 2 })) return error.BadExlr8Shape;
        const offsets = try s.view.tensor(try std.fmt.bufPrint(&name, "L{d:0>3}.offset", .{layer_id}), .i64, &.{ n, 3 });
        const sums = try s.view.tensor(try std.fmt.bufPrint(&name, "L{d:0>3}.checksum", .{layer_id}), .u64, &.{ n, 3 });
        var l: Layer = .{ .slice = s, .number = layer_id, .geometry = geometry, .units = units, .offsets = offsets, .sums = sums };
        if (s.store == .trellis) {
            l.chan = try s.view.tensor(try std.fmt.bufPrint(&name, "L{d:0>3}.chan", .{layer_id}), .f16, &.{ n, 3, 128 });
            l.block = try s.view.tensor(try std.fmt.bufPrint(&name, "L{d:0>3}.block", .{layer_id}), .f16, &.{ block_rows, 3, geometry.hidden / 128 });
            l.signs = try s.view.tensor(try std.fmt.bufPrint(&name, "L{d:0>3}.signs", .{layer_id}), .i8, &.{ 2, geometry.hidden });
            for (l.signs.?.bytes) |sign| if (sign != 1 and sign != 255) return error.BadExlr8Signs;
            l.ids = s.view.get(try std.fmt.bufPrint(&name, "L{d:0>3}.codebook", .{layer_id}));
            if (l.ids) |ids| if (!ids.is(.u8, &.{n})) return error.BadExlr8Shape;
            const definitions = try meta.string(try layerValue(try s.view.metadataJson(s.arena, "codebooks"), layer_id));
            var entries = std.mem.splitScalar(u8, definitions, ';');
            var books: std.ArrayList(T.Book) = .empty;
            while (entries.next()) |entry| {
                const book = try meta.definitionBook(entry);
                _ = try T.init(s.store.trellis, book);
                try books.append(s.arena, book);
            }
            l.books = books.items;
            if (l.books.len == 0 or (l.ids == null and l.books.len != 1)) return error.BadExlr8CodebookTable;
            if (l.ids) |ids| for (ids.bytes) |id| if (id >= l.books.len) return error.BadExlr8CodebookId;
        }
        var seen: std.AutoHashMapUnmanaged(usize, void) = .empty;
        for (0..n) |i| {
            const e, const u = try l.identity(i);
            if (try geometry.owner(layer_id, e, u, s.tp) != s.rank) return error.BadExlr8Shard;
            const key = e * geometry.units() + u;
            if (seen.contains(key)) return error.DuplicateExlr8Unit;
            try seen.put(s.arena, key, {});
        }
        return l;
    }
};
pub const Layer = struct {
    slice: Slice,
    number: u16,
    geometry: meta.Geometry,
    units: st.Tensor,
    offsets: st.Tensor,
    sums: st.Tensor,
    chan: ?st.Tensor = null,
    block: ?st.Tensor = null,
    signs: ?st.Tensor = null,
    ids: ?st.Tensor = null,
    books: []const T.Book = &.{},
    pub fn identity(l: Layer, at: usize) !struct { usize, usize } {
        if (at >= l.units.dim(0)) return error.BadExlr8Unit;
        const e = std.math.cast(usize, std.mem.readInt(i16, l.units.bytes[4 * at ..][0..2], .little)) orelse return error.BadExlr8Expert;
        const u = std.math.cast(usize, std.mem.readInt(i16, l.units.bytes[4 * at + 2 ..][0..2], .little)) orelse return error.BadExlr8Unit;
        const count = if (e == l.geometry.experts) (l.geometry.shared_intermediate orelse l.geometry.intermediate) / 128 else l.geometry.units();
        if (e > l.geometry.experts or u >= count) return error.BadExlr8Unit;
        return .{ e, u };
    }
    /// Standalone slices verify the base checksum before taking the rank's owned healed channel and block values.
    pub fn healedUnit(l: Layer, weights: meta.View, base_index: meta.View, overlay: @import("exlr8_qheal.zig").Overlay, at: usize, proj: ex.Proj) !ex.Unit {
        if (l.slice.prehealed) return l.readUnit(weights, base_index, at, proj);
        var result = try l.unit(weights, at, proj);
        if (result == .trellis) {
            const e, const u = try l.identity(at);
            result.trellis = try overlay.half(base_index, l.number, e, u, l.slice.store, result.trellis);
            var key: [16]u8 = undefined;
            var name: [256]u8 = undefined;
            const prefix = try std.fmt.bufPrint(&name, "slices.tp{d}.{s}.rank{d}.L{d:0>3}", .{ l.slice.tp, try l.slice.store.name(&key), l.slice.rank, l.number });
            if (try sliceOverride(overlay.view, prefix, "chan", l.chan.?)) |chan| {
                result.trellis.chan = std.mem.bytesAsSlice(f16, chan.bytes[(at * 3 + @backingInt(proj)) * 256 ..][0..256]);
            }
            if (try sliceOverride(overlay.view, prefix, "block", l.block.?)) |block| {
                const offset = (e * 3 + @backingInt(proj)) * l.geometry.hidden / 64;
                result.trellis.block = std.mem.bytesAsSlice(f16, block.bytes[offset..][0 .. l.geometry.hidden / 64]);
            }
        }
        return result;
    }
    pub fn unit(l: Layer, weights: meta.View, at: usize, proj: ex.Proj) !ex.Unit {
        return l.readUnit(weights, null, at, proj);
    }
    fn readUnit(l: Layer, weights: meta.View, base_index: ?meta.View, at: usize, proj: ex.Proj) !ex.Unit {
        const e, const u = try l.identity(at);
        const p = @backingInt(proj);
        const index = at * 3 + p;
        const offset = std.math.cast(usize, std.mem.readInt(i64, l.offsets.bytes[index * 8 ..][0..8], .little)) orelse return error.BadExlr8Offset;
        const count = l.slice.unit_bytes;
        if (offset < weights.data or offset > weights.memory.len or count > weights.memory.len - offset) return error.BadExlr8Offset;
        const bytes = weights.memory[offset..][0..count];
        const sum = std.mem.readInt(u64, l.sums.bytes[index * 8 ..][0..8], .little);
        const shared = e == l.geometry.experts;
        var key: [16]u8 = undefined;
        var name: [256]u8 = undefined;
        const base = try std.fmt.bufPrint(&name, "{s}{s}.{s}", .{ if (shared) "shared." else "", if (l.slice.store == .trellis) "trellis" else try l.slice.store.name(&key), proj.name() });
        var tensor: st.Tensor = undefined;
        var result: ex.Unit = undefined;
        if (l.slice.store == .trellis) {
            const selected = try weights.resolve(l.slice.arena, base, l.slice.store.trellis, if (shared) 1 else l.geometry.experts);
            const t = try T.init(l.slice.store.trellis, l.books[if (l.ids) |ids| ids.bytes[at] else 0]);
            const authoritative = try selected.trellis(if (shared) 0 else e);
            if (!std.meta.eql(t, authoritative) or (l.ids == null) != (selected.ids == null)) return error.Exlr8SliceCodebookMismatch;
            if (l.ids) |ids| if (ids.bytes[at] != selected.ids.?[if (shared) 0 else e]) return error.Exlr8SliceCodebookMismatch;
            tensor = selected.tensor;
            const b = (e * 3 + p) * l.geometry.hidden / 128;
            var h: ex.Half = .{ .k = t.halves / 2, .half_width = t.halves, .book = t.book, .dims = l.geometry.hidden, .proj = proj, .trellis = bytes, .chan = std.mem.bytesAsSlice(f16, l.chan.?.bytes[index * 256 ..][0..256]), .block = std.mem.bytesAsSlice(f16, l.block.?.bytes[2 * b ..][0 .. l.geometry.hidden / 64]), .signs = std.mem.bytesAsSlice(i8, l.signs.?.bytes[if (proj == .down) l.geometry.hidden else 0..][0..l.geometry.hidden]), .checksum = sum, .codebook_id = if (l.ids) |ids| ids.bytes[at] else null };
            if (base_index) |base_view| {
                try l.verifyBase(base_view, h, e, u, offset);
                h.base_verified = true;
            }
            if (!h.verify()) return error.Exlr8ChecksumMismatch;
            result = .{ .trellis = h };
        } else {
            tensor = weights.get(base) orelse return error.MissingExlr8Tensor;
            const n: @import("exlr8_native.zig").Native = .{ .store = l.slice.store, .hidden = l.geometry.hidden, .down = proj == .down, .bytes = bytes, .checksum = sum };
            if (!n.verify()) return error.Exlr8ChecksumMismatch;
            result = .{ .native = n };
        }
        const start = @intFromPtr(tensor.bytes.ptr) - @intFromPtr(weights.memory.ptr);
        if (offset < start or offset - start > tensor.bytes.len or count > tensor.bytes.len - (offset - start)) return error.BadExlr8Offset;
        return result;
    }
    fn verifyBase(l: Layer, base: meta.View, healed: ex.Half, expert: usize, unit_: usize, offset: usize) !void {
        var key: [16]u8 = undefined;
        var name: [256]u8 = undefined;
        const shared = expert == l.geometry.experts;
        const prefix = if (shared) "shared." else "";
        const store = try l.slice.store.name(&key);
        const experts = if (shared) 1 else l.geometry.experts;
        const units = if (shared) (l.geometry.shared_intermediate orelse l.geometry.intermediate) / 128 else l.geometry.units();
        const e = if (shared) 0 else expert;
        const p = @backingInt(healed.proj);
        const index = (e * 3 + p) * units + unit_;
        const offsets = try base.tensor(try std.fmt.bufPrint(&name, "{s}{s}.index", .{ prefix, store }), .i64, &.{ experts, 3, units, 2 });
        const sums = try base.tensor(try std.fmt.bufPrint(&name, "{s}{s}.checksum", .{ prefix, store }), .u64, &.{ experts, 3, units });
        const base_offset = std.math.cast(usize, std.mem.readInt(i64, offsets.bytes[index * 16 ..][0..8], .little)) orelse return error.BadExlr8Offset;
        const base_length = std.math.cast(usize, std.mem.readInt(i64, offsets.bytes[index * 16 + 8 ..][0..8], .little)) orelse return error.BadExlr8Offset;
        if (base_offset != offset or base_length != l.slice.unit_bytes or
            std.mem.readInt(u64, sums.bytes[index * 8 ..][0..8], .little) != healed.checksum) return error.Exlr8SliceBaseMismatch;
        const channel = try base.tensor(try std.fmt.bufPrint(&name, "{s}{s}.{s}.{s}", .{ prefix, store, healed.proj.name(), if (healed.proj == .down) "suh" else "svh" }), .f16, &.{ experts, units * 128 });
        const blocks = try base.tensor(try std.fmt.bufPrint(&name, "{s}{s}.{s}.{s}", .{ prefix, store, healed.proj.name(), if (healed.proj == .down) "sv_block" else "su_block" }), .f16, &.{ experts, l.geometry.hidden / 128 });
        const signs = try base.tensor(if (healed.proj == .down) "signs.out" else "signs.in", .i8, &.{l.geometry.hidden});
        if (!std.mem.eql(u8, signs.bytes, std.mem.sliceAsBytes(healed.signs))) return error.Exlr8SliceBaseMismatch;
        var original = healed;
        original.chan = std.mem.bytesAsSlice(f16, channel.bytes[(e * units + unit_) * 256 ..][0..256]);
        original.block = std.mem.bytesAsSlice(f16, blocks.bytes[e * l.geometry.hidden / 64 ..][0 .. l.geometry.hidden / 64]);
        if (!original.verify()) return error.Exlr8ChecksumMismatch;
        for (healed.chan) |v| if (!std.math.isFinite(v)) return error.NonfiniteExlr8Overlay;
        for (healed.block) |v| if (!std.math.isFinite(v)) return error.NonfiniteExlr8Overlay;
    }
};
pub fn bundled(arena: std.mem.Allocator, manifest: meta.View, tp: usize, store: meta.Store, rank: usize, set: ?[]const u8) !?Slice {
    var key: [16]u8 = undefined;
    const identity = try std.fmt.allocPrint(arena, "tp{d}/{s}/rank{d}", .{ tp, try store.name(&key), rank });
    if (!manifest.meta.contains("slices")) return null;
    const metadata = try meta.object(try manifest.metadataJson(arena, "slices"));
    const entry = metadata.get(identity) orelse return null;
    var view = manifest;
    view.names = .empty;
    view.meta = try meta.object(entry);
    try view.meta.put(arena, "format", .{ .string = "exlr8-v4-index-slice" });
    view.geometry = try meta.Geometry.parse(view.meta);
    const prefix = try std.fmt.allocPrint(arena, "slices.tp{d}.{s}.rank{d}.", .{ tp, try store.name(&key), rank });
    for (manifest.names.keys(), manifest.names.values()) |name, tensor| {
        if (std.mem.startsWith(u8, name, prefix)) try view.names.put(arena, name[prefix.len..], tensor);
    }
    var slice = try Slice.init(arena, view, set);
    slice.prehealed = true;
    if (slice.tp != tp or slice.rank != rank or !std.meta.eql(slice.store, store)) return error.Exlr8SliceIdentity;
    return slice;
}
fn number(view: meta.View, key: []const u8) !usize {
    return std.fmt.parseInt(usize, try meta.string(view.meta.get(key)), 10) catch error.BadExlr8Slice;
}
fn layerValue(value: meta.Value, layer: u16) !?meta.Value {
    var entries = (try meta.object(value)).iterator();
    while (entries.next()) |entry| {
        const number_ = std.fmt.parseInt(u16, entry.key_ptr.*, 10) catch return error.BadExlr8Layer;
        if (number_ == layer) return entry.value_ptr.*;
    }
    return null;
}

fn sliceOverride(view: meta.View, prefix: []const u8, suffix: []const u8, base: st.Tensor) !?st.Tensor {
    var buf: [512]u8 = undefined;
    const replacement = view.get(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, suffix })) orelse return null;
    if (replacement.dtype != base.dtype or replacement.rank != base.rank or !std.mem.eql(usize, &replacement.shape, &base.shape))
        return error.BadExlr8OverlayShape;
    try @import("exlr8_qheal.zig").finite(replacement);
    return replacement;
}
