//! An EXLR8 MoE layer's index (offsets, side data, checksums) and its K2/K3/K4 trellis files, mapped read-only.

const std = @import("std");
const st = @import("safetensors.zig");
const codec = @import("exlr8_codec.zig");
const xxh = @import("xxhash64.zig");
pub const Native = @import("exlr8_native.zig").Native;

pub const hidden = 6144;
pub const halves = 16;
pub const routed = 256;
/// The shared expert's number in index slices and in this API.
pub const shared = 256;

pub const Proj = enum(u2) {
    gate,
    up,
    down,

    pub fn name(p: Proj) []const u8 {
        return @tagName(p);
    }
};

/// Bytes of one 128-channel half at width k: 3072 tiles.
pub fn halfBytes(k: u8) usize {
    return 3072 * codec.tileBytes(k);
}

/// One half's trellis bytes and side data, decoded on its own with its width's vectors.
pub const Half = struct {
    k: u8,
    half_width: u8 = 0,
    book: codec.Trellis.Book = .mcg,
    dims: usize = hidden,
    codebook_id: ?u8 = null,
    proj: Proj,
    trellis: []const u8,
    /// gate/up: svh of the half's 128 output channels; down: suh of its 128 input channels.
    chan: []align(1) const f16,
    /// gate/up: su_block, down: sv_block; one scale per 128 hidden channels.
    block: []align(1) const f16,
    /// gate/up: signs.in; down: signs.out.
    signs: []const i8,
    checksum: u64,
    base_verified: bool = false,

    pub fn rows(h: Half) usize {
        return if (h.proj == .down) 128 else h.dims;
    }
    pub fn cols(h: Half) usize {
        return if (h.proj == .down) h.dims else 128;
    }
    pub fn order(h: Half) codec.Order {
        return if (h.proj == .down) .in_major else .out_major;
    }
    pub fn spec(h: Half) !codec.Trellis {
        return codec.Trellis.init(if (h.half_width == 0) std.math.mul(u8, 2, h.k) catch
            return error.UnsupportedExlr8Width else h.half_width, h.book);
    }

    /// xxhash64 seed 0 of the trellis bytes, the 128 channel values, then the 48 block scales.
    pub fn verify(h: Half) bool {
        if (h.base_verified) return true;
        var x = xxh.Hasher.init(0);
        x.update(h.trellis);
        x.update(std.mem.sliceAsBytes(h.chan));
        x.update(std.mem.sliceAsBytes(h.block));
        if (h.codebook_id) |id| x.update(&.{id});
        return x.final() == h.checksum;
    }

    /// The hidden side's scales: the layer's signs times the expert's block scale (exact in fp16).
    fn hiddenScales(h: Half, out: []f32) void {
        for (out, 0..) |*v, i| v.* = @as(f32, @floatFromInt(h.signs[i])) * @as(f32, h.block[i / 128]);
    }
    pub fn suh(h: Half, out: []f32) void {
        if (h.proj == .down) {
            for (out, h.chan) |*v, c| v.* = c;
        } else h.hiddenScales(out);
    }
    pub fn svh(h: Half, out: []f32) void {
        if (h.proj == .down) {
            h.hiddenScales(out);
        } else for (out, h.chan) |*v, c| {
            v.* = c;
        }
    }
};

/// A half's place in its width file and what its checksum covers after the trellis bytes: chan, then block.
pub const Entry = struct {
    off: usize,
    len: usize,
    chan: []const u8,
    block: []const u8,
    checksum: u64,
    codebook_id: ?u8 = null,

    /// xxhash64 seed 0 of `trellis` (the half's bytes), its 128 channel values, then its 48 block scales.
    pub fn verify(en: Entry, trellis: []const u8) bool {
        var x = xxh.Hasher.init(0);
        x.update(trellis);
        x.update(en.chan);
        x.update(en.block);
        if (en.codebook_id) |id| x.update(&.{id});
        return x.final() == en.checksum;
    }
};

/// experts/exlr8-layer-LLL.kK.safetensors under `root`.
pub fn widthPath(gpa: std.mem.Allocator, root: []const u8, number: u16, k: u8) ![]u8 {
    return std.fmt.allocPrint(gpa, "{s}/experts/exlr8-layer-{d:0>3}.k{d}.safetensors", .{ root, number, k });
}

pub const decodeUnit = @import("exlr8_unit_decode.zig").decode;
pub const Layer = @import("exlr8_layer.zig").Layer;
pub const Unit = @import("exlr8_layer.zig").Unit;

/// The header's __metadata__ strings (the safetensors index skips them).
pub fn metadata(arena: std.mem.Allocator, f: *const st.File) !std.StringArrayHashMapUnmanaged([]const u8) {
    const json = f.map.memory[8..f.data];
    const v = try std.json.parseFromSliceLeaky(std.json.Value, arena, json, .{});
    var out: std.StringArrayHashMapUnmanaged([]const u8) = .empty;
    if (v != .object) return error.BadSafetensors;
    const m = v.object.get("__metadata__") orelse return out;
    if (m != .object) return error.BadSafetensors;
    var it = m.object.iterator();
    while (it.next()) |kv| if (kv.value_ptr.* == .string) try out.put(arena, kv.key_ptr.*, kv.value_ptr.string);
    return out;
}
