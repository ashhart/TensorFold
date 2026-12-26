//! Entropy-coded weight groups in safetensors (core/entropy_weight.zig): their tensors, checks, decoding, writing.
const std = @import("std");
const builtin = @import("builtin");
const st = @import("safetensors.zig");
const weight = @import("entropy_weight.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;

/// A group stands for its codes' tensor `base` as `base` ++ each tail; a loader finds it by its `meta`.
pub const tails = struct {
    pub const meta = ".ewd.meta";
    pub const words = ".ewd.words";
    pub const starts = ".ewd.starts";
    pub const table = ".ewd.table";
    /// MXFP4 only: the name of the scales tensor the group codes as well, as UTF-8 bytes.
    pub const scales = ".ewd.scales";
};

/// "TFEW" read as a little-endian word, and the one layout this reader takes.
pub const magic: u32 = 0x57454654;
pub const version: u32 = 1;
/// The longest tensor name a group may name, as the loaders' name buffers hold.
pub const max_name = 256;

/// A plain tensor's dtype (1 + its place in `dtypes`) and dims; all zero where the group has no such tensor.
pub const Layout = extern struct {
    dtype: u32 = 0,
    rank: u32 = 0,
    dims: [st.max_rank]u32 = @splat(0),
};

/// `.ewd.meta`, 32 little-endian words; the digest is SHA-256 of the plain codes, then of MXFP4's plain scales.
pub const Meta = extern struct {
    magic: u32 = magic,
    version: u32 = version,
    /// 0 MXFP4, 1 FP8.
    kind: u32,
    shape: weight.Shape,
    codes: Layout,
    scales: Layout = .{},
    reserved: [3]u32 = @splat(0),
    digest: [32]u8,
};

comptime {
    std.debug.assert(@sizeOf(Meta) == 128);
}

/// The dtypes a group's plain tensors may have; a layout names one by its place here, from 1.
const dtypes = [_]st.DType{ .u8, .i8, .f8_e4m3, .f8_e8m0 };

pub fn dtypeTag(d: st.DType) u32 {
    for (dtypes, 1..) |x, i| if (x == d) return @intCast(i);
    return 0;
}

/// A plain tensor a group decodes to: what the checkpoint held before it was coded.
pub const Plain = struct {
    dtype: st.DType,
    rank: u8,
    shape: [st.max_rank]usize = @splat(1),
    bytes: usize,

    pub fn tensor(p: Plain, bytes: []const u8) st.Tensor {
        std.debug.assert(bytes.len == p.bytes);
        return .{ .dtype = p.dtype, .rank = p.rank, .shape = p.shape, .bytes = bytes };
    }
};

/// A group's header, checked: its kind, and the plain tensors it decodes to.
pub const Group = struct {
    meta: Meta,
    kind: weight.Kind,
    codes: Plain,
    scales: ?Plain,

    /// The bytes the group decodes to: the codes, then MXFP4's scales.
    pub fn bytes(g: Group) usize {
        return g.codes.bytes + if (g.scales) |s| s.bytes else 0;
    }
};

/// The table's words: 256 magnitude pairs and 256 scales for MXFP4, 1,024 exponent pairs for FP8.
pub fn tableWords(kind: weight.Kind) usize {
    return if (kind == .mxfp4) 512 else 1024;
}

/// A group's `.ewd.meta` bytes, refused unless its kind, shape and both layouts agree with one another.
pub fn parse(meta: []const u8) error{BadEntropyMeta}!Group {
    if (meta.len != @sizeOf(Meta)) return error.BadEntropyMeta;
    var m = std.mem.bytesToValue(Meta, meta[0..@sizeOf(Meta)]);
    if (builtin.cpu.arch.endian() == .big) std.mem.byteSwapAllFields(Meta, &m);
    if (m.magic != magic or m.version != version or m.kind > 1) return error.BadEntropyMeta;
    for (m.reserved) |r| if (r != 0) return error.BadEntropyMeta;
    m.shape.check() catch return error.BadEntropyMeta;
    const kind: weight.Kind = if (m.kind == 0) .mxfp4 else .fp8;
    const cells = @as(u64, m.shape.rows) * m.shape.groups;
    const codes = try plain(m.codes, if (kind == .mxfp4) &.{ .u8, .i8 } else &.{.f8_e4m3}, cells * kind.groupBytes());
    if (kind == .fp8) {
        if (m.scales.dtype != 0 or m.scales.rank != 0 or std.mem.indexOfNone(u32, &m.scales.dims, &.{0}) != null)
            return error.BadEntropyMeta;
        return .{ .meta = m, .kind = kind, .codes = codes, .scales = null };
    }
    return .{ .meta = m, .kind = kind, .codes = codes, .scales = try plain(m.scales, &.{ .u8, .f8_e8m0 }, cells) };
}

fn plain(l: Layout, allowed: []const st.DType, want: u64) error{BadEntropyMeta}!Plain {
    if (l.dtype == 0 or l.dtype > dtypes.len or l.rank == 0 or l.rank > st.max_rank) return error.BadEntropyMeta;
    const dtype = dtypes[l.dtype - 1];
    if (std.mem.indexOfScalar(st.DType, allowed, dtype) == null) return error.BadEntropyMeta;
    var out: Plain = .{ .dtype = dtype, .rank = @intCast(l.rank), .bytes = std.math.cast(usize, want) orelse return error.BadEntropyMeta };
    var n: u64 = 1;
    for (l.dims, 0..) |d, i| {
        if (i >= l.rank) {
            if (d != 0) return error.BadEntropyMeta;
            continue;
        }
        if (d == 0) return error.BadEntropyMeta;
        n = std.math.mul(u64, n, d) catch return error.BadEntropyMeta;
        out.shape[i] = d;
    }
    if (n != want) return error.BadEntropyMeta;
    return out;
}

pub const Part = enum { words, starts, table };

/// Refuses a part whose header entry is not a U32 row of the count the group needs: words, at least the zero pad.
pub fn checkPart(g: Group, part: Part, dtype: st.DType, rank: usize, len: usize) error{BadEntropyPart}!void {
    if (dtype != .u32 or rank != 1) return error.BadEntropyPart;
    const ok = switch (part) {
        .words => len >= weight.lanes,
        .starts => len == @as(usize, g.meta.shape.strips()) + 1,
        .table => len == tableWords(g.kind),
    };
    if (!ok) return error.BadEntropyPart;
}

/// A name a group may give its MXFP4 scales: printable, of loader length, and no group's part.
pub fn plainName(name: []const u8) bool {
    if (name.len == 0 or name.len > max_name) return false;
    for (name) |c| if (c < 0x20 or c == 0x7F) return false;
    return std.mem.indexOf(u8, name, ".ewd.") == null;
}

/// A group's stored parts, as a file or a buffer holds them: little-endian U32 rows, at any address.
pub const Parts = struct { words: []const u8, starts: []const u8, table: []const u8 };

pub const DecodeError = error{ OutOfMemory, BadEntropyPart, BadEntropyTable, BadEntropyStream, EntropyChecksum };

/// Decodes `g` into `codes` and MXFP4's `scales`, from copies of its parts; refused unless the digest holds.
pub fn decode(gpa: std.mem.Allocator, g: Group, parts: Parts, codes: []u8, scales: []u8) DecodeError!void {
    std.debug.assert(codes.len == g.codes.bytes and scales.len == if (g.scales) |s| s.bytes else 0);
    const words = try copyWords(gpa, parts.words);
    defer gpa.free(words);
    const starts = try copyWords(gpa, parts.starts);
    defer gpa.free(starts);
    const table = try copyWords(gpa, parts.table);
    defer gpa.free(table);
    try checkTable(g.kind, table);
    try checkStarts(g.meta.shape, starts, words);
    const coded: weight.Coded = .{ .kind = g.kind, .shape = g.meta.shape, .words = words, .starts = starts, .table = table };
    try coded.decode(codes, scales);
    var h = Sha256.init(.{});
    h.update(codes);
    h.update(scales);
    if (!std.mem.eql(u8, &h.finalResult(), &g.meta.digest)) return error.EntropyChecksum;
}

/// A part's words, copied out of storage that may be shared, mapped or misaligned.
fn copyWords(gpa: std.mem.Allocator, bytes: []const u8) error{ OutOfMemory, BadEntropyPart }![]u32 {
    if (bytes.len % 4 != 0) return error.BadEntropyPart;
    const out = try gpa.alloc(u32, bytes.len / 4);
    for (out, 0..) |*w, i| w.* = std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
    return out;
}

/// Every entry a lookup can meet: a code of 1 to 8 (FP8: 10) bits, its value only in the bits the kernels place.
fn checkTable(kind: weight.Kind, table: []const u32) error{BadEntropyTable}!void {
    if (table.len != tableWords(kind)) return error.BadEntropyTable;
    for (table, 0..) |e, i| {
        const len = e & 31;
        const value = e & ~@as(u32, 31);
        const ok = switch (kind) {
            .fp8 => len <= 10 and value & ~@as(u32, 0x3C003C00) == 0,
            .mxfp4 => len <= 8 and (if (i < 256) value & ~@as(u32, 0x0E000E00) == 0 else scaleEntry(value)),
        };
        if (len == 0 or !ok) return error.BadEntropyTable;
    }
}

/// An E8M0 scale's entry: the scale plus 14 in fp32's exponent, or nothing for a window no code starts.
fn scaleEntry(value: u32) bool {
    const e = value >> 23;
    return value & 0x007FFFE0 == 0 and (e == 0 or (e >= 14 and e <= 14 + 255));
}

/// Starts from 0 in order, the last strip ending one lane of zero words before the end.
fn checkStarts(s: weight.Shape, starts: []const u32, words: []const u32) error{BadEntropyStream}!void {
    if (starts.len != @as(usize, s.strips()) + 1 or starts[0] != 0) return error.BadEntropyStream;
    for (starts[0 .. starts.len - 1], starts[1..]) |a, b| if (b < a) return error.BadEntropyStream;
    const end: usize = starts[starts.len - 1];
    if (end + weight.lanes != words.len) return error.BadEntropyStream;
    if (std.mem.indexOfNone(u32, words[end..], &.{0}) != null) return error.BadEntropyStream;
}

/// A tensor that stands for part of a group: a row of `len` elements of `dtype` (a safetensors dtype name).
pub const Written = struct { name: []const u8, dtype: []const u8, len: usize, bytes: []const u8 };

/// What a writer codes: the plain tensors' bytes and layouts as the checkpoint stores them.
pub const Source = struct {
    kind: weight.Kind,
    shape: weight.Shape,
    codes: []const u8,
    codes_layout: Layout,
    scales: []const u8 = &.{},
    scales_layout: Layout = .{},
    /// MXFP4 only: the scales tensor's name in the checkpoint.
    scales_name: []const u8 = "",
};

/// The tensors that stand for `src` under `base`, decoded back and compared first; `a` is an arena: none is freed.
pub fn write(a: std.mem.Allocator, base: []const u8, src: Source) ![]Written {
    var m: Meta = .{ .kind = if (src.kind == .mxfp4) 0 else 1, .shape = src.shape, .codes = src.codes_layout, .scales = src.scales_layout, .digest = undefined };
    var h = Sha256.init(.{});
    h.update(src.codes);
    h.update(src.scales);
    m.digest = h.finalResult();
    var le = m;
    if (builtin.cpu.arch.endian() == .big) std.mem.byteSwapAllFields(Meta, &le);
    const meta = std.mem.toBytes(le);
    const g = try parse(&meta);
    if (src.codes.len != g.codes.bytes or src.scales.len != (if (g.scales) |s| s.bytes else 0)) return error.BadEntropyMeta;
    if (g.kind == .mxfp4 and !plainName(src.scales_name)) return error.BadEntropyMeta;
    // FP8's own scales are not coded; the codec checks its row kernels' block scales, which zeros pass
    const scale_rows: usize = (src.shape.rows + 31) / 32;
    var fp8_scales: []u8 = &.{};
    if (g.kind == .fp8) fp8_scales = try a.alloc(u8, scale_rows * src.shape.groups);
    @memset(fp8_scales, 0);
    const coded = try weight.encode(a, .{ .kind = src.kind, .shape = src.shape, .codes = src.codes, .scales = if (g.kind == .fp8) fp8_scales else src.scales });
    const parts: Parts = .{ .words = try wordBytes(a, coded.words), .starts = try wordBytes(a, coded.starts), .table = try wordBytes(a, coded.table) };
    const back = try a.alloc(u8, g.bytes());
    try decode(a, g, parts, back[0..g.codes.bytes], back[g.codes.bytes..]);
    if (!std.mem.eql(u8, back[0..g.codes.bytes], src.codes) or !std.mem.eql(u8, back[g.codes.bytes..], src.scales))
        return error.NotLossless;
    var out: std.ArrayList(Written) = .empty;
    const rows = [_]struct { []const u8, []const u8 }{ .{ tails.meta, &meta }, .{ tails.words, parts.words }, .{ tails.starts, parts.starts }, .{ tails.table, parts.table } };
    for (rows) |r| try out.append(a, .{ .name = try std.mem.concat(a, u8, &.{ base, r[0] }), .dtype = "U32", .len = r[1].len / 4, .bytes = try a.dupe(u8, r[1]) });
    if (g.kind == .mxfp4) try out.append(a, .{ .name = try std.mem.concat(a, u8, &.{ base, tails.scales }), .dtype = "U8", .len = src.scales_name.len, .bytes = try a.dupe(u8, src.scales_name) });
    return out.toOwnedSlice(a);
}

fn wordBytes(a: std.mem.Allocator, words: []const u32) ![]u8 {
    const out = try a.alloc(u8, 4 * words.len);
    for (words, 0..) |w, i| std.mem.writeInt(u32, out[4 * i ..][0..4], w, .little);
    return out;
}
