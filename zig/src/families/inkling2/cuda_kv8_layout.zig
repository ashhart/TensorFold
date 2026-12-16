//! Inkling 2 Mini's opt-in CUDA `--kv-cache fp8` addresses: where a visit's E4M3 rows and FP32 scales would sit.
const std = @import("std");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const kv8 = @import("cuda_kv8.zig");

/// The two rows a position stores in a visit.
pub const Side = enum { key, value };

pub const Error = error{ BadLoopCache, UnsupportedKvWidth, BadKvCache, KvRowOutOfRange };

/// One row's absolute byte offsets in a stream cache: its `dim` E4M3 codes and its little-endian FP32 scale.
pub const Row = struct { codes: u64, scale: u64 };

/// A visit's FP8 block: key then value codes ([kv][ring][dim] each), then key then value scales ([kv][ring]).
pub const Slot = struct {
    offset: u64, // the block's first byte in the stream cache
    kv: u32, // KV heads
    dim: u32, // a head's width
    ring: u32, // rows a head holds: the served BF16 ring, so a position keeps its row index

    /// One side's codes: kv * ring rows of dim bytes.
    pub fn codeBytes(s: Slot) u64 {
        return @as(u64, s.kv) * s.ring * s.dim;
    }

    /// One side's scales: kv * ring FP32 values.
    pub fn scaleBytes(s: Slot) u64 {
        return @as(u64, s.kv) * s.ring * 4;
    }

    /// The whole block, as cuda_kv8.kvBytes counts it for this ring.
    pub fn bytes(s: Slot) u64 {
        return 2 * (s.codeBytes() + s.scaleBytes());
    }

    /// The row index attention.cu gives (head, pos) in a BF16 ring: h * ring + pos % ring.
    pub fn index(s: Slot, head: u32, pos: u32) Error!u64 {
        if (head >= s.kv) return error.KvRowOutOfRange;
        return @as(u64, head) * s.ring + pos % s.ring;
    }

    /// The offsets of `side`'s row for (head, pos).
    pub fn row(s: Slot, side: Side, head: u32, pos: u32) Error!Row {
        const i = try s.index(head, pos);
        const codes = s.offset + @as(u64, @backingInt(side)) * s.codeBytes();
        const scales = s.offset + 2 * s.codeBytes() + @as(u64, @backingInt(side)) * s.scaleBytes();
        return .{ .codes = codes + i * s.dim, .scale = scales + i * 4 };
    }
};

/// `span` rows rounded up to the 64-row tile, in u64; BadLoopCache when the ring cannot be a u32.
fn ringOf(span: u64) Error!u32 {
    return std.math.cast(u32, std.mem.alignForward(u64, span, 64)) orelse error.BadLoopCache;
}

/// A stream's FP8 cache: each visit's block in visit order, then loop.CacheLayout's unchanged FP32 conv states.
pub const Layout = struct {
    slots: [config.max_visits]Slot,
    n: u32,
    context: u32,
    conv_offset: u64, // the first conv state's byte: the end of the last FP8 block
    conv_bytes: u64, // one visit's four conv states
    bytes: u64,

    pub fn init(c: *const config.Text, p: *const plan_.Plan, context: u32) Error!Layout {
        if (context == 0 or context > c.max_context or p.n_visits != c.visitCount()) return error.BadLoopCache;
        var out: Layout = undefined;
        out.n = p.n_visits;
        out.context = context;
        const rows: u32 = @min(2048, context);
        var end: u64 = 0;
        for (p.visits[0..p.n_visits], 0..) |visit, i| {
            const layer = p.layers[visit.layer];
            try kv8.width(layer.heads.dim);
            const span: u64 = if (layer.kind == .global) context else @as(u64, c.window) + rows - 1;
            const ring = try ringOf(span);
            out.slots[i] = .{ .offset = end, .kv = layer.heads.kv, .dim = layer.heads.dim, .ring = ring };
            const block = kv8.kvBytes(ring, layer.heads, true) catch return error.BadLoopCache;
            end = std.math.add(u64, end, block) catch return error.BadLoopCache;
        }
        out.conv_offset = end;
        out.conv_bytes = 4 * 3 * (2 * @as(u64, c.local.kv) * c.local.dim + 2 * @as(u64, c.hidden));
        const conv = std.math.mul(u64, out.conv_bytes, p.n_visits) catch return error.BadLoopCache;
        out.bytes = std.math.add(u64, end, conv) catch return error.BadLoopCache;
        return out;
    }

    pub fn at(l: *const Layout, visit: u32) Error!Slot {
        if (visit >= l.n) return error.KvRowOutOfRange;
        return l.slots[visit];
    }

    /// A visit's conv states, in loop.CacheLayout's order.
    pub fn convAt(l: *const Layout, visit: u32) Error!u64 {
        if (visit >= l.n) return error.KvRowOutOfRange;
        return l.conv_offset + @as(u64, visit) * l.conv_bytes;
    }

    /// `side`'s row for (visit, head, pos): positions past the admitted context are refused.
    pub fn row(l: *const Layout, visit: u32, side: Side, head: u32, pos: u32) Error!Row {
        if (pos >= l.context) return error.KvRowOutOfRange;
        return (try l.at(visit)).row(side, head, pos);
    }
};

/// A row's place in `cache`, after checking the cache is the layout's whole stream.
fn place(cache_len: usize, l: *const Layout, visit: u32, side: Side, head: u32, pos: u32, len: usize) Error!Row {
    if (cache_len != l.bytes) return error.BadKvCache;
    const r = try l.row(visit, side, head, pos);
    if (len != l.slots[visit].dim) return error.UnsupportedKvWidth;
    return r;
}

/// Quantizes `x` as kv_fp8.cuh's finite-scale quantizer and writes its codes and scale; a refusal writes nothing.
pub fn store(cache: []u8, l: *const Layout, visit: u32, side: Side, head: u32, pos: u32, x: []const f32) !void {
    const r = try place(cache.len, l, visit, side, head, pos, x.len);
    const scale = try kv8.quantRow(x, cache[@intCast(r.codes)..][0..x.len]);
    std.mem.writeInt(u32, cache[@intCast(r.scale)..][0..4], @bitCast(scale), .little);
}

/// The attention read's input for one row; a NaN code or a bad scale is refused before `out` is written.
pub fn load(cache: []const u8, l: *const Layout, visit: u32, side: Side, head: u32, pos: u32, out: []f32) !void {
    const r = try place(cache.len, l, visit, side, head, pos, out.len);
    const codes = cache[@intCast(r.codes)..][0..out.len];
    const scale: f32 = @bitCast(std.mem.readInt(u32, cache[@intCast(r.scale)..][0..4], .little));
    if (!std.math.isFinite(scale) or scale <= 0) return error.InvalidKvScale;
    for (codes) |code| _ = try kv8.decode(code);
    try kv8.dequantRow(codes, scale, out);
}
