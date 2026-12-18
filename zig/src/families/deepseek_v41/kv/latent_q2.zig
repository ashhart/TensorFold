//! TFQ latent Q2: DeepSeek-V4.1 MLA latent KV rows at 2 to 4 bits after a signed FWHT-256 (opt-in, not wired).

const std = @import("std");
const m = @import("latent_q2_math.zig");

pub const block = m.block;

pub const Error = error{
    BadLayers,
    BadLatent,
    BadRope,
    BadGroup,
    BadBits,
    Overflow,
    OutOfRange,
    BadLength,
    NonFinite,
    ScaleOverflow,
    BadScale,
};

/// The 0.89 GB target in decimal bytes; admission is strict, so a cache fits only when its total stays below it.
pub const target_bytes: u64 = 890_000_000;

/// The widest latent or RoPE key a geometry may name, so row sizes stay small integers.
pub const max_dim: u32 = 1 << 16;

/// A layer holds `sinks` exact FP16 rows, then coded rows (codes, FP16 group scales, FP16 RoPE key), by position.
pub const Geometry = struct {
    layers: u32 = 60,
    latent: u32 = 512,
    rope: u32 = 64,
    sinks: u32 = 4,
    bits: u8 = 2,
    group: u32 = 256,

    pub fn check(g: Geometry) Error!void {
        if (g.layers == 0) return error.BadLayers;
        if (g.latent == 0 or g.latent % block != 0 or g.latent > max_dim) return error.BadLatent;
        if (g.rope > max_dim) return error.BadRope;
        if (g.group < 16 or g.group > block or !std.math.isPowerOfTwo(g.group)) return error.BadGroup;
        if (g.bits < 2 or g.bits > 4) return error.BadBits;
    }

    /// The packed codes of a coded row's latent.
    pub fn codeBytes(g: Geometry) u64 {
        return @as(u64, g.latent) * g.bits / 8;
    }

    /// A coded row's FP16 scales, one per group.
    pub fn scaleBytes(g: Geometry) u64 {
        return @as(u64, g.latent) / g.group * 2;
    }

    pub fn ropeBytes(g: Geometry) u64 {
        return @as(u64, g.rope) * 2;
    }

    /// A coded row: codes, then scales, then the FP16 RoPE key.
    pub fn rowBytes(g: Geometry) u64 {
        return g.codeBytes() + g.scaleBytes() + g.ropeBytes();
    }

    /// A sink row: the FP16 latent, then the FP16 RoPE key.
    pub fn sinkBytes(g: Geometry) u64 {
        return (@as(u64, g.latent) + g.rope) * 2;
    }

    pub fn rowLen(g: Geometry, position: u64) u64 {
        return if (position < g.sinks) g.sinkBytes() else g.rowBytes();
    }

    /// One layer's bytes for its first `tokens` positions.
    pub fn layerBytes(g: Geometry, tokens: u64) Error!u64 {
        try g.check();
        const exact = @min(tokens, g.sinks);
        return add(try mul(exact, g.sinkBytes()), try mul(tokens - exact, g.rowBytes()));
    }

    /// Every layer's bytes for `tokens` positions.
    pub fn totalBytes(g: Geometry, tokens: u64) Error!u64 {
        return mul(try g.layerBytes(tokens), g.layers);
    }

    /// Where a layer's position lives in a cache of `capacity` positions per layer; the whole cache must fit u64.
    pub fn span(g: Geometry, capacity: u64, layer: u32, position: u64) Error!Span {
        try g.check();
        if (layer >= g.layers or position >= capacity) return error.OutOfRange;
        const total = try g.totalBytes(capacity);
        const base = try mul(try g.layerBytes(capacity), layer);
        const s: Span = .{ .offset = try add(base, try g.layerBytes(position)), .len = g.rowLen(position) };
        std.debug.assert(s.offset <= total and s.len <= total - s.offset);
        return s;
    }
};

pub const Span = struct { offset: u64, len: u64 };

pub const Admission = struct { bytes: u64, cap: u64, fits: bool };

/// Whether `tokens` positions on every layer fit strictly under `cap` bytes, with the exact total.
pub fn admit(g: Geometry, tokens: u64, cap: u64) Error!Admission {
    const bytes = try g.totalBytes(tokens);
    return .{ .bytes = bytes, .cap = cap, .fits = bytes < cap };
}

/// The most positions per layer whose total stays strictly under `cap` (0 when not even one fits).
pub fn maxTokens(g: Geometry, cap: u64) Error!u64 {
    try g.check();
    var lo: u64 = 0;
    var hi: u64 = std.math.maxInt(u64);
    while (hi - lo > 1) {
        const mid = lo + (hi - lo) / 2;
        const bytes = g.totalBytes(mid) catch |e| switch (e) {
            error.Overflow => {
                hi = mid;
                continue;
            },
            else => return e,
        };
        if (bytes < cap) lo = mid else hi = mid;
    }
    return lo;
}

/// Codes one position's row into `out`; inputs are checked in full before any byte of `out` is written.
pub fn encode(g: Geometry, position: u64, latent: []const f16, rope: []const f16, out: []u8) Error!void {
    try g.check();
    if (latent.len != g.latent or rope.len != g.rope or out.len != g.rowLen(position)) return error.BadLength;
    for (latent) |x| if (!std.math.isFinite(x)) return error.NonFinite;
    for (rope) |x| if (!std.math.isFinite(x)) return error.NonFinite;
    if (position < g.sinks) {
        putHalves(out[0 .. latent.len * 2], latent);
        putHalves(out[latent.len * 2 ..], rope);
        return;
    }
    try codeLatent(g, latent, null);
    const codes = out[0..g.codeBytes()];
    @memset(codes, 0);
    try codeLatent(g, latent, out[0 .. g.codeBytes() + g.scaleBytes()]);
    putHalves(out[g.codeBytes() + g.scaleBytes() ..], rope);
}

/// Pass one (dest null) only checks every group's scale; pass two writes codes and scales.
fn codeLatent(g: Geometry, latent: []const f16, dest: ?[]u8) Error!void {
    const groups = block / g.group;
    var buf: [block]f32 = undefined;
    for (0..g.latent / block) |b| {
        for (&buf, latent[b * block ..][0..block]) |*v, x| v.* = x;
        m.rotate(&buf);
        for (0..groups) |k| {
            const xs = buf[k * g.group ..][0..g.group];
            const s = m.groupScale(xs);
            if (!std.math.isFinite(s)) return error.ScaleOverflow;
            const d = dest orelse continue;
            const gi = b * groups + k;
            std.mem.writeInt(u16, d[g.codeBytes() + gi * 2 ..][0..2], @bitCast(s), .little);
            const scale: f32 = s;
            for (xs, 0..) |x, i| {
                const v = if (scale == 0) 0 else x / scale;
                m.put(d[0..g.codeBytes()], b * block + k * g.group + i, g.bits, m.nearest(g.bits, v));
            }
        }
    }
}

/// Decodes one position's row: sinks give back their FP16 values exactly; stored bytes are checked before writing.
pub fn decode(g: Geometry, position: u64, row: []const u8, latent: []f32, rope: []f16) Error!void {
    try g.check();
    if (latent.len != g.latent or rope.len != g.rope or row.len != g.rowLen(position)) return error.BadLength;
    if (position < g.sinks) {
        try finiteHalves(row);
        for (latent, 0..) |*v, i| v.* = getHalf(row, i);
        getHalves(rope, row[latent.len * 2 ..]);
        return;
    }
    const scales = row[g.codeBytes() .. g.codeBytes() + g.scaleBytes()];
    const keys = row[g.codeBytes() + g.scaleBytes() ..];
    try finiteHalves(keys);
    for (0..scales.len / 2) |i| {
        const s = getHalf(scales, i);
        if (!std.math.isFinite(s) or std.math.signbit(s)) return error.BadScale;
    }
    const lv = m.levels(g.bits);
    var buf: [block]f32 = undefined;
    for (0..g.latent / block) |b| {
        for (&buf, 0..) |*v, i| {
            const at = b * block + i;
            const scale: f32 = getHalf(scales, at / g.group);
            v.* = lv[m.get(row[0..g.codeBytes()], at, g.bits)] * scale;
        }
        m.unrotate(&buf);
        @memcpy(latent[b * block ..][0..block], &buf);
    }
    getHalves(rope, keys);
}

/// Writes one position of one layer into a whole cache of `capacity` positions per layer.
pub fn store(
    g: Geometry,
    cache: []u8,
    capacity: u64,
    layer: u32,
    position: u64,
    latent: []const f16,
    rope: []const f16,
) Error!void {
    const s = try cacheSpan(g, cache.len, capacity, layer, position);
    try encode(g, position, latent, rope, cache[@intCast(s.offset)..][0..@intCast(s.len)]);
}

/// Reads one position of one layer back from a whole cache of `capacity` positions per layer.
pub fn load(
    g: Geometry,
    cache: []const u8,
    capacity: u64,
    layer: u32,
    position: u64,
    latent: []f32,
    rope: []f16,
) Error!void {
    const s = try cacheSpan(g, cache.len, capacity, layer, position);
    try decode(g, position, cache[@intCast(s.offset)..][0..@intCast(s.len)], latent, rope);
}

fn cacheSpan(g: Geometry, len: usize, capacity: u64, layer: u32, position: u64) Error!Span {
    if (len != try g.totalBytes(capacity)) return error.BadLength;
    return g.span(capacity, layer, position);
}

fn mul(a: u64, b: u64) Error!u64 {
    return std.math.mul(u64, a, b) catch error.Overflow;
}

fn add(a: u64, b: u64) Error!u64 {
    return std.math.add(u64, a, b) catch error.Overflow;
}

fn putHalves(dest: []u8, xs: []const f16) void {
    for (xs, 0..) |x, i| std.mem.writeInt(u16, dest[i * 2 ..][0..2], @bitCast(x), .little);
}

fn getHalf(src: []const u8, i: usize) f16 {
    return @bitCast(std.mem.readInt(u16, src[i * 2 ..][0..2], .little));
}

fn getHalves(dest: []f16, src: []const u8) void {
    for (dest, 0..) |*x, i| x.* = getHalf(src, i);
}

fn finiteHalves(src: []const u8) Error!void {
    for (0..src.len / 2) |i| if (!std.math.isFinite(getHalf(src, i))) return error.NonFinite;
}

test {
    _ = m;
}
