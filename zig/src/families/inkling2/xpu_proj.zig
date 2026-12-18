//! Inkling 2's fused attention projections on the Intel GPU (glue_proj.h ink2_proj): the joined weight's 16-row tiles.
const std = @import("std");
const config = @import("config.zig");

/// One 16-row tile of the concatenated weight: input xi (0, 1 or 2), outputs jl.. of a [rows][ld] slice at rows * oc.
pub const Tile = extern struct { xi: u32, oc: u32, ld: u32, jl: u32 };

/// One projection of the launch: j outputs from input xi into the slice whose start is rows * oc elements of out.
pub const Seg = struct { xi: u32, j: u32, oc: u32 };

/// Dynamic conv taps a global layer's key (and value) projects: 4 taps a key head.
pub fn tapColumns(kv_heads: u32) u32 {
    return config.conv_taps * kv_heads;
}

/// A layer's projections in weight order: q, rel, gate, sink on x0, k (taps) on x1, v (taps) on x2; oc as pj's slices.
pub fn attention(heads: u32, kv_heads: u32, dynamic: bool, out: *[8]Seg) []const Seg {
    const qd = heads * config.head_dim;
    const kd = kv_heads * config.head_dim;
    const rel = heads * config.d_rel;
    const taps = tapColumns(kv_heads);
    const tail = 2 * qd + 2 * kd + rel;
    const all = [8]Seg{
        .{ .xi = 0, .j = qd, .oc = 0 },
        .{ .xi = 0, .j = rel, .oc = qd + 2 * kd },
        .{ .xi = 0, .j = qd, .oc = qd + 2 * kd + rel },
        .{ .xi = 0, .j = heads, .oc = tail },
        .{ .xi = 1, .j = kd, .oc = qd },
        .{ .xi = 1, .j = taps, .oc = tail + heads },
        .{ .xi = 2, .j = kd, .oc = qd + kd },
        .{ .xi = 2, .j = taps, .oc = tail + heads + taps },
    };
    if (dynamic) {
        out.* = all;
        return out[0..8];
    }
    const sliding = [6]Seg{ all[0], all[1], all[2], all[3], all[4], all[6] };
    @memcpy(out[0..6], &sliding);
    return out[0..6];
}

/// ink2_proj_p's store: oc is read as a 16-bit word, and ld x row (rows up to 2^14) must fit 32 bits.
pub const max_oc = 1 << 16;
pub const max_ld = 1 << 18;

fn tilesOf(j: u32) u32 {
    return (j + 15) / 16;
}

/// Rows of the concatenated weight: each segment's j rounded up to 16.
pub fn rows(segs: []const Seg) usize {
    var n: usize = 0;
    for (segs) |s| n += 16 * @as(usize, tilesOf(s.j));
    return n;
}

/// The tiles of segs in weight order, into out (rows(segs) / 16 of them).
pub fn tiles(segs: []const Seg, out: []Tile) error{Inkling2Tiles}!void {
    if (out.len * 16 != rows(segs)) return error.Inkling2Tiles;
    for (segs) |s| if (s.oc >= max_oc or s.j >= max_ld) return error.Inkling2Tiles;
    var t: usize = 0;
    for (segs) |s| {
        for (0..tilesOf(s.j)) |i| {
            out[t] = .{ .xi = s.xi, .oc = s.oc, .ld = s.j, .jl = @intCast(16 * i) };
            t += 1;
        }
    }
}

/// The tiles of one weight of `j` rows (the output projection, the unembedding) on input 0, rows `j` apart.
pub fn uniform(j: u32, out: []Tile) error{Inkling2Tiles}!void {
    if (j % 16 != 0 or j >= max_ld or out.len * 16 != j) return error.Inkling2Tiles;
    for (out, 0..) |*e, i| e.* = .{ .xi = 0, .oc = 0, .ld = j, .jl = @intCast(16 * i) };
}

/// Tiles t0.. t0 + nt of the joined weight that read one input.
pub const Run = struct { t0: u32, nt: u32 };

/// The segments' tiles as runs of one input each (consecutive segments on the same input join), in weight order.
pub fn runs(segs: []const Seg, out: *[8]Run) []const Run {
    var n: usize = 0;
    var t: u32 = 0;
    for (segs, 0..) |s, i| {
        const nt = tilesOf(s.j);
        if (i > 0 and segs[i - 1].xi == s.xi) {
            out[n - 1].nt += nt;
        } else {
            out[n] = .{ .t0 = t, .nt = nt };
            n += 1;
        }
        t += nt;
    }
    return out[0..n];
}

/// The whole weight as one run (the output projection, the unembedding).
pub fn whole(tile_count: u32, out: *[8]Run) []const Run {
    out[0] = .{ .t0 = 0, .nt = tile_count };
    return out[0..1];
}

/// First row of each segment in the concatenated weight (each padded to 16 rows).
pub fn offsets(segs: []const Seg, out: []u32) void {
    var r: u32 = 0;
    for (segs, 0..) |s, i| {
        out[i] = r;
        r += 16 * tilesOf(s.j);
    }
}
