//! Which output tile a linear CTA index computes: strips of `group` tile columns, row by row within a strip.
const std = @import("std");

/// One output tile: its row (M) and column (N) in tile units.
pub const Tile = struct { m: u32, n: u32 };

/// Unique tiles a launch order touches, summed over every wave of `slots` CTAs that run together.
pub const Traffic = struct { a_tiles: u64 = 0, b_tiles: u64 = 0 };

/// A bijection from CTA index to output tile over a grid_m x grid_n tile grid; only launch order changes.
pub const Raster = struct {
    grid_m: u32,
    grid_n: u32,
    group: u32, // tile columns a strip, 1..grid_n; grid_n is plain row-major order

    pub fn init(grid_m: u32, grid_n: u32, group: u32) Raster {
        std.debug.assert(grid_m > 0 and grid_n > 0);
        return .{ .grid_m = grid_m, .grid_n = grid_n, .group = std.math.clamp(group, 1, grid_n) };
    }

    pub fn rowMajor(grid_m: u32, grid_n: u32) Raster {
        return init(grid_m, grid_n, grid_n);
    }

    pub fn tiles(r: Raster) u64 {
        return @as(u64, r.grid_m) * r.grid_n;
    }

    fn fullStrips(r: Raster) u32 {
        return r.grid_n / r.group;
    }

    /// Strip s's first CTA index and its width in tile columns (the last strip may be narrower).
    fn strip(r: Raster, s: u32) struct { first: u64, width: u32 } {
        const span = @as(u64, r.group) * r.grid_m;
        const width = if (s < r.fullStrips()) r.group else r.grid_n - r.fullStrips() * r.group;
        return .{ .first = span * s, .width = width };
    }

    fn stripOf(r: Raster, cta: u64) u32 {
        return @intCast(@min(cta / (@as(u64, r.group) * r.grid_m), r.fullStrips()));
    }

    /// The tile CTA `cta` computes; every cta below tiles() gets a distinct tile inside the grid.
    pub fn tileOf(r: Raster, cta: u64) Tile {
        std.debug.assert(cta < r.tiles());
        const s = r.stripOf(cta);
        const st = r.strip(s);
        const off = cta - st.first;
        return .{ .m = @intCast(off / st.width), .n = s * r.group + @as(u32, @intCast(off % st.width)) };
    }

    /// The inverse of tileOf.
    pub fn ctaOf(r: Raster, t: Tile) u64 {
        std.debug.assert(t.m < r.grid_m and t.n < r.grid_n);
        const s = @min(t.n / r.group, r.fullStrips());
        const st = r.strip(s);
        return st.first + @as(u64, t.m) * st.width + (t.n - s * r.group);
    }

    /// Distinct tile rows (A tiles) and tile columns (B tiles) the CTAs lo..hi-1 touch.
    pub fn window(r: Raster, lo: u64, hi: u64) Traffic {
        std.debug.assert(lo < hi and hi <= r.tiles());
        const first_s = r.stripOf(lo);
        const last_s = r.stripOf(hi - 1);
        var cols: u64 = 0;
        var s = first_s;
        while (s <= last_s) : (s += 1) {
            const st = r.strip(s);
            const p = @max(lo, st.first) - st.first;
            const q = @min(hi, st.first + @as(u64, st.width) * r.grid_m) - st.first;
            cols += @min(st.width, q - p); // consecutive offsets cover min(width, count) distinct columns
        }
        const a = r.strip(first_s);
        const z = r.strip(last_s);
        const top = (lo - a.first) / a.width;
        const bottom = (hi - 1 - z.first) / z.width;
        // One strip: rows top..bottom. Two: top..last row, then 0..bottom. More: a middle strip spans every row.
        const whole = last_s - first_s > 1 or bottom + 1 >= top;
        const split = r.grid_m - top + bottom + 1;
        const rows: u64 = if (first_s == last_s) bottom - top + 1 else if (whole) r.grid_m else split;
        return .{ .a_tiles = rows, .b_tiles = cols };
    }

    /// Unique A and B tiles summed over the launch's waves of `slots` concurrent CTAs.
    pub fn traffic(r: Raster, slots: u64) Traffic {
        std.debug.assert(slots > 0);
        var t: Traffic = .{};
        var lo: u64 = 0;
        while (lo < r.tiles()) : (lo += slots) {
            const w = r.window(lo, @min(r.tiles(), lo + slots));
            t.a_tiles += w.a_tiles;
            t.b_tiles += w.b_tiles;
        }
        return t;
    }
};

/// Bytes a launch order moves into L2 per K step: unique A tiles times a_bytes plus unique B tiles times b_bytes.
pub fn trafficBytes(t: Traffic, a_bytes: u64, b_bytes: u64) u64 {
    return t.a_tiles * a_bytes + t.b_tiles * b_bytes;
}

/// The strip width with the least L2 traffic per wave; row-major (grid_n) wins every tie, so it never costs more.
pub fn bestGroup(grid_m: u32, grid_n: u32, slots: u64, a_bytes: u64, b_bytes: u64) u32 {
    var best = grid_n;
    var least = trafficBytes(Raster.rowMajor(grid_m, grid_n).traffic(slots), a_bytes, b_bytes);
    var cands: [64]u32 = undefined;
    var n: usize = 0;
    var p: u32 = 1;
    while (p < grid_n and n < 32) : (p *= 2) {
        cands[n] = p;
        n += 1;
    }
    var j: u64 = 1;
    while (j <= 16) : (j += 1) {
        cands[n] = @intCast(@min(grid_n, (slots + j * grid_m - 1) / (j * grid_m))); // one wave spans j strip rows
        n += 1;
    }
    for (cands[0..n]) |g| {
        if (g >= grid_n) continue;
        const cost = trafficBytes(Raster.init(grid_m, grid_n, g).traffic(slots), a_bytes, b_bytes);
        if (cost < least) {
            least = cost;
            best = g;
        }
    }
    return best;
}
