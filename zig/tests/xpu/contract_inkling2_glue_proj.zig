//! Inkling 2's XPU glue under the contract: ink2_proj against the DPAS model of its eight K slices, bit for bit.
const std = @import("std");
const core = @import("core");
const k_ = @import("contract_inkling2_glue_case.zig");
const Case = k_.Case;
const Ptr = k_.Ptr;
const G = k_.G;
const c = k_.c;
const Xg = @import("inkling2_xpu").glue;
const dpas = core.xe2_dpas;

/// The weight a shape's k names: a global layer's eight fused projections, a sliding layer's six, or wo.
pub const Which = enum(usize) { global, sliding, wo, head };

fn shp(rows: usize, n: usize, w: Which) c.Shape {
    return .{ .rows = rows, .n = n, .k = @backingInt(w) };
}

const proj_mini = [_]c.Shape{
    shp(8, 8664, .global), shp(1, 8664, .global), shp(32, 8600, .sliding), shp(5, 2304, .wo), shp(32, 2304, .wo), shp(13, 8664, .global),
};
const proj_tiny = [_]c.Shape{ shp(8, 1620, .global), shp(1, 1620, .global), shp(32, 1604, .sliding), shp(32, 256, .wo), shp(17, 256, .wo) };

const slices = 8; // ink2_proj's PKS

/// One output: eight chains of K / 8 inputs in K = 16 DPAS calls from +0, added in slice order in fp32, bf16 by RNE.
pub fn modeled(w: []const u32, x: []const u32) !u16 {
    const kc = w.len / slices;
    var s: f32 = 0;
    for (0..slices) |p| {
        const part = try dpas.dot(.bf16, w[p * kc ..][0..kc], x[p * kc ..][0..kc], 0.0);
        s = if (p == 0) part else s + part;
    }
    return Case.toBf(s);
}

pub const proj = struct {
    pub fn served(tiny: bool) []const c.Shape {
        return if (tiny) &proj_tiny else &proj_mini;
    }

    pub const Dims = struct { which: Which, K: usize, cols: usize };

    pub fn segsOf(s: *const Case, buf: *[8]Xg.proj.Seg) []const Xg.proj.Seg {
        const g = s.geo;
        return switch (@as(Which, @fromBackingInt(@intCast(s.shape.k)))) {
            .global => Xg.proj.attention(g.heads, g.kv_heads, true, buf),
            .sliding => Xg.proj.attention(g.heads, g.kv_heads, false, buf),
            .wo, .head => blk: {
                buf[0] = .{ .xi = 0, .j = @intCast(s.shape.n), .oc = 0 };
                break :blk buf[0..1];
            },
        };
    }

    pub fn dims(s: *const Case) Dims {
        const w: Which = @fromBackingInt(@intCast(s.shape.k));
        return .{ .which = w, .K = if (w == .wo) s.geo.queryWidth() else s.geo.hidden, .cols = s.shape.n };
    }

    // host slots: 0 weight bf16 [rows][K], 1 tiles, 2 x0, 3 x1, 4 x2; device slots the same
    pub fn prepare(s: *Case) !bool {
        return prepareUpTo(s, Xg.proj_rows);
    }

    /// The prompt path takes any number of rows: `max` is the decode kernel's 32, or the caller's own bound.
    pub fn prepareUpTo(s: *Case, max: usize) !bool {
        const d = dims(s);
        const R = s.shape.rows;
        var buf: [8]Xg.proj.Seg = undefined;
        const segs = segsOf(s, &buf);
        var cols: usize = 0;
        for (segs) |g| cols += g.j;
        if (R == 0 or R > max or cols != d.cols) return false;
        const rng = s.rand();
        const nrows = Xg.proj.rows(segs);
        const w = try s.keep(u16, nrows * d.K);
        const tl = try s.keep(Xg.proj.Tile, nrows / 16);
        const xs = [3][]u16{ try s.keep(u16, R * d.K), try s.keep(u16, R * d.K), try s.keep(u16, R * d.K) };
        var off: [8]u32 = undefined;
        Xg.proj.offsets(segs, &off);
        for (segs, 0..) |g, i| for (0..g.j) |r| for (0..d.K) |q| {
            w[(off[i] + r) * d.K + q] = Case.bits(0.05 * rng.floatNorm(f64));
        };
        // a last output of bf16 subnormals only: its sums are subnormal, so a flush of them shows
        for (0..d.K) |q| w[(off[0] + segs[0].j - 1) * d.K + q] = @intCast(1 + rng.uintLessThan(u32, 127));
        for (xs) |x| for (x) |*v| {
            v.* = Case.bits(rng.floatNorm(f64));
        };
        // bf16 subnormals among both operands: the chain keeps them (the DPAS model's, and the card's)
        for (w) |*v| if (rng.uintLessThan(u32, 40) == 0) {
            v.* = @intCast(1 + rng.uintLessThan(u32, 127));
        };
        for (xs) |x| for (x) |*v| if (rng.uintLessThan(u32, 40) == 0) {
            v.* = @intCast(0x8000 | (1 + rng.uintLessThan(u32, 127)));
        };
        for (segs, 0..) |g, i| @memset(w[(off[i] + g.j) * d.K .. (off[i] + (g.j + 15) / 16 * 16) * d.K], 0);
        if (s.fill == .nonfinite) {
            xs[0][3] = c.toBf16(std.math.nan(f32));
            if (R > 1) {
                xs[0][d.K + 7] = c.toBf16(std.math.inf(f32)); // infinity against a subnormal weight, and against a zero pad row
                w[5 * d.K + 7] = 1;
            }
            if (R > 2) xs[0][2 * d.K + 9] = c.toBf16(-std.math.inf(f32));
            xs[1][5] = c.toBf16(std.math.inf(f32));
        }
        if (d.which == .wo or d.which == .head) try Xg.proj.uniform(@intCast(d.cols), tl) else try Xg.proj.tiles(segs, tl);
        try s.upload(0, w);
        try s.upload(1, tl);
        for (xs, 0..) |x, i| try s.upload(2 + i, x);
        try s.output(.bf16, R * cols);
        s.extra[0] = nrows / 16;
        return true;
    }

    pub fn weight(s: *const Case) Xg.Weight {
        return .{ .w = s.in[0], .tiles = s.in[1], .n_tiles = @intCast(s.extra[0]) };
    }

    pub fn launch(s: *Case, k: *const G.Kernels, dst: [6]Ptr, _: bool) !void {
        const d = dims(s);
        try G.project(k, s.stream(), weight(s), .{ s.in[2], s.in[3], s.in[4] }, dst[0], @intCast(d.K), @intCast(s.shape.rows));
    }

    /// Each row alone: its slices land at 1 * oc, and move to the grouped layout's R * oc + row * j.
    pub fn apart(s: *Case) !void {
        const d = dims(s);
        const R = s.shape.rows;
        const a = s.rig.a;
        var buf: [8]Xg.proj.Seg = undefined;
        const segs = segsOf(s, &buf);
        try s.cat.resize(a, R * d.cols * 2);
        @memset(s.cat.items, 0xff);
        const one = try s.rig.scratch(d.cols * 2);
        for (0..R) |r| {
            try s.poison(one, d.cols * 2);
            const x: [3]Ptr = .{ Xg.at(s.in[2], r * d.K * 2), Xg.at(s.in[3], r * d.K * 2), Xg.at(s.in[4], r * d.K * 2) };
            try G.project(&s.kern, s.stream(), weight(s), x, one, @intCast(d.K), 1);
            const got = try s.rig.bytes(one, d.cols * 2);
            for (segs) |g| @memcpy(s.cat.items[(R * g.oc + r * g.j) * 2 ..][0 .. g.j * 2], got[g.oc * 2 ..][0 .. g.j * 2]);
        }
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const d = dims(s);
        const R = s.shape.rows;
        const a = s.rig.a;
        const out = try s.rig.outputBytes();
        var buf: [8]Xg.proj.Seg = undefined;
        const segs = segsOf(s, &buf);
        var off: [8]u32 = undefined;
        Xg.proj.offsets(segs, &off);
        const w = std.mem.bytesAsSlice(u16, s.host[0]);
        const ww = try a.alloc(u32, w.len);
        defer a.free(ww);
        for (w, ww) |v, *o| o.* = v;
        const xw = try a.alloc(u32, 3 * R * d.K);
        defer a.free(xw);
        for (0..3) |i| for (std.mem.bytesAsSlice(u16, s.host[2 + i]), 0..) |v, j| {
            xw[i * R * d.K + j] = v;
        };
        for (segs, 0..) |g, si| for (0..R) |r| for (0..g.j) |col| {
            const want = try modeled(ww[(off[si] + col) * d.K ..][0..d.K], xw[g.xi * R * d.K + r * d.K ..][0..d.K]);
            const at_ = (R * g.oc + r * g.j + col) * 2;
            const got = std.mem.readInt(u16, out[at_..][0..2], .little);
            if (got != want) return s.fail("segment {d} row {d} column {d}: {x:0>4} where the K-sliced DPAS chain gives {x:0>4}", .{ si, r, col, got, want });
        };
        return null;
    }
};
