//! lfm3.cl's split-K attention pair over row tiles: rows are independent, so the bits stay; po/pm/pl hold a tile.
const std = @import("std");
const rt = @import("rt.zig");

/// Bytes a tile's po (nq heads x maxc chunks x head_dim f32 a row) may take: a pass that fits is one tile.
pub const budget: usize = 32 << 20;

/// Rows a tile takes: the most whose po fits the budget, at least one.
pub fn tileRows(nq: usize, maxc: usize, head_dim: usize) usize {
    return @max(1, budget / (nq * maxc * head_dim * 4));
}

/// Partial scratch rows for passes of up to `max_rows` rows.
pub fn scratchRows(max_rows: usize, nq: usize, maxc: usize, head_dim: usize) usize {
    return @min(max_rows, tileRows(nq, maxc, head_dim));
}

/// A pass's rows: q and out [rows, nq, head_dim] bf16, gate [rows, nq] bf16, device addresses; the first at pos0.
pub const Rows = struct { q: u64, gate: u64, out: u64, rows: usize, pos0: usize };

/// One tile: its rows' addresses, first position, rows, and the chunks its last row's keys span.
pub const Tile = struct { q: u64, gate: u64, out: u64, pos0: u32, rows: u32, chunks: u32 };

/// `l.tile(t)` for each tile of `size` rows; `l` names nq, head_dim, chunk and window as the kernels take them.
pub fn tilesOf(l: anytype, a: Rows, size: usize) !void {
    const row = @as(usize, l.nq) * l.head_dim * 2;
    var r0: usize = 0;
    while (r0 < a.rows) : (r0 += size) {
        const n = @min(size, a.rows - r0);
        const end = a.pos0 + r0 + n;
        const span = if (l.window == 0) end else @min(end, l.window);
        try l.tile(.{
            .q = a.q + r0 * row,
            .gate = a.gate + r0 * l.nq * 2,
            .out = a.out + r0 * row,
            .pos0 = @intCast(a.pos0 + r0),
            .rows = @intCast(n),
            .chunks = @intCast((span + l.chunk - 1) / l.chunk),
        });
    }
}

/// The pair on the device: keys at slot k % ring of kc/vc, partials in po/pm/pl (`maxc` chunks a row, tile rows).
pub const Pair = struct {
    r: *rt.Runtime,
    part: *rt.Kernel,
    merge: *rt.Kernel,
    kc: u64,
    vc: u64,
    po: u64,
    pm: u64,
    pl: u64,
    nq: u32,
    nkv: u32,
    head_dim: u32,
    chunk: u32,
    ring: u32,
    window: u32,
    maxc: u32,
    scale: f32,

    pub fn attention(p: Pair, a: Rows) !void {
        try tilesOf(p, a, tileRows(p.nq, p.maxc, p.head_dim));
    }

    pub fn tile(p: Pair, t: Tile) !void {
        try set(p.r, p.part, .{ t.q, p.kc, p.vc, p.po, p.pm, p.pl, t.pos0, p.chunk, p.ring, p.window, p.nkv, p.maxc, p.scale });
        try p.part.launch(.{ p.nkv, t.chunks, t.rows });
        try set(p.r, p.merge, .{ p.po, p.pm, p.pl, t.gate, t.out, t.pos0, p.chunk, p.window, p.nq, p.maxc });
        try p.merge.launch(.{ p.nq, t.rows, 1 });
    }
};

fn set(r: *rt.Runtime, k: *rt.Kernel, args: anytype) !void {
    inline for (args, 0..) |v, i| switch (@TypeOf(v)) {
        u64 => try k.setBuffer(i, .{ .rt = r, .ptr = @ptrFromInt(v), .len = 0 }),
        u32 => try k.setU32(i, v),
        f32 => try k.setF32(i, v),
        else => @compileError("attn_tiles: a u64 address, u32 or f32"),
    };
}

/// The kernels' arithmetic on the host, addresses as element offsets: tiled against untiled on random rows.
const Emu = struct {
    q: []const f32,
    kc: []const f32,
    vc: []const f32,
    gate: []const f32,
    out: []f32,
    po: []f32,
    pm: []f32,
    pl: []f32,
    scratch_rows: usize,
    nq: u32,
    nkv: u32,
    head_dim: u32,
    chunk: u32,
    ring: u32,
    window: u32,
    maxc: u32,
    plant_merge_pos: ?u32 = null, // a planted bug: every tile merged at this position (the pass's first)

    fn keyLo(p: usize, window: usize) usize {
        return if (window == 0 or p + 1 <= window) 0 else p + 1 - window;
    }

    // q, gate and out addresses are bytes of bf16 rows, as the device's: halved into element offsets here
    pub fn tile(e: *Emu, t: Tile) !void {
        if (t.rows > e.scratch_rows) return error.ScratchRows;
        const hd = e.head_dim;
        const gq = e.nq / e.nkv;
        for (0..t.rows) |z| for (0..e.nq) |h| for (0..t.chunks) |c| {
            const p = t.pos0 + z;
            const lo = keyLo(p, e.window) + c * e.chunk;
            const hi = @min(p + 1, lo + e.chunk);
            const qr = e.q[t.q / 2 + (z * e.nq + h) * hd ..][0..hd];
            var m: f32 = -std.math.inf(f32);
            var l: f32 = 0;
            const slot = (z * e.nq + h) * e.maxc + c;
            const o = e.po[slot * hd ..][0..hd];
            @memset(o, 0);
            var k = lo;
            while (k < hi) : (k += 1) {
                const base = ((k % e.ring) * e.nkv + h / gq) * hd;
                var s: f32 = 0;
                for (0..hd) |d| s += qr[d] * e.kc[base + d];
                const mn = @max(m, s);
                const corr = @exp(m - mn);
                const w = @exp(s - mn);
                l = l * corr + w;
                for (0..hd) |d| o[d] = o[d] * corr + w * e.vc[base + d];
                m = mn;
            }
            e.pm[slot] = m;
            e.pl[slot] = l;
        };
        const pos0 = e.plant_merge_pos orelse t.pos0;
        for (0..t.rows) |z| for (0..e.nq) |h| {
            const p = pos0 + z;
            const nch = (p + 1 - keyLo(p, e.window) + e.chunk - 1) / e.chunk;
            const base = (z * e.nq + h) * e.maxc;
            var mx: f32 = -std.math.inf(f32);
            for (0..nch) |c| mx = @max(mx, e.pm[base + c]);
            var big_l: f32 = 0;
            const dst = e.out[t.out / 2 + (z * e.nq + h) * hd ..][0..hd];
            @memset(dst, 0);
            for (0..nch) |c| {
                const w = @exp(e.pm[base + c] - mx);
                big_l += e.pl[base + c] * w;
                for (dst, e.po[(base + c) * hd ..][0..hd]) |*d, v| d.* += v * w;
            }
            const g = 1.0 / (1.0 + @exp(-e.gate[t.gate / 2 + z * e.nq + h]));
            for (dst) |*d| d.* = d.* / big_l * g;
        };
    }
};

fn emuRun(gpa: std.mem.Allocator, src: Emu, a: Rows, size: usize, plant: bool) ![]f32 {
    var e = src;
    const slots = size * e.nq * e.maxc;
    e.scratch_rows = size;
    e.po = try gpa.alloc(f32, slots * e.head_dim);
    defer gpa.free(e.po);
    e.pm = try gpa.alloc(f32, slots);
    defer gpa.free(e.pm);
    e.pl = try gpa.alloc(f32, slots);
    defer gpa.free(e.pl);
    e.out = try gpa.alloc(f32, a.rows * e.nq * e.head_dim);
    @memset(e.out, std.math.nan(f32));
    if (plant) e.plant_merge_pos = @intCast(a.pos0);
    try tilesOf(&e, a, size);
    return e.out;
}

test "attn tiles: 16-row tiles give the untiled pass's bits on random rows; a planted merge position goes red" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x7f80);
    const rnd = prng.random();
    const hd = 16;
    const nq = 4;
    const nkv = 2;
    const cap = 700;
    const kv = try gpa.alloc(f32, 2 * cap * nkv * hd);
    defer gpa.free(kv);
    for (kv) |*v| v.* = rnd.floatNorm(f32);
    var planted_red: usize = 0;
    // rows over the tile edge, full and sliding attention (window 64 in a ring of 112 slots), chunks of 16 and 128
    for ([_]usize{ 1, 15, 16, 17, 33, 47 }) |rows| for ([_]usize{ 0, 5, 130, 600 }) |pos0| for ([_]u32{ 0, 64 }) |window| {
        for ([_]u32{ 16, 128 }) |chunk| {
            if (pos0 + rows > cap) continue;
            const q = try gpa.alloc(f32, rows * nq * hd);
            defer gpa.free(q);
            for (q) |*v| v.* = rnd.floatNorm(f32);
            const gate = try gpa.alloc(f32, rows * nq);
            defer gpa.free(gate);
            for (gate) |*v| v.* = rnd.floatNorm(f32);
            const ring: u32 = if (window == 0) cap else window + 48;
            const emu: Emu = .{
                .q = q,
                .kc = kv[0 .. cap * nkv * hd],
                .vc = kv[cap * nkv * hd ..],
                .gate = gate,
                .out = &.{},
                .po = &.{},
                .pm = &.{},
                .pl = &.{},
                .scratch_rows = 0,
                .nq = nq,
                .nkv = nkv,
                .head_dim = hd,
                .chunk = chunk,
                .ring = ring,
                .window = window,
                .maxc = (cap + chunk - 1) / chunk,
            };
            const a: Rows = .{ .q = 0, .gate = 0, .out = 0, .rows = rows, .pos0 = pos0 };
            const whole = try emuRun(gpa, emu, a, rows, false);
            defer gpa.free(whole);
            const tiled = try emuRun(gpa, emu, a, @min(rows, 16), false);
            defer gpa.free(tiled);
            try std.testing.expectEqualSlices(u32, @ptrCast(whole), @ptrCast(tiled));
            const planted = try emuRun(gpa, emu, a, @min(rows, 16), true);
            defer gpa.free(planted);
            if (!std.mem.eql(u32, @ptrCast(whole), @ptrCast(planted))) planted_red += 1;
            // a tile's scratch only: the untiled pass over more rows than a tile refuses it
            if (rows > 16) {
                var small = emu;
                small.scratch_rows = 16;
                try std.testing.expectError(error.ScratchRows, tilesOf(&small, a, rows));
            }
        }
    };
    try std.testing.expect(planted_red > 0);
}

/// Counts tiles and checks each fits the scratch the family sizes with scratchRows.
const Count = struct {
    nq: u32,
    head_dim: u32,
    chunk: u32 = 128,
    window: u32 = 0,
    scratch: usize,
    tiles: usize = 0,

    pub fn tile(c: *Count, t: Tile) !void {
        if (t.rows > c.scratch) return error.ScratchRows;
        c.tiles += 1;
    }
};

test "attn tiles: a pass whose partials fit the budget is one tile (main's launches); longer ones tile under it" {
    // nq, positions, pass rows, tiles: Qwen3-ASR 0.6B at 30 s, 2 min, 5 min; LFM3 128-row windows at 4096 and 32768
    const cases = [_][4]usize{ .{ 16, 846, 397, 1 }, .{ 16, 2081, 1632, 7 }, .{ 16, 4397, 3948, 34 }, .{ 16, 4096, 128, 1 }, .{ 16, 32768, 128, 8 }, .{ 16, 32768, 1, 1 } };
    for (cases) |k| {
        const maxc = (k[1] + 127) / 128;
        const rows = scratchRows(k[2], k[0], maxc, 128);
        try std.testing.expect(rows * k[0] * maxc * 128 * 4 <= budget);
        var c: Count = .{ .nq = @intCast(k[0]), .head_dim = 128, .scratch = rows };
        try tilesOf(&c, .{ .q = 0, .gate = 0, .out = 0, .rows = k[2], .pos0 = 0 }, tileRows(k[0], maxc, 128));
        try std.testing.expectEqual(k[3], c.tiles);
    }
}
