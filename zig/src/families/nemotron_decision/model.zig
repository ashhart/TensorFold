//! One bidirectional pass over packed decision reads: groups of a trunk (attending to itself) and branches over it.
const std = @import("std");
const cuda = @import("cuda");
const Config = @import("config.zig").Config;
const Weights = @import("weights.zig").Weights;
const kern = @import("kernels.zig");
const rope = @import("rope.zig");
const Projector = @import("project.zig").Projector;
const fp8 = @import("attention_fp8.zig");
const Allocator = std.mem.Allocator;

/// FFN rows a step: gate|up for this many rows at once bounds the widest scratch.
pub const ffn_rows = 8192;
pub const readouts_most = 4096;
pub const candidates_most = 8192;

/// The opt-in fast-tier switches (each off by default; the exact path never reads them).
pub const Options = struct { fp8_attention: bool = false };

/// A trunk every branch of the group reads (empty: each branch is a read of its own), and its branches.
pub const Group = struct { trunk: []const u32, branches: []const []const u32 };

pub const Model = struct {
    gpa: Allocator,
    cfg: *const Config,
    w: *const Weights,
    k: kern.Kernels,
    embed: cuda.embed_rows.EmbedRows,
    proj: Projector,
    stream: cuda.Stream,
    rows_most: usize,
    scratch: cuda.DeviceBuffer,
    tables: cuda.DeviceBuffer, // cos, sin [rows_most, dim] and the query scale [rows_most], bf16
    host: cuda.HostBuffer, // pinned: the pass's index rows in, the candidate logits out
    b: Buffers,
    cos: u64,
    sin: u64,
    qscale: u64,
    fp8: ?Fp8 = null,

    const Fp8 = struct { k: fp8.Fp8Attention, scales: cuda.DeviceBuffer, kv: cuda.DeviceBuffer };

    const Buffers = struct { index: u64, h: u64, x: u64, qkv: u64, q: u64, kk: u64, v: u64, y: u64, gu: u64, g: u64, xr: u64, logits: u64 };

    /// Scratch for passes of up to `rows_most` rows (a read's longest).
    pub fn init(gpa: Allocator, d: *const cuda.Driver, cfg: *const Config, w: *const Weights, rows_most: usize, o: Options) !Model {
        var m: Model = .{ .gpa = gpa, .cfg = cfg, .w = w, .rows_most = rows_most, .k = try kern.Kernels.load(d), .embed = undefined, .proj = undefined, .stream = undefined, .scratch = undefined, .tables = undefined, .host = undefined, .b = undefined, .cos = 0, .sin = 0, .qscale = 0 };
        errdefer m.k.unload();
        m.embed = try cuda.embed_rows.EmbedRows.load(d);
        errdefer m.embed.unload();
        m.stream = try cuda.Stream.init(d, true);
        errdefer m.stream.deinit();
        const r = rows_most;
        const h = cfg.hidden;
        const c: usize = @min(r, ffn_rows);
        m.proj = try Projector.init(gpa, d, .{ .{ r, @max(h, cfg.heads * cfg.dim) }, .{ c, cfg.ffn } }, cfg.quant.quantized(cfg.layers));
        errdefer m.proj.deinit();
        const sizes = [_]usize{ indexBytes(r), 2 * r * h, 2 * r * h, 2 * r * cfg.qkv(), 2 * r * cfg.heads * cfg.dim, 2 * r * cfg.kv_heads * cfg.dim, 2 * r * cfg.kv_heads * cfg.dim, 2 * r * h, 2 * c * 2 * cfg.ffn, 2 * c * cfg.ffn, 2 * readouts_most * h, 4 * candidates_most };
        var at: [sizes.len]u64 = undefined;
        m.scratch = try alloc(d, &sizes, &at);
        errdefer m.scratch.free();
        m.b = .{ .index = at[0], .h = at[1], .x = at[2], .qkv = at[3], .q = at[4], .kk = at[5], .v = at[6], .y = at[7], .gu = at[8], .g = at[9], .xr = at[10], .logits = at[11] };
        m.host = try cuda.HostBuffer.alloc(d, indexBytes(r) + 4 * candidates_most);
        errdefer m.host.free();
        try m.buildTables(d, r);
        errdefer m.tables.free();
        if (o.fp8_attention) m.fp8 = try loadFp8(d, cfg, r);
        return m;
    }

    fn buildTables(m: *Model, d: *const cuda.Driver, r: usize) !void {
        const dim = m.cfg.dim;
        var inv: [64]f32 = undefined;
        rope.invFreq(m.cfg.rope, dim, inv[0 .. dim / 2]);
        const at = tableLayout(r, dim);
        m.tables = try cuda.DeviceBuffer.alloc(d, at.bytes);
        errdefer m.tables.free();
        m.cos = m.tables.ptr;
        m.sin = m.tables.ptr + at.sin;
        m.qscale = m.tables.ptr + at.qscale;
        try m.tables.upload(at.inv, std.mem.sliceAsBytes(inv[0 .. dim / 2]));
        const rp = m.cfg.rope;
        try m.k.ropeTable(m.stream, m.tables.ptr + at.inv, m.cos, m.sin, m.qscale, r, dim / 2, @floatCast(rope.attentionFactor(rp)), @floatCast(rp.llama4_beta), @floatFromInt(rp.original_max));
        try m.stream.synchronize();
    }

    fn loadFp8(d: *const cuda.Driver, cfg: *const Config, rows: usize) !Fp8 {
        if (cfg.heads != 32 or cfg.kv_heads != 8 or cfg.dim != 128) return error.Fp8AttentionShape;
        var k = try fp8.Fp8Attention.load(d) orelse return error.Fp8AttentionUnavailable;
        errdefer k.unload();
        var scales = try cuda.DeviceBuffer.alloc(d, 64);
        errdefer scales.free();
        return .{ .k = k, .scales = scales, .kv = try cuda.DeviceBuffer.alloc(d, rows * fp8.kv_bytes_a_row) };
    }

    pub fn deinit(m: *Model) void {
        if (m.fp8) |*f| {
            f.kv.free();
            f.scales.free();
            f.k.unload();
        }
        m.host.free();
        m.proj.deinit();
        m.tables.free();
        m.scratch.free();
        m.stream.deinit();
        m.embed.unload();
        m.k.unload();
    }

    /// One pass: every branch's candidate logits (fp32 of the head's bf16) at its last row, in branch order.
    pub fn decide(m: *Model, groups: []const Group, counts: []const usize, labels: []const u32, logits: []f32) !void {
        const p = try m.upload(groups, counts, labels);
        try m.forward(p);
        const out = m.host.slice(f32)[0..labels.len];
        try m.scratch.downloadAsync(m.b.logits - m.scratch.ptr, std.mem.sliceAsBytes(out), m.stream.handle);
        try m.stream.synchronize();
        @memcpy(logits, out);
    }

    /// A two-token read through every kernel and product plan, so a GPU that cannot run them fails at open.
    pub fn probe(m: *Model) !void {
        const toks = [_]u32{ 1, 1 };
        const br = [_][]const u32{&toks};
        var logit: [1]f32 = undefined;
        try m.decide(&.{.{ .trunk = &.{}, .branches = &br }}, &.{1}, &.{1}, &logit);
    }

    /// What `upload` placed: the row count, segments and tiles, readouts and candidates, and their device addresses.
    const Placed = struct { rows: usize, tiles: usize, readouts: usize, cands: usize, ids: u64, pos: u64, seg: u64, tile: u64, rrows: u64, cand: u64, crow: u64 };

    fn upload(m: *Model, groups: []const Group, counts: []const usize, labels: []const u32) !Placed {
        const host = m.host.slice(i32);
        const p = try pack(groups, counts, labels, m.cfg.vocab, m.rows_most, host);
        const base = m.b.index;
        try m.scratch.uploadAsync(base - m.scratch.ptr, std.mem.sliceAsBytes(host[0..p.words]), m.stream.handle);
        const at = p.at;
        return .{ .rows = p.rows, .tiles = p.tiles, .readouts = p.readouts, .cands = p.cands, .ids = base + 4 * at[0], .pos = base + 4 * at[1], .seg = base + 4 * at[2], .tile = base + 4 * at[3], .rrows = base + 4 * at[4], .cand = base + 4 * at[5], .crow = base + 4 * at[6] };
    }

    /// The layers over the placed rows, then the final norm and the head at the readout rows alone.
    fn forward(m: *Model, p: Placed) !void {
        const c = m.cfg;
        const s = m.stream;
        const b = m.b;
        const h = c.hidden;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.dim)));
        const n = p.rows;
        try m.embed.bf16(s, p.ids, m.w.embed, b.h, n, h);
        for (m.w.layers, 0..) |l, i| {
            // h += the previous layer's MLP (none before the first), then its attention norm (quantized when q|k|v is)
            const prev: ?u64 = if (i == 0) null else b.y;
            if (l.qkv.algo == .bf16) {
                try m.k.addRms(s, b.h, prev, l.attn_norm, b.x, null, n, h, c.eps);
                try m.proj.run(&m.k, s, l.qkv, b.x, b.qkv, n);
            } else {
                try m.k.addRmsQuant(s, b.h, prev, l.attn_norm, m.proj.input(.norm, l.qkv), n, h, c.eps);
                try m.proj.fromQuantized(s, l.qkv, .norm, 0, b.qkv, n);
            }
            try m.k.rope(s, b.qkv, p.pos, m.cos, m.sin, m.qscale, b.q, b.kk, b.v, n, c.heads, c.kv_heads);
            if (m.fp8) |f| {
                try f.k.run(s, b.q, b.kk, b.v, b.x, p.seg, p.tile, p.tiles, n, f.scales, f.kv.ptr, scale);
            } else try m.k.attention(s, b.q, b.kk, b.v, b.x, p.seg, p.tile, p.tiles, n, c.heads, c.kv_heads, scale);
            try m.proj.run(&m.k, s, l.o, b.x, b.y, n);
            if (l.gate_up.algo == .bf16) {
                try m.k.addRms(s, b.h, b.y, l.mlp_norm, b.x, null, n, h, c.eps);
            } else try m.k.addRmsQuant(s, b.h, b.y, l.mlp_norm, m.proj.input(.norm, l.gate_up), n, h, c.eps);
            var r: usize = 0;
            while (r < n) : (r += ffn_rows) {
                const k: usize = @min(ffn_rows, n - r);
                if (l.gate_up.algo == .bf16) {
                    try m.proj.run(&m.k, s, l.gate_up, b.x + 2 * r * h, b.gu, k);
                } else try m.proj.fromQuantized(s, l.gate_up, .norm, r, b.gu, k);
                if (l.down.algo == .bf16) {
                    try m.k.siluMul(s, b.gu, b.g, k, c.ffn);
                    try m.proj.run(&m.k, s, l.down, b.g, b.y + 2 * r * h, k);
                } else {
                    try m.k.siluQuant(s, b.gu, m.proj.input(.mid, l.down), k, c.ffn);
                    try m.proj.fromQuantized(s, l.down, .mid, 0, b.y + 2 * r * h, k);
                }
            }
        }
        try m.k.addRms(s, b.h, b.y, m.w.norm, b.xr, p.rrows, p.readouts, h, c.eps);
        try m.k.readout(s, b.xr, m.w.head, p.cand, p.crow, b.logits, p.cands, h);
    }
};

/// Where `pack` put the pass's index arrays (each array's first word in the host rows) and their sizes.
pub const Packed = struct { rows: usize, tiles: usize, readouts: usize, cands: usize, words: usize, at: [7]usize };

/// The pass's index rows into `host`: token ids, positions, segments, tiles, readout rows, candidates and their rows.
pub fn pack(groups: []const Group, counts: []const usize, labels: []const u32, vocab: usize, rows_most: usize, host: []i32) !Packed {
    var rows: usize = 0;
    var segs: usize = 0;
    var tiles: usize = 0;
    var readouts: usize = 0;
    const per = kern.rows_per_tile;
    for (groups) |g| {
        if (g.trunk.len > 0) {
            segs += 1;
            tiles += (g.trunk.len + per - 1) / per;
        }
        if (g.branches.len == 0) return error.EmptyGroup;
        rows += g.trunk.len;
        for (g.branches) |br| {
            if (br.len == 0) return error.EmptyBranch;
            if (g.trunk.len + br.len > rows_most) return error.PromptLength;
            rows += br.len;
            segs += 1;
            tiles += (br.len + per - 1) / per;
            readouts += 1;
        }
    }
    if (rows > rows_most) return error.PromptLength;
    if (readouts != counts.len or readouts > readouts_most or labels.len > candidates_most) return error.TooManyReadouts;
    var total: usize = 0;
    for (counts) |n| total += n;
    if (total != labels.len) return error.LabelCounts;
    if (2 * rows + 4 * segs + 2 * tiles + readouts + 2 * labels.len + 7 * 3 > host.len) return error.IndexSpace;
    var off: usize = 0;
    var at: [7]usize = undefined; // each array's first word, 16-byte aligned for the int4 and int2 loads
    const ids = take(host, &off, &at[0], rows);
    const pos = take(host, &off, &at[1], rows);
    const seg = take(host, &off, &at[2], 4 * segs);
    const tile = take(host, &off, &at[3], 2 * tiles);
    const rrows = take(host, &off, &at[4], readouts);
    const cand = take(host, &off, &at[5], labels.len);
    const crow = take(host, &off, &at[6], labels.len);
    var r: usize = 0;
    var s: usize = 0;
    var t: usize = 0;
    var o: usize = 0;
    var c: usize = 0;
    for (groups) |g| {
        const t0 = r;
        if (g.trunk.len > 0) addSeg(seg, tile, &s, &t, r, g.trunk.len, r, 0);
        for (g.trunk, 0..) |id, j| {
            ids[r] = try token(id, vocab);
            pos[r] = @intCast(j);
            r += 1;
        }
        for (g.branches) |br| {
            addSeg(seg, tile, &s, &t, r, br.len, t0, g.trunk.len);
            for (br, 0..) |id, j| {
                ids[r] = try token(id, vocab);
                pos[r] = @intCast(g.trunk.len + j);
                r += 1;
            }
            rrows[o] = @intCast(r - 1);
            for (0..counts[o]) |_| {
                cand[c] = try token(labels[c], vocab);
                crow[c] = @intCast(o);
                c += 1;
            }
            o += 1;
        }
    }
    return .{ .rows = rows, .tiles = tiles, .readouts = readouts, .cands = labels.len, .words = off, .at = at };
}

/// Where the rotary tables sit in one buffer: bf16 cos and sin [rows, dim], the query scale [rows], fp32 inv_freq.
pub fn tableLayout(rows: usize, dim: usize) struct { sin: usize, qscale: usize, inv: usize, bytes: usize } {
    const qscale = 4 * rows * dim;
    const inv = std.mem.alignForward(usize, qscale + 2 * rows, 16);
    return .{ .sin = 2 * rows * dim, .qscale = qscale, .inv = inv, .bytes = inv + 4 * 64 };
}

/// The pass's index rows: ids, positions, segments (4 a segment), tiles (2 each), readouts, candidates and their rows.
fn indexBytes(rows: usize) usize {
    const segs = rows; // every segment holds at least one row
    const tiles = rows;
    return 4 * (2 * rows + 4 * segs + 2 * tiles + readouts_most + 2 * candidates_most + 7 * 3);
}

fn take(host: []i32, off: *usize, first: *usize, n: usize) []i32 {
    off.* = std.mem.alignForward(usize, off.*, 4);
    first.* = off.*;
    const out = host[off.*..][0..n];
    off.* += n;
    return out;
}

fn addSeg(seg: []i32, tile: []i32, s: *usize, t: *usize, row0: usize, len: usize, trunk0: usize, trunk_len: usize) void {
    seg[4 * s.* ..][0..4].* = .{ @intCast(row0), @intCast(len), @intCast(trunk0), @intCast(trunk_len) };
    var first: usize = 0;
    while (first < len) : (first += kern.rows_per_tile) {
        tile[2 * t.* ..][0..2].* = .{ @intCast(s.*), @intCast(first) };
        t.* += 1;
    }
    s.* += 1;
}

/// Every token and candidate names a row of the tables: the kernels read `embed[id]` with no bound of their own.
fn token(id: u32, vocab: usize) !i32 {
    if (id >= vocab) return error.TokenOutsideVocabulary;
    return @intCast(id);
}

fn alloc(d: *const cuda.Driver, sizes: []const usize, at: []u64) !cuda.DeviceBuffer {
    var total: usize = 0;
    for (sizes) |s| total += std.mem.alignForward(usize, s, 256);
    const buf = try cuda.DeviceBuffer.alloc(d, total);
    var off: usize = 0;
    for (sizes, at) |s, *p| {
        p.* = buf.ptr + off;
        off += std.mem.alignForward(usize, s, 256);
    }
    return buf;
}

test "addSeg: a segment's rows in tiles of 32, each naming its segment and first row" {
    var seg: [8]i32 = undefined;
    var tile: [8]i32 = undefined;
    var s: usize = 0;
    var t: usize = 0;
    addSeg(&seg, &tile, &s, &t, 10, 40, 0, 10);
    try std.testing.expectEqualSlices(i32, &.{ 10, 40, 0, 10 }, seg[0..4]);
    try std.testing.expectEqual(@as(usize, 2), t);
    try std.testing.expectEqualSlices(i32, &.{ 0, 0, 0, 32 }, tile[0..4]);
}

test "pack: segments, tiles, positions and readouts at edge lengths, and every limit refused" {
    const t = std.testing;
    var host: [4096]i32 = undefined;
    const lens = [_]usize{ 1, 31, 32, 33, 65 };
    const toks: [200]u32 = @splat(7);
    var branches: [lens.len][]const u32 = undefined;
    var off: usize = 0;
    for (lens, &branches) |n, *b| {
        b.* = toks[off..][0..n];
        off += n;
    }
    const counts = [_]usize{ 2, 1, 1, 1, 3 };
    const labels = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    for ([_]usize{ 0, 1, 33 }) |trunk_len| {
        const groups = [_]Group{.{ .trunk = toks[0..trunk_len], .branches = &branches }};
        const p = try pack(&groups, &counts, &labels, 100, 4096, &host);
        var tiles: usize = (trunk_len + 31) / 32;
        for (lens) |n| tiles += (n + 31) / 32;
        try t.expectEqual(tiles, p.tiles);
        try t.expectEqual(trunk_len + 162, p.rows);
        try t.expect(p.at[2] % 4 == 0 and p.at[3] % 4 == 0);
        const seg = host[p.at[2]..];
        for (0..p.tiles) |i| {
            const tile = host[p.at[3] + 2 * i ..][0..2];
            const sg: usize = @intCast(tile[0]);
            try t.expect(tile[1] >= 0 and tile[1] < seg[4 * sg + 1]);
        }
        const pos = host[p.at[1]..];
        var r: usize = trunk_len;
        for (lens, host[p.at[4]..][0..lens.len]) |n, rr| {
            try t.expectEqual(@as(i32, @intCast(trunk_len)), pos[r]);
            r += n;
            try t.expectEqual(@as(i32, @intCast(r - 1)), rr);
        }
    }
    const one = [_]Group{.{ .trunk = &.{}, .branches = &branches }};
    try t.expectError(error.PromptLength, pack(&one, &counts, &labels, 100, 64, &host));
    try t.expectError(error.TokenOutsideVocabulary, pack(&one, &counts, &labels, 7, 4096, &host));
    try t.expectError(error.TooManyReadouts, pack(&one, counts[0..4], labels[0..5], 100, 4096, &host));
    const empty = [_][]const u32{toks[0..0]};
    try t.expectError(error.EmptyBranch, pack(&.{.{ .trunk = &.{}, .branches = &empty }}, counts[0..1], labels[0..2], 100, 4096, &host));
    try t.expectError(error.IndexSpace, pack(&one, &counts, &labels, 100, 4096, host[0..100]));
}

test "tableLayout: inv_freq starts 16-byte aligned past the bf16 tables at any window, odd ones too" {
    for ([_]usize{ 1, 2, 3, 31, 4095, 131071, 131072 }) |r| {
        const at = tableLayout(r, 128);
        try std.testing.expect(at.inv % 16 == 0 and at.inv >= at.qscale + 2 * r and at.bytes == at.inv + 4 * 64);
    }
}
