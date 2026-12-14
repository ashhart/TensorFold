//! glm-index-share-check (GPU): TF_GLM_INDEX_SHARE's runs as the mixer runs them, byte-equal to each stream alone.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const glm = @import("glm_cuda");
const sp = glm.sparse;
const share = glm.index_share;

const d = 128;
const heads = 32;
const page_bytes = 65536; // 128 pools of keys in a page's first half, as glm-index-check's paged case
const page_tokens = 512; // a page's tokens: 128 pools of 4
const guard = 256; // zero floats past the window's places, which no launch may write
const most = 8; // a case's streams
const groups = 4; // a case's prefixes
const g: sp.Geometry = .{};

/// A window: each stream's rows, first position, prefix, pages of its prefix's head, the pool cap and its runs.
const Case = struct { rows: []const usize, pos: []const usize, group: []const u8, shared: []const usize, cap: usize, runs: usize, what: []const u8, control: bool = false };
const p1 = 1040384; // a 1016K prefix: 2,032 pages
const cases = [_]Case{
    .{ .rows = &.{ 1, 1, 4, 1 }, .pos = &.{ p1 + 31, p1 + 95, p1 + 300, p1 + 700 }, .group = &.{ 0, 0, 0, 0 }, .shared = &.{ 2032, 2032, 2032, 2032 }, .cap = 262144, .runs = 1, .what = "1016K, a 4-row stream among 1-row ones, tails of 31 to 700" },
    .{ .rows = &.{ 1, 2, 1, 1 }, .pos = &.{ p1 + 31, p1 + 64, p1 + 129, p1 + 513 }, .group = &.{ 0, 0, 0, 0 }, .shared = &.{ 2032, 2032, 1500, 2032 }, .cap = 262144, .runs = 1, .what = "1016K, one stream sharing 1,500 pages" },
    .{ .rows = &.{ 1, 2, 1 }, .pos = &.{ 799744 + 10, 799744 + 60, 799744 + 333 }, .group = &.{ 0, 0, 0 }, .shared = &.{ 1562, 1562, 1562 }, .cap = 216080, .runs = 1, .what = "780K on a 216,080-pool cap (np not a multiple of 64)" },
    .{ .rows = &.{ 1, 1, 1, 1, 1, 1, 1, 1 }, .pos = &.{ 262176, 262176, 262176, 262176, 262176, 262176, 262176, 262176 }, .group = &.{ 0, 0, 0, 0, 0, 0, 0, 0 }, .shared = &.{ 512, 512, 512, 512, 512, 512, 512, 512 }, .cap = 131072, .runs = 1, .what = "256K, 8 streams at one position" },
    .{ .rows = &.{ 1, 1, 2 }, .pos = &.{ p1 + 40, 200007, 200090 }, .group = &.{ 1, 0, 0 }, .shared = &.{ 0, 390, 390 }, .cap = 262144, .runs = 1, .control = true, .what = "a 1016K stream alone in the widest bucket, then a 195K pair" },
    .{ .rows = &.{ 1, 2, 1, 1, 4 }, .pos = &.{ 300003, 300050, 300009, 300077, 300120 }, .group = &.{ 0, 0, 1, 0, 0 }, .shared = &.{ 585, 585, 0, 585, 585 }, .cap = 262144, .runs = 2, .what = "an unrelated stream between two pairs over one prefix, a 4-row stream" },
    .{ .rows = &.{ 2, 1, 1, 3 }, .pos = &.{ 200001, 200064, p1 + 5, p1 + 333 }, .group = &.{ 0, 0, 1, 1 }, .shared = &.{ 390, 390, 2032, 2032 }, .cap = 262144, .runs = 2, .what = "two prefixes in two buckets, a run each" },
    .{ .rows = &.{ 1, 1, 1 }, .pos = &.{ 300003, 300050, 300099 }, .group = &.{ 0, 0, 0 }, .shared = &.{ 585, 585, 60 }, .cap = 262144, .runs = 1, .what = "a stream sharing 60 pages (120 blocks) after a pair: under the bound, alone" },
};

fn bf16(x: f32) u16 {
    const b: u32 = @bitCast(x);
    return @intCast((b + 0x7FFF + ((b >> 16) & 1)) >> 16);
}

const Bufs = std.ArrayList(cuda.DeviceBuffer);

fn zeros(gpu: check.Gpu, bufs: *Bufs, n: usize) !u64 {
    var b = try cuda.DeviceBuffer.alloc(gpu.d, n);
    errdefer b.free();
    try b.fill8(0, null);
    try gpu.d.synchronize(); // before any launch on the non-blocking stream
    try bufs.append(gpu.gpa, b);
    return b.ptr;
}

fn fromHost(gpu: check.Gpu, bufs: *Bufs, bytes: []const u8) !u64 {
    var b = try cuda.DeviceBuffer.fromHost(gpu.d, bytes);
    errdefer b.free();
    try bufs.append(gpu.gpa, b);
    return b.ptr;
}

/// 1 if any 4-byte word of the n bytes at a and b differs.
fn same(gpu: check.Gpu, label: []const u8, what: []const u8, a: u64, b: u64, n: usize, ci: usize, si: usize) !usize {
    const ha = try gpu.gpa.alloc(u8, n);
    defer gpu.gpa.free(ha);
    const hb = try gpu.gpa.alloc(u8, n);
    defer gpu.gpa.free(hb);
    try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = a, .len = n, .borrowed = true }).download(0, ha);
    try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = b, .len = n, .borrowed = true }).download(0, hb);
    var diff: usize = 0;
    for (std.mem.bytesAsSlice(u32, ha), std.mem.bytesAsSlice(u32, hb)) |x, y| diff += @intFromBool(x != y);
    if (diff != 0) std.debug.print("{s} case {d} stream {d} {s}: {d} words differ\n", .{ label, ci, si, what, diff });
    return @intFromBool(diff != 0);
}

/// A case on the device: queries and weights (rows in stream order), the keys' pages, each stream's table and place.
const Win = struct { c: Case, n: usize, dq: u64, dw: u64, dk: u64, t: [most]glm.latent.Table, dpos: [most]u64, np: [most]usize, row0: [most]usize };

/// A stream's select buffers and what it gives: scores (its rows in its bucket), pools, token lists and counts.
const Outs = struct { scores: u64, ls: u64, li: u64, pools: u64, tokens: u64, counts: u64 };

fn outs(gpu: check.Gpu, bufs: *Bufs, w: *const Win, o: []Outs) !void {
    for (o[0..w.n], 0..) |*x, i| {
        const r = w.c.rows[i];
        x.* = .{ .scores = try zeros(gpu, bufs, r * w.np[i] * 4), .ls = try zeros(gpu, bufs, sp.bitsBytes(r, w.np[i])), .li = try zeros(gpu, bufs, r * sp.select_list * 4), .pools = try zeros(gpu, bufs, r * sp.topk_pools * 8), .tokens = try zeros(gpu, bufs, r * sp.width * 4), .counts = try zeros(gpu, bufs, r * 4) };
    }
}

/// The mixer's order on one scores scratch `sc`: a launch a run at its place, then each segment's select.
fn mixed(s: cuda.Stream, set: glm.glue.Set, ops: cuda.Module, w: *const Win, runs: []const share.Run, places: []const share.Pre, o: []const Outs, sc: u64, at: u64) !void {
    for (runs) |x| {
        const last = x.first + x.count - 1;
        const r0 = w.row0[x.first];
        try share.sharedScores(set, s, w.dq + r0 * heads * d * 2, w.dw + r0 * heads * 2, heads, w.dk, w.t[x.first], w.row0[last] + w.c.rows[last] - r0, heads, d, x.np, x.blocks, g, .{ .scores = sc + places[x.first].at * 4, .ls = 0, .li = 0, .pools = 0, .at = at });
    }
    for (0..w.n) |i| {
        const r = w.c.rows[i];
        var sb: sp.Scratch = .{ .scores = sc, .ls = o[i].ls, .li = o[i].li, .pools = o[i].pools, .at = at, .bits_rows = r };
        if (places[i].nb > 0) {
            sb.pre_scores = sc + places[i].at * 4;
            sb.pre_nb = places[i].nb;
        }
        try sp.selectTokensProfile(set, ops, s, w.dq + w.row0[i] * heads * d * 2, w.dw + w.row0[i] * heads * 2, heads, w.dk, w.t[i], w.t[i], w.dpos[i], w.c.pos[i], r, heads, d, g, w.c.cap, sb, o[i].tokens, o[i].counts, null, null);
        try s.d.check(s.d.api.cuMemcpyDtoDAsync_v2(o[i].scores, if (places[i].nb > 0) sb.pre_scores else sc, r * w.np[i] * 4, s.handle), "cuMemcpyDtoDAsync");
    }
    try s.synchronize();
}

/// How many streams' buffers differ between a and b; a run's scores too (a lone stream's rows hold stale columns).
fn differ(gpu: check.Gpu, w: *const Win, a: []const Outs, b: []const Outs, places: []const share.Pre, ci: usize, label: []const u8) !usize {
    var n: usize = 0;
    for (0..w.n) |i| {
        const r = w.c.rows[i];
        if (places[i].nb > 0) n += try same(gpu, label, "scores", a[i].scores, b[i].scores, r * w.np[i] * 4, ci, i);
        n += try same(gpu, label, "pools", a[i].pools, b[i].pools, r * sp.topk_pools * 8, ci, i);
        n += try same(gpu, label, "tokens", a[i].tokens, b[i].tokens, r * sp.width * 4, ci, i);
        n += try same(gpu, label, "counts", a[i].counts, b[i].counts, r * 4, ci, i);
    }
    return n;
}

pub fn run(gpu: check.Gpu) !void {
    const gpa = gpu.gpa;
    var s = try cuda.Stream.init(gpu.d, true);
    defer s.deinit();
    var glue_mod = try cuda.Module.load(gpu.d, cuda.kernels.glm_glue);
    defer glue_mod.unload();
    var ops = try cuda.Module.load(gpu.d, cuda.kernels.glm_ops);
    defer ops.unload();
    const ks = try glm.glue.Kernels.load(glue_mod);
    var idx = try glm.index.Kernels.load(gpu.d, cuda.kernels.glm_index, .scores);
    defer idx.unload();
    const set: glm.glue.Set = .{ .glue = &ks, .dsel = true, .dscore = &idx };
    var prng = std.Random.DefaultPrng.init(0x2026_1116);
    const rand = prng.random();
    var fails: usize = 0;
    var runs_all: usize = 0;
    var shared_blocks: usize = 0;
    var planted: usize = 0;
    for (cases, 0..) |c, ci| {
        const n = c.rows.len;
        var bufs: Bufs = .empty;
        defer {
            for (bufs.items) |*b| b.free();
            bufs.deinit(gpa);
        }
        // page ids: each prefix's head (its longest share), then every stream's own pages, shuffled over the arena
        var lens: [most]usize = undefined;
        var head_len: [groups]usize = @splat(0);
        for (0..n) |i| {
            lens[i] = (c.pos[i] + c.rows[i]) / page_tokens + 2;
            head_len[c.group[i]] = @max(head_len[c.group[i]], c.shared[i]);
        }
        var head_at: [groups]usize = undefined;
        var total: usize = 0;
        for (&head_at, head_len) |*h, l| {
            h.* = total;
            total += l;
        }
        var own = total;
        for (0..n) |i| total += lens[i] - c.shared[i];
        const ids = try gpa.alloc(i32, total);
        defer gpa.free(ids);
        for (ids, 0..) |*v, i| v.* = @intCast(i);
        rand.shuffle(i32, ids);
        const arena = try gpa.alloc(u16, total * page_bytes / 2);
        defer gpa.free(arena);
        @memset(arena, 0);
        for (0..total) |pg| for (arena[pg * page_bytes / 2 ..][0 .. 128 * d]) |*x| {
            x.* = bf16(rand.floatNorm(f32) * 2);
        };
        var w: Win = .{ .c = c, .n = n, .dq = 0, .dw = 0, .dk = try fromHost(gpu, &bufs, std.mem.sliceAsBytes(arena)), .t = undefined, .dpos = undefined, .np = undefined, .row0 = undefined };
        var tables: [most][]i32 = undefined;
        var pages: [most][]u32 = undefined;
        for (0..n) |i| {
            tables[i] = try gpa.alloc(i32, lens[i]);
            pages[i] = try gpa.alloc(u32, lens[i]);
            for (0..lens[i]) |j| {
                tables[i][j] = if (j < c.shared[i]) ids[head_at[c.group[i]] + j] else blk: {
                    defer own += 1;
                    break :blk ids[own];
                };
                pages[i][j] = @intCast(tables[i][j]);
            }
        }
        defer for (0..n) |i| {
            gpa.free(tables[i]);
            gpa.free(pages[i]);
        };
        var rows_all: usize = 0;
        var np_most: usize = 0;
        var pl: [most][]const u32 = undefined;
        var firsts: [most]usize = undefined;
        var ok: [most]bool = undefined;
        for (0..n) |i| {
            w.t[i] = .{ .pt = try fromHost(gpu, &bufs, std.mem.sliceAsBytes(tables[i])), .ps = page_bytes, .page_rows = page_tokens };
            const p0: i32 = @intCast(c.pos[i]);
            w.dpos[i] = try fromHost(gpu, &bufs, std.mem.asBytes(&p0));
            w.np[i] = sp.poolBucket(c.pos[i], c.rows[i], c.cap, g);
            w.row0[i] = rows_all;
            rows_all += c.rows[i];
            np_most = @max(np_most, w.np[i]);
            pl[i] = pages[i];
            firsts[i] = c.pos[i] / g.pool;
            // as the mixer's share: a row's blocks within its bucket (every stream here is paged and sparse)
            ok[i] = (sp.scoreColumns(c.pos[i], c.rows[i], w.np[i], g) + 63) / 64 * 64 <= w.np[i] and w.np[i] >= g.topk;
        }
        const qi = try gpa.alloc(u16, rows_all * heads * d);
        defer gpa.free(qi);
        for (qi) |*x| x.* = bf16(rand.floatNorm(f32));
        const wts = try gpa.alloc(u16, rows_all * heads);
        defer gpa.free(wts);
        for (wts) |*x| x.* = bf16(rand.floatNorm(f32));
        w.dq = try fromHost(gpu, &bufs, std.mem.sliceAsBytes(qi));
        w.dw = try fromHost(gpu, &bufs, std.mem.sliceAsBytes(wts));
        var runs: [most / 2]share.Run = undefined;
        const nr = share.shareRuns(pl[0..n], firsts[0..n], w.np[0..n], ok[0..n], share.pagePools(g), share.share_min, &runs);
        try check.expect(nr == c.runs, "glm-index-share-check: case {d} makes {d} runs, not {d}", .{ ci, nr, c.runs });
        var places: [most]share.Pre = undefined;
        share.prePlaces(runs[0..nr], w.row0[0..n], np_most, places[0..n]);
        // a: each stream alone, main's path
        var alone: [most]Outs = undefined;
        try outs(gpu, &bufs, &w, alone[0..n]);
        const a_at = try zeros(gpu, &bufs, 4);
        for (0..n) |i| try sp.selectTokens(set, ops, s, w.dq + w.row0[i] * heads * d * 2, w.dw + w.row0[i] * heads * 2, heads, w.dk, w.t[i], w.dpos[i], c.pos[i], c.rows[i], heads, d, g, c.cap, .{ .scores = alone[i].scores, .ls = alone[i].ls, .li = alone[i].li, .pools = alone[i].pools, .at = a_at, .bits_rows = c.rows[i] }, alone[i].tokens, alone[i].counts);
        try s.synchronize();
        // b: the runs and segments as the mixer runs them, a guard past the window's places
        var got: [most]Outs = undefined;
        try outs(gpu, &bufs, &w, got[0..n]);
        const sc = try zeros(gpu, &bufs, (rows_all * np_most + guard) * 4);
        try mixed(s, set, ops, &w, runs[0..nr], places[0..n], got[0..n], sc, try zeros(gpu, &bufs, 4));
        fails += try differ(gpu, &w, alone[0..n], got[0..n], places[0..n], ci, "FAIL");
        const tail = try gpa.alloc(u8, guard * 4);
        defer gpa.free(tail);
        try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = sc + rows_all * np_most * 4, .len = guard * 4, .borrowed = true }).download(0, tail);
        for (tail) |x| if (x != 0) {
            std.debug.print("FAIL case {d}: a launch wrote past the window's places\n", .{ci});
            fails += 1;
            break;
        };
        // the planted control: each run at its first row times its own bucket, where a wider stream before it writes
        if (c.control) {
            var wrong: [most]share.Pre = @splat(.{});
            for (runs[0..nr]) |x| for (x.first..x.first + x.count) |i| {
                wrong[i] = .{ .at = w.row0[i] * x.np, .nb = x.blocks };
            };
            var bad: [most]Outs = undefined;
            try outs(gpu, &bufs, &w, bad[0..n]);
            try mixed(s, set, ops, &w, runs[0..nr], wrong[0..n], bad[0..n], try zeros(gpu, &bufs, (rows_all * np_most + guard) * 4), try zeros(gpu, &bufs, 4));
            const k = try differ(gpu, &w, alone[0..n], bad[0..n], wrong[0..n], ci, "planted (it must differ)");
            if (k == 0) {
                std.debug.print("FAIL case {d}: the planted placement gave every stream's buffers unchanged\n", .{ci});
                fails += 1;
            }
            planted += k;
        }
        var blocks: usize = 0;
        for (runs[0..nr]) |x| blocks += x.blocks;
        runs_all += nr;
        shared_blocks += blocks;
        std.debug.print("case {d} ({s}): {d} streams, {d} rows, widest bucket {d}, {d} runs over {d} shared blocks\n", .{ ci, c.what, n, rows_all, np_most, nr, blocks });
    }
    try check.expect(fails == 0, "glm-index-share-check: {d} buffers differ", .{fails});
    check.pass("glm-index-share-check: pools, token lists, counts and runs' scores byte-equal at {d} windows ({d} runs, {d} shared blocks); the planted placement differs in {d} buffers", .{ cases.len, runs_all, shared_blocks, planted });
}
