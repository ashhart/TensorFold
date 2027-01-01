//! TF_GLM_INDEX_SHARE=1: a decode window's streams over one kept prefix score its index pools in one launch a run.

const std = @import("std");
const fw = @import("cuda_forward.zig");
const glue = @import("cuda_glue.zig");
const latent = @import("cuda_latent.zig");
const index_mod = @import("cuda_index.zig");
const sparse = @import("cuda_sparse.zig");
const dsa_block = @import("cuda_dsa_block.zig");
const cuda = @import("cuda");

/// Pools a KV page holds: its rows (cuda_cache_shape.page_rows) over the indexer's pool size.
pub fn pagePools(g: sparse.Geometry) usize {
    return @import("cuda_cache_shape.zig").page_rows / g.pool;
}

/// Whether `g` can share prefix score launches: roped indexers depend on each row's true position.
pub fn eligible(g: sparse.Geometry) bool {
    const pp = pagePools(g);
    return g.rope == 0 and pp > 0 and pp % 64 == 0;
}

/// The 64-pool blocks every stream reads from the same pages: the page lists' common head before each one's own pool.
pub fn sharedBlocks(pages: []const []const u32, first_pools: []const usize, page_pools: usize) usize {
    if (pages.len < 2) return 0;
    var n = pages[0].len;
    for (pages[1..]) |p| {
        var i: usize = 0;
        while (i < @min(n, p.len) and p[i] == pages[0][i]) : (i += 1) {}
        n = i;
    }
    for (first_pools) |f| n = @min(n, f / page_pools);
    return n * page_pools / 64;
}

/// Adjacent segments of a window over one shared head: the first, how many, the shared 64-pool blocks, their bucket.
pub const Run = struct { first: usize, count: usize, blocks: usize, np: usize };

/// The fewest shared blocks a run takes: under it, one launch over them cost more than the streams' own (GB10, speed).
pub const share_min = 128;

/// A window's runs, each of two segments or more over `min` shared blocks or more in one bucket; the rest score alone.
pub fn shareRuns(pages: []const []const u32, first_pools: []const usize, nps: []const usize, ok: []const bool, page_pools: usize, min: usize, out: []Run) usize {
    var n: usize = 0;
    var i: usize = 0;
    while (i < pages.len) {
        var j = i + 1;
        var blocks: usize = 0;
        while (ok[i] and j < pages.len and ok[j] and nps[j] == nps[i] and n < out.len) : (j += 1) {
            const b = sharedBlocks(pages[i .. j + 1], first_pools[i .. j + 1], page_pools);
            if (b < min) break;
            blocks = b;
        }
        if (j - i < 2) {
            i += 1;
            continue;
        }
        out[n] = .{ .first = i, .count = j - i, .blocks = blocks, .np = nps[i] };
        n += 1;
        i = j;
    }
    return n;
}

/// A segment's rows in its run's launch: their first score `at` floats into the scratch, the first `nb` blocks there.
pub const Pre = struct { at: usize = 0, nb: usize = 0 };

/// Each run from its first row times the widest bucket, past every lone segment's rows (which start at the scratch's).
pub fn prePlaces(runs: []const Run, row0: []const usize, np_most: usize, out: []Pre) void {
    @memset(out, .{});
    for (runs) |run| {
        const base = row0[run.first] * np_most;
        for (run.first..run.first + run.count) |i| out[i] = .{ .at = base + (row0[i] - row0[run.first]) * run.np, .nb = run.blocks };
    }
}

/// `order` (a window's parts) stably by their streams' page lists: streams over one kept prefix side by side.
pub fn byPrefix(pages: []const []const u32, order: []usize) void {
    for (1..order.len) |i| {
        const v = order[i];
        var j = i;
        while (j > 0 and std.mem.order(u32, pages[order[j - 1]], pages[v]) == .gt) : (j -= 1) order[j] = order[j - 1];
        order[j] = v;
    }
}

/// A run's `rows` rows over its first `blocks` blocks in one glm_index_scores launch into s.scores (row r at r * np).
pub fn sharedScores(set: glue.Set, stream: cuda.Stream, qi: u64, wts: u64, w_stride: usize, pk: u64, t: latent.Table, rows: usize, heads: usize, d: usize, np: usize, blocks: usize, g: sparse.Geometry, s: sparse.Scratch) !void {
    const k = set.dscore orelse return error.NoDecodeScores;
    if (d != 128 or heads > 32 or g.rope != 0) return error.IndexShape;
    const scale: f32 = @floatCast(std.math.pow(f64, @floatFromInt(d), -0.5));
    // every row sees every shared pool: the position of the shared blocks' last token
    try stream.d.check(stream.d.api.cuMemsetD32Async(s.at, @intCast(g.pool * 64 * blocks - 1), 1, stream.handle), "cuMemsetD32Async");
    try k.scoresTiles(stream, qi, wts, w_stride, pk, s.scores, s.at, rows, np, blocks, scale, sparse.headScale(heads), heads, t.pt, t.ps, index_mod.decodeLoop(rows, blocks), g);
}

/// Logged once: the first window whose shared prefixes scored in one launch a run.
var said = false;

/// The mixer's runs on a shared decode window: each run's shared scores in one launch, `pre` each segment's place.
pub fn share(f: *const fw.Forward, r: fw.Rank, l: dsa_block.Layer, di: usize, pre: []Pre) !void {
    @memset(pre, .{});
    const set = f.set();
    const b = r.b;
    const ix = l.index;
    const g = ix.geom;
    if (!f.index_share or set.dscore == null or b.prefill or !ix.own or r.segs.len < 2 or !eligible(g)) return;
    const page_pools = pagePools(g);
    var pages: [fw.window_rows][]const u32 = undefined;
    var firsts: [fw.window_rows]usize = undefined;
    var nps: [fw.window_rows]usize = undefined;
    var ok: [fw.window_rows]bool = undefined;
    var row0s: [fw.window_rows]usize = undefined;
    var np_most: usize = 0;
    var c0: ?dsa_block.Caches = null; // the first paged segment's: every run's segments on its pool and layout
    for (r.segs, 0..) |seg, i| {
        const c = seg.st.caches[di];
        const np = sparse.poolBucket(seg.st.pos, seg.rows, c.pk_rows - 2, g);
        np_most = @max(np_most, np);
        const paged = c.pt != 0 and c.pks == 0 and c.pkt == 0 and c.pk % 16 == 0 and c.ps % 16 == 0; // TF_GLM_KV_HOST, TF_GLM_KV_SPLIT: each stream scores alone
        if (paged and c0 == null) c0 = c;
        const like = if (c0) |x| paged and c.pk == x.pk and c.ps == x.ps and c.pk_rows == x.pk_rows else false;
        // the kernels guard a row's columns by np: views a run along stay in the row only while its blocks fit there
        const fits = (sparse.scoreColumns(seg.st.pos, seg.rows, np, g) + 63) / 64 * 64 <= np and np >= g.topk;
        ok[i] = like and fits and dsa_block.sparseRows(l, seg.st.pos, seg.rows);
        nps[i] = np;
        pages[i] = seg.st.pages;
        firsts[i] = seg.st.pos / g.pool;
        row0s[i] = seg.row0;
    }
    const n_segs = r.segs.len;
    var runs: [fw.window_rows / 2]Run = undefined;
    const n = shareRuns(pages[0..n_segs], firsts[0..n_segs], nps[0..n_segs], ok[0..n_segs], page_pools, share_min, &runs);
    if (n == 0) return;
    prePlaces(runs[0..n], row0s[0..n_segs], np_most, pre);
    const kw_rows = ix.d + ix.heads;
    for (runs[0..n]) |run| {
        const first = r.segs[run.first];
        const last = r.segs[run.first + run.count - 1];
        const c = first.st.caches[di];
        var s = b.dsa.select;
        s.scores += pre[run.first].at * 4;
        const qi = b.dsa.qi + first.row0 * ix.heads * ix.d * 2;
        const wts = b.dsa.ikr + first.row0 * kw_rows * 2 + ix.d * 2;
        try sharedScores(set, f.stream, qi, wts, kw_rows, c.pk, .{ .pt = c.pt, .ps = c.ps }, last.row0 + last.rows - first.row0, ix.heads, ix.d, run.np, run.blocks, g, s);
    }
    if (!said) {
        said = true;
        var in_runs: usize = 0;
        for (runs[0..n]) |run| in_runs += run.count;
        const first = r.segs[runs[0].first];
        const last = r.segs[runs[0].first + runs[0].count - 1];
        std.log.info("glm: TF_GLM_INDEX_SHARE scored shared prefixes once: {d} of {d} streams in {d} runs; the first {d} streams, {d} rows, {d} shared blocks in rows of {d} pools", .{ in_runs, n_segs, n, runs[0].count, last.row0 + last.rows - first.row0, runs[0].blocks, runs[0].np });
    }
}

test "TF_GLM_INDEX_SHARE: default on, 0 opts out, off under TF_GLM_GRAPHS=1, refused at 1+1, in rank agreement" {
    const ranks = @import("cuda_ranks.zig");
    const Get = struct {
        fn none(_: [:0]const u8) ?[]const u8 {
            return null;
        }
        fn off(name: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, name, "TF_GLM_INDEX_SHARE")) "0" else null;
        }
        fn on(name: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, name, "TF_GLM_INDEX_SHARE")) "1" else null;
        }
        fn graphsOnly(name: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, name, "TF_GLM_GRAPHS")) "1" else null;
        }
        fn typo(name: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, name, "TF_GLM_INDEX_SHARE")) "yes" else null;
        }
        fn graphed(name: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, name, "TF_GLM_INDEX_SHARE") or std.mem.eql(u8, name, "TF_GLM_GRAPHS")) "1" else null;
        }
    };
    var problem: []const u8 = "";
    try std.testing.expect((try ranks.Settings.read(&Get.none, &problem)).index_share);
    const s_off = try ranks.Settings.read(&Get.off, &problem);
    try std.testing.expect(!s_off.index_share);
    const s = try ranks.Settings.read(&Get.on, &problem);
    try std.testing.expect(s.index_share);
    const g_only = try ranks.Settings.read(&Get.graphsOnly, &problem);
    try std.testing.expect(g_only.graphs and !g_only.index_share);
    try std.testing.expectError(error.BadSetting, ranks.Settings.read(&Get.typo, &problem));
    try std.testing.expectEqualStrings("TF_GLM_INDEX_SHARE: 0 or 1", problem);
    try std.testing.expectError(error.BadSetting, ranks.Settings.read(&Get.graphed, &problem));
    try std.testing.expect(std.mem.startsWith(u8, problem, "TF_GLM_INDEX_SHARE=1 beside TF_GLM_GRAPHS=1"));
    const on = ranks.Fingerprint.of(2, 0, s, 8192, true, @splat(0), @splat(0), ranks.hashBytes("/c"));
    const off = ranks.Fingerprint.of(2, 1, s_off, 8192, true, @splat(0), @splat(0), ranks.hashBytes("/c"));
    try std.testing.expectEqual(ranks.Fingerprint.Field.index_share, ranks.mismatch(&[_]ranks.Fingerprint{ on, off }).?.field);
}

test "TF_GLM_INDEX_SHARE: a page holds 128 pools of 4 rows, two 64-pool blocks" {
    try std.testing.expectEqual(@as(usize, 128), pagePools(.{}));
}

test "TF_GLM_INDEX_SHARE: the shared blocks are the streams' pages' common head, before each one's own pool, in pages" {
    const a = [_]u32{ 5, 9, 2, 7, 1 };
    const b = [_]u32{ 5, 9, 2, 8, 3 };
    const c = [_]u32{ 5, 9, 4 };
    try std.testing.expectEqual(@as(usize, 6), sharedBlocks(&[_][]const u32{ &a, &b }, &[_]usize{ 640, 700 }, 128)); // 3 pages
    try std.testing.expectEqual(@as(usize, 4), sharedBlocks(&[_][]const u32{ &a, &b, &c }, &[_]usize{ 640, 700, 400 }, 128));
    try std.testing.expectEqual(@as(usize, 2), sharedBlocks(&[_][]const u32{ &a, &b }, &[_]usize{ 640, 255 }, 128)); // b in page 1
    try std.testing.expectEqual(@as(usize, 0), sharedBlocks(&[_][]const u32{&a}, &[_]usize{640}, 128)); // one stream
    try std.testing.expectEqual(@as(usize, 0), sharedBlocks(&[_][]const u32{ &a, &c }, &[_]usize{ 100, 640 }, 128));
}

test "TF_GLM_INDEX_SHARE: a window's runs are adjacent segments in one bucket that share at least the lower bound" {
    const a = comptime blk: { // 72 pages: 144 blocks
        var v: [72]u32 = undefined;
        for (&v, 0..) |*p, k| p.* = @intCast(7 + k % 6);
        break :blk v;
    };
    var b = a;
    b[70] = 99; // diverges in its last pages
    const x = comptime blk: { // another prefix
        var v: [72]u32 = undefined;
        for (&v, 0..) |*p, k| p.* = @intCast(100 + k % 3);
        break :blk v;
    };
    const f: [8]usize = @splat(72 * 128); // every first pool past the shared pages
    var out: [4]Run = undefined;
    // every stream on one prefix
    try std.testing.expectEqual(@as(usize, 1), shareRuns(&[_][]const u32{ &a, &a, &b, &a }, &f, &.{ 4096, 4096, 4096, 4096 }, &.{ true, true, true, true }, 128, 128, &out));
    try std.testing.expectEqual(Run{ .first = 0, .count = 4, .blocks = 140, .np = 4096 }, out[0]);
    // an unrelated stream between two pairs: two runs, the stream alone
    try std.testing.expectEqual(@as(usize, 2), shareRuns(&[_][]const u32{ &a, &a, &x, &a, &a }, &f, &.{ 4096, 4096, 4096, 4096, 4096 }, &.{ true, true, true, true, true }, 128, 128, &out));
    try std.testing.expectEqual(Run{ .first = 0, .count = 2, .blocks = 144, .np = 4096 }, out[0]);
    try std.testing.expectEqual(Run{ .first = 3, .count = 2, .blocks = 144, .np = 4096 }, out[1]);
    // another bucket, a segment that cannot share, or a head under the bound: no run across them
    try std.testing.expectEqual(@as(usize, 0), shareRuns(&[_][]const u32{ &a, &a }, &f, &.{ 4096, 8192 }, &.{ true, true }, 128, 128, &out));
    try std.testing.expectEqual(@as(usize, 0), shareRuns(&[_][]const u32{ &a, &a, &a }, &f, &.{ 4096, 4096, 4096 }, &.{ true, false, true }, 128, 128, &out));
    try std.testing.expectEqual(@as(usize, 0), shareRuns(&[_][]const u32{ &a, &b }, &f, &.{ 4096, 4096 }, &.{ true, true }, 128, 141, &out));
    // a stream that shares only a short head with the one before starts its own run
    try std.testing.expectEqual(@as(usize, 1), shareRuns(&[_][]const u32{ &x, &a, &a }, &f, &.{ 4096, 4096, 4096 }, &.{ true, true, true }, 128, 128, &out));
    try std.testing.expectEqual(Run{ .first = 1, .count = 2, .blocks = 144, .np = 4096 }, out[0]);
}

test "TF_GLM_INDEX_SHARE: a run's place starts at its first row times the window's widest bucket" {
    // a 1-row stream in the 8192 bucket, a run of a 1-row and a 2-row stream in the 4096 one, a stream alone after it
    var out: [4]Pre = undefined;
    prePlaces(&.{.{ .first = 1, .count = 2, .blocks = 144, .np = 4096 }}, &.{ 0, 1, 2, 4 }, 8192, &out);
    try std.testing.expectEqualSlices(Pre, &.{ .{}, .{ .at = 8192, .nb = 144 }, .{ .at = 8192 + 4096, .nb = 144 }, .{} }, &out);
    // two runs: the second from its first row (3) times the widest bucket, past the first run's 3 rows of 4096
    prePlaces(&.{ .{ .first = 0, .count = 2, .blocks = 200, .np = 4096 }, .{ .first = 2, .count = 2, .blocks = 300, .np = 8192 } }, &.{ 0, 2, 3, 4 }, 8192, &out);
    try std.testing.expectEqualSlices(Pre, &.{ .{ .nb = 200 }, .{ .at = 2 * 4096, .nb = 200 }, .{ .at = 3 * 8192, .nb = 300 }, .{ .at = 3 * 8192 + 8192, .nb = 300 } }, &out);
}

test "TF_GLM_INDEX_SHARE: a window's parts side by side by their page lists, equal lists in their order" {
    const a1 = [_]u32{ 7, 8, 9, 1 };
    const a2 = [_]u32{ 7, 8, 9, 2 };
    const b1 = [_]u32{ 7, 5, 6 };
    const x = [_]u32{ 3, 4 };
    var order = [_]usize{ 0, 1, 2, 3, 4 };
    byPrefix(&[_][]const u32{ &a1, &x, &a2, &b1, &.{} }, &order);
    try std.testing.expectEqualSlices(usize, &.{ 4, 1, 3, 0, 2 }, &order); // none, x, b1, a1, a2
    order = .{ 0, 1, 2, 3, 4 };
    byPrefix(&[_][]const u32{ &a2, &a1, &a2, &a1, &a2 }, &order);
    try std.testing.expectEqualSlices(usize, &.{ 1, 3, 0, 2, 4 }, &order);
}

test "TF_GLM_INDEX_SHARE: roped indexers are ineligible and sharedScores rejects them before launching" {
    const Trap = struct {
        var touched: usize = 0;
        fn memset(_: cuda.abi.DevicePtr, _: c_uint, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            touched += 1;
            return 0;
        }
    };
    const flash: sparse.Geometry = .{};
    const full: sparse.Geometry = .{ .pool = 1, .topk = 2048, .rope = 64, .inv = 0x1000 };
    try std.testing.expect(eligible(flash));
    try std.testing.expect(!eligible(full));
    var d: cuda.Driver = undefined;
    d.api.cuMemsetD32Async = Trap.memset;
    var gk: glue.Kernels = undefined;
    var dk: index_mod.Kernels = undefined;
    const set: glue.Set = .{ .glue = &gk, .dscore = &dk };
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    const scratch: sparse.Scratch = .{ .scores = 0x1000, .ls = 0, .li = 0, .pools = 0, .at = 0x2000 };
    Trap.touched = 0;
    try std.testing.expectError(error.IndexShape, sharedScores(set, stream, 0x100, 0x200, 160, 0x300, .{ .pt = 0x400, .ps = 4096 }, 4, 32, 128, 4096, 128, full, scratch));
    try std.testing.expectEqual(@as(usize, 0), Trap.touched);
}
