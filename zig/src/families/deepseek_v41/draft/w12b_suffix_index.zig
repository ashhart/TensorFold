//! Incremental O(1) dual-order (3-gram + 5-gram) suffix-hash index spanning up to 1M tokens for Hybrid Spark.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const min_cap: usize = 1024;
pub const max_window: usize = 1 << 20; // 1,048,576 tokens (full 1M context)
pub const small_scan_limit: usize = 64;
pub const max_chain_steps: usize = 64;
pub const max_match: usize = 15;

pub const Hit = struct {
    mlen: usize = 0,
    idx: usize = 0,
    prefix: u32 = 0,
    best_pos: usize = 0,
    best_next: u32 = 0,
    runner_mlen: usize = 0,
    runner_pos: usize = 0,
    runner_next: u32 = 0,
};

inline fn mix64(x_in: u64) u32 {
    var x = x_in;
    x ^= x >> 33;
    x *%= 0xFF51AFD7ED558CCD;
    x ^= x >> 33;
    x *%= 0xC4CEB9FE1A85EC53;
    x ^= x >> 33;
    return @truncate(x);
}

inline fn hash3(a: u32, b: u32, c: u32) u32 {
    return mix64((@as(u64, a) *% 0x9E3779B185EBCA87) ^
        (@as(u64, b) *% 0xC2B2AE3D27D4EB4F) ^
        (@as(u64, c) *% 0x165667B19E3779F9));
}

inline fn hash5(a: u32, b: u32, c: u32, d: u32, e: u32) u32 {
    return mix64((@as(u64, a) *% 0x9E3779B185EBCA87) ^
        (@as(u64, b) *% 0xC2B2AE3D27D4EB4F) ^
        (@as(u64, c) *% 0x165667B19E3779F9) ^
        (@as(u64, d) *% 0x85EBCA77C2B2AE63) ^
        (@as(u64, e) *% 0x27D4EB2F165667C5));
}

fn nextPow2(n: usize) usize {
    if (n <= min_cap) return min_cap;
    if (n >= max_window) return max_window;
    return std.math.ceilPowerOfTwoAssert(usize, n);
}

fn recordCandidate(h: *Hit, mlen: usize, pos: usize, next_idx: usize, prefix: u32, next_tok: u32) void {
    if ((h.mlen > 0 and pos == h.best_pos) or (h.runner_mlen > 0 and pos == h.runner_pos)) return;
    if (mlen > h.mlen or (mlen == h.mlen and h.mlen > 0 and pos > h.best_pos)) {
        if (h.mlen > 0) {
            h.runner_mlen = h.mlen;
            h.runner_pos = h.best_pos;
            h.runner_next = h.best_next;
        }
        h.mlen = mlen;
        h.best_pos = pos;
        h.idx = next_idx;
        h.prefix = prefix;
        h.best_next = next_tok;
    } else if (mlen > h.runner_mlen or (mlen == h.runner_mlen and h.runner_mlen > 0 and pos > h.runner_pos)) {
        h.runner_mlen = mlen;
        h.runner_pos = pos;
        h.runner_next = next_tok;
    }
}

/// Flat ring hash-chain index: zero per-bucket allocations, bounded at <= 16 MiB for full 1M context.
pub const SuffixIndex = struct {
    head3: []u32 = &.{},
    prev3: []u32 = &.{},
    head5: []u32 = &.{},
    prev5: []u32 = &.{},
    cap: usize = 0,
    indexed_end: usize = 0,
    fp_len: usize = 0,
    fp_first: u32 = 0,
    fp_mid: u32 = 0,
    fp_last: u32 = 0,

    pub fn deinit(s: *SuffixIndex, gpa: Allocator) void {
        if (s.cap == 0) return;
        gpa.free(s.head3);
        gpa.free(s.prev3);
        gpa.free(s.head5);
        gpa.free(s.prev5);
        s.* = .{};
    }

    pub fn clear(s: *SuffixIndex) void {
        if (s.cap > 0) {
            @memset(s.head3, 0);
            @memset(s.head5, 0);
        }
        s.indexed_end = 0;
        s.fp_len = 0;
    }

    fn ensureCap(s: *SuffixIndex, gpa: Allocator, want_end: usize) bool {
        const need = @min(max_window, want_end);
        if (s.cap >= need and s.cap > 0) return true;
        const target = nextPow2(@max(want_end + want_end / 2, min_cap));
        const h3 = gpa.alloc(u32, target) catch return false;
        const p3 = gpa.alloc(u32, target) catch {
            gpa.free(h3);
            return false;
        };
        const h5 = gpa.alloc(u32, target) catch {
            gpa.free(p3);
            gpa.free(h3);
            return false;
        };
        const p5 = gpa.alloc(u32, target) catch {
            gpa.free(h5);
            gpa.free(p3);
            gpa.free(h3);
            return false;
        };
        @memset(h3, 0);
        @memset(h5, 0);
        if (s.cap > 0) {
            gpa.free(s.head3);
            gpa.free(s.prev3);
            gpa.free(s.head5);
            gpa.free(s.prev5);
        }
        s.head3 = h3;
        s.prev3 = p3;
        s.head5 = h5;
        s.prev5 = p5;
        s.cap = target;
        s.indexed_end = 0;
        s.fp_len = 0;
        return true;
    }

    /// Incrementally index all positions [2 .. ctx.len - 2] in O(delta) time.
    pub fn sync(s: *SuffixIndex, gpa: Allocator, ctx: []const u32) bool {
        if (ctx.len < 4) return false;
        const want_end = ctx.len - 1;
        const same_prefix = s.indexed_end > 2 and want_end >= s.indexed_end and
            s.fp_len <= ctx.len and
            ctx[0] == s.fp_first and
            ctx[s.indexed_end / 2] == s.fp_mid and
            ctx[s.indexed_end - 1] == s.fp_last;
        if (!same_prefix) s.clear();
        if (!s.ensureCap(gpa, want_end)) return false;

        const mask = s.cap - 1;
        const win_lo = want_end -| s.cap;
        const start_pos = @max(@max(s.indexed_end, 2), win_lo);
        var pos = start_pos;
        while (pos < want_end) : (pos += 1) {
            const h3 = hash3(ctx[pos - 2], ctx[pos - 1], ctx[pos]) & mask;
            s.prev3[pos & mask] = s.head3[h3];
            s.head3[h3] = @intCast(pos + 1);
            if (pos >= 4) {
                const h5 = hash5(ctx[pos - 4], ctx[pos - 3], ctx[pos - 2], ctx[pos - 1], ctx[pos]) & mask;
                s.prev5[pos & mask] = s.head5[h5];
                s.head5[h5] = @intCast(pos + 1);
            }
        }
        s.indexed_end = want_end;
        s.fp_len = ctx.len;
        s.fp_first = ctx[0];
        s.fp_mid = ctx[want_end / 2];
        s.fp_last = ctx[want_end - 1];
        return true;
    }

    fn walkFull(
        head: []const u32,
        prev: []const u32,
        cap: usize,
        ctx: []const u32,
        query: []const u32,
        base_n: u32,
        bucket: usize,
        min_match_n: usize,
        out: *Hit,
    ) void {
        const mask = cap - 1;
        const qlen = query.len;
        const want_end = ctx.len - 1;
        const min_pos = @max(want_end -| cap, min_match_n - 1);
        const l0 = query[qlen - 1];
        const l1 = query[qlen - 2];
        const l2 = query[qlen - 3];
        var upper: usize = want_end;
        var cur = head[bucket];
        var steps: usize = 0;
        while (cur != 0 and steps < max_chain_steps) : (steps += 1) {
            const pos: usize = cur - 1;
            if (pos >= upper or pos < min_pos) break;
            upper = pos;
            cur = prev[pos & mask];
            if (ctx[pos] != l0 or ctx[pos - 1] != l1 or ctx[pos - 2] != l2) continue;
            var mlen: usize = 3;
            const max_m = @min(max_match, @min(qlen, pos + 1));
            while (mlen < max_m and ctx[pos - mlen] == query[qlen - 1 - mlen]) : (mlen += 1) {}
            if (mlen < min_match_n) continue;
            const nxt = pos + 1;
            if (nxt < ctx.len) {
                recordCandidate(out, mlen, pos, nxt, base_n, ctx[nxt]);
                if (out.mlen == max_match and out.runner_mlen == max_match) break;
            }
        }
    }

    /// O(1) lookup for full query suffix ending in `query[0..qlen]` across up to 1M tokens.
    pub fn matchFull(s: *const SuffixIndex, ctx: []const u32, query: []const u32, base_n: u32) Hit {
        var h: Hit = .{};
        if (s.cap == 0 or ctx.len < 4 or query.len < 3) return h;
        const mask = s.cap - 1;
        const qlen = query.len;
        if (qlen >= 5 and ctx.len >= 6) {
            const b5 = hash5(query[qlen - 5], query[qlen - 4], query[qlen - 3], query[qlen - 2], query[qlen - 1]) & mask;
            walkFull(s.head5, s.prev5, s.cap, ctx, query, base_n, b5, 5, &h);
        }
        if (h.mlen < max_match or h.runner_mlen < max_match) {
            const b3 = hash3(query[qlen - 3], query[qlen - 2], query[qlen - 1]) & mask;
            walkFull(s.head3, s.prev3, s.cap, ctx, query, base_n, b3, 3, &h);
        }
        return h;
    }

    fn walkPrefix(
        head: []const u32,
        prev: []const u32,
        cap: usize,
        ctx: []const u32,
        anchor: u32,
        held: []const u32,
        bucket: usize,
        min_back: usize,
        out: *Hit,
    ) void {
        const mask = cap - 1;
        const want_end = ctx.len - 1;
        const min_pos = @max(want_end -| cap, min_back - 1);
        const l1 = ctx[ctx.len - 1];
        const l2 = ctx[ctx.len - 2];
        var upper: usize = want_end;
        var cur = head[bucket];
        var steps: usize = 0;
        while (cur != 0 and steps < max_chain_steps) : (steps += 1) {
            const pos: usize = cur - 1;
            if (pos >= upper or pos < min_pos) break;
            upper = pos;
            cur = prev[pos & mask];
            if (ctx[pos] != anchor or ctx[pos - 1] != l1 or ctx[pos - 2] != l2) continue;
            var bm: usize = 3;
            const max_b = @min(max_match, @min(ctx.len + 1, pos + 1));
            while (bm < max_b and ctx[pos - bm] == ctx[ctx.len - bm]) : (bm += 1) {}
            if (bm < min_back) continue;
            var fp: usize = 0;
            while (fp < held.len and pos + 1 + fp < ctx.len and ctx[pos + 1 + fp] == held[fp]) : (fp += 1) {}
            const nxt = pos + 1 + fp;
            if (fp < held.len and nxt < ctx.len) {
                const tot = @min(max_match, bm + fp);
                recordCandidate(out, tot, pos, nxt, @intCast(fp), ctx[nxt]);
                if (out.mlen == max_match and out.runner_mlen == max_match) break;
            }
        }
    }

    /// O(1) prefix-graft lookup from `(ctx_tail, anchor)` matching the `held` prefix across up to 1M tokens.
    pub fn matchPrefix(s: *const SuffixIndex, ctx: []const u32, anchor: u32, held: []const u32) Hit {
        var h: Hit = .{};
        if (s.cap == 0 or ctx.len < 4 or held.len == 0) return h;
        const mask = s.cap - 1;
        if (ctx.len >= 6) {
            const b5 = hash5(ctx[ctx.len - 4], ctx[ctx.len - 3], ctx[ctx.len - 2], ctx[ctx.len - 1], anchor) & mask;
            walkPrefix(s.head5, s.prev5, s.cap, ctx, anchor, held, b5, 5, &h);
        }
        if (h.mlen < max_match or h.runner_mlen < max_match) {
            const b3 = hash3(ctx[ctx.len - 2], ctx[ctx.len - 1], anchor) & mask;
            walkPrefix(s.head3, s.prev3, s.cap, ctx, anchor, held, b3, 3, &h);
        }
        return h;
    }
};

const Vec = @Vector(8, u32);

/// Linear SIMD fallback for tiny contexts (< 64 tokens) or allocator-free unit tests.
pub fn scanFullLinear(ctx: []const u32, query: []const u32, scan_start: usize, base_n: u32) Hit {
    var h: Hit = .{};
    const qlen = query.len;
    const last0 = query[qlen - 1];
    const last1 = query[qlen - 2];
    const last2 = query[qlen - 3];
    const v0: Vec = @splat(last0);
    const check = struct {
        inline fn at(c: []const u32, q: []const u32, pos: usize, l1: u32, l2: u32, bn: u32, out: *Hit) void {
            if (c[pos - 1] != l1 or c[pos - 2] != l2) return;
            var mlen: usize = 3;
            const max_m = @min(max_match, @min(q.len, pos + 1));
            while (mlen < max_m and c[pos - mlen] == q[q.len - 1 - mlen]) : (mlen += 1) {}
            const nxt = pos + 1;
            if (nxt < c.len) recordCandidate(out, mlen, pos, nxt, bn, c[nxt]);
        }
    }.at;
    var i: usize = ctx.len - 1;
    while (i >= scan_start + 10) {
        const base = i - 8;
        const mask: u8 = @bitCast(@as(Vec, ctx[base..][0..8].*) == v0);
        if (mask != 0) {
            var k: usize = 8;
            while (k > 0) {
                k -= 1;
                if ((mask & (@as(u8, 1) << @intCast(k))) != 0) check(ctx, query, base + k, last1, last2, base_n, &h);
            }
        }
        i = base;
    }
    while (i > scan_start + 2) {
        i -= 1;
        if (ctx[i] == last0) check(ctx, query, i, last1, last2, base_n, &h);
    }
    return h;
}

pub fn scanPrefixLinear(ctx: []const u32, anchor: u32, held: []const u32, scan_start: usize) Hit {
    var h: Hit = .{};
    if (ctx.len < 4) return h;
    const last1 = ctx[ctx.len - 1];
    const last2 = ctx[ctx.len - 2];
    const v0: Vec = @splat(anchor);
    const check = struct {
        inline fn at(c: []const u32, hd: []const u32, pos: usize, l1: u32, l2: u32, out: *Hit) void {
            if (c[pos - 1] != l1 or c[pos - 2] != l2) return;
            var bm: usize = 3;
            const max_b = @min(max_match, @min(c.len + 1, pos + 1));
            while (bm < max_b and c[pos - bm] == c[c.len - bm]) : (bm += 1) {}
            var fp: usize = 0;
            while (fp < hd.len and pos + 1 + fp < c.len and c[pos + 1 + fp] == hd[fp]) : (fp += 1) {}
            const nxt = pos + 1 + fp;
            if (fp < hd.len and nxt < c.len) {
                const tot = @min(max_match, bm + fp);
                recordCandidate(out, tot, pos, nxt, @intCast(fp), c[nxt]);
            }
        }
    }.at;
    var i: usize = ctx.len - 1;
    while (i >= scan_start + 10) {
        const base = i - 8;
        const mask: u8 = @bitCast(@as(Vec, ctx[base..][0..8].*) == v0);
        if (mask != 0) {
            var k: usize = 8;
            while (k > 0) {
                k -= 1;
                if ((mask & (@as(u8, 1) << @intCast(k))) != 0) check(ctx, held, base + k, last1, last2, &h);
            }
        }
        i = base;
    }
    while (i > scan_start + 2) {
        i -= 1;
        if (ctx[i] == anchor) check(ctx, held, i, last1, last2, &h);
    }
    return h;
}

/// The copy-tail scan as hybrid_spark ran it before this index: the reference the linear fallback must equal.
const OldHit = struct { mlen: usize = 0, idx: usize = 0, prefix: u32 = 0, runner_mlen: usize = 0, runner_next: u32 = 0 };

fn oldRecord(h: *OldHit, mlen: usize, idx: usize, prefix: u32, tok: u32) void {
    if (mlen > h.mlen) {
        if (h.mlen > 0) {
            h.runner_mlen = h.mlen;
            h.runner_next = tok;
        }
        h.mlen = mlen;
        h.idx = idx;
        h.prefix = prefix;
    } else if (mlen > h.runner_mlen) {
        h.runner_mlen = mlen;
        h.runner_next = tok;
    }
}

fn oldScanFull(ctx: []const u32, query: []const u32, scan_start: usize, base_n: u32) OldHit {
    var h: OldHit = .{};
    const q = query;
    // the 8-wide scan visits positions len-2 down to scan_start+2, each once, last first
    var pos: usize = ctx.len - 1;
    while (pos > scan_start + 2) {
        pos -= 1;
        if (ctx[pos] != q[q.len - 1] or ctx[pos - 1] != q[q.len - 2] or ctx[pos - 2] != q[q.len - 3]) continue;
        var mlen: usize = 3;
        const max_m = @min(@as(usize, 15), @min(q.len, pos + 1));
        while (mlen < max_m and ctx[pos - mlen] == q[q.len - 1 - mlen]) : (mlen += 1) {}
        const nxt = pos + 1;
        if (nxt < ctx.len) oldRecord(&h, mlen, nxt, base_n, if (h.mlen > 0 and mlen > h.mlen) ctx[h.idx] else ctx[nxt]);
    }
    return h;
}

fn fillCtx(ctx: []u32, seed: u64, vocab: u32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    for (ctx) |*t| t.* = rng.random().uintLessThan(u32, vocab);
}

fn expectRealMatch(ctx: []const u32, query: []const u32, h: Hit) !void {
    if (h.mlen == 0) return;
    try std.testing.expect(h.mlen >= 3 and h.mlen <= max_match and h.idx == h.best_pos + 1 and h.idx < ctx.len);
    for (0..h.mlen) |k| try std.testing.expectEqual(query[query.len - 1 - k], ctx[h.best_pos - k]);
    try std.testing.expectEqual(ctx[h.idx], h.best_next);
}

test "suffix index: the linear fallback keeps the pre-index scan's hit, runner and graft prefix" {
    var ctx: [4096]u32 = undefined;
    for (0..24) |seed| {
        fillCtx(&ctx, seed, 6);
        for ([_]usize{ 3, 5, 9, 15 }) |qlen| {
            const query = ctx[ctx.len - qlen ..];
            const scan_start: usize = if (seed % 2 == 0) 0 else 1500;
            const got = scanFullLinear(ctx[0 .. ctx.len - 1], query, scan_start, 7);
            const want = oldScanFull(ctx[0 .. ctx.len - 1], query, scan_start, 7);
            try std.testing.expectEqual(want.mlen, got.mlen);
            try std.testing.expectEqual(want.idx, got.idx);
            try std.testing.expectEqual(want.prefix, got.prefix);
            try std.testing.expectEqual(want.runner_mlen, got.runner_mlen);
            if (want.runner_mlen > 0) try std.testing.expectEqual(want.runner_next, got.runner_next);
        }
    }
}

test "suffix index: every hit is a real match of the current context, and incremental sync equals a fresh build" {
    const gpa = std.testing.allocator;
    const ctx = try gpa.alloc(u32, 20_000);
    defer gpa.free(ctx);
    fillCtx(ctx, 11, 9);
    var inc: SuffixIndex = .{};
    defer inc.deinit(gpa);
    var fresh: SuffixIndex = .{};
    defer fresh.deinit(gpa);
    var n: usize = 64;
    while (n <= ctx.len) : (n += 1777) {
        try std.testing.expect(inc.sync(gpa, ctx[0..n]));
        fresh.clear();
        try std.testing.expect(fresh.sync(gpa, ctx[0..n]));
        const query = ctx[n - 7 .. n];
        const a = inc.matchFull(ctx[0..n], query, 3);
        const b = fresh.matchFull(ctx[0..n], query, 3);
        try expectRealMatch(ctx[0..n], query, a);
        try std.testing.expectEqual(b.mlen, a.mlen);
        try std.testing.expectEqual(b.best_pos, a.best_pos);
        try std.testing.expectEqual(b.runner_mlen, a.runner_mlen);
        const p = inc.matchPrefix(ctx[0..n], ctx[n / 2], ctx[n / 2 + 1 ..][0..4]);
        if (p.mlen > 0) try std.testing.expect(ctx[p.best_pos] == ctx[n / 2] and p.idx < n);
    }
}

test "suffix index: a rewound or replaced context clears the index and finds no stale positions" {
    const gpa = std.testing.allocator;
    var ctx: [3000]u32 = undefined;
    fillCtx(&ctx, 5, 50);
    var s: SuffixIndex = .{};
    defer s.deinit(gpa);
    try std.testing.expect(s.sync(gpa, &ctx));
    try std.testing.expectEqual(@as(usize, ctx.len - 1), s.indexed_end);
    try std.testing.expect(s.sync(gpa, ctx[0..1000]));
    try std.testing.expectEqual(@as(usize, 999), s.indexed_end);
    var other: [3000]u32 = undefined;
    fillCtx(&other, 6, 50);
    try std.testing.expect(s.sync(gpa, &other));
    const query = other[other.len - 6 ..];
    const h = s.matchFull(&other, query, 0);
    try expectRealMatch(&other, query, h);
    try std.testing.expect(!s.sync(gpa, other[0..3]));
}

test "suffix index: a long match far outside the old 16K scan window is found and verified" {
    const gpa = std.testing.allocator;
    const ctx = try gpa.alloc(u32, 200_000);
    defer gpa.free(ctx);
    fillCtx(ctx, 21, 30_000);
    const planted = [_]u32{ 40_001, 40_002, 40_003, 40_004, 40_005, 40_006, 40_007, 40_008 };
    @memcpy(ctx[1_000..][0..planted.len], &planted);
    @memcpy(ctx[ctx.len - 6 ..], planted[0..6]);
    var s: SuffixIndex = .{};
    defer s.deinit(gpa);
    try std.testing.expect(s.sync(gpa, ctx));
    const query = ctx[ctx.len - 6 ..];
    const h = s.matchFull(ctx, query, 0);
    try expectRealMatch(ctx, query, h);
    try std.testing.expectEqual(@as(usize, 6), h.mlen);
    try std.testing.expectEqual(@as(usize, 1_006), h.idx);
    try std.testing.expectEqual(planted[6], h.best_next);
    const lin = scanFullLinear(ctx, query, ctx.len - 16_384, 0);
    try std.testing.expect(lin.mlen < 6);
}
