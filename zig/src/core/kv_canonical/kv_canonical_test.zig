//! Differential and adversarial tests: canonical stored-form reads make every chunking and resume bit-identical.
const std = @import("std");
const kv = @import("kv_canonical.zig");
const attn = @import("chunk_attention.zig");
const sparse = @import("sparse_index.zig");

const testing = std.testing;
const StoredDtype = kv.StoredDtype;
const dtypes = [_]StoredDtype{ .bf16, .f16 };
const chunk_sizes = [_]usize{ 1, 2, 3, 5, 7, 13, 16, 31, 32, 64, 128 };
const topks = [_]usize{ 1, 4, 8, 16, 32 };
const seq_len = 131;
const splits = [_]usize{ 1, 2, 7, 15, 16, 31, seq_len - 1 };
const resume_chunks = [_][2]usize{ .{ 1, 1 }, .{ 7, 3 }, .{ seq_len, seq_len }, .{ 16, 64 } };

test {
    _ = kv;
    _ = attn;
    _ = sparse;
    _ = @import("refusal_test.zig");
}

fn mantissaBits(dtype: StoredDtype) u5 {
    return if (dtype == .bf16) 7 else 10;
}

/// The bits of the largest finite magnitude, one below the infinity pattern.
fn maxFinite(dtype: StoredDtype) u16 {
    return if (dtype == .bf16) 0x7f7f else 0x7bff;
}

/// An independent oracle: binary search the magnitudes, compare distances in f64, break ties to the even pattern.
fn oracle(dtype: StoredDtype, x: f32) kv.StoreError!u16 {
    if (!std.math.isFinite(x)) return error.NonFinite;
    const ax: f64 = @abs(@as(f64, x));
    var lo: u16 = 0;
    var hi: u16 = maxFinite(dtype);
    if (ax >= kv.load(dtype, hi)) lo = hi else while (hi - lo > 1) {
        const mid = lo + (hi - lo) / 2;
        if (kv.load(dtype, mid) <= ax) lo = mid else hi = mid;
    }
    const top: f64 = if (dtype == .bf16) 0x1p128 else 0x1p16;
    const up: f64 = if (lo == maxFinite(dtype)) top else kv.load(dtype, lo + 1);
    const d_lo = ax - kv.load(dtype, lo);
    const d_up = up - ax;
    const pick = if (d_lo < d_up or (d_lo == d_up and lo & 1 == 0)) lo else lo + 1;
    if (pick > maxFinite(dtype)) return error.Overflow;
    if (pick == 0) return 0;
    return if (x < 0) pick | 0x8000 else pick;
}

fn expectStoreMatchesOracle(dtype: StoredDtype, x: f32) !void {
    const want = oracle(dtype, x);
    const got = kv.store(dtype, x);
    if (want) |w| {
        try testing.expectEqual(w, try got);
        const once = try kv.canonicalize(dtype, x);
        const twice = try kv.canonicalize(dtype, once);
        try testing.expectEqual(@as(u32, @bitCast(once)), @as(u32, @bitCast(twice)));
    } else |e| try testing.expectError(e, got);
    if (dtype == .f16 and std.math.isFinite(x)) {
        const native: f16 = @floatCast(x);
        if (std.math.isInf(native)) try testing.expectError(error.Overflow, got) else {
            const nb: u16 = @bitCast(native);
            try testing.expectEqual(if (nb & 0x7fff == 0) 0 else nb, try got);
        }
    }
}

test "store-read idempotency: every one of the 65,536 stored patterns per format" {
    for (dtypes) |dtype| {
        var canonical: usize = 0;
        for (0..0x10000) |i| {
            const h: u16 = @intCast(i);
            const x = kv.load(dtype, h);
            if (!kv.isCanonical(dtype, h)) {
                if (h == 0x8000) try testing.expectEqual(@as(u16, 0), try kv.store(dtype, x)) else {
                    try testing.expectError(error.NonFinite, kv.store(dtype, x));
                }
                continue;
            }
            canonical += 1;
            try testing.expectEqual(h, try kv.store(dtype, x));
            try testing.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(try kv.canonicalize(dtype, x))));
        }
        try testing.expectEqual(@as(usize, if (dtype == .bf16) 65279 else 63487), canonical);
    }
}

test "rounding: every value, midpoint and fp32 neighbour of the midpoint matches the oracle, both signs" {
    for (dtypes) |dtype| {
        for (0..maxFinite(dtype) + 1) |i| {
            const h: u16 = @intCast(i);
            const x = kv.load(dtype, h);
            const top: f64 = if (dtype == .bf16) 0x1p128 else 0x1p16;
            const next: f64 = if (h == maxFinite(dtype)) top else kv.load(dtype, h + 1);
            const mid_wide = (@as(f64, x) + next) / 2;
            if (mid_wide >= 0x1p128) continue;
            const mid: f32 = @floatCast(mid_wide);
            try testing.expectEqual(mid_wide, @as(f64, mid));
            const up = std.math.inf(f32);
            for ([_]f32{ x, mid, std.math.nextAfter(f32, mid, 0), std.math.nextAfter(f32, mid, up) }) |v| {
                try expectStoreMatchesOracle(dtype, v);
                try expectStoreMatchesOracle(dtype, -v);
            }
        }
    }
}

test "rounding: 200,000 seeded fp32 bit patterns per format match the oracle and stay idempotent" {
    var prng = std.Random.DefaultPrng.init(0x5eed_0033);
    for (dtypes) |dtype| for (0..200_000) |_| {
        try expectStoreMatchesOracle(dtype, @bitCast(prng.random().int(u32)));
    };
}

test "edges: -0 is stored as +0, subnormal ties go to even, max finite stays, overflow and non-finite refuse" {
    for (dtypes) |dtype| {
        const p = mantissaBits(dtype);
        try testing.expectEqual(@as(u16, 0), try kv.store(dtype, -0.0));
        try testing.expectEqual(@as(u16, 0), try kv.store(dtype, -std.math.floatTrueMin(f32)));
        const tiny = kv.load(dtype, 1);
        try testing.expectEqual(@as(u16, 0), try kv.store(dtype, tiny / 2));
        try testing.expectEqual(@as(u16, 2), try kv.store(dtype, tiny * 1.5));
        try testing.expectEqual(@as(u16, 2), try kv.store(dtype, tiny * 2.5));
        try testing.expectEqual(@as(u16, 0x8001), try kv.store(dtype, -tiny));
        const one_tie = 1 + std.math.ldexp(@as(f32, 1), -@as(i32, p) - 1);
        try testing.expectEqual(try kv.store(dtype, 1), try kv.store(dtype, one_tie));
        const big = kv.load(dtype, maxFinite(dtype));
        try testing.expectEqual(maxFinite(dtype), try kv.store(dtype, big));
        try testing.expectEqual(maxFinite(dtype) | 0x8000, try kv.store(dtype, -big));
        const step = big - kv.load(dtype, maxFinite(dtype) - 1);
        try testing.expectError(error.Overflow, kv.store(dtype, big + step / 2));
        try testing.expectEqual(maxFinite(dtype), try kv.store(dtype, std.math.nextAfter(f32, big + step / 2, 0)));
        try testing.expectError(error.Overflow, kv.store(.bf16, std.math.floatMax(f32)));
        for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |v| {
            try testing.expectError(error.NonFinite, kv.store(dtype, v));
        }
        var row: [3]u16 = .{ 7, 7, 7 };
        const nan_row = [_]f32{ 1, std.math.nan(f32), 2 };
        try testing.expectError(error.NonFiniteValue, kv.storeRow(dtype, &nan_row, &row, error.NonFiniteValue));
        const big_row = [_]f32{ 1, 2, std.math.floatMax(f32) };
        try testing.expectError(error.StoreOverflow, kv.storeRow(dtype, &big_row, &row, error.NonFiniteKey));
        try testing.expectEqualSlices(u16, &.{ 7, 7, 7 }, &row);
    }
}

/// One seeded sequence for all readers; copies of earlier rows nudged under half a step tie only once stored.
const Data = struct {
    q: []f32,
    first: []f32,
    aux: []f32,
    sq: []f32,
    w: []f32,
    k: []f32,

    const dim = 16;
    const aux_dim = 8;
    const heads = 3;
    const idx_dim = 8;
    const per_token = (dim + aux_dim) + dim + aux_dim + heads * idx_dim + heads + idx_dim;

    fn init(gpa: std.mem.Allocator, dtype: StoredDtype, seed: u64) !Data {
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        const all = try gpa.alloc(f32, seq_len * per_token);
        var at: usize = 0;
        var d: Data = undefined;
        inline for (.{ "q", "first", "aux", "sq", "w", "k" }, .{
            dim + aux_dim, dim, aux_dim, heads * idx_dim, heads, idx_dim,
        }) |name, width| {
            @field(d, name) = all[at..][0 .. seq_len * width];
            at += seq_len * width;
        }
        std.debug.assert(at == all.len);
        for (all) |*x| x.* = r.float(f32) * 2 - 1;
        const nudge = 1 + std.math.ldexp(@as(f32, 1), -@as(i32, mantissaBits(dtype)) - 3);
        inline for (.{ "first", "aux", "k" }, .{ dim, aux_dim, idx_dim }) |name, width| {
            const rows = @field(d, name);
            for (rows) |*x| x.* = kv.canonicalize(dtype, x.*) catch unreachable;
            for (1..seq_len) |t| {
                const pick = r.uintLessThan(u8, 4);
                if (pick >= 2) continue;
                const src = rows[r.uintLessThan(usize, t) * width ..][0..width];
                for (rows[t * width ..][0..width], src) |*y, x| y.* = if (pick == 0) x else x * nudge;
            }
        }
        for (0..seq_len) |t| if (t % 5 == 0) {
            for (d.k[t * idx_dim ..][0..idx_dim]) |*x| x.* *= nudge;
        };
        return d;
    }

    fn deinit(d: *Data, gpa: std.mem.Allocator) void {
        gpa.free(d.q.ptr[0 .. seq_len * per_token]);
    }

    fn attnInputs(d: Data, kind: attn.Kind) attn.Inputs {
        const qd: usize = if (kind == .standard) dim else dim + aux_dim;
        const q = if (kind == .standard) d.q[0 .. seq_len * qd] else d.q;
        return .{ .tokens = seq_len, .q = q, .first = d.first, .aux = d.aux };
    }

    fn sparseInputs(d: Data) sparse.Inputs {
        return .{ .tokens = seq_len, .q = d.sq, .w = d.w, .k = d.k };
    }
};

const Plan = union(enum) { chunk: usize, resumed: struct { split: usize, chunks: [2]usize } };

/// Run one plan through either reader (`attn` or `sparse`: both export the same prefill API).
fn runPlan(comptime M: type, gpa: std.mem.Allocator, c: M.Config, in: M.Inputs, plan: Plan) !M.Outputs {
    var o = try M.Outputs.init(gpa, c, in.tokens);
    errdefer o.deinit(gpa);
    switch (plan) {
        .chunk => |n| try M.prefill(gpa, c, in, n, o),
        .resumed => |r| try M.prefillResumed(gpa, c, in, r.split, r.chunks, o),
    }
    return o;
}

/// How many entries differ in bits; the largest ULP gap goes to `max_ulp`.
fn bitDiffs(a: []const f32, b: []const f32, max_ulp: *u64) usize {
    var n: usize = 0;
    for (a, b) |x, y| if (@as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) {
        n += 1;
        max_ulp.* = @max(max_ulp.*, kv.ulpDistance(x, y));
    };
    return n;
}

fn expectBits(a: []const f32, b: []const f32) !void {
    var ulp: u64 = 0;
    try testing.expectEqual(@as(usize, 0), bitDiffs(a, b, &ulp));
    try testing.expectEqual(@as(u64, 0), ulp);
}

fn plans() [chunk_sizes.len + splits.len * resume_chunks.len]Plan {
    var out: [chunk_sizes.len + splits.len * resume_chunks.len]Plan = undefined;
    for (chunk_sizes, 0..) |n, i| out[i] = .{ .chunk = n };
    for (splits, 0..) |s, i| for (resume_chunks, 0..) |rc, j| {
        out[chunk_sizes.len + i * resume_chunks.len + j] = .{ .resumed = .{ .split = s, .chunks = rc } };
    };
    return out;
}

fn attnConfig(kind: attn.Kind, dtype: StoredDtype, aux: StoredDtype, read: kv.ReadMode) attn.Config {
    return .{
        .kind = kind,
        .dtype = dtype,
        .aux_dtype = aux,
        .dim = Data.dim,
        .aux_dim = Data.aux_dim,
        .scale = 0.25,
        .read = read,
    };
}

fn sparseConfig(dtype: StoredDtype, topk: usize, read: kv.ReadMode) sparse.Config {
    return .{ .dtype = dtype, .heads = Data.heads, .dim = Data.idx_dim, .scale = 0.5, .topk = topk, .read = read };
}

test "invariance sweep: causal and latent attention are bit-identical across every chunking and prefix resume" {
    const gpa = testing.allocator;
    for (dtypes) |dtype| for ([_]attn.Kind{ .standard, .mla }) |kind| for (dtypes) |aux| {
        var d = try Data.init(gpa, dtype, @as(u64, 0x33) + @backingInt(kind));
        defer d.deinit(gpa);
        const c = attnConfig(kind, dtype, aux, .canonical);
        const in = d.attnInputs(kind);
        var mono = try runPlan(attn, gpa, c, in, .{ .chunk = seq_len });
        defer mono.deinit(gpa);
        for (plans()) |plan| {
            var o = try runPlan(attn, gpa, c, in, plan);
            defer o.deinit(gpa);
            try expectBits(mono.scores, o.scores);
            try expectBits(mono.out, o.out);
        }
        const raw = attnConfig(kind, dtype, aux, .raw_same_chunk);
        var raw_mono = try runPlan(attn, gpa, raw, in, .{ .chunk = seq_len });
        defer raw_mono.deinit(gpa);
        var raw_7 = try runPlan(attn, gpa, raw, in, .{ .chunk = 7 });
        defer raw_7.deinit(gpa);
        var ulp: u64 = 0;
        try testing.expect(bitDiffs(raw_mono.scores, raw_7.scores, &ulp) > 0);
        try testing.expect(bitDiffs(raw_mono.out, raw_7.out, &ulp) > 0);
    };
}

test "invariance sweep: indexer scores and top-k picks match across every chunking, listed split and token split" {
    const gpa = testing.allocator;
    for (dtypes) |dtype| {
        var d = try Data.init(gpa, dtype, 0x5a);
        defer d.deinit(gpa);
        for (topks) |k| {
            const c = sparseConfig(dtype, k, .canonical);
            var mono = try runPlan(sparse, gpa, c, d.sparseInputs(), .{ .chunk = seq_len });
            defer mono.deinit(gpa);
            var every: [seq_len - 1]Plan = undefined;
            for (&every, 1..) |*p, s| p.* = .{ .resumed = .{ .split = s, .chunks = .{ 3, 16 } } };
            const listed = plans();
            const lists = [_][]const Plan{ &listed, &every };
            for (lists) |list| for (list) |plan| {
                var o = try runPlan(sparse, gpa, c, d.sparseInputs(), plan);
                defer o.deinit(gpa);
                try expectBits(mono.scores, o.scores);
                try testing.expectEqualSlices(u32, mono.picks, o.picks);
            };
        }
    }
}

fn stored(dtype: StoredDtype, x: f32) f64 {
    return kv.canonicalize(dtype, x) catch unreachable;
}

/// q . row over the row's stored values, index 0 first: the order the readers must use.
fn storedDot(dtype: StoredDtype, q: []const f32, row: []const f32) f32 {
    var s: f32 = 0;
    for (q, row) |x, y| s += x * (kv.canonicalize(dtype, y) catch unreachable);
    return s;
}

fn ranked(scores: []const f32, a: u32, b: u32) bool {
    return scores[a] > scores[b] or (scores[a] == scores[b] and a < b);
}

test "values: scores are fixed-order fp32 sums over stored rows, outputs match f64, picks match a full sort" {
    const gpa = testing.allocator;
    var d = try Data.init(gpa, .bf16, 0x99);
    defer d.deinit(gpa);
    var p: [seq_len]f64 = undefined;
    for ([_]attn.Kind{ .standard, .mla }) |kind| {
        const c = attnConfig(kind, .bf16, .f16, .canonical);
        const in = d.attnInputs(kind);
        var o = try runPlan(attn, gpa, c, in, .{ .chunk = 7 });
        defer o.deinit(gpa);
        for (0..seq_len) |t| {
            const q = in.q[t * (try c.queryDim()) ..][0..(try c.queryDim())];
            var m = -std.math.inf(f64);
            for (p[0 .. t + 1], 0..) |*pj, j| {
                const s = storedDot(c.dtype, q[0..c.dim], in.first[j * c.dim ..][0..c.dim]);
                const want = if (kind == .standard) s * c.scale else (s + storedDot(
                    c.aux_dtype,
                    q[c.dim..],
                    in.aux[j * c.aux_dim ..][0..c.aux_dim],
                )) * c.scale;
                try testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(o.scores[(try attn.tri(t)) + j])));
                pj.* = want;
                m = @max(m, pj.*);
            }
            var sum: f64 = 0;
            for (p[0 .. t + 1]) |*pj| {
                pj.* = @exp(pj.* - m);
                sum += pj.*;
            }
            for (0..c.outDim()) |i| {
                var y: f64 = 0;
                for (p[0 .. t + 1], 0..) |pj, j| y += pj * if (kind == .standard)
                    stored(c.aux_dtype, in.aux[j * c.aux_dim + i])
                else
                    stored(c.dtype, in.first[j * c.dim + i]);
                try testing.expectApproxEqAbs(y / sum, o.out[t * c.outDim() + i], 1e-4);
            }
        }
    }
    const sc = sparseConfig(.f16, 8, .canonical);
    var so = try runPlan(sparse, gpa, sc, d.sparseInputs(), .{ .chunk = 13 });
    defer so.deinit(gpa);
    var order: [seq_len]u32 = undefined;
    for (0..seq_len) |t| {
        const row = so.scores[(try attn.tri(t))..][0 .. t + 1];
        for (row, 0..) |s, j| {
            var want: f32 = 0;
            for (0..Data.heads) |h| {
                const qh = d.sq[(t * Data.heads + h) * Data.idx_dim ..][0..Data.idx_dim];
                const dt = storedDot(.f16, qh, d.k[j * Data.idx_dim ..][0..Data.idx_dim]);
                want += d.w[t * Data.heads + h] * if (dt > 0) dt else 0;
            }
            try testing.expectEqual(@as(u32, @bitCast(want * sc.scale)), @as(u32, @bitCast(s)));
        }
        for (order[0 .. t + 1], 0..) |*x, j| x.* = @intCast(j);
        std.sort.pdq(u32, order[0 .. t + 1], row, ranked);
        const n = @min(t + 1, sc.topk);
        try testing.expectEqualSlices(u32, order[0..n], so.picks[t * sc.topk ..][0..n]);
    }
}

/// Keys at 0 and 7 that both store as 1.0 but differ in fp32 (0 above 7); every other key is 0.25.
fn flipKeys(dtype: StoredDtype, keys: []f32, width: usize) void {
    const p: i32 = mantissaBits(dtype);
    @memset(keys, 0);
    for (0..keys.len / width) |t| keys[t * width] = 0.25;
    keys[0] = 1 + std.math.ldexp(@as(f32, 1), -p - 2);
    keys[7 * width] = 1 + std.math.ldexp(@as(f32, 1), -p - 3);
}

test "negative control: fp32 same-chunk reads flip a top-1 pick between chunk=N and chunk=7; stored reads do not" {
    const gpa = testing.allocator;
    const n = 14;
    for (dtypes) |dtype| {
        var q: [n * 4]f32 = @splat(0);
        for (0..n) |t| q[t * 4] = 1;
        var k: [n * 4]f32 = undefined;
        flipKeys(dtype, &k, 4);
        const w: [n]f32 = @splat(1);
        const in: sparse.Inputs = .{ .tokens = n, .q = &q, .w = &w, .k = &k };
        var picks: [2][2]u32 = undefined;
        var ulps: [2]u64 = .{ 0, 0 };
        var diffs: [2]usize = .{ 0, 0 };
        for ([_]kv.ReadMode{ .raw_same_chunk, .canonical }, 0..) |read, m| {
            var c: sparse.Config = .{ .dtype = dtype, .heads = 1, .dim = 4, .scale = 1, .topk = 1 };
            c.read = read;
            var mono = try runPlan(sparse, gpa, c, in, .{ .chunk = n });
            defer mono.deinit(gpa);
            var chunked = try runPlan(sparse, gpa, c, in, .{ .chunk = 7 });
            defer chunked.deinit(gpa);
            picks[m] = .{ mono.picks[7], chunked.picks[7] };
            diffs[m] = bitDiffs(mono.scores, chunked.scores, &ulps[m]);
        }
        try testing.expectEqual([2]u32{ 0, 7 }, picks[0]);
        try testing.expect(diffs[0] > 0 and ulps[0] > 0);
        try testing.expectEqual([2]u32{ 0, 0 }, picks[1]);
        try testing.expectEqual(@as(usize, 0), diffs[1]);
        try testing.expectEqual(@as(u64, 0), ulps[1]);
        var first: [n * 4]f32 = undefined;
        flipKeys(dtype, &first, 4);
        const aux: [n * 4]f32 = @splat(0.5);
        const ain: attn.Inputs = .{ .tokens = n, .q = &q, .first = &first, .aux = &aux };
        for ([_]kv.ReadMode{ .raw_same_chunk, .canonical }) |read| {
            var c = attnConfig(.standard, dtype, dtype, read);
            c.dim = 4;
            c.aux_dim = 4;
            var mono = try runPlan(attn, gpa, c, ain, .{ .chunk = n });
            defer mono.deinit(gpa);
            var chunked = try runPlan(attn, gpa, c, ain, .{ .chunk = 7 });
            defer chunked.deinit(gpa);
            var ulp: u64 = 0;
            const diff = bitDiffs(mono.scores, chunked.scores, &ulp);
            try testing.expectEqual(read == .raw_same_chunk, diff > 0);
        }
    }
}

test "ties: equal scores always break to the lowest position, wherever the chunk boundaries fall" {
    const gpa = testing.allocator;
    const n = 40;
    for (dtypes) |dtype| {
        const nudge = 1 + std.math.ldexp(@as(f32, 1), -@as(i32, mantissaBits(dtype)) - 3);
        var q: [n * 2]f32 = undefined;
        var k: [n * 2]f32 = undefined;
        for (0..n) |t| {
            q[t * 2 ..][0..2].* = .{ 1, 0.5 };
            const s: f32 = if (t % 2 == 0) 1 else nudge;
            k[t * 2 ..][0..2].* = .{ 0.75 * s, if (t % 3 == 0) 0.5 * s else 0.5 };
        }
        const w: [n]f32 = @splat(1);
        const in: sparse.Inputs = .{ .tokens = n, .q = &q, .w = &w, .k = &k };
        for ([_]usize{ 1, 4, 8, 16, 32 }) |topk| {
            const c: sparse.Config = .{ .dtype = dtype, .heads = 1, .dim = 2, .scale = 1, .topk = topk };
            const tie_plans = [_]Plan{
                .{ .chunk = n },
                .{ .chunk = 1 },
                .{ .chunk = 7 },
                .{ .resumed = .{ .split = 13, .chunks = .{ 5, 3 } } },
            };
            for (tie_plans) |plan| {
                var o = try runPlan(sparse, gpa, c, in, plan);
                defer o.deinit(gpa);
                for (0..n) |t| for (0..topk) |i| {
                    const want: u32 = if (i <= t) @intCast(i) else sparse.none;
                    try testing.expectEqual(want, o.picks[t * topk + i]);
                };
            }
        }
    }
}

fn resumedRuns(gpa: std.mem.Allocator, d: *const Data) !void {
    const c = attnConfig(.mla, .bf16, .f16, .canonical);
    var o = try runPlan(attn, gpa, c, d.attnInputs(.mla), .{ .resumed = .{ .split = 7, .chunks = .{ 5, 64 } } });
    o.deinit(gpa);
    var s = try runPlan(sparse, gpa, sparseConfig(.f16, 4, .canonical), d.sparseInputs(), .{
        .resumed = .{ .split = 9, .chunks = .{ 4, 32 } },
    });
    s.deinit(gpa);
}

test "every allocation failure is refused cleanly, with no leak" {
    var d = try Data.init(testing.allocator, .bf16, 0x0f);
    defer d.deinit(testing.allocator);
    try testing.checkAllAllocationFailures(testing.allocator, resumedRuns, .{&d});
}
