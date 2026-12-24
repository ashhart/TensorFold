//! Page skipping on the host: every stored bit is the dense split's, at 131,072 keys and on random contexts.
const std = @import("std");
const bf = @import("bf16_round");
const ps = @import("page_skip.zig");

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const inf = std.math.inf(f32);
const page_keys = ps.page_keys;

/// A context's bf16 words, all keys visible until a test clears some, and room for its envelopes.
const Context = struct {
    pair: ps.Pair,
    q: []u16,
    k: []u16,
    v: []u16,
    mask: []u8,
    envelopes: []ps.Envelope,
    centroids: []u16,

    fn init(a: std.mem.Allocator, dim: usize, group: usize, keys: usize) !Context {
        const q = try a.alloc(u16, group * dim);
        const k = try a.alloc(u16, keys * dim);
        const v = try a.alloc(u16, keys * dim);
        const mask = try a.alloc(u8, keys);
        @memset(mask, 1);
        const full = keys / page_keys;
        const scale = 1 / @sqrt(@as(f32, @floatFromInt(dim)));
        return .{
            .pair = .{ .dim = dim, .group = group, .scale = scale, .q = q, .k = k, .v = v, .mask = mask },
            .q = q,
            .k = k,
            .v = v,
            .mask = mask,
            .envelopes = try a.alloc(ps.Envelope, full),
            .centroids = try a.alloc(u16, full * dim),
        };
    }

    /// Seals every full page but the last `open`.
    fn seal(c: Context, m: ps.Machine, open: usize) ps.Sealed {
        const dim = c.pair.dim;
        const n = c.envelopes.len - open;
        for (c.envelopes[0..n], 0..) |*e, page| e.* = ps.seal(m, c.pair, page, c.centroids[page * dim ..][0..dim]);
        return .{ .envelopes = c.envelopes[0..n], .centroids = c.centroids[0 .. n * dim] };
    }
};

/// Outputs whose stored bits differ; a NaN equals a NaN.
fn differing(want: []const f32, got: []const f32) usize {
    var n: usize = 0;
    for (want, got) |w, h| {
        if (!ps.same(w, h) and !(std.math.isNan(w) and std.math.isNan(h))) n += 1;
    }
    return n;
}

/// Uniform between `lo` and `hi`.
fn span(r: std.Random, lo: f32, hi: f32) f32 {
    return lo + (hi - lo) * r.float(f32);
}

fn pick(r: std.Random, comptime T: type, options: []const T) T {
    return options[r.uintLessThan(usize, options.len)];
}

/// 16,384 values between -1 and 1, whose slices make keys and values quickly.
fn noiseOf(a: std.mem.Allocator, r: std.Random) ![]f32 {
    const noise = try a.alloc(f32, 1 << 14);
    for (noise) |*x| x.* = span(r, -1, 1);
    return noise;
}

/// Fills a page with keys within `spread` of `centre` a channel and values between -1.7 and 1.7.
fn fillPage(r: std.Random, noise: []const f32, c: Context, page: usize, centre: []const f32, spread: f32) void {
    const dim = c.pair.dim;
    for (page * page_keys..@min(c.mask.len, (page + 1) * page_keys)) |key| {
        const away = noise[r.uintLessThan(usize, noise.len - dim)..][0..dim];
        const held = noise[r.uintLessThan(usize, noise.len - dim)..][0..dim];
        for (c.k[key * dim ..][0..dim], c.v[key * dim ..][0..dim], centre, away, held) |*k, *v, x, n, h| {
            k.* = bf.bits(x + spread * n);
            v.* = bf.bits(1.7 * h);
        }
    }
}

/// A random direction of length sqrt(dim).
fn direction(r: std.Random, out: []f32) void {
    var size: f32 = 0;
    for (out) |*x| {
        x.* = span(r, -1, 1);
        size += x.* * x.*;
    }
    const to = @sqrt(@as(f32, @floatFromInt(out.len)) / size);
    for (out) |*x| x.* *= to;
}

test "the dense split here is softmax attention, in every sum order and with exp off by 4 ulps" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(1);
    const r = prng.random();
    const noise = try noiseOf(a, r);
    const c = try Context.init(a, 64, 2, 600);
    const zero: [64]f32 = @splat(0);
    for (0..3) |page| fillPage(r, noise, c, page, &zero, 1.7);
    for (c.q) |*q| q.* = bf.bits(span(r, -4, 4));
    for (0..600) |key| c.mask[key] = @intFromBool(key % 7 != 3);
    var out: [128]f32 = undefined;
    for (std.enums.values(ps.Order), 0..) |order, i| {
        try ps.dense(a, .{ .order = order, .exp_ulps = 4, .seed = @intCast(i) }, c.pair, .f32, &out);
        for (0..2) |g| {
            var best: f64 = -std.math.inf(f64);
            var scores: [600]f64 = undefined;
            for (&scores, 0..) |*s, key| {
                s.* = 0;
                for (0..64) |d| s.* += @as(f64, bf.value(c.q[g * 64 + d])) * bf.value(c.k[key * 64 + d]) / 8;
                if (c.mask[key] != 0) best = @max(best, s.*);
            }
            for (0..64) |d| {
                var total: f64 = 0;
                var sum: f64 = 0;
                for (scores, 0..) |s, key| {
                    if (c.mask[key] == 0) continue;
                    total += @exp(s - best);
                    sum += @exp(s - best) * bf.value(c.v[key * 64 + d]);
                }
                try expect(@abs(sum / total - out[g * 64 + d]) < 2e-4);
            }
        }
    }
}

test "a page's bound is at least every score, in every sum order, and close where the keys are equal" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(2);
    const r = prng.random();
    const noise = try noiseOf(a, r);
    var tight: usize = 0;
    for (0..240) |trial| {
        const dim: usize = pick(r, usize, &.{ 32, 64, 128, 256 });
        const c = try Context.init(a, dim, 1, page_keys);
        const size = std.math.ldexp(@as(f32, 1), r.intRangeAtMost(i32, -20, 20));
        const spread: f32 = if (trial % 3 == 0) 0 else size * pick(r, f32, &.{ 0.01, 0.1, 1 });
        const centre = try a.alloc(f32, dim);
        for (centre) |*x| x.* = span(r, -size, size);
        fillPage(r, noise, c, 0, centre, spread);
        // half the queries lean on the page: the largest score then sits near the bound
        for (c.q, centre) |*q, x| q.* = bf.bits(if (trial % 2 == 0) x else span(r, -size, size));
        const sealed = c.seal(.{ .order = .halves }, 0);
        for (std.enums.values(ps.Order)) |order| {
            const m: ps.Machine = .{ .order = order };
            const most = ps.bound(m, c.pair, sealed, 0, 0);
            var best: f32 = -inf;
            for (0..page_keys) |key| best = @max(best, m.dot(c.q, c.k[key * dim ..][0..dim]) * c.pair.scale);
            try expect(best <= most);
            if (trial % 6 == 0 and most - best < 1e-4 * best + 0x1p-39) tight += 1;
        }
    }
    try expectEqual(@as(usize, 160), tight);
}

test "a skipped mass under a quarter of a bf16 step can still flip a bit, so the certificate asks for more" {
    const sum: f32 = 1 + 0x1p-8 - 0x1p-23; // just under the tie between 1 and 1 + 2^-7
    const skipped: f32 = 0x1p-20;
    try expect(skipped < 0.25 * 0x1p-7);
    try expectEqual(@as(f32, 1), ps.Out.store(.bf16, sum));
    try expectEqual(@as(f32, 1 + 0x1p-7), ps.Out.store(.bf16, sum + skipped));
}

/// Partials of up to 33 pages over 32 channels, with the bounds, marks and envelopes the merge would see.
const Case = struct {
    pages: usize = 0,
    part: [33 * 34]f32 = undefined,
    bounds: [33]f32 = undefined,
    marks: [33]ps.Mark = undefined,
    envelopes: [33]ps.Envelope = undefined,
};

/// Read pages that average to bf16 ties or a few fp32 steps beside them; unread pages at the edge of their bounds.
fn adversary(r: std.Random, c: *Case) void {
    c.pages = pick(r, usize, &.{ 2, 2, 2, 3, 3, 5, 9, 33 });
    const crowd = pick(r, f32, &.{ 0.03, 0.03, 0.1, 0.7 }); // channels on a tie: many make the head refuse
    const top = span(r, -20, 60);
    const base: f32 = if (r.boolean()) 1 else std.math.ldexp(@as(f32, 1), r.intRangeAtMost(i32, -20, 20));
    const gap = pick(r, f32, &.{ 0, 4, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 28, 36 });
    const off = pick(r, i32, &.{ 1, 4, 16, 64, 1024 });
    const lead = r.uintLessThan(usize, c.pages);
    var ties: [32]f32 = undefined;
    for (&ties) |*t| {
        const word = @as(u32, @bitCast(base * span(r, 0.25, 4))) & 0xffff_0000;
        const half: u32 = if (r.float(f32) < crowd) 0x8000 else 0;
        t.* = @bitCast(word | half);
        if (r.boolean()) t.* = -t.*;
    }
    for (0..c.pages) |page| {
        const mark: ps.Mark = if (page == lead or r.float(f32) < 0.15) .near else pick(r, ps.Mark, &.{ .left, .left, .left, .left, .left, .left, .left, .blind });
        const most = base * pick(r, f32, &.{ 1, 1, 2, 0x1p-6, 0, 30 });
        const total: f32 = if (mark == .near) span(r, 1, 256) else if (r.boolean()) span(r, 1, 256) else 256.04;
        const down = if (r.float(f32) < 0.97) @max(0, gap + pick(r, f32, &.{ -0.5, 0, 0, 3, 9 })) else 0;
        const high = if (page == lead) top else if (mark == .near) top - span(r, 0, 30) else top - down;
        const slot = c.part[page * 34 ..][0..34];
        for (slot[0..32], ties) |*o, t| {
            const step: u32 = @bitCast(r.intRangeAtMost(i32, -off, off));
            const beside: f32 = @bitCast(@as(u32, @bitCast(t * total)) +% step);
            o.* = if (mark == .near) beside else total * most * pick(r, f32, &.{ -1, 1, 1, 0.3 });
        }
        slot[32] = high;
        slot[33] = total;
        if (mark == .blind) {
            @memset(slot, 0);
            slot[32] = -inf;
        }
        c.bounds[page] = if (r.float(f32) < 0.7) high else high + r.float(f32);
        c.marks[page] = mark;
        c.envelopes[page] = .{ .radius = 0, .key_norm = 0, .value_max = most, .rows = page_keys };
    }
}

/// Cases kept with a page unread, and those of them with a wrong stored bit.
const Kept = struct { sure: usize = 0, wrong: usize = 0 };

fn hunt(comptime fault: ps.Fault, cases: usize) Kept {
    var prng = std.Random.DefaultPrng.init(3);
    const r = prng.random();
    const visible: [33 * page_keys]u8 = @splat(1);
    var kept: Kept = .{};
    var c: Case = .{};
    for (0..cases) |i| {
        adversary(r, &c);
        const pair: ps.Pair = .{ .dim = 32, .scale = 1, .q = &.{}, .k = &.{}, .v = &.{}, .mask = visible[0 .. c.pages * page_keys] };
        const m: ps.Machine = .{ .exp_ulps = if (i % 2 == 0) 0 else 4, .seed = @intCast(i) };
        const to: ps.Out = if (i % 3 == 0) .f32 else .bf16;
        var want: [32]f32 = undefined;
        ps.merge(m, pair, &c.part, 0, &want);
        // the unread pages' partials are not there to be read
        for (c.marks[0..c.pages], 0..) |mark, page| if (mark == .left or mark == .blind) @memset(c.part[page * 34 ..][0..34], std.math.nan(f32));
        const seen: ps.Read = .{ .part = &c.part, .bounds = c.bounds[0..c.pages], .marks = c.marks[0..c.pages], .envelopes = c.envelopes[0..c.pages] };
        var got: [32]f32 = undefined;
        if (!ps.certify(fault, m, pair, seen, 0, to, &got)) continue;
        if (std.mem.indexOfScalar(ps.Mark, seen.marks, .left) == null) continue;
        for (&want, &got) |*w, *h| {
            w.* = to.store(w.*);
            h.* = to.store(h.*);
        }
        kept.sure += 1;
        kept.wrong += @intFromBool(differing(&want, &got) > 0);
    }
    return kept;
}

test "adversarial partials: the certificate keeps no wrong bit, and each weakened one keeps some" {
    const kept = hunt(.none, 40_000);
    try expect(kept.sure > 4_000);
    try expectEqual(@as(usize, 0), kept.wrong);
    inline for (.{ .quarter_ulp_alone, .light_mass, .weight_left_out, .low_not_widened, .high_not_widened }) |fault| {
        try expect(hunt(fault, 20_000).wrong > 0);
    }
}

const Scene = enum { peaked, window, tie, flat, open_tail };

/// 131,072 keys (77 fewer in the open tail) in 512 clusters, a page each; each of two heads leans on one page.
fn build(a: std.mem.Allocator, scene: Scene) !Context {
    const dim = 64;
    // the window sees pages 433 and later, and page 0's first 8 keys
    const hot: [2]usize = if (scene == .window) .{ 500, 460 } else .{ 200, 77 };
    var prng = std.Random.DefaultPrng.init(4);
    const r = prng.random();
    const noise = try noiseOf(a, r);
    const c = try Context.init(a, dim, 2, if (scene == .open_tail) 131_072 - 77 else 131_072);
    const gain: f32 = switch (scene) {
        .flat => 0,
        .window => 2,
        else => 11,
    };
    var centre: [dim]f32 = undefined;
    for (0..512) |page| {
        direction(r, &centre);
        fillPage(r, noise, c, page, &centre, 0.05);
        for (hot, 0..) |h, g| if (page == h) for (c.q[g * dim ..][0..dim], centre) |*q, x| {
            q.* = bf.bits(gain * x);
        };
        // page 200 averages 1 or, in the even channels, the tie above it: 1 and 1 + 2^-7 at equal weights
        if (scene == .tie and page == 200) for (0..page_keys) |i| for (centre, 0..) |x, d| {
            c.k[(200 * page_keys + i) * dim + d] = bf.bits(x);
            c.v[(200 * page_keys + i) * dim + d] = if (d % 2 == 0 and i % 2 == 1) 0x3f81 else 0x3f80;
        };
    }
    // page 301, 14 nats down, pushes every tie over
    if (scene == .tie) for (0..page_keys) |i| for (0..dim) |d| {
        c.k[(301 * page_keys + i) * dim + d] = bf.bits(bf.value(c.k[200 * page_keys * dim + d]) * (1 - 14.0 / 88.0));
        if (d % 2 == 0) c.v[(301 * page_keys + i) * dim + d] = 0x4000;
    };
    if (scene == .window) @memset(c.mask[8 .. 131_072 - 20_000], 0);
    return c;
}

test "131,072 keys: zero stored bits differ from the dense split's, whatever is skipped or refused" {
    for (std.enums.values(Scene)) |scene| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const c = try build(a, scene);
        const m: ps.Machine = if (scene == .tie) .{} else .{ .order = .halves, .exp_ulps = 4, .seed = 9 };
        const sealed = c.seal(m, 0);
        var want: [128]f32 = undefined;
        try ps.dense(a, m, c.pair, .bf16, &want);
        var got: [128]f32 = undefined;
        const far = try ps.attend(.none, a, m, c.pair, sealed, 30, .bf16, &got);
        try expectEqual(@as(usize, 0), differing(&want, &got));
        try expectEqual(@as(usize, 0), far.refused);
        const near = try ps.attend(.none, a, m, c.pair, sealed, 9, .bf16, &got);
        try expectEqual(@as(usize, 0), differing(&want, &got));
        try expectEqual(@as(usize, if (scene == .window) 432 else 0), near.blind);
        switch (scene) {
            .peaked, .open_tail => try expect(far.unread > 480 and near.unread > 500 and near.refused == 0),
            .window => try expect(far.unread == 0 and near.refused == 2),
            .flat => try expect(far.unread == 0 and near.unread == 0),
            .tie => {
                try expect(far.unread > 480 and near.refused == 1);
                // what a quarter of a bf16 step alone would have let through: every channel on the tie
                _ = try ps.attend(.quarter_ulp_alone, a, m, c.pair, sealed, 9, .bf16, &got);
                try expectEqual(@as(usize, 32), differing(&want, &got));
            },
        }
    }
}

test "random contexts keep every bit at any reach: windows, holes, open pages, NaN, infinities and subnormals" {
    var shared: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer shared.deinit();
    var prng = std.Random.DefaultPrng.init(5);
    const r = prng.random();
    const noise = try noiseOf(shared.allocator(), r);
    var certified: usize = 0;
    var refused: usize = 0;
    var not_finite: usize = 0;
    for (0..96) |trial| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const dim = pick(r, usize, &.{ 32, 32, 64 });
        const group = r.intRangeAtMost(usize, 1, 3);
        const keys = r.intRangeAtMost(usize, 3, 10) * page_keys - pick(r, usize, &.{ 0, 0, 1, 100, 255 });
        const c = try Context.init(a, dim, group, keys);
        const centres = try a.alloc(f32, c.pair.pages() * dim);
        const spread = pick(r, f32, &.{ 0, 0.02, 0.1, 0.4 });
        for (0..c.pair.pages()) |page| {
            direction(r, centres[page * dim ..][0..dim]);
            fillPage(r, noise, c, page, centres[page * dim ..][0..dim], spread);
        }
        const gain = pick(r, f32, &.{ 0, 1, 2, 3, 4, 6, 9 });
        for (0..group) |g| {
            const page = r.uintLessThan(usize, c.pair.pages());
            for (c.q[g * dim ..][0..dim], centres[page * dim ..][0..dim]) |*q, x| q.* = bf.bits(gain * x);
        }
        if (trial % 3 == 1) {
            const from = r.uintLessThan(usize, keys);
            for (c.mask, 0..) |*on, key| on.* = @intFromBool(key >= from and r.float(f32) > 0.02);
        }
        if (trial % 4 == 3) for ([_]u16{ 0x7fc0, 0x7f80, 0xff80, 0x0001, 0x8003 }) |word| {
            const into = pick(r, []u16, &.{ c.q, c.k, c.v, c.v });
            if (r.boolean()) into[r.uintLessThan(usize, into.len)] = word;
        };
        const m: ps.Machine = .{ .order = pick(r, ps.Order, std.enums.values(ps.Order)), .exp_ulps = pick(r, u32, &.{ 0, 1, 4 }), .seed = r.int(u32) };
        const to: ps.Out = if (trial % 5 == 0) .f32 else .bf16;
        const sealed = c.seal(m, r.uintAtMost(usize, c.envelopes.len));
        const want = try a.alloc(f32, group * dim);
        const got = try a.alloc(f32, group * dim);
        try ps.dense(a, m, c.pair, to, want);
        for (want) |w| not_finite += @intFromBool(!std.math.isFinite(w));
        for ([_]f32{ 0, 4, 8, 12, 16, 22, 30 }) |reach| {
            const tally = try ps.attend(.none, a, m, c.pair, sealed, reach, to, got);
            try expectEqual(@as(usize, 0), differing(want, got));
            certified += @intFromBool(tally.unread > 0);
            refused += tally.refused;
        }
    }
    try expect(certified > 40 and refused > 80 and not_finite > 100);
}
