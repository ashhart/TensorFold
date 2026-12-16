//! DREM end to end on a toy MoE target: verify windows with doomed rows commit exactly the greedy stream.
const std = @import("std");
const coal4 = @import("coal4.zig");
const drem = @import("drem.zig");
const t = std.testing;

const dim = 8;
const vocab = 24;
const layers = 6;
const probe_layer = 2;
const k = 4;
const slots = k + 1;
const experts = 12;
const max_rows = 16;
const max_pos = 512;

/// A causal toy target: each layer attends the cache and the row's ancestors, then runs routed and shared experts.
const Model = struct {
    emb: [vocab][dim]f32,
    pos: [max_pos][dim]f32,
    wq: [layers][dim][dim]f32,
    wk: [layers][dim][dim]f32,
    wv: [layers][dim][dim]f32,
    router: [layers][experts][dim]f32,
    expert: [layers][experts + 1][dim][dim]f32,
    out: [vocab][dim]f32,
    probe: [dim]f32,

    fn init(gpa: std.mem.Allocator, seed: u64) !*Model {
        const m = try gpa.create(Model);
        var prng = std.Random.DefaultPrng.init(seed);
        const flat: []f32 = @as([*]f32, @ptrCast(m))[0 .. @sizeOf(Model) / @sizeOf(f32)];
        for (flat) |*x| x.* = prng.random().float(f32) * 1.2 - 0.6;
        return m;
    }
};

fn matvec(w: *const [dim][dim]f32, x: [dim]f32) [dim]f32 {
    var y: [dim]f32 = undefined;
    for (&y, w) |*o, row| {
        var acc: f32 = 0.0;
        for (row, x) |a, b| acc += a * b;
        o.* = acc;
    }
    return y;
}

fn dot(a: [dim]f32, b: [dim]f32) f32 {
    var acc: f32 = 0.0;
    for (a, b) |x, y| acc += x * y;
    return acc;
}

/// The committed rows' keys and values, per layer, in position order.
const Cache = struct {
    keys: [layers]std.ArrayList([dim]f32) = @splat(.empty),
    vals: [layers]std.ArrayList([dim]f32) = @splat(.empty),

    fn deinit(c: *Cache, gpa: std.mem.Allocator) void {
        for (&c.keys, &c.vals) |*a, *b| {
            a.deinit(gpa);
            b.deinit(gpa);
        }
    }

    fn len(c: Cache) usize {
        return c.keys[0].items.len;
    }
};

/// One verify window's forward: each row's keys, values and greedy pick, and the plan's doomed rows.
const Rows = struct {
    n: usize,
    keys: [max_rows][layers][dim]f32,
    vals: [max_rows][layers][dim]f32,
    picks: [max_rows]u32,
    doomed: [max_rows]bool,
    dropped: u32,
};

fn forward(m: *const Model, cache: *const Cache, cfg: drem.Config, tokens: []const u32, parents: []const i32) !Rows {
    const n = tokens.len;
    var o: Rows = undefined;
    o.n = n;
    o.dropped = 0;
    @memset(&o.doomed, false);
    var h: [max_rows][dim]f32 = undefined;
    var depth: [max_rows]usize = undefined;
    for (0..n) |r| {
        depth[r] = if (r == 0) 0 else depth[@intCast(parents[r])] + 1;
        for (&h[r], m.emb[tokens[r]], m.pos[cache.len() + depth[r]]) |*x, e, p| x.* = e + p;
    }
    for (0..layers) |l| {
        var q: [max_rows][dim]f32 = undefined;
        for (0..n) |r| {
            q[r] = matvec(&m.wq[l], h[r]);
            o.keys[r][l] = matvec(&m.wk[l], h[r]);
            o.vals[r][l] = matvec(&m.wv[l], h[r]);
        }
        for (0..n) |r| {
            // The row's ancestors and itself, in position order, after the committed rows.
            var chain: [max_rows]usize = undefined;
            var c = depth[r] + 1;
            var at: i32 = @intCast(r);
            while (at >= 0) : (at = parents[@intCast(at)]) {
                c -= 1;
                chain[c] = @intCast(at);
            }
            const ctx = cache.len() + depth[r] + 1;
            var s: [max_pos + max_rows]f32 = undefined;
            var top = -std.math.inf(f32);
            for (0..ctx) |j| {
                const key = if (j < cache.len()) cache.keys[l].items[j] else o.keys[chain[j - cache.len()]][l];
                s[j] = dot(q[r], key) * 0.35;
                top = @max(top, s[j]);
            }
            var sum: f32 = 0.0;
            var acc: [dim]f32 = @splat(0.0);
            for (0..ctx) |j| {
                const e = @exp(s[j] - top);
                sum += e;
                const val = if (j < cache.len()) cache.vals[l].items[j] else o.vals[chain[j - cache.len()]][l];
                for (&acc, val) |*a, v| a.* += e * v;
            }
            for (&h[r], acc) |*x, a| x.* += a / sum;
        }
        var pick: [max_rows * slots]i32 = undefined;
        var wts: [max_rows * slots]f32 = undefined;
        for (0..n) |r| {
            var logit: [experts]f32 = undefined;
            for (&logit, m.router[l]) |*g, row| g.* = dot(row, h[r]);
            var taken: [experts]bool = @splat(false);
            var sum: f32 = 0.0;
            for (0..k) |s| {
                var best: usize = 0;
                while (taken[best]) best += 1;
                for (0..experts) |e| if (!taken[e] and logit[e] > logit[best]) {
                    best = e;
                };
                taken[best] = true;
                pick[r * slots + s] = @intCast(best);
                wts[r * slots + s] = @exp(logit[best]);
                sum += wts[r * slots + s];
            }
            for (wts[r * slots ..][0..k]) |*x| x.* /= sum;
            pick[r * slots + k] = experts;
            wts[r * slots + k] = 1.0;
        }
        const w: coal4.Window = .{
            .pick = pick[0 .. n * slots],
            .wts = wts[0 .. n * slots],
            .rows = n,
            .k = k,
            .slots = slots,
            .experts = experts,
        };
        o.dropped += try drem.apply(cfg, @intCast(l), o.doomed[0..n], w);
        for (0..n) |r| {
            var acc = h[r];
            for (0..slots) |s| {
                const p = pick[r * slots + s];
                if (p == w.drop()) continue;
                const y = matvec(&m.expert[l][@intCast(p)], h[r]);
                for (&acc, y) |*a, v| a.* += wts[r * slots + s] * std.math.tanh(v);
            }
            h[r] = acc;
        }
        if (l == cfg.probe_layer) {
            var row_scores: [max_rows]f32 = undefined;
            const hidden = @as([*]const f32, @ptrCast(&h))[0 .. n * dim];
            try drem.scores(.{ .weights = &m.probe, .bias = 0.1 }, hidden, row_scores[0..n]);
            _ = try drem.plan(cfg, row_scores[0..n], parents, o.doomed[0..n]);
        }
    }
    for (0..n) |r| {
        var best: u32 = 0;
        var top = -std.math.inf(f32);
        for (m.out, 0..) |row, v| {
            const z = dot(row, h[r]);
            if (z > top) {
                top = z;
                best = @intCast(v);
            }
        }
        o.picks[r] = best;
    }
    return o;
}

/// lanes accept.zig's walk: from row 0, follow the first child (by row) whose token is the target's pick.
fn acceptPath(tokens: []const u32, parents: []const i32, picks: []const u32, out: []u32) []u32 {
    out[0] = 0;
    var n: usize = 1;
    outer: while (true) {
        const at = out[n - 1];
        for (parents, 0..) |q, row| if (q == @as(i32, @intCast(at)) and tokens[row] == picks[at]) {
            out[n] = @intCast(row);
            n += 1;
            continue :outer;
        };
        return out[0..n];
    }
}

fn keepRow(gpa: std.mem.Allocator, cache: *Cache, o: *const Rows, row: usize) !void {
    for (0..layers) |l| {
        try cache.keys[l].append(gpa, o.keys[row][l]);
        try cache.vals[l].append(gpa, o.vals[row][l]);
    }
}

const Shape = enum { single, chain, tree };

const Tally = struct {
    rounds: u64 = 0,
    doomed: u64 = 0,
    dropped: u64 = 0,
    capped: u64 = 0,
    changed: u64 = 0,
    tokens: u64 = 0,
};

/// One draft window from `ref`: a chain or tree of guesses after the pending row, right about 3 times in 4.
fn draft(random: std.Random, shape: Shape, ref: []const u32, g: usize, tokens: []u32, parents: []i32) usize {
    if (shape == .single) return 1;
    const depth = 1 + random.uintLessThan(usize, 6);
    var n: usize = 1;
    var level_lo: usize = 0;
    var level_hi: usize = 1;
    for (1..depth + 1) |d| {
        const width: usize = if (shape == .tree) 1 + random.uintLessThan(usize, 3) else 1;
        const lo = n;
        for (0..width) |_| {
            if (n == max_rows) break;
            const good = g + d - 1 < ref.len and random.uintLessThan(u32, 4) != 0;
            tokens[n] = if (good) ref[g + d - 1] else random.uintLessThan(u32, vocab);
            parents[n] = @intCast(level_lo + random.uintLessThan(usize, level_hi - level_lo));
            n += 1;
        }
        level_lo = lo;
        level_hi = n;
    }
    return n;
}

/// Decode `want` tokens after `prompt` with drafts from `ref`; rows the probe dooms must not change a token.
fn decode(
    gpa: std.mem.Allocator,
    m: *const Model,
    cfg: drem.Config,
    shape: Shape,
    prompt: []const u32,
    ref: []const u32,
    want: usize,
    seed: u64,
    tally: *Tally,
) ![]u32 {
    var prng = std.Random.DefaultPrng.init(seed);
    var cache: Cache = .{};
    defer cache.deinit(gpa);
    for (prompt[0 .. prompt.len - 1]) |tok| {
        const o = try forward(m, &cache, cfg, &.{tok}, &.{-1});
        try keepRow(gpa, &cache, &o, 0);
    }
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(gpa);
    var pending = prompt[prompt.len - 1];
    while (out.items.len < want) {
        var tokens: [max_rows]u32 = undefined;
        var parents: [max_rows]i32 = undefined;
        tokens[0] = pending;
        parents[0] = -1;
        const n = draft(prng.random(), shape, ref, out.items.len, &tokens, &parents);
        const o = try forward(m, &cache, cfg, tokens[0..n], parents[0..n]);
        // The same window with DREM off: rows left undoomed must match it bit for bit, keys and picks.
        const exact = try forward(m, &cache, .{}, tokens[0..n], parents[0..n]);
        for (0..n) |r| if (o.doomed[r]) {
            tally.doomed += 1;
            const same = std.mem.eql(u8, std.mem.asBytes(&o.keys[r]), std.mem.asBytes(&exact.keys[r]));
            tally.changed += @intFromBool(!same or o.picks[r] != exact.picks[r]);
            const upto = probe_layer + 2;
            try t.expectEqualSlices(u8, std.mem.asBytes(exact.keys[r][0..upto]), std.mem.asBytes(o.keys[r][0..upto]));
        } else {
            try t.expectEqual(exact.picks[r], o.picks[r]);
            try t.expectEqualSlices(u8, std.mem.asBytes(&exact.keys[r]), std.mem.asBytes(&o.keys[r]));
            try t.expectEqualSlices(u8, std.mem.asBytes(&exact.vals[r]), std.mem.asBytes(&o.vals[r]));
        };
        var buf: [max_rows]u32 = undefined;
        const path = acceptPath(tokens[0..n], parents[0..n], o.picks[0..n], &buf);
        const keep = try drem.kept(o.doomed[0..n], path);
        tally.capped += @intFromBool(keep.len < path.len);
        tally.dropped += o.dropped;
        tally.rounds += 1;
        for (keep) |row| try keepRow(gpa, &cache, &o, row);
        for (keep[1..]) |row| try out.append(gpa, tokens[row]);
        pending = o.picks[keep[keep.len - 1]];
        try out.append(gpa, pending);
    }
    tally.tokens += out.items.len;
    return out.toOwnedSlice(gpa);
}

test "DREM: chains and trees with doomed rows commit the exact greedy stream" {
    const gpa = t.allocator;
    const m = try Model.init(gpa, 7504);
    defer gpa.destroy(m);
    const want = 96;
    for ([_]u64{ 1, 2, 3 }) |seed| {
        const prompt = [_]u32{ @intCast(seed), 5, 9, @intCast(seed * 7 % vocab) };
        var plain: Tally = .{};
        const ref = try decode(gpa, m, .{}, .single, &prompt, &.{}, want + max_rows, seed, &plain);
        defer gpa.free(ref);
        const inf = std.math.inf(f32);
        for ([_]Shape{ .chain, .tree }) |shape| for ([_]f32{ -inf, -0.4, 0.0, 0.4, inf }) |thr| {
            const cfg: drem.Config = .{ .on = true, .probe_layer = probe_layer, .threshold = thr };
            var tally: Tally = .{};
            const draft_seed = seed * 31 + @intFromBool(shape == .tree);
            const got = try decode(gpa, m, cfg, shape, &prompt, ref, want, draft_seed, &tally);
            defer gpa.free(got);
            try t.expectEqualSlices(u32, ref[0..got.len], got);
            if (thr == inf) try t.expectEqual(tally.rounds, tally.tokens);
            if (thr == -inf) try t.expectEqual(0, tally.doomed);
            if (thr == 0.0) {
                // Not vacuous: rows were doomed, their arithmetic changed, and the cap cut accepted paths.
                try t.expect(tally.doomed > 0 and tally.dropped > 0 and tally.changed > 0 and tally.capped > 0);
                try t.expect(tally.tokens > tally.rounds);
            }
        };
    }
}
