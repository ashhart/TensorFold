//! Multi-stream speculative round tests: roofline depth, solo-vs-batch invariance, losslessness, fail-closed.
const std = @import("std");
const ms = @import("multi_stream_spec.zig");
const hz = ms.horizon;
const bv = ms.batch_verify;

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectError = std.testing.expectError;

test {
    _ = ms;
    _ = hz;
    _ = bv;
}

const V = 8;
const K = 6;
const N = ms.max_batch;

/// Test-only xorshift64* so the fixtures never share a generator with the code under test.
const Rng = struct {
    s: u64,

    fn next(r: *Rng) u64 {
        r.s ^= r.s >> 12;
        r.s ^= r.s << 25;
        r.s ^= r.s >> 27;
        return r.s *% 0x2545F4914F6CDD1D;
    }

    fn below(r: *Rng, n: u64) u32 {
        return @intCast(r.next() % n);
    }
};

const Case = struct {
    k: u8 = 0,
    mode: ms.Mode = .greedy,
    id: u64 = 0,
    seed: u64 = 0,
    step: u64 = 0,
    has_eos: bool = false,
    max_new: u32 = std.math.maxInt(u32),
    cancelled: bool = false,
    ids: [K]u32 = @splat(0),
    eos: [1]u32 = .{V - 1},
    target: [(K + 1) * V]f32 = @splat(0),
    draft: [K * V]f32 = @splat(0),

    fn stream(c: *const Case) ms.Stream {
        return .{
            .id = c.id,
            .seed = c.seed,
            .step_index = c.step,
            .mode = c.mode,
            .draft = c.ids[0..c.k],
            .eos = if (c.has_eos) @as([]const u32, &c.eos) else &.{},
            .max_new_tokens = c.max_new,
            .cancelled = c.cancelled,
        };
    }

    fn targetRows(c: *const Case) []const f32 {
        return c.target[0 .. (@as(usize, c.k) + 1) * V];
    }

    fn draftRows(c: *const Case) []const f32 {
        return if (c.mode == .sample) c.draft[0 .. @as(usize, c.k) * V] else &.{};
    }
};

fn probRow(r: *Rng, row: []f32) void {
    var w: [V]u32 = undefined;
    var sum: u32 = 0;
    for (&w) |*x| {
        x.* = r.below(6);
        sum += x.*;
    }
    if (sum == 0) {
        w[r.below(V)] = 1;
        sum = 1;
    }
    for (row, w) |*x, n| x.* = @as(f32, @floatFromInt(n)) / @as(f32, @floatFromInt(sum));
}

fn pickFrom(r: *Rng, q: []const f32) u32 {
    while (true) {
        const t = r.below(V);
        if (q[t] > 0 and r.below(4) != 0) return t;
    }
}

/// Stream `i` of the shared corpus: mixed modes, k in 0..6, stops, cancellations and planted faults.
fn makeCase(c: *Case, i: u32) void {
    var r: Rng = .{ .s = 0x9E37_79B9 + @as(u64, i) * 0x1000_0001 };
    c.* = .{};
    c.k = @intCast((i * 5 + 3) % (K + 1));
    c.mode = if (i % 3 == 0) .greedy else .sample;
    c.id = 1000 + @as(u64, i) * 7;
    c.seed = 0x5EED ^ (@as(u64, i) << 20);
    c.step = i % 4;
    c.has_eos = i % 5 == 1;
    if (i % 7 == 3) c.max_new = 1 + i % 3;
    c.cancelled = i % 11 == 7;
    for (0..@as(usize, c.k) + 1) |row| {
        const t = c.target[row * V ..][0..V];
        if (c.mode == .greedy) {
            for (t) |*x| x.* = @as(f32, @floatFromInt(r.below(9))) * 0.5 - 2;
        } else probRow(&r, t);
        if (row == c.k) break;
        const q = c.draft[row * V ..][0..V];
        if (c.mode == .sample) {
            if (i % 4 == 0) @memcpy(q, t) else probRow(&r, q);
            c.ids[row] = pickFrom(&r, q);
        } else {
            const best = bv.argmax(t);
            c.ids[row] = if (r.below(4) != 0) best else (best + 1) % V;
        }
    }
    if (i % 13 == 5) c.target[1] = std.math.nan(f32);
    if (i % 17 == 9 and c.mode == .sample) c.target[2] = -0.25;
    if (i % 19 == 4 and c.k > 0) c.ids[0] = V;
    if (i % 23 == 12 and c.mode == .sample and c.k > 0) c.draft[c.ids[0]] = 0;
}

fn makeCorpus(gpa: std.mem.Allocator) !*[N]Case {
    const corpus = try gpa.create([N]Case);
    for (corpus, 0..) |*c, i| makeCase(c, @intCast(i));
    return corpus;
}

/// Packs `order`'s rows exactly as a batched verify pass would and verifies them; caller frees the results.
fn runBatch(gpa: std.mem.Allocator, cases: []const Case, order: []const u32) ![]ms.Result {
    var streams: [N]ms.Stream = undefined;
    var t_len: usize = 0;
    var d_len: usize = 0;
    for (order, 0..) |idx, j| {
        streams[j] = cases[idx].stream();
        t_len += cases[idx].targetRows().len;
        d_len += cases[idx].draftRows().len;
    }
    const target = try gpa.alloc(f32, t_len);
    defer gpa.free(target);
    const draft = try gpa.alloc(f32, d_len);
    defer gpa.free(draft);
    var t_at: usize = 0;
    var d_at: usize = 0;
    for (order) |idx| {
        const t = cases[idx].targetRows();
        const d = cases[idx].draftRows();
        @memcpy(target[t_at..][0..t.len], t);
        @memcpy(draft[d_at..][0..d.len], d);
        t_at += t.len;
        d_at += d.len;
    }
    return bv.verifyBatch(gpa, .{
        .vocab = V,
        .max_k = K,
        .streams = streams[0..order.len],
        .target = target,
        .draft = draft,
    });
}

fn soloAll(gpa: std.mem.Allocator, cases: []const Case, out: []ms.Result) !void {
    for (out, 0..) |*o, i| {
        const one = try runBatch(gpa, cases, &.{@intCast(i)});
        defer gpa.free(one);
        o.* = one[0];
    }
}

fn shuffle(r: *Rng, perm: []u32) void {
    var i = perm.len;
    while (i > 1) : (i -= 1) std.mem.swap(u32, &perm[i - 1], &perm[r.below(i)]);
}

test "every stream is bit-identical solo and in batches of 2..64 under any order" {
    const gpa = std.testing.allocator;
    const corpus = try makeCorpus(gpa);
    defer gpa.destroy(corpus);
    var solo: [N]ms.Result = undefined;
    try soloAll(gpa, corpus, &solo);
    var r: Rng = .{ .s = 0xBA7C4 };
    var perm: [N]u32 = undefined;
    for ([_]usize{ 2, 4, 8, 16, 32, 64 }) |n| {
        for (0..12) |round| {
            for (&perm, 0..) |*p, i| p.* = @intCast(i);
            shuffle(&r, &perm);
            if (round == 0) std.mem.reverse(u32, &perm);
            const res = try runBatch(gpa, corpus, perm[0..n]);
            defer gpa.free(res);
            for (perm[0..n], res) |idx, got| try expect(got.same(solo[idx]));
        }
    }
}

test "the corpus reaches every tail, stop and refusal the contract names" {
    const gpa = std.testing.allocator;
    const corpus = try makeCorpus(gpa);
    defer gpa.destroy(corpus);
    var solo: [N]ms.Result = undefined;
    try soloAll(gpa, corpus, &solo);
    var tails: [4]u32 = @splat(0);
    var stops: [4]u32 = @splat(0);
    var refusals: [7]u32 = @splat(0);
    var full_accepts: u32 = 0;
    for (solo, corpus) |res, c| switch (res) {
        .ok => |o| {
            tails[@backingInt(o.tail)] += 1;
            stops[@backingInt(o.stop)] += 1;
            if (o.accepted == c.k and c.k > 0) full_accepts += 1;
        },
        .refused => |e| refusals[
            switch (e) {
                error.DraftTooLong => 0,
                error.RowShape => 1,
                error.DraftTokenOutOfRange => 2,
                error.NonFinite => 3,
                error.NegativeProbability => 4,
                error.ImpossibleDraft => 5,
                error.ZeroSum => 6,
            }
        ] += 1,
    };
    for (tails) |n| try expect(n > 0);
    for (stops) |n| try expect(n > 0);
    for (refusals[2..6]) |n| try expect(n > 0);
    try expect(full_accepts > 0);
}

test "a stream's result ignores siblings' depth, cancellation, faults and stops" {
    const gpa = std.testing.allocator;
    const corpus = try makeCorpus(gpa);
    defer gpa.destroy(corpus);
    var solo: [N]ms.Result = undefined;
    try soloAll(gpa, corpus, &solo);
    const other = try gpa.create([N]Case);
    defer gpa.destroy(other);
    var order: [N]u32 = undefined;
    for (&order, 0..) |*o, i| o.* = @intCast(i);
    for (0..4) |variant| {
        other.* = corpus.*;
        for (other, 0..) |*c, i| {
            if (i % 4 == 2) continue;
            switch ((i + variant) % 4) {
                0 => c.k /= 2,
                1 => c.cancelled = !c.cancelled,
                2 => c.target[0] = std.math.inf(f32),
                else => {
                    c.has_eos = true;
                    c.max_new = 1;
                },
            }
        }
        const res = try runBatch(gpa, other, &order);
        defer gpa.free(res);
        var i: usize = 2;
        while (i < N) : (i += 4) try expect(res[i].same(solo[i]));
    }
}

test "the receipt digest and totals do not depend on batch order" {
    const gpa = std.testing.allocator;
    const corpus = try makeCorpus(gpa);
    defer gpa.destroy(corpus);
    var order: [N]u32 = undefined;
    for (&order, 0..) |*o, i| o.* = @intCast(i);
    var streams: [N]ms.Stream = undefined;
    const a = try runBatch(gpa, corpus, &order);
    defer gpa.free(a);
    for (&streams, order) |*s, idx| s.* = corpus[idx].stream();
    const ra = try ms.receipt(&streams, a);
    var r: Rng = .{ .s = 77 };
    shuffle(&r, &order);
    const b = try runBatch(gpa, corpus, &order);
    defer gpa.free(b);
    for (&streams, order) |*s, idx| s.* = corpus[idx].stream();
    const rb = try ms.receipt(&streams, b);
    try expect(std.meta.eql(ra, rb));
    try expectEqual(@as(u32, N), ra.streams);
    try expect(ra.refused > 0 and ra.accepted > 0 and ra.emitted > ra.accepted);
    try expectError(error.LengthMismatch, ms.receipt(streams[0..2], b[0..1]));
    try expectEqual(@as(u64, 0x107358d904421968), ra.digest);
    try expectEqual([4]u32{ 36, 4, 7, 6 }, ra.stops);
    try expectEqual([3]u32{ 114, 74, 11 }, .{ ra.emitted, ra.accepted, ra.refused });
}

test "greedy: exact argmax, lowest-id ties, correction, bonus and every stop bound" {
    const rows = [_]f32{ 1, 3, 3, 0, 0, 0, 5, 5, 9, 1, 1, 1 };
    var s: ms.Stream = .{ .id = 1, .draft = &.{ 1, 2 } };
    var o = bv.verifyOne(s, 4, 4, &rows, &.{}).ok;
    try expect(std.mem.eql(u32, &.{ 1, 2, 0 }, o.emitted()));
    try expect(o.accepted == 2 and o.tail == .bonus and o.stop == .none and o.tail_draw == 0);
    s.draft = &.{ 1, 3 };
    o = bv.verifyOne(s, 4, 4, &rows, &.{}).ok;
    try expect(std.mem.eql(u32, &.{ 1, 2 }, o.emitted()));
    try expect(o.accepted == 1 and o.tail == .correction);
    s.draft = &.{ 1, 2 };
    s.eos = &.{2};
    o = bv.verifyOne(s, 4, 4, &rows, &.{}).ok;
    try expect(std.mem.eql(u32, &.{ 1, 2 }, o.emitted()));
    try expect(o.accepted == 2 and o.tail == .none and o.stop == .eos);
    s.max_new_tokens = 2;
    try expectEqual(ms.StopReason.eos, bv.verifyOne(s, 4, 4, &rows, &.{}).ok.stop);
    s.eos = &.{};
    s.max_new_tokens = 1;
    o = bv.verifyOne(s, 4, 4, &rows, &.{}).ok;
    try expect(o.len == 1 and o.stop == .max_tokens);
    s.max_new_tokens = 0;
    o = bv.verifyOne(s, 4, 4, &rows, &.{}).ok;
    try expect(o.len == 0 and o.stop == .max_tokens);
    s.cancelled = true;
    o = bv.verifyOne(s, 4, 4, &.{}, &.{}).ok;
    try expect(o.len == 0 and o.stop == .cancelled);
}

test "rejection sampling is lossless: first and bonus tokens follow the target" {
    const p0 = [_]f32{ 0.1, 0.4, 0.2, 0.3 };
    const q0 = [_]f32{ 0.4, 0.1, 0.3, 0.2 };
    const p1 = [_]f32{ 0.5, 0.25, 0.125, 0.125 };
    const target = p0 ++ p1;
    var r: Rng = .{ .s = 4242 };
    const trials = 40000;
    var first: [4]u32 = @splat(0);
    var bonus: [4]u32 = @splat(0);
    var accepted: u32 = 0;
    for (0..trials) |t| {
        var d: u32 = 0;
        var u = @as(f64, @floatFromInt(r.next() >> 11)) * 0x1p-53;
        while (d < 3 and u >= q0[d]) : (d += 1) u -= q0[d];
        const s: ms.Stream = .{ .id = 9, .seed = 3, .step_index = t, .mode = .sample, .draft = &.{d} };
        const o = bv.verifyOne(s, 4, 1, &target, &q0).ok;
        first[o.tokens[0]] += 1;
        if (o.accepted == 1) {
            accepted += 1;
            bonus[o.tokens[1]] += 1;
            try expect(o.tail == .bonus);
        } else try expect(o.tail == .residual and o.tail_draw != 0);
    }
    const n: f64 = trials;
    for (first, p0) |c, p| try expect(@abs(@as(f64, @floatFromInt(c)) / n - p) < 0.012);
    try expect(@abs(@as(f64, @floatFromInt(accepted)) / n - 0.6) < 0.012);
    const a: f64 = @floatFromInt(accepted);
    for (bonus, p1) |c, p| try expect(@abs(@as(f64, @floatFromInt(c)) / a - p) < 0.016);
}

test "the canonical sum runs in ascending index order with one f64 accumulator" {
    const row = [_]f32{ 1, 0x1p-53, 0x1p-53 };
    try expectEqual(@as(f64, 1), bv.weightSum(&row, null));
    try expectEqual(@as(f64, 1 + 0x1p-52), bv.weightSum(&.{ 0x1p-53, 0x1p-53, 1 }, null));
    try expectEqual(@as(?u32, 0), bv.pick(&row, null, 1 - 0x1p-53));
}

test "draws are keyed by seed, step, stream and slot only" {
    try expectEqual(@as(u64, 0x6eb007a2ce6a0f99), ms.draw(1, 2, 3, 4));
    try expectEqual(@as(u64, 0xb24ed1791c00dd9e), ms.draw(0, 0, 0, 0));
    var seen = std.AutoHashMap(u64, void).init(std.testing.allocator);
    defer seen.deinit();
    for (0..4) |seed| for (0..4) |step| for (0..4) |id| for (0..2 * K + 2) |slot| {
        try seen.putNoClobber(ms.draw(seed, step, id, slot), {});
    };
    try expectEqual(@as(u32, 4 * 4 * 4 * (2 * K + 2)), seen.count());
}

const Fault = struct { err: ms.VerifyError, mode: ms.Mode = .sample, max_k: u8 = 2, at: usize, value: f32 = 0 };

test "non-finite, negative, out-of-range, impossible and zero-sum input fail closed per stream" {
    const gpa = std.testing.allocator;
    const faults = [_]Fault{
        .{ .err = error.NonFinite, .at = 5, .value = std.math.nan(f32) },
        .{ .err = error.NonFinite, .at = 12 + 3, .value = std.math.inf(f32) },
        .{ .err = error.NonFinite, .mode = .greedy, .at = 9, .value = -std.math.inf(f32) },
        .{ .err = error.NegativeProbability, .at = 2, .value = -0.5 },
        .{ .err = error.DraftTokenOutOfRange, .at = 100, .value = 4 },
        .{ .err = error.ImpossibleDraft, .at = 12 + 1, .value = 0 },
        .{ .err = error.ZeroSum, .at = 200 },
        .{ .err = error.DraftTooLong, .max_k = 1, .at = 300 },
    };
    const good: ms.Stream = .{ .id = 5, .seed = 11, .mode = .sample, .draft = &.{0} };
    const good_rows = [_]f32{ 0.25, 0.25, 0.25, 0.25, 0.1, 0.2, 0.3, 0.4 };
    const good_q = [_]f32{ 0.4, 0.2, 0.2, 0.2 };
    const alone = bv.verifyOne(good, 4, 2, &good_rows, &good_q);
    for (faults) |f| {
        var target = [_]f32{ 0.1, 0.4, 0.2, 0.3, 0.4, 0.3, 0.2, 0.1, 0.25, 0.25, 0.25, 0.25 };
        var q = [_]f32{ 0.2, 0.3, 0.3, 0.2, 0.1, 0.2, 0.3, 0.4 };
        var ids = [_]u32{ 1, 2 };
        if (f.at < target.len) target[f.at] = f.value;
        if (f.at >= 12 and f.at < 20) q[f.at - 12] = f.value;
        if (f.at == 100) ids[1] = 4;
        if (f.at == 200) {
            target[0..4].* = .{ 0.0, 0.0, 0.2, 0.0 };
            q[0..4].* = .{ 0.5, 0.2, 0.3, 0.0 };
            ids[0] = 0;
        }
        const s: ms.Stream = .{ .id = 4, .mode = f.mode, .draft = &ids };
        const d: []const f32 = if (f.mode == .sample) &q else &.{};
        const streams = [_]ms.Stream{ s, good };
        const res = try bv.verifyBatch(gpa, .{
            .vocab = 4,
            .max_k = f.max_k,
            .streams = &streams,
            .target = &(target ++ good_rows),
            .draft = if (f.mode == .sample) &(q ++ good_q) else &good_q,
        });
        defer gpa.free(res);
        try expectEqual(@as(ms.VerifyError, f.err), res[0].refused);
        try expect(res[1].same(alone));
        try expect(bv.verifyOne(s, 4, f.max_k, &target, d).same(res[0]));
    }
    const short = [_]f32{ 0.5, 0.5 };
    const one: ms.Stream = .{ .id = 1, .mode = .sample, .draft = &.{0} };
    try expectEqual(@as(ms.VerifyError, error.RowShape), bv.verifyOne(one, 2, 2, &short, &short).refused);
}

test "batch shape refusals and zero-leak allocation failure paths" {
    const gpa = std.testing.allocator;
    var all: [N + 1]ms.Stream = @splat(.{ .id = 0, .cancelled = true });
    const xs: [(N + 1) * 2]f32 = @splat(0.5);
    const cases = [_]struct { err: bv.BatchError, b: bv.Batch }{
        .{ .err = error.EmptyBatch, .b = .{ .vocab = 2, .max_k = 1, .streams = &.{}, .target = &.{} } },
        .{ .err = error.BatchTooLarge, .b = .{ .vocab = 2, .max_k = 1, .streams = &all, .target = &xs } },
        .{ .err = error.BadVocab, .b = .{ .vocab = 0, .max_k = 1, .streams = all[0..1], .target = &.{} } },
        .{ .err = error.BadDepth, .b = .{ .vocab = 2, .max_k = 17, .streams = all[0..1], .target = xs[0..2] } },
        .{ .err = error.PackedShape, .b = .{ .vocab = 2, .max_k = 1, .streams = all[0..2], .target = xs[1..4] } },
        .{ .err = error.PackedShape, .b = .{ .vocab = 2, .max_k = 1, .streams = all[0..2], .target = xs[0..5] } },
        .{ .err = error.PackedShape, .b = .{
            .vocab = 2,
            .max_k = 1,
            .streams = all[0..1],
            .target = xs[0..2],
            .draft = xs[0..1],
        } },
    };
    for (cases) |c| try expectError(c.err, bv.verifyBatch(gpa, c.b));
    try std.testing.checkAllAllocationFailures(gpa, struct {
        fn run(a: std.mem.Allocator) !void {
            const corpus = try makeCorpus(a);
            defer a.destroy(corpus);
            const order = [_]u32{ 3, 1, 2, 0 };
            const res = try runBatch(a, corpus, &order);
            a.free(res);
        }
    }.run, .{});
}

const ref_hw: hz.Inputs = .{
    .batch_size = 1,
    .dram_bw_gb_s = 1000,
    .peak_tflops = 100,
    .active_bytes_per_step = 8e9,
    .accept_rate_ewma = 0.8,
    .max_k = 8,
    .kv_headroom_tokens = 1 << 20,
};

test "the horizon steps down through the ridge instead of switching off at batch 2" {
    const t = try hz.table(ref_hw);
    try expectEqual(@as(f64, 50), t[0].ridge_tokens);
    try expect(t[0].k == 8 and t[1].k == 8 and t[0].bound == .depth_cap);
    var levels: u32 = 1;
    for (t[1..], t[0 .. N - 1]) |now, before| {
        try expect(now.k <= before.k);
        if (now.k < before.k) levels += 1;
    }
    try expect(levels >= 5);
    try expect(t[N - 1].k == 0 and t[N - 1].bound == .compute);
    try expect(t[5].k == 7 and t[5].bound == .compute);
    for (t, 1..) |p, b| {
        var in = ref_hw;
        in.batch_size = @intCast(b);
        try expect(std.meta.eql(p, try hz.plan(in)));
    }
}

fn refThroughput(in: hz.Inputs, alpha: f64, k: u8) f128 {
    const b: f128 = @floatFromInt(in.batch_size);
    const ridge: f128 = @as(f128, in.peak_tflops) * 1e12 / (@as(f128, in.dram_bw_gb_s) * 1e9 * in.flops_per_byte);
    var e: f128 = 0;
    var term: f128 = 1;
    for (0..@as(usize, k) + 1) |_| {
        e += term;
        term *= alpha;
    }
    const rows = b * (@as(f128, @floatFromInt(k)) + 1);
    const t = @as(f128, in.active_bytes_per_step) / (@as(f128, in.dram_bw_gb_s) * 1e9) * @max(1.0, rows / ridge);
    return b * e / t;
}

test "the horizon is monotone in batch, KV-bounded and optimal across a hardware grid" {
    const bws = [_]f64{ 100, 900, 3350 };
    const tfs = [_]f64{ 10, 200, 990 };
    const accs = [_]f64{ 0, 0.3, 0.6, 0.85, 1 };
    for (bws) |bw| for (tfs) |tf| for (accs) |acc| {
        const kvs = [_]u64{ 1, 64, 300, 1 << 20 };
        for ([_]u8{ 1, 4, 8, 16 }) |max_k| for ([_]u8{ 0, 1, 3 }) |min_k| for (kvs) |kv| {
            if (min_k > max_k) continue;
            const in: hz.Inputs = .{
                .batch_size = 1,
                .dram_bw_gb_s = bw,
                .peak_tflops = tf,
                .active_bytes_per_step = 3e9,
                .accept_rate_ewma = acc,
                .max_k = max_k,
                .min_k = min_k,
                .kv_headroom_tokens = kv,
            };
            const t = try hz.table(in);
            for (t, 0..) |p, i| {
                if (i > 0) try expect(p.k <= t[i - 1].k);
                try expect(p.k == 0 or (p.k >= min_k and p.k <= max_k and p.rows <= kv));
                if (acc == 0) try expect(p.k == 0 and (p.bound == .no_gain or kv < i + 1));
                if (kv < i + 1) try expect(p.k == 0 and p.bound == .kv);
                var each = in;
                each.batch_size = @intCast(i + 1);
                const alpha = @as(f64, @floatFromInt(p.accept_q16)) / 65536.0;
                const mine = refThroughput(each, alpha, p.k);
                var k: u8 = 0;
                while (k <= max_k) : (k += 1) {
                    if ((k > 0 and k < min_k) or @as(u64, k + 1) * (i + 1) > kv) continue;
                    try expect(mine >= refThroughput(each, alpha, k) * (1 - 1e-12));
                }
            }
        };
    };
}

test "the horizon fails closed on invalid hardware, rates, depths and KV headroom" {
    const Bad = struct { err: hz.Error, in: hz.Inputs };
    var bads: [12]Bad = @splat(.{ .err = error.NonFinite, .in = ref_hw });
    bads[0].in.dram_bw_gb_s = std.math.nan(f64);
    bads[1].in.peak_tflops = std.math.inf(f64);
    bads[2].in.active_bytes_per_step = -std.math.inf(f64);
    bads[3] = .{ .err = error.NonPositive, .in = ref_hw };
    bads[3].in.dram_bw_gb_s = 0;
    bads[4] = .{ .err = error.NonPositive, .in = ref_hw };
    bads[4].in.active_bytes_per_step = -1;
    bads[5] = .{ .err = error.AcceptRate, .in = ref_hw };
    bads[5].in.accept_rate_ewma = std.math.nan(f64);
    bads[6] = .{ .err = error.AcceptRate, .in = ref_hw };
    bads[6].in.accept_rate_ewma = 1.5;
    bads[7] = .{ .err = error.BadBatch, .in = ref_hw };
    bads[7].in.batch_size = 0;
    bads[8] = .{ .err = error.BadBatch, .in = ref_hw };
    bads[8].in.batch_size = 65;
    bads[9] = .{ .err = error.DepthRange, .in = ref_hw };
    bads[9].in.min_k = 9;
    bads[10] = .{ .err = error.DepthRange, .in = ref_hw };
    bads[10].in.max_k = 17;
    bads[11] = .{ .err = error.NoKvHeadroom, .in = ref_hw };
    bads[11].in.kv_headroom_tokens = 0;
    for (bads) |b| {
        try expectError(b.err, hz.plan(b.in));
        try expectEqual(@as(u8, 0), hz.depth(b.in));
    }
    var huge = ref_hw;
    huge.peak_tflops = 1e308;
    try expectError(error.NonFinite, hz.plan(huge));
    try expectEqual(@as(u8, 8), hz.depth(ref_hw));
}

test "the horizon refuses throughput overflow from finite positive inputs" {
    const in: hz.Inputs = .{
        .batch_size = 1,
        .dram_bw_gb_s = 1,
        .peak_tflops = 1,
        .active_bytes_per_step = 0x1p-1022,
        .accept_rate_ewma = 1,
        .max_k = 1,
        .min_k = 1,
        .kv_headroom_tokens = 2,
    };
    try expectError(error.NonFinite, hz.plan(in));
    try expectEqual(@as(u8, 0), hz.depth(in));
}

test "the horizon is deterministic within an accept-rate rounding bucket and honours min_k and KV" {
    var a = ref_hw;
    a.batch_size = 6;
    var b = a;
    b.accept_rate_ewma = 0.8 + 0x1p-20;
    try expect(std.meta.eql(try hz.plan(a), try hz.plan(b)));
    var tight = a;
    tight.kv_headroom_tokens = 6 * 3;
    const p = try hz.plan(tight);
    try expect(p.k == 2 and p.bound == .kv and p.rows == 18);
    tight.kv_headroom_tokens = 5;
    try expect((try hz.plan(tight)).k == 0 and (try hz.plan(tight)).bound == .kv);
    var floor = ref_hw;
    floor.batch_size = 40;
    floor.min_k = 3;
    try expectEqual(@as(u8, 0), (try hz.plan(floor)).k);
    var sure = ref_hw;
    sure.accept_rate_ewma = 1;
    try expectEqual(@as(u8, 8), (try hz.plan(sure)).k);
}
