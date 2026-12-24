//! DSpark's greedy chain on the GPU over the whole vocabulary against the host's reference (draft/dspark.chainFull).
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const host = @import("dsv41");
const fixture = @import("fixture.zig");
const fds = @import("fixture_ds.zig");

const testing = std.testing;
const limit = 1280;

extern "c" fn log(x: f64) f64;

/// A draft's score as the host's race gives it: z / T, plus the keyed Gumbel noise when sampled.
fn score(mk: host.dspark.Markov, row: []const f32, prev: u32, id: u32, p: host.dspark.Params, at: u64) f64 {
    const z: f64 = row[id] + mk.bias(prev, id);
    if (!p.sampled) return z;
    return z / @max(p.temperature, 1e-6) - log(-log(host.lanes.sampling.uniform(p.seed, at, id)));
}

test "dsv41 metal markov: GPU chains (1 and 3 slots, greedy and keyed) equal the host's over the whole vocabulary" {
    // rank 32 reads a value a lane at a time, the release's 256 in word quads
    for ([_]u32{ 32, 256 }) |rank| try ranked(rank);
}

fn ranked(rank: u32) !void {
    const a = testing.allocator;
    var c = fixture.dsparkConfig();
    c.dspark_markov_rank = rank;
    const ds = try fds.Ds.initWith(a, testing.io, c, limit, 81, 3, .{ .gpu_chain = true });
    defer ds.deinit();
    try testing.expect(ds.pass.mk != null);
    const n: usize = c.dspark_block;
    const V: usize = c.vocab;
    const D: usize = c.hidden;
    const mk = ds.pass.markov();
    var rows: usize = 0;
    var near: usize = 0;
    var bad: usize = 0;
    for ([_]u32{ 1, 3 }) |slots| for (0..4) |round| {
        var asks: [3]pkg.dspark.Ask = undefined;
        var outs: [3]fds.Out = undefined;
        var props: [3]pkg.dspark.Proposal = undefined;
        for (0..slots) |s| {
            const at: u64 = 300 + 37 * round + 11 * s;
            ds.pass.reset(@intCast(s));
            try ds.ingest(@intCast(s), at - 150, 150, 60 + round);
            // every other ask keyed as the host races a row (T 0.8, no top-k or nucleus)
            const keyed: ?host.dspark.Params = if ((s + round) % 2 == 1) .{ .seed = 900 + round, .pos0 = at + 1, .sampled = true, .temperature = 0.8 } else null;
            asks[s] = fds.Ds.ask(@intCast(s), @intCast((17 * round + 5 * s) % V), at, keyed);
            outs[s] = try fds.Out.init(a, &c);
            props[s] = .{ .drafts = outs[s].drafts, .conf = outs[s].conf };
        }
        defer for (outs[0..slots]) |o| o.deinit(a);
        try ds.pass.propose(asks[0..slots], props[0..slots]);
        const logits = ds.pass.b.logitsOf(&c, slots * n);
        const hf: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, ds.pass.b.bytes(ds.pass.b.hf, 2 * slots * n * D)));
        for (0..slots) |s| {
            var hid: [16 * 256]f32 = undefined;
            for (hid[0 .. n * D], hf[s * n * D ..][0 .. n * D]) |*h, v| h.* = host.dspark.bf16(v);
            var want: [16]u32 = undefined;
            var wconf: [16]f32 = undefined;
            try host.dspark.chainFull(a, mk, logits[s * n * V ..][0 .. n * V], V, asks[s].anchor, asks[s].params, hid[0 .. n * D], want[0..n], wconf[0..n]);
            for (0..n) |i| {
                rows += 1;
                if (@abs(outs[s].conf[i] - wconf[i]) > 1e-4) bad += 1;
                if (outs[s].drafts[i] == want[i]) continue;
                // a near-tie apart: the two picks' scores within float rounding of each other
                const prev = if (i == 0) asks[s].anchor else want[i - 1];
                const row = logits[(s * n + i) * V ..][0..V];
                const at = asks[s].params.pos0 + i;
                const sw = score(mk, row, prev, want[i], asks[s].params, at);
                const sg = score(mk, row, prev, outs[s].drafts[i], asks[s].params, at);
                if (@abs(sw - sg) <= 1e-4 * @max(1.0, @abs(sw))) near += 1 else bad += 1;
                break; // later drafts follow another token
            }
        }
    };
    std.debug.print("{s} dsv41 metal markov rank {d}: {d} GPU draft rows equal the host's whole-vocabulary chain, {d} near-ties apart, {d} wrong\n", .{ if (bad == 0) "PASS" else "FAIL", rank, rows - near, near, bad });
    try testing.expectEqual(@as(usize, 0), bad);
}

test "dsv41 metal markov: top-K single-TG GPU chain matches host candidateRows and filtered sampling" {
    const a = testing.allocator;
    var c = fixture.dsparkConfig();
    c.dspark_markov_rank = 256;
    const K: usize = 64;
    const ds = try fds.Ds.initWith(a, testing.io, c, limit, 83, 3, .{ .gpu_chain = true, .markov_topk = K, .candidates = K });
    defer ds.deinit();
    try testing.expect(ds.pass.mk != null);
    const n: usize = c.dspark_block;
    const V: usize = c.vocab;
    const D: usize = c.hidden;
    const mk = ds.pass.markov();
    const params = [_]host.dspark.Params{
        .{ .seed = 101, .pos0 = 301, .sampled = true, .temperature = 0.8, .top_k = 20, .top_p = 0.95 },
        .{ .seed = 202, .pos0 = 312, .sampled = true, .temperature = 0.8, .top_k = 0, .top_p = 0.95 },
        .{ .seed = 303, .pos0 = 323, .sampled = true, .temperature = 0.8, .top_k = 0, .top_p = 1.0, .min_p = 0.05 },
    };
    var asks: [3]pkg.dspark.Ask = undefined;
    var outs: [3]fds.Out = undefined;
    var props: [3]pkg.dspark.Proposal = undefined;
    const cand_got = try a.alloc(i32, 3 * n * K);
    defer a.free(cand_got);
    const base_got = try a.alloc(f32, 3 * n * K);
    defer a.free(base_got);
    for (0..3) |s| {
        const at: u64 = 300 + 11 * s;
        ds.pass.reset(@intCast(s));
        try ds.ingest(@intCast(s), at - 150, 150, 70 + s);
        asks[s] = fds.Ds.ask(@intCast(s), @intCast((23 * s + 7) % V), at, params[s]);
        outs[s] = try fds.Out.init(a, &c);
        props[s] = .{ .drafts = outs[s].drafts, .conf = outs[s].conf, .cand = cand_got[s * n * K ..][0 .. n * K], .base = base_got[s * n * K ..][0 .. n * K] };
    }
    defer for (outs) |o| o.deinit(a);
    try ds.pass.propose(&asks, &props);
    const logits = ds.pass.b.logitsOf(&c, 3 * n);
    const hf: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, ds.pass.b.bytes(ds.pass.b.hf, 2 * 3 * n * D)));
    const cand_want = try a.alloc(i32, 3 * n * K);
    defer a.free(cand_want);
    const base_want = try a.alloc(f32, 3 * n * K);
    defer a.free(base_want);
    try host.dspark.candidateRows(logits, V, K, cand_want, base_want);
    for (cand_want, cand_got) |w, g| try testing.expectEqual(w, g);
    for (base_want, base_got) |w, g| try testing.expectEqual(w, g);
    var bad: usize = 0;
    for (0..3) |s| {
        var hid: [16 * 256]f32 = undefined;
        for (hid[0 .. n * D], hf[s * n * D ..][0 .. n * D]) |*h, v| h.* = host.dspark.bf16(v);
        var want: [16]u32 = undefined;
        var wconf: [16]f32 = undefined;
        try host.dspark.chain(a, mk, cand_want[s * n * K ..][0 .. n * K], base_want[s * n * K ..][0 .. n * K], K, asks[s].anchor, asks[s].params, hid[0 .. n * D], want[0..n], wconf[0..n]);
        for (0..n) |i| {
            if (@abs(outs[s].conf[i] - wconf[i]) > 1e-4) bad += 1;
            if (outs[s].drafts[i] != want[i]) bad += 1;
        }
    }
    try testing.expectEqual(@as(usize, 0), bad);
}

test "dsv41 metal markov: a one-ask full-vocab chain selects candidates on the GPU only with trees on, == host" {
    const a = testing.allocator;
    var c = fixture.dsparkConfig();
    c.dspark_markov_rank = 256;
    const K: usize = 64;
    const n: usize = c.dspark_block;
    const V: usize = c.vocab;
    const keyed: host.dspark.Params = .{ .seed = 202, .pos0 = 301, .sampled = true, .temperature = 0.8 };
    for ([_]bool{ true, false }) |trees| {
        const ds = try fds.Ds.initWith(a, testing.io, c, limit, 87, 1, .{ .gpu_chain = true, .markov_topk = K, .trees = trees, .candidates = K });
        defer ds.deinit();
        try testing.expectEqual(@as(u32, if (trees) K else 0), ds.pass.mk.?.o.topk);
        for ([_]?host.dspark.Params{ null, keyed }, 0..) |params, round| {
            ds.pass.reset(0);
            try ds.ingest(0, 150, 150, 72 + round);
            const asks = [_]pkg.dspark.Ask{fds.Ds.ask(0, @intCast((13 + 29 * round) % V), 300, params)};
            const l = try ds.pass.prepare(&asks);
            try testing.expect(l.gpu and !l.use_topk);
            // only this pass's select can overwrite the poisoned GPU lists
            @memset(@constCast(ds.pass.mk.?.o.cand(n, K)), -7);
            var out = try fds.Out.init(a, &c);
            defer out.deinit(a);
            const cand = try a.alloc(i32, n * K);
            defer a.free(cand);
            const base = try a.alloc(f32, n * K);
            defer a.free(base);
            var props = [_]pkg.dspark.Proposal{.{ .drafts = out.drafts, .conf = out.conf, .cand = cand, .base = base }};
            try ds.pass.propose(&asks, &props);
            const want = try a.alloc(i32, n * K);
            defer a.free(want);
            const wbase = try a.alloc(f32, n * K);
            defer a.free(wbase);
            try host.dspark.candidateRows(ds.pass.b.logitsOf(&c, n), V, K, want, wbase);
            // trees off: no select ran (the lists stay poisoned) and the host's lists were the ones copied
            if (trees) {
                try testing.expectEqualSlices(i32, want, ds.pass.mk.?.o.cand(n, K));
            } else for (ds.pass.mk.?.o.cand(n, K)) |v| try testing.expectEqual(@as(i32, -7), v);
            try testing.expectEqualSlices(i32, want, cand);
            for (wbase, base) |w, g| try testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
        }
    }
}

test "dsv41 metal markov: radix top-K tie order matches host candidateRows across K=1/64/256 and full vocab" {
    const a = testing.allocator;
    const device = try mtl.Device.init();
    const queue = try device.queue();
    var p = try pkg.markov.Pipelines.load(device, 256);
    defer p.deinit();
    var o = try pkg.markov.Out.init(device);
    defer o.deinit();
    const rows: u32 = 4;
    for ([_]u32{ 4096, 129280 }) |V| {
        const lg = try device.buffer(@as(usize, rows) * V * 4, mtl.ResourceOptions.shared);
        defer lg.deinit();
        const logits = lg.slice(f32, @as(usize, rows) * V);
        var prng = std.Random.DefaultPrng.init(4191 +% V);
        const rnd = prng.random();
        // row 0: all equal with alternating +/-0.0
        for (logits[0..V], 0..) |*v, i| v.* = if (i % 2 == 0) 0.0 else -0.0;
        // row 1: dense integer ties across the whole vocabulary
        for (logits[V .. 2 * V]) |*v| v.* = @floatFromInt(rnd.intRangeAtMost(i32, -9, 9));
        // row 2: tie plateau straddling the K-th cutoff across all 16 slices, plus later higher peaks
        @memset(logits[2 * V .. 3 * V], -5.0);
        const step = @max(1, V / 512);
        var idx: usize = 3;
        while (idx < V) : (idx += step) logits[2 * V + idx] = 2.5;
        for (0..32) |j| logits[2 * V + V - 1 - j * 37] = 6.0;
        // row 3: -inf, negative ties, and +/-0.0 ties
        @memset(logits[3 * V .. 4 * V], -std.math.inf(f32));
        for (0..400) |j| logits[3 * V + (j * 251) % V] = if (j % 3 == 0) -0.0 else if (j % 3 == 1) 0.0 else -1.5;

        for ([_]u32{ 1, 64, 256 }) |K| {
            {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                pkg.markov.encodeTopKSelect(&p, e, &o, .{ .buf = lg }, V, rows, K);
                e.end();
                cb.commit();
                cb.wait();
            }
            const cand_want = try a.alloc(i32, @as(usize, rows) * K);
            defer a.free(cand_want);
            const base_want = try a.alloc(f32, @as(usize, rows) * K);
            defer a.free(base_want);
            try host.dspark.candidateRows(logits, V, K, cand_want, base_want);
            const cand_got = o.cand(rows, K);
            const base_got = o.base(rows, K);
            try testing.expectEqualSlices(i32, cand_want, cand_got);
            for (base_want, base_got) |w, g| try testing.expectEqual(w, g);
        }
    }
}

test "dsv41 metal markov: topk=0 and greedy/raced tree asks never select the top-K path" {
    const a = testing.allocator;
    var c = fixture.dsparkConfig();
    c.dspark_markov_rank = 256;
    const K: usize = 64;
    const filtered: host.dspark.Params = .{ .seed = 101, .pos0 = 301, .sampled = true, .temperature = 0.8, .top_k = 20, .top_p = 0.95 };
    const raced_p: host.dspark.Params = .{ .seed = 202, .pos0 = 301, .sampled = true, .temperature = 0.8, .top_k = 0, .top_p = 1.0 };
    const greedy_p: host.dspark.Params = .{ .pos0 = 301 };

    // markov_topk = 0: filtered stays off GPU, greedy/raced stay on full-vocab even with tree candidates
    const ds0 = try fds.Ds.initWith(a, testing.io, c, limit, 85, 2, .{ .gpu_chain = true, .markov_topk = 0, .candidates = K });
    defer ds0.deinit();
    try testing.expectEqual(@as(u32, 0), ds0.pass.mk.?.topk);
    try testing.expect(!ds0.pass.drawsOnGpu(filtered));
    try testing.expect(ds0.pass.drawsOnGpu(greedy_p));
    try testing.expect(ds0.pass.drawsOnGpu(raced_p));

    // markov_topk = 64: greedy/raced-only asks stay on full-vocab (use_topk = false) even when tree cands are requested
    const ds64 = try fds.Ds.initWith(a, testing.io, c, limit, 86, 2, .{ .gpu_chain = true, .markov_topk = K, .candidates = K });
    defer ds64.deinit();
    try testing.expect(!ds64.pass.needsTopK(greedy_p));
    try testing.expect(!ds64.pass.needsTopK(raced_p));
    try testing.expect(ds64.pass.needsTopK(filtered));
    ds64.pass.reset(0);
    try ds64.ingest(0, 150, 150, 71);
    const asks = [_]pkg.dspark.Ask{fds.Ds.ask(0, 7, 300, raced_p)};
    const l = try ds64.pass.prepare(&asks);
    try testing.expect(l.gpu);
    try testing.expect(!l.use_topk);
}
