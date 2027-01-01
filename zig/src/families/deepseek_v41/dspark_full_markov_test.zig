//! Deterministic host parity and regression tests for TF_DSV41_DRAFT_FULL_MARKOV (CUDA full-vocab DSpark Markov).

const std = @import("std");
const t = std.testing;
const dspark = @import("draft/dspark.zig");
const full_mk = @import("dspark_full_markov.zig");
const partition = @import("partition.zig");
const kops = @import("dsv41_kernels").ops;
const env = @import("sys").env;

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @intCast(bits >> 16);
}

fn fillDeterministicTables(rng: std.Random, w1: []u16, w2: []u16, conf: []f32, logits: []f32, hid: []f32) void {
    for (w1) |*v| v.* = f32ToBf16((rng.float(f32) - 0.5) * 0.6);
    for (w2) |*v| v.* = f32ToBf16((rng.float(f32) - 0.5) * 0.6);
    for (conf) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
    for (logits) |*v| v.* = (rng.float(f32) - 0.5) * 4.0;
    for (hid) |*v| v.* = (rng.float(f32) - 0.5) * 0.8;
}

/// Simulate rank-major gathered `[world][rows][max_shard]` buffer from ground-truth `[rows][vocab]` logits.
fn gatherSim(a: std.mem.Allocator, full_logits: []const f32, rows: usize, vocab: u32, world: usize) ![]f32 {
    const max_shard = try full_mk.maxShardLen(vocab, world);
    const V: usize = vocab;
    const out = try a.alloc(f32, world * rows * max_shard);
    @memset(out, 0.0);
    for (0..world) |w| {
        const sh = try partition.share(vocab, w, world);
        const lo: usize = sh.lo;
        const len: usize = sh.len;
        const local = try a.alloc(f32, rows * len);
        defer a.free(local);
        for (0..rows) |i| @memcpy(local[i * len ..][0..len], full_logits[i * V + lo ..][0..len]);
        full_mk.packLocalLogits(local, rows, len, max_shard, out[w * rows * max_shard ..][0 .. rows * max_shard]);
    }
    return out;
}

test "DSpark full Markov: rank-#80 base token promoted to #1 after Markov bias (top-64 drops, full-vocab picks)" {
    const a = t.allocator;
    const vocab: u32 = 256; // 2x 128-col shards for TP=2
    const V: usize = vocab;
    const rank: usize = 16;
    const block: usize = 3;
    const dim: usize = 8;
    const anchor: u32 = 5;
    // Target token sits in rank-1 shard at rank #80 by base logits alone (outside top-64 shortlist!).
    const target_tok: u32 = 173;

    const w1 = try a.alloc(u16, V * rank);
    defer a.free(w1);
    const w2 = try a.alloc(u16, V * rank);
    defer a.free(w2);
    const conf_w = try a.alloc(f32, dim + rank);
    defer a.free(conf_w);
    const logits = try a.alloc(f32, block * V);
    defer a.free(logits);
    const hid = try a.alloc(f32, block * dim);
    defer a.free(hid);

    @memset(w1, 0);
    @memset(w2, 0);
    @memset(conf_w, 0.125);
    @memset(hid, 0.5);

    // Row 0: place 79 decoys ahead of target_tok in each rank so target_tok ranks #80 inside rank 1.
    for (0..block) |row| {
        for (0..V) |id| logits[row * V + id] = -10.0;
    }
    for (0..79) |i| {
        logits[i] = 10.0 - @as(f32, @floatFromInt(i)) * 0.05;
        logits[128 + i] = 9.0 - @as(f32, @floatFromInt(i)) * 0.05;
    }
    // target_tok = 173 is at index 45 in rank 1; override it below the 79 decoys so it is rank #80 in rank 1!
    logits[128 + 79] = 5.0; // 79th decoy in rank 1 (replacing 173's slot)
    logits[target_tok] = 1.0; // strictly below all 79 decoys in rank 1 (and all 79 in rank 0)
    // Subsequent rows: clean winners so steps 1..2 are deterministic too.
    logits[1 * V + 42] = 6.0;
    logits[2 * V + 99] = 7.0;

    // Strong low-rank Markov transition from anchor -> target_tok: bias = 16 * (2.0 * 1.0) = +32.0 -> z = 33.0 (#1!).
    for (0..rank) |r| {
        w1[@as(usize, anchor) * rank + r] = f32ToBf16(2.0);
        w2[@as(usize, target_tok) * rank + r] = f32ToBf16(1.0);
    }

    const m: dspark.Markov = .{ .w1 = w1, .w2 = w2, .rank = rank, .conf = conf_w };
    const params: dspark.Params = .{ .sampled = false, .pos0 = 10 };

    // 1. Prove the legacy top-64-per-rank shortlist DROPS target_tok (both world=1 top-64 and world=2 top-64/rank).
    {
        const k: usize = 64;
        const ids_s = try a.alloc(i32, block * 2 * k);
        defer a.free(ids_s);
        const vals_s = try a.alloc(f32, block * 2 * k);
        defer a.free(vals_s);
        for (0..block) |row| {
            try dspark.candidates(a, logits[row * V ..][0..128], 0, ids_s[row * 2 * k ..][0..k], vals_s[row * 2 * k ..][0..k]);
            try dspark.candidates(a, logits[row * V + 128 ..][0..128], 128, ids_s[row * 2 * k + k ..][0..k], vals_s[row * 2 * k + k ..][0..k]);
        }
        var short_drafts: [block]u32 = undefined;
        var short_conf: [block]f32 = undefined;
        try dspark.chain(a, m, ids_s, vals_s, 2 * k, anchor, params, hid, &short_drafts, &short_conf);
        try t.expect(short_drafts[0] != target_tok);
    }

    // 2. Reference Metal/host rule: dspark.chainFull MUST select target_tok at step 0.
    var ref_drafts: [block]u32 = undefined;
    var ref_conf: [block]f32 = undefined;
    try dspark.chainFull(a, m, logits, V, anchor, params, hid, &ref_drafts, &ref_conf);
    try t.expectEqual(target_tok, ref_drafts[0]);

    // 3. CUDA full-vocab Markov (world=1, 2 sharded + partial reduction) matches chainFull bit-for-bit.
    for ([_]usize{ 1, 2 }) |world| {
        const gathered = try gatherSim(a, logits, block, vocab, world);
        defer a.free(gathered);
        var got_drafts: [block]u32 = undefined;
        var got_conf: [block]f32 = undefined;
        try full_mk.chainFullSharded(a, m, gathered, world, block, vocab, anchor, params, hid, &got_drafts, &got_conf);
        try t.expectEqualSlices(u32, &ref_drafts, &got_drafts);
        for (ref_conf, got_conf) |rc, gc| try t.expectEqual(@as(u32, @bitCast(rc)), @as(u32, @bitCast(gc)));

        // Also check the exact GPU-mirrored per-shard partial reduction for step 0.
        var pvals: [2]f32 = undefined;
        var pids: [2]i32 = undefined;
        for (0..world) |w| {
            const sh = try partition.share(vocab, w, world);
            const top = full_mk.localTop1Greedy(m, logits[sh.lo .. sh.lo + sh.len], sh.lo, anchor);
            pvals[w] = top.val;
            pids[w] = top.id;
        }
        const merged = full_mk.mergePartials(pvals[0..world], pids[0..world]);
        try t.expectEqual(@as(i32, @intCast(target_tok)), merged.id);
    }
}

test "DSpark full Markov: bit-exact parity vs chainFull and Metal tie-breaking across world=1,2,4 and sampling" {
    const a = t.allocator;
    // V = 640 = 5 * 128 exercises both uniform (world=1) and uneven 128-col splits (world=2, 4).
    const vocab: u32 = 640;
    const V: usize = vocab;
    const rank: usize = 32;
    const block: usize = 5;
    const dim: usize = 16;

    const w1 = try a.alloc(u16, V * rank);
    defer a.free(w1);
    const w2 = try a.alloc(u16, V * rank);
    defer a.free(w2);
    const conf_w = try a.alloc(f32, dim + rank);
    defer a.free(conf_w);
    const logits = try a.alloc(f32, block * V);
    defer a.free(logits);
    const hid = try a.alloc(f32, block * dim);
    defer a.free(hid);

    var prng = std.Random.DefaultPrng.init(0xD541_F011_CAFE_0001);
    fillDeterministicTables(prng.random(), w1, w2, conf_w, logits, hid);

    // Plant an exact cross-shard tie at row 0 (tokens 17 and 401): lower token id 17 must win.
    for (0..rank) |r| {
        w2[17 * rank + r] = f32ToBf16(0.5);
        w2[401 * rank + r] = f32ToBf16(0.5);
    }
    logits[17] = 50.0;
    logits[401] = 50.0;

    const m: dspark.Markov = .{ .w1 = w1, .w2 = w2, .rank = rank, .conf = conf_w };
    const cases = [_]dspark.Params{
        .{ .sampled = false, .pos0 = 100 },
        .{ .sampled = true, .seed = 0x1234_5678, .pos0 = 200, .temperature = 0.7, .top_k = 0, .top_p = 1.0, .min_p = 0.0 },
        .{ .sampled = true, .seed = 0x9ABC_DEF0, .pos0 = 300, .temperature = 0.85, .top_k = 16, .top_p = 0.9, .min_p = 0.05 },
    };

    for (cases) |params| {
        var ref_drafts: [block]u32 = undefined;
        var ref_conf: [block]f32 = undefined;
        try dspark.chainFull(a, m, logits, V, 11, params, hid, &ref_drafts, &ref_conf);
        if (!params.sampled) try t.expectEqual(@as(u32, 17), ref_drafts[0]);

        for ([_]usize{ 1, 2, 4 }) |world| {
            const gathered = try gatherSim(a, logits, block, vocab, world);
            defer a.free(gathered);
            var got_drafts: [block]u32 = undefined;
            var got_conf: [block]f32 = undefined;
            try full_mk.chainFullSharded(a, m, gathered, world, block, vocab, 11, params, hid, &got_drafts, &got_conf);
            try t.expectEqualSlices(u32, &ref_drafts, &got_drafts);
            for (ref_conf, got_conf) |rc, gc| try t.expectEqual(@as(u32, @bitCast(rc)), @as(u32, @bitCast(gc)));
        }
    }

    // Signed-zero equality and NaN total ordering match Metal markov.metal:tf_mk_better.
    try t.expect(full_mk.better(-0.0, 5, 0.0, 9));
    try t.expect(!full_mk.better(0.0, 9, -0.0, 5));
    try t.expect(full_mk.better(-std.math.inf(f32), 50, std.math.nan(f32), 0));
    try t.expect(!full_mk.better(std.math.nan(f32), 0, -std.math.inf(f32), 50));
    try t.expect(full_mk.better(-1.0, 4, -1.0, 4) == false);
    try t.expect(full_mk.better(0.0, 0, 100.0, full_mk.none_id));
}

test "DSpark full Markov: tree candidates, strict env default-off, and kernel launch bounds" {
    const a = t.allocator;
    // 1. Tree candidates helper matches dspark.candidates bit-for-bit.
    const logits = [_]f32{ 1.0, 5.0, 5.0, -2.0, 3.0, 0.0, 4.0, 4.0 };
    var ref_ids: [4]i32 = undefined;
    var ref_vals: [4]f32 = undefined;
    var got_ids: [4]i32 = undefined;
    var got_vals: [4]f32 = undefined;
    try dspark.candidates(a, &logits, 0, &ref_ids, &ref_vals);
    try full_mk.fillTreeCandidates(a, &logits, logits.len, 1, 4, &got_ids, &got_vals);
    try t.expectEqualSlices(i32, &ref_ids, &got_ids);
    try t.expectEqualSlices(f32, &ref_vals, &got_vals);

    // 2. Strict default-off env reader (TF_DSV41_DRAFT_FULL_MARKOV).
    _ = env.unsetenv("TF_DSV41_DRAFT_FULL_MARKOV");
    defer _ = env.unsetenv("TF_DSV41_DRAFT_FULL_MARKOV");
    try t.expectEqual(false, try full_mk.fromEnv());
    _ = env.setenv("TF_DSV41_DRAFT_FULL_MARKOV", "0", 1);
    try t.expectEqual(false, try full_mk.fromEnv());
    _ = env.setenv("TF_DSV41_DRAFT_FULL_MARKOV", "1", 1);
    try t.expectEqual(true, try full_mk.fromEnv());
    for ([_][:0]const u8{ "", " ", "\t", "true", "2", "on" }) |bad| {
        _ = env.setenv("TF_DSV41_DRAFT_FULL_MARKOV", bad, 1);
        try t.expectError(error.BadDraftFullMarkov, full_mk.fromEnv());
    }

    // 3. Kernel launcher refuses missing kernel and zero dimensions cleanly without device access.
    var fns: kops.Functions = undefined;
    fns.ds_markov_full = null;
    const ops: kops.Ops = .{ .f = &fns, .s = undefined };
    try t.expectError(error.Unsupported, ops.dsMarkovTop1Part(1, 2, 3, 0, 128, 0, 64, 256, 4, 5));
    fns.ds_markov_full = .{ .d = undefined, .handle = @ptrFromInt(1) };
    try t.expectError(error.Shape, ops.dsMarkovTop1Part(1, 2, 3, 0, 0, 0, 64, 256, 4, 5));
    try t.expectError(error.Shape, ops.dsMarkovTop1Part(1, 2, 3, 0, 128, 0, 0, 256, 4, 5));
    try t.expectError(error.Shape, ops.dsMarkovTop1Part(1, 2, 3, 0, 128, 0, 64, 0, 4, 5));
}
