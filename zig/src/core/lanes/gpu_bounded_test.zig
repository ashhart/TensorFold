//! Exhaustive differential exactness (>= 1M draws in Release), non-vacuous planted controls, and 202k parity tests.
const std = @import("std");
const builtin = @import("builtin");
const full = @import("gpu_full.zig");
const rule = @import("gpu_rule.zig");
const bounded = @import("gpu_bounded.zig");
const ref_full = @import("gpu_draw_full_reference_test.zig");
const grammar = @import("grammar.zig");
const sampling = @import("sampling.zig");
const Sampling = sampling.Sampling;
const Penalties = sampling.Penalties;
const repetition = @import("repetition.zig");

const t = std.testing;
const a = t.allocator;
const inf = std.math.inf(f32);
const nan = std.math.nan(f32);

/// Frozen reference for gpu_rule.sample using full sort, independent of gpu_bounded.
fn refRuleSample(logits: []const f32, s: Sampling, position: u32, ids: ?[]const u32) !u32 {
    const r = rule.rule(s);
    const kc = r.top_k;
    const cap: usize = if (kc == 0 or kc > rule.candidates) rule.candidates else kc;
    const all = try a.alloc(rule.Cand, logits.len);
    defer a.free(all);
    var m = -inf;
    for (all, logits, 0..) |*c, l, i| {
        c.* = .{ .v = l * r.inv_t, .i = @intCast(i) };
        m = @max(m, c.v);
    }
    var lanes: [1024]f32 = @splat(0.0);
    for (all, 0..) |c, i| lanes[i % 1024] += @exp(c.v - m);
    const z = rule.lanesSum(&lanes);
    std.mem.sort(rule.Cand, all, {}, rule.better);
    const n: usize = @min(@min(all.len, rule.candidates), cap);
    var norm = z;
    if (kc != 0) {
        norm = 0.0;
        for (all[0..n]) |c| norm += @exp(c.v - m);
    }
    var keep: usize = n;
    if (r.top_p > 0.0 and r.top_p < 1.0) {
        var cum: f32 = 0.0;
        for (all[0..n], 0..) |c, j| {
            cum += @exp(c.v - m) / norm;
            if (cum >= r.top_p) {
                keep = j + 1;
                break;
            }
        }
    }
    if (r.min_log > -inf) {
        const floor = m + r.min_log;
        var j: usize = 0;
        while (j < keep and all[j].v >= floor) j += 1;
        keep = j;
    }
    var best: usize = 0;
    var best_score = -inf;
    for (all[0..keep], 0..) |c, idx| {
        const id = if (ids) |map| map[c.i] else c.i;
        const score = c.v - @log(-@log(rule.uniform24(s.seed, position, id)));
        if (idx == 0 or score > best_score) {
            best = idx;
            best_score = score;
        }
    }
    const pick = all[best].i;
    return if (ids) |map| map[pick] else pick;
}

/// Exact Gumbel score for a chosen token, verifying identical logprob/score state between paths.
fn gumbelScore(logits: []const f32, s: Sampling, position: u32, tok: u32, ids: ?[]const u32) f32 {
    const r = rule.rule(s);
    const col: usize = if (ids) |map| std.mem.indexOfScalar(u32, map, tok).? else tok;
    const v = logits[col] * r.inv_t;
    return v - @log(-@log(full.raceUniform(s.seed, position, tok)));
}

const RowKind = enum {
    gaussian,
    ties,
    equal,
    signed_zero,
    neg_inf_mix,
    pos_inf_mix,
    nan_mix,
    extremes,
    ramp_up,
    ramp_down,
    all_neg_inf,
    plateaus,
    subnormal_zero,
    peaked_tail,
};

fn fillRow(row: []f32, kind: RowKind, rng: std.Random) void {
    const n: f32 = @floatFromInt(row.len);
    for (row, 0..) |*x, i| {
        const g: f32 = @floatCast(rng.floatNorm(f64) * 3.0);
        const at: f32 = @floatFromInt(i);
        x.* = switch (kind) {
            .gaussian => g,
            .ties => @round(g) * 0.5,
            .equal => 1.25,
            .signed_zero => if (i % 2 == 0) -0.0 else 0.0,
            .neg_inf_mix => if (rng.uintLessThan(u8, 3) == 0) -inf else g,
            .pos_inf_mix => if (rng.uintLessThan(u8, 25) == 0) inf else g,
            .nan_mix => if (rng.uintLessThan(u8, 20) == 0) (if (rng.boolean()) nan else -nan) else g,
            .extremes => switch (rng.uintLessThan(u8, 6)) {
                0 => 1e30,
                1 => -1e30,
                2 => 1e-30,
                3 => 1e-42,
                4 => -1e-42,
                else => g,
            },
            .ramp_up => at / n * 20.0 - 10.0,
            .ramp_down => (n - at) / n * 20.0 - 10.0,
            .all_neg_inf => -inf,
            .plateaus => -@floor(at / 5.0) * 0.001,
            .subnormal_zero => switch (rng.uintLessThan(u8, 4)) {
                0 => -0.0,
                1 => 0.0,
                2 => -@as(f32, @bitCast(@as(u32, 1))),
                else => @bitCast(@as(u32, 1)),
            },
            .peaked_tail => if (i + 3 >= row.len) 15.0 - @as(f32, @floatFromInt(row.len - 1 - i)) * 0.3 else -12.0 + g * 0.5,
        };
    }
}

fn applyPenalties(logits: []f32, history: []const u32, p: Penalties) !void {
    if (p.repetitionActive()) try repetition.apply(a, logits, p.repetition, history);
    if (!p.active()) return;
    for (logits, 0..) |*l, id| {
        var count: u32 = 0;
        for (history) |tok| count += @intFromBool(tok == id);
        if (count > 0) l.* -= p.of(count);
    }
}

/// Reference sampleGreedyHost matching pre-PR gpu_full semantics (copyMasked + ref_full.sample).
fn refSampleGreedyHost(logits: []const f32, s: Sampling, position: u32, mask: []const u32) !u32 {
    const tmp = try a.alloc(f32, logits.len);
    defer a.free(tmp);
    for (logits, tmp, 0..) |l, *dst, id| dst.* = if (mask.len > 0 and !grammar.allows(mask, id)) -inf else l;
    return ref_full.sample(a, tmp, s, position, null);
}

test "gpu draw: bounded differential draws match frozen gpu_full and gpu_rule with 0 mismatches" {
    var prng = std.Random.DefaultPrng.init(0xB00D_ED01);
    const rng = prng.random();
    const lens: []const usize = if (builtin.mode == .debug)
        &.{ 1, 2, 16, 17, 64, 65, 129 }
    else
        &.{ 1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257 };
    const temps: []const f64 = if (builtin.mode == .debug)
        &.{ 1e-9, 0.6, 1.0, 1e4 }
    else
        &.{ 1e-9, 0.05, 0.6, 1.0, 2.5, 1e4 };
    const cfgs = [_]struct { k: u32, p: f64, mp: f64 }{
        .{ .k = 0, .p = 1.0, .mp = 0.0 },
        .{ .k = 0, .p = 1.0, .mp = 0.02 },
        .{ .k = 0, .p = 1.0, .mp = 0.5 },
        .{ .k = 0, .p = 1.0, .mp = 1.0 },
        .{ .k = 0, .p = 1.0, .mp = 1.5 },
        .{ .k = 0, .p = 0.0, .mp = 0.02 },
        .{ .k = 1, .p = 1.0, .mp = 0.0 },
        .{ .k = 1, .p = 0.95, .mp = 0.02 },
        .{ .k = 16, .p = 0.95, .mp = 0.02 },
        .{ .k = 16, .p = 0.5, .mp = 0.5 },
        .{ .k = 64, .p = 0.95, .mp = 0.02 },
        .{ .k = 64, .p = 0.99999994, .mp = 0.0 },
        .{ .k = 64, .p = 1.0, .mp = 0.02 },
        .{ .k = 100, .p = 0.95, .mp = 0.02 },
        .{ .k = 128, .p = 0.9, .mp = 0.05 },
        .{ .k = 129, .p = 0.95, .mp = 0.02 },
    };

    var row_buf: [257]f32 = undefined;
    var map_buf: [257]u32 = undefined;
    var total_draws: usize = 0;

    for (std.enums.values(RowKind), 0..) |kind, ki| {
        for (lens, 0..) |len, li| {
            const row = row_buf[0..len];
            const map = map_buf[0..len];
            fillRow(row, kind, rng);
            for (map, 0..) |*x, i| x.* = @intCast((i * 7919 + 13) % @max(len, 1));
            const argmax_tok = full.greedy(row);
            for (temps, 0..) |temp, ti| {
                for (cfgs, 0..) |cfg, ci| {
                    const s: Sampling = .{
                        .seed = @as(u64, ki * 10007 + li * 313 + ti * 17 + ci),
                        .temperature = temp,
                        .top_k = cfg.k,
                        .top_p = cfg.p,
                        .min_p = cfg.mp,
                    };
                    const want_plan = try ref_full.plan(a, row, s);
                    const ids: ?[]const u32 = if ((ki + li + ci) % 5 == 0) map else null;
                    const hint: ?u32 = switch ((ki + ci) % 4) {
                        0 => argmax_tok,
                        1 => null,
                        2 => 0,
                        else => @intCast(len + 3),
                    };
                    const pos_reps: usize = if (builtin.mode == .debug) 2 else if (len <= 65) 64 else 16;
                    for (0..pos_reps) |pr| {
                        const pos: u32 = if (pr == 0) 66903620 else @intCast(pr * 97 + ki * 7 + ci);
                        const want = ref_full.race(row, want_plan, s.seed, pos, ids);
                        const got = if (bounded.sample(row, s, pos, ids, hint)) |tok| tok else try full.sample(a, row, s, pos, ids);
                        try t.expectEqual(want, got);
                        total_draws += 1;
                    }
                    const pos0: u32 = @intCast(ki * 37 + li * 11 + ci);
                    try t.expectEqual(ref_full.race(row, want_plan, s.seed, pos0, ids), try full.sample(a, row, s, pos0, ids));
                    total_draws += 1;
                    if (cfg.k != 0 and cfg.k <= bounded.max_k) {
                        const want_rule = try rule.sample(a, row, s, pos0, ids);
                        try t.expectEqual(try refRuleSample(row, s, pos0, ids), want_rule);
                        const got_rule = if (bounded.sampleRule(row, s, pos0, ids)) |tok| tok else want_rule;
                        try t.expectEqual(want_rule, got_rule);
                        try t.expectEqual(want_rule, try full.draw(a, row, s, pos0, ids));
                        total_draws += 1;
                    }
                }
            }
        }
    }
    const min_draws: usize = if (builtin.mode == .debug) 20_000 else 1_000_000;
    try t.expect(total_draws >= min_draws);
}

test "gpu draw: bounded grammar masks, penalties, BF16 host draws, and scratch preservation" {
    var prng = std.Random.DefaultPrng.init(0x5A11_7E57);
    const rng = prng.random();
    const len: usize = 1025;
    const words = (len + 31) / 32;
    const logits = try a.alloc(f32, len);
    defer a.free(logits);
    const penalized = try a.alloc(f32, len);
    defer a.free(penalized);
    const bf16 = try a.alloc(u16, len);
    defer a.free(bf16);
    const scratch = try a.alloc(f32, len);
    defer a.free(scratch);
    const mask = try a.alloc(u32, words);
    defer a.free(mask);

    const history = [_]u32{ 0, 1, 2, 2, 7, 15, 64, 512, 1024 };
    const pen_cases = [_]Penalties{
        .{},
        .{ .presence = 0.8, .frequency = 0.3, .repetition = 1.15 },
        .{ .presence = -0.5, .frequency = 0.0, .repetition = 0.9 },
    };
    const samp_cases = [_]Sampling{
        .{ .seed = 101, .temperature = 0.6, .top_k = 64, .top_p = 0.95, .min_p = 0.02 },
        .{ .seed = 202, .temperature = 0.6, .top_k = 0, .top_p = 1.0, .min_p = 0.02 },
        .{ .seed = 303, .temperature = 0.8, .top_k = 16, .top_p = 0.5, .min_p = 0.1 },
        .{ .seed = 404, .temperature = 1.0, .top_k = 100, .top_p = 0.9, .min_p = 0.0 },
    };

    for (pen_cases, 0..) |pen, pi| {
        fillRow(logits, if (pi == 0) .gaussian else .ties, rng);
        @memcpy(penalized, logits);
        try applyPenalties(penalized, &history, pen);
        for (penalized, bf16) |v, *w| w.* = @truncate(@as(u32, @bitCast(v)) >> 16);

        for (samp_cases, 0..) |s, si| {
            const pos: u64 = @intCast(17 + pi * 13 + si);
            const argmax_tok = full.greedy(penalized);
            @memset(scratch, -999.0);
            const want_unmasked = try refSampleGreedyHost(penalized, s, @intCast(pos), &.{});
            const got_sg = try full.sampleGreedyHost(f32, a, penalized, scratch, s, argmax_tok, pos, &.{});
            try t.expectEqual(want_unmasked, got_sg);
            try t.expectEqual(@as(u32, @bitCast(gumbelScore(penalized, s, @intCast(pos), want_unmasked, null))), @as(u32, @bitCast(gumbelScore(penalized, s, @intCast(pos), got_sg, null))));
            for (scratch) |v| try t.expectEqual(@as(f32, -999.0), v);

            const got_sh = try full.sampleHost(f32, a, penalized, scratch, s, pos, &.{});
            try t.expectEqual(want_unmasked, got_sh);
            for (scratch) |v| try t.expectEqual(@as(f32, -999.0), v);

            const want_draw = if (full.fullVocabulary(s)) want_unmasked else try refRuleSample(penalized, s, @intCast(pos), null);
            const got_dh = try full.drawHost(f32, a, penalized, scratch, s, pos, &.{});
            try t.expectEqual(want_draw, got_dh);
            for (scratch) |v| try t.expectEqual(@as(f32, -999.0), v);

            for (mask, 0..) |*m, wi| m.* = if ((wi + si) % 3 == 0) 0 else rng.int(u32);
            mask[0] |= 1;
            const want_masked = try refSampleGreedyHost(penalized, s, @intCast(pos), mask);
            try t.expectEqual(want_masked, try full.sampleGreedyHost(f32, a, penalized, scratch, s, argmax_tok, pos, mask));
            try t.expectEqual(want_masked, try full.sampleHost(f32, a, penalized, scratch, s, pos, mask));

            const bf16_f32 = try a.alloc(f32, len);
            defer a.free(bf16_f32);
            for (bf16, bf16_f32) |w, *dst| dst.* = @bitCast(@as(u32, w) << 16);
            const want_bf16 = try refSampleGreedyHost(bf16_f32, s, @intCast(pos), mask);
            try t.expectEqual(want_bf16, try full.sampleGreedyHost(u16, a, bf16, scratch, s, null, pos, mask));
        }
    }
}

test "gpu draw: bounded planted defects (min_p in norm, lane sum order, tie order) are non-vacuous" {
    // 1. min_p applied to nucleus normalizer flips cutoff: top-6 with min_p=0.5, top_p=0.60.
    const row1 = [_]f32{ 0.0, -0.5, -1.0, -1.0, -1.0, -1.0 };
    const s1: Sampling = .{ .seed = 11, .temperature = 1.0, .top_k = 6, .top_p = 0.60, .min_p = 0.5 };
    const p1 = try ref_full.plan(a, &row1, s1);
    try t.expect(p1.cut.id >= 2);
    var wrong_norm: f32 = 0.0;
    for (row1[0..2]) |v| wrong_norm += @exp(v);
    try t.expect(@exp(@as(f32, 0.0)) / wrong_norm >= 0.60);
    var saw_tok1 = false;
    for (0..64) |pos| {
        const want = ref_full.race(&row1, p1, s1.seed, @intCast(pos), null);
        try t.expectEqual(want, bounded.sample(&row1, s1, @intCast(pos), null, 0).?);
        if (want == 1) saw_tok1 = true;
    }
    try t.expect(saw_tok1);

    // 2. Non-vacuous 1-ULP lane-order check: lane 0 holds (0, 1024, 2048), lane 1 holds (1).
    var row2: [2050]f32 = @splat(-100.0);
    row2[0] = -16.75;
    row2[1024] = -16.75;
    row2[2048] = 0.0;
    row2[1] = -1.0;
    const entries = [_]bounded.Entry{
        .{ .key = rule.key(0.0), .v = 0.0, .i = 2048 },
        .{ .key = rule.key(-1.0), .v = -1.0, .i = 1 },
        .{ .key = rule.key(-16.75), .v = -16.75, .i = 0 },
        .{ .key = rule.key(-16.75), .v = -16.75, .i = 1024 },
    };
    const got_norm = bounded.boundedLanesNorm(&entries, 0.0);
    var ref_lanes: [1024]f32 = @splat(0.0);
    ref_lanes[0] += @exp(@as(f32, -16.75));
    ref_lanes[1] += @exp(@as(f32, -1.0));
    ref_lanes[0] += @exp(@as(f32, -16.75));
    ref_lanes[0] += @exp(@as(f32, 0.0));
    const ref_norm = rule.lanesSum(&ref_lanes);
    try t.expectEqual(@as(u32, @bitCast(ref_norm)), @as(u32, @bitCast(got_norm)));

    // Planted wrong order (descending value: 2048, 1, 0, 1024) drops both exp(-16.75) < 0.5 ULP below 1.0.
    var wrong_desc_norm: f32 = 0.0;
    for (entries) |e| wrong_desc_norm += @exp(e.v);
    try t.expect(@as(u32, @bitCast(ref_norm)) != @as(u32, @bitCast(wrong_desc_norm)));
    const razor_top_p: f32 = @exp(@as(f32, 0.0)) / wrong_desc_norm;
    try t.expect(@exp(@as(f32, 0.0)) / ref_norm < razor_top_p);
    try t.expect(@exp(@as(f32, 0.0)) / wrong_desc_norm >= razor_top_p);

    const s2: Sampling = .{ .seed = 77, .temperature = 1.0, .top_k = 4, .top_p = @as(f64, razor_top_p), .min_p = 0.0 };
    const p2 = try ref_full.plan(a, &row2, s2);
    try t.expectEqual(@as(u32, 1), p2.cut.id);
    var saw_lane1 = false;
    for (0..64) |pos| {
        const want = ref_full.race(&row2, p2, s2.seed, @intCast(pos), null);
        try t.expectEqual(want, bounded.sample(&row2, s2, @intCast(pos), null, 2048).?);
        if (want == 1) saw_lane1 = true;
    }
    try t.expect(saw_lane1);

    // 3. Exact tie-breaking keeps the lower id when top_k=1 even if hint points to the higher id.
    var row3: [64]f32 = @splat(-5.0);
    row3[5] = 3.0;
    row3[50] = 3.0;
    const s3: Sampling = .{ .seed = 9, .temperature = 0.6, .top_k = 1, .top_p = 1.0, .min_p = 0.0 };
    try t.expectEqual(@as(u32, 5), try ref_full.sample(a, &row3, s3, 0, null));
    try t.expectEqual(@as(u32, 5), bounded.sample(&row3, s3, 0, null, 50).?);
}

test "gpu draw: bounded full vocab 202,048 deterministic parity across production and CLI configs" {
    const vocab: usize = 202048;
    const row = try a.alloc(f32, vocab);
    defer a.free(row);
    const scratch = try a.alloc(f32, vocab);
    defer a.free(scratch);

    var prng = std.Random.DefaultPrng.init(202048);
    const rng = prng.random();
    for (row) |*v| v.* = @floatCast(rng.floatNorm(f64) * 3.0);
    row[42] = 18.5;
    row[1066] = 17.9;
    row[99123] = 17.4;
    row[150000] = 16.8;
    row[202047] = 16.2;
    const argmax_tok = full.greedy(row);
    try t.expectEqual(@as(u32, 42), argmax_tok);

    const configs = [_]Sampling{
        .{ .seed = 42, .temperature = 0.6, .top_k = 64, .top_p = 0.95, .min_p = 0.02 },
        .{ .seed = 42, .temperature = 0.6, .top_k = 0, .top_p = 1.0, .min_p = 0.02 },
        .{ .seed = 42, .temperature = 0.6, .top_k = 0, .top_p = 1.0, .min_p = 0.0 },
        .{ .seed = 42, .temperature = 0.6, .top_k = 100, .top_p = 0.95, .min_p = 0.02 },
    };

    for (configs) |s| {
        const ref_plan = try full.plan(a, row, s);
        @memset(scratch, -777.0);
        for (0..16) |pos| {
            const p: u32 = @intCast(pos);
            const want = full.race(row, ref_plan, s.seed, p, null);
            const got = try full.sampleGreedyHost(f32, a, row, scratch, s, argmax_tok, p, &.{});
            try t.expectEqual(want, got);
            const got_no_hint = try full.sampleGreedyHost(f32, a, row, scratch, s, null, p, &.{});
            try t.expectEqual(want, got_no_hint);
        }
        try t.expectEqual(@as(f32, -777.0), scratch[0]);
        try t.expectEqual(@as(f32, -777.0), scratch[vocab - 1]);
    }
}
