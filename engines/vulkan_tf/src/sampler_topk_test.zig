const std = @import("std");
const topk = @import("sampler_topk.zig");
const sampler = @import("sampler.zig");
const reference = @import("sampler_fullsort_test_ref.zig");
const expect = std.testing.expect;
const eq = std.testing.expectEqual;
const a = std.testing.allocator;

fn legacyLess(_: void, lhs: topk.Cand, rhs: topk.Cand) bool {
    if (lhs.prob != rhs.prob) return lhs.prob > rhs.prob;
    return lhs.id < rhs.id;
}

fn compareCands(want: anytype, got: anytype) !void {
    try eq(want.len, got.len);
    for (want, got) |w, g| {
        try eq(w.id, g.id);
        try eq(@as(u32, @bitCast(w.prob)), @as(u32, @bitCast(g.prob)));
    }
}

fn next(state: *u64) u64 {
    state.* = state.* *% 6364136223846793005 +% 1442695040888963407;
    return state.*;
}

test "top-k: every small size and heap boundary matches the full-sort prefix bits" {
    var state: u64 = 42;
    for (0..130) |n| {
        const input = try a.alloc(topk.Cand, n);
        defer a.free(input);
        for (0..4) |mode| {
            for (input, 0..) |*c, i| {
                const value: f32 = switch (mode) {
                    0 => @floatFromInt(next(&state) % 13),
                    1 => @floatFromInt(i),
                    2 => @floatFromInt(n - i),
                    else => if (i % 2 == 0) -0.0 else 0.0,
                };
                c.* = .{ .id = @intCast(n - i), .prob = value };
            }
            for ([_]u32{ 0, 1, 2, 3, 4, @intCast(n / 4), @intCast(n / 4 + 1), @intCast(n), @intCast(n + 1), 0xFFFFFFFF }) |k| {
                const want = try a.dupe(topk.Cand, input);
                defer a.free(want);
                const got = try a.dupe(topk.Cand, input);
                defer a.free(got);
                std.mem.sort(topk.Cand, want, {}, legacyLess);
                const keep = topk.sort(got, k);
                try eq(if (k == 0) n else @min(n, k), keep);
                try compareCands(want[0..keep], got[0..keep]);
            }
        }
    }
}

test "top-k: non-finite probabilities retain the reference sorting behavior" {
    const bad = [_]f32{ std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32) };
    for (bad) |value| for ([_]usize{ 0, 8, 31 }) |index| {
        var input: [32]topk.Cand = undefined;
        for (&input, 0..) |*c, i| c.* = .{ .id = @intCast(i), .prob = @floatFromInt(i % 5) };
        input[index].prob = value;
        var want = input;
        std.mem.sort(topk.Cand, &want, {}, legacyLess);
        for ([_]u32{ 0, 1, 2, 8, 9, 31, 32, 33 }) |k| {
            var got = input;
            const keep = topk.sort(&got, k);
            try compareCands(want[0..keep], got[0..keep]);
        }
    };
}

const Counter = struct {
    comparisons: usize = 0,
    fn less(self: *@This(), lhs: topk.Cand, rhs: topk.Cand) bool {
        self.comparisons += 1;
        return legacyLess({}, lhs, rhs);
    }
};

test "top-k: small retained sets use fewer comparisons than full sorting" {
    const input = try a.alloc(topk.Cand, 32768);
    defer a.free(input);
    var state: u64 = 2026;
    for (input, 0..) |*c, i| c.* = .{ .id = @intCast(i), .prob = @floatFromInt(next(&state) >> 40) };
    const want = try a.dupe(topk.Cand, input);
    defer a.free(want);
    var full = Counter{};
    std.mem.sort(topk.Cand, want, &full, Counter.less);
    for ([_]u32{ 1, 16, 64 }) |k| {
        const got = try a.dupe(topk.Cand, input);
        defer a.free(got);
        var bounded = Counter{};
        const keep = topk.sortContext(got, k, &bounded, Counter.less);
        try compareCands(want[0..keep], got[0..keep]);
        std.debug.print("top-k comparisons: n={d} k={d} bounded={d} full={d}\n", .{ input.len, k, bounded.comparisons, full.comparisons });
        try expect(bounded.comparisons * 3 < full.comparisons);
    }
}

const Logit = f32;

fn fromF32(value: f32) Logit {
    return value;
}

fn toF32(value: Logit) f32 {
    return value;
}

fn fill(logits: []Logit, seed: u64) struct { id: u32, max: f32 } {
    var state = seed;
    var best: f32 = -std.math.inf(f32);
    var id: u32 = 0;
    for (logits, 0..) |*v, i| {
        const x = @as(f32, @floatFromInt(next(&state) % 64)) / 8.0 - 4.0;
        v.* = fromF32(x);
        if (toF32(v.*) > best) {
            best = toF32(v.*);
            id = @intCast(i);
        }
    }
    return .{ .id = id, .max = best };
}

const ParamCase = struct { temp: f32 = 0.8, min_p: f32 = 0, top_p: f32 = 1 };
const cases = [_]ParamCase{
    .{},                                                         .{ .temp = 0 },                .{ .temp = 1e-7 },              .{ .temp = 0.3, .min_p = 0.01, .top_p = 0.95 },
    .{ .temp = 3, .min_p = 0.5, .top_p = 0.5 },                  .{ .min_p = 2 },               .{ .temp = std.math.nan(f32) }, .{ .temp = std.math.inf(f32) },
    .{ .min_p = std.math.nan(f32), .top_p = std.math.nan(f32) }, .{ .min_p = -1, .top_p = -1 },
};

fn paramsFor(comptime T: type, c: ParamCase, k: u32, penalties: bool) T {
    return .{ .temperature = c.temp, .top_k = k, .top_p = c.top_p, .min_p = c.min_p, .repetition_penalty = if (penalties) 1.25 else 1, .frequency_penalty = if (penalties) 0.125 else 0, .presence_penalty = if (penalties) -0.25 else 0 };
}

test "top-k: normalized probability bits, draws and RNG states match receiving base" {
    for ([_]usize{ 0, 1, 2, 7, 8, 31, 32, 33, 64, 65, 257, 4096 }) |n| {
        const logits = try a.alloc(Logit, n);
        defer a.free(logits);
        const peak = fill(logits, 89 + n);
        if (n > 8) {
            logits[1] = fromF32(std.math.nan(f32));
            logits[2] = fromF32(std.math.inf(f32));
            logits[3] = fromF32(-std.math.inf(f32));
        }
        const unchanged = try a.dupe(Logit, logits);
        defer a.free(unchanged);
        for (cases) |c| for ([_]u32{ 0, 1, 2, 8, 40, 0xFFFFFFFF }) |k| {
            const p = paramsFor(sampler.SamplingParams, c, k, false);
            const rp = paramsFor(reference.SamplingParams, c, k, false);
            var got = try sampler.SparseDist.build(a, logits, peak.id, peak.max, p);
            defer got.deinit(a);
            var want = try reference.SparseDist.build(a, logits, peak.id, peak.max, rp);
            defer want.deinit(a);
            try compareCands(want.cands.items, got.cands.items);
            for (0..8) |seed| {
                var rng = sampler.Rng.init(seed);
                var ref_rng = reference.Rng.init(seed);
                try eq(want.sample(&ref_rng), got.sample(&rng));
                try eq(ref_rng.state, rng.state);
            }
        };
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(unchanged), std.mem.sliceAsBytes(logits));
    }
}

test "top-k: penalty and unpenalized entry points preserve tokens and RNG state" {
    for ([_]usize{ 0, 1, 8, 65, 257, 2048 }) |n| {
        const logits = try a.alloc(Logit, n);
        defer a.free(logits);
        const peak = fill(logits, 123 + n);
        var seen = std.AutoHashMap(u32, u32).init(a);
        defer seen.deinit();
        try seen.put(0, 0);
        if (n > 1) try seen.put(1, 3);
        if (n > 64) try seen.put(64, 7);
        try seen.put(peak.id, 2);
        try seen.put(0xFFFFFFFF, 5);
        for (cases) |c| for ([_]u32{ 0, 1, 2, 8, 40, 0xFFFFFFFF }) |k| {
            const p = paramsFor(sampler.SamplingParams, c, k, true);
            const rp = paramsFor(reference.SamplingParams, c, k, true);
            for ([_]?*const std.AutoHashMap(u32, u32){ null, &seen }) |counts| {
                for (0..8) |seed| {
                    var rng = sampler.Rng.init(seed);
                    var ref_rng = reference.Rng.init(seed);
                    const want = try reference.sampleLogitsWithPenalties(a, logits, peak.id, peak.max, rp, &ref_rng, counts);
                    const got = try sampler.sampleLogitsWithPenalties(a, logits, peak.id, peak.max, p, &rng, counts);
                    try eq(want, got);
                    try eq(ref_rng.state, rng.state);
                }
            }
        };
    }
}

test "top-k: speculative residual draws remain exact" {
    var target_logits: [1024]Logit = undefined;
    var draft_logits: [1024]Logit = undefined;
    const t = fill(&target_logits, 2026);
    const d = fill(&draft_logits, 2027);
    for ([_]u32{ 1, 8, 40 }) |k| {
        const p = sampler.SamplingParams{ .temperature = 0.8, .top_k = k, .top_p = 0.95 };
        const rp = reference.SamplingParams{ .temperature = 0.8, .top_k = k, .top_p = 0.95 };
        var target = try sampler.SparseDist.build(a, &target_logits, t.id, t.max, p);
        defer target.deinit(a);
        var draft = try sampler.SparseDist.build(a, &draft_logits, d.id, d.max, p);
        defer draft.deinit(a);
        var rt = try reference.SparseDist.build(a, &target_logits, t.id, t.max, rp);
        defer rt.deinit(a);
        var rd = try reference.SparseDist.build(a, &draft_logits, d.id, d.max, rp);
        defer rd.deinit(a);
        for (0..256) |seed| {
            var rng = sampler.Rng.init(seed);
            var ref_rng = reference.Rng.init(seed);
            try eq(reference.sampleResidual(&rt, &rd, &ref_rng), sampler.sampleResidual(&target, &draft, &rng));
            try eq(ref_rng.state, rng.state);
        }
    }
}

fn allocationScenario(alloc: std.mem.Allocator) !void {
    var logits: [1024]Logit = undefined;
    const peak = fill(&logits, 77);
    const p = sampler.SamplingParams{ .temperature = 0.8, .top_k = 16, .presence_penalty = 0.5 };
    var dist = try sampler.SparseDist.build(alloc, &logits, peak.id, peak.max, p);
    defer dist.deinit(alloc);
    var seen = std.AutoHashMap(u32, u32).init(alloc);
    defer seen.deinit();
    try seen.put(peak.id, 2);
    var rng = sampler.Rng.init(3);
    _ = try sampler.sampleLogitsWithPenalties(alloc, &logits, peak.id, peak.max, p, &rng, &seen);
}

test "top-k: every sampler allocation failure releases owned memory" {
    try std.testing.checkAllAllocationFailures(a, allocationScenario, .{});
}

test "top-k: bf16 distribution and penalized draws preserve exact bits and RNG state" {
    var logits: [1024]u16 = undefined;
    var state: u64 = 73;
    for (&logits) |*v| v.* = @truncate(@as(u32, @bitCast(@as(f32, @floatFromInt(next(&state) % 32)) / 8.0)) >> 16);
    logits[0] = 0x4080;
    logits[1] = 0x7FC0;
    logits[2] = 0x7F80;
    logits[3] = 0xFF80;
    var seen = std.AutoHashMap(u32, u32).init(a);
    defer seen.deinit();
    try seen.put(0, 3);
    try seen.put(63, 0);
    try seen.put(64, 2);
    try seen.put(0xFFFFFFFF, 9);
    for (cases) |c| for ([_]u32{ 0, 1, 2, 8, 40, 256, 257, 0xFFFFFFFF }) |k| {
        const p = paramsFor(sampler.SamplingParams, c, k, true);
        const rp = paramsFor(reference.SamplingParams, c, k, true);
        var got = try sampler.SparseDist.buildBf16(a, &logits, 0, 4, p);
        defer got.deinit(a);
        var want = try reference.SparseDist.buildBf16(a, &logits, 0, 4, rp);
        defer want.deinit(a);
        try compareCands(want.cands.items, got.cands.items);
        for (0..32) |seed| {
            var rng = sampler.Rng.init(seed);
            var ref_rng = reference.Rng.init(seed);
            try eq(want.sample(&ref_rng), got.sample(&rng));
            try eq(ref_rng.state, rng.state);
            const rt = try reference.sampleLogitsWithPenaltiesBf16(a, &logits, 0, 4, rp, &ref_rng, &seen);
            const gt = try sampler.sampleLogitsWithPenaltiesBf16(a, &logits, 0, 4, p, &rng, &seen);
            try eq(rt, gt);
            try eq(ref_rng.state, rng.state);
        }
    };
}
