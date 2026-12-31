//! Identical target and draft candidate scores must share their keyed sampling race.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const L = @import("core").lanes;
const shared = @import("qwen27_dflash");
const op = shared.operators;
const lt = @import("dflash2_lanes_test.zig");
const coupled = @import("metal_coupled_verify.zig");
const Drafter = @import("dflash2_drafter.zig").Drafter(L);

const Source = struct {
    stacked: usize = 0,
    fn taps(_: *anyopaque, _: *L.Stream, _: u64, count: u32) !op.View {
        const width = lt.draftConfig().tapWidth();
        return .{ .handle = 1, .rows = count, .width = width, .stride = width, .dtype = .bf16 };
    }
    fn cache(_: *anyopaque, s: *L.Stream) !u64 {
        return 1 + s.id[0] - 'a';
    }
    fn stackedTaps(p: *anyopaque, _: []const *L.Stream, _: []const u64, counts: []const u32) !op.View {
        const source: *Source = @ptrCast(@alignCast(p));
        source.stacked += 1;
        var rows: u32 = 0;
        for (counts) |n| rows += n;
        const width = lt.draftConfig().tapWidth();
        return .{ .handle = 1, .rows = rows, .width = width, .stride = width, .dtype = .bf16 };
    }
};

// The existing operator instrument supplies scores {1, 0} for tokens {1, 2}, with zero codebook edges.
fn batchLattices(p: *anyopaque, frame: u64, head: op.Head, projected: op.View, c: shared.config.Config, block: u32, out: []op.Lattice) !void {
    var sub = projected;
    sub.rows = block - 1;
    var ops: lt.Ops = .{};
    const single = ops.ops().vtable.lattice;
    var made: usize = 0;
    errdefer for (out[0..made]) |*l| l.deinit();
    for (out) |*l| {
        l.* = try single(p, frame, head, sub, c);
        made += 1;
    }
}

fn streamAppend(_: *anyopaque, _: u64, _: u32, _: u32, _: op.View, _: op.View, _: []const u64) !void {}

fn expected(s: L.Sampling, position: u32, use_coupled: bool) !u32 {
    var logits: [32]f32 = @splat(-std.math.inf(f32));
    logits[1] = 1;
    logits[2] = 0;
    if (!use_coupled) return L.gpu_full.draw(a, &logits, s, position, null);
    var words: [32]u16 = @splat(0xff80);
    words[1] = 0x3f80;
    words[2] = 0;
    return coupled.sampleRowOracle(a, &words, .fromSampling(s, 0, position));
}

fn attenuated(s: L.Sampling, position: u32, use_coupled: bool) u32 {
    var scores: [2]f64 = undefined;
    for (&scores, 1..) |*score, token| {
        const u: f64 = if (use_coupled)
            coupled.uniform24(s.seed, 0, position, @intCast(token))
        else
            L.gpu_full.raceUniform(s.seed, position, @intCast(token));
        score.* = (if (token == 1) @as(f64, 1) / s.temperature else 0) - 0.7 * @log(-@log(u));
    }
    return if (scores[0] >= scores[1]) 1 else 2;
}

const Path = enum { hold, fused, stacked };

fn prepare(dr: L.drafter.Drafter, streams: []L.Stream, absorbs: []const L.drafter.Absorb, path: Path) !void {
    for (streams) |*s| try dr.open(s);
    if (path == .hold) return dr.absorb(absorbs);
    for (absorbs) |item| {
        var before = item;
        before.start -= 1;
        try dr.absorb(&.{before});
    }
}

fn check(path: Path) !void {
    var store = try shared.fixtures.Store.initConfig(a, lt.draftConfig());
    defer store.deinit();
    var graph = try store.graph(a);
    defer graph.deinit();
    var control_misses: usize = 0;
    for ([_]bool{ false, true }) |use_coupled| for ([_]u32{ 3, 17, 129 }) |position| {
        var ops: lt.Ops = .{};
        var vt = ops.ops().vtable.*;
        vt.lattices = batchLattices;
        vt.stream_append = streamAppend;
        var source: Source = .{};
        const count: usize = if (path == .stacked) 2 else 1;
        var d = try Drafter.init(a, .{ .ptr = &ops, .vtable = &vt }, &graph, .{ .ptr = &source, .taps = Source.taps, .cache = Source.cache, .taps_stacked = Source.stackedTaps }, 4, 0.01, count);
        defer d.deinit();
        d.batched = path == .stacked;
        d.coupled_verify = use_coupled;
        const dr = d.drafter();
        var streams: [2]L.Stream = undefined;
        var made: usize = 0;
        defer for (streams[0..made]) |*s| s.deinit(a);
        var absorbs: [2]L.drafter.Absorb = undefined;
        var holds: [2]L.drafter.Hold = undefined;
        for (streams[0..count], 0..) |*s, i| {
            s.* = try L.Stream.init(a, .{ .id = "ab"[i..][0..1], .prompt = &.{ 1, 2 }, .max_new = 8 });
            made += 1;
            const end = position + i - 1;
            absorbs[i] = .{ .stream = s, .start = end - 1, .features = .{ .buffer = 1, .rows = 1, .row_bytes = lt.draftConfig().tapWidth() * 2, .space = .host, .dtype = .bf16 }, .follow = &.{2} };
            holds[i] = .{ .stream = s, .pending = 2, .position = end + 1, .depth = 4 };
        }
        for ([_]f64{ 0.5, 1, 2 }) |temperature| for (1..65) |seed| {
            try prepare(dr, streams[0..count], absorbs[0..count], path);
            const sampling: L.Sampling = .{ .temperature = temperature, .seed = seed, .top_k = 0, .top_p = 1 };
            for (holds[0..count]) |*h| h.sampling = sampling;
            if (path == .hold) try dr.hold(holds[0..count]) else try dr.vtable.draft_round.?(dr.ptr, absorbs[0..count], holds[0..count]);
            for (streams[0..count], holds[0..count]) |*s, h| {
                var got: [4]u32 = undefined;
                try dr.held(&.{s}, &.{&got});
                for (got, 0..) |token, depth| {
                    const at: u32 = @intCast(h.position + depth);
                    const want = try expected(sampling, at, use_coupled);
                    control_misses += @intFromBool(attenuated(sampling, at, use_coupled) != want);
                    if (token != want) std.debug.print("path={t} coupled={} seed={d} position={d} T={d}: draft={d}, target={d}\n", .{ path, use_coupled, seed, at, temperature, token, want });
                    try t.expectEqual(want, token);
                }
            }
        };
        for ([_]?L.Sampling{ null, .{ .temperature = 0, .seed = 35 } }) |sampling| {
            for (holds[0..count]) |*h| h.sampling = sampling;
            try dr.hold(holds[0..count]);
            for (streams[0..count]) |*s| {
                var got: [4]u32 = undefined;
                try dr.held(&.{s}, &.{&got});
                try t.expectEqualSlices(u32, &.{ 1, 1, 1, 1 }, &got);
            }
        }
        if (path == .stacked) try t.expectEqual(@as(usize, 192), source.stacked);
    };
    try t.expect(control_misses > 0);
}

test "Qwen4 DFlash2 chances: a draft's is its chain's so far, greedy or in the sampled race; a draft not held has none" {
    var store = try shared.fixtures.Store.initConfig(a, lt.draftConfig());
    defer store.deinit();
    var graph = try store.graph(a);
    defer graph.deinit();
    var ops: lt.Ops = .{};
    var source: Source = .{};
    var d = try Drafter.init(a, ops.ops(), &graph, .{ .ptr = &source, .taps = Source.taps, .cache = Source.cache }, 4, 0.01, 1);
    defer d.deinit();
    const dr = d.drafter();
    try t.expect(!dr.facts().chances and !dr.facts().lone_chances); // a family that wants them says so in its own facts
    var s = try L.Stream.init(a, .{ .id = "a", .prompt = &.{ 1, 2 }, .max_new = 8 });
    defer s.deinit(a);
    try dr.open(&s);
    try dr.absorb(&.{.{ .stream = &s, .start = 0, .features = .{ .buffer = 1, .rows = 1, .row_bytes = lt.draftConfig().tapWidth() * 2, .space = .host, .dtype = .bf16 }, .follow = &.{2} }});
    var got: [5]f64 = undefined;
    try t.expect(!try dr.chances(&s, got[0..1])); // nothing held yet
    const tau = (shared.selector.Options{}).tau;
    const each = 1 / (1 + @exp(-1.0 / tau)); // scores {1, 0}, no edges
    for ([_]?L.Sampling{ null, .{ .temperature = 0, .seed = 35 } }) |sampling| {
        try dr.hold(&.{.{ .stream = &s, .pending = 2, .position = 2, .depth = 4, .sampling = sampling }});
        try t.expect(try dr.chances(&s, got[0..4]) and !try dr.chances(&s, &got));
        for (got[0..4], 1..) |chance, n| try t.expectApproxEqAbs(std.math.pow(f64, each, @floatFromInt(n)), chance, 1e-12);
    }
    try dr.hold(&.{.{ .stream = &s, .pending = 2, .position = 2, .depth = 4, .sampling = .{ .temperature = 1, .seed = 35, .top_k = 0, .top_p = 1 } }});
    var ids: [4]u32 = undefined;
    try dr.held(&.{&s}, &.{&ids});
    try t.expect(try dr.chances(&s, got[0..4]));
    var reach: f64 = 1;
    for (ids, got[0..4], 2..) |token, chance, at| {
        var race: [2]f64 = undefined; // tokens 1 and 2 with their keyed draws, as the target races them
        for (&race, 1..) |*r, id| r.* = @as(f64, @floatFromInt(2 - id)) - @log(-@log(@as(f64, L.gpu_full.raceUniform(35, @intCast(at), @intCast(id)))));
        reach /= 1 + @exp((race[2 - token] - race[token - 1]) / tau);
        try t.expectApproxEqAbs(reach, chance, 1e-9);
    }
}

test "Qwen4 DFlash2 noise: ordinary hold matches target at every depth and absolute position" {
    try check(.hold);
}

test "Qwen4 DFlash2 noise: fused absorb and hold matches target" {
    try check(.fused);
}

test "Qwen4 DFlash2 noise: stacked multi-stream round matches each stream's target" {
    try check(.stacked);
}
