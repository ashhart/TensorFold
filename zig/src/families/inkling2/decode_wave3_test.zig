//! Host unit and parity tests for prefill drafter warming.
const std = @import("std");
const lanes = @import("lanes");
const prefill_warm = @import("prefill_warm.zig");

const Cost = lanes.config.Cost;
const Stream = lanes.Stream;
const Engine = lanes.Engine;
const Config = lanes.Config;
const Fake = lanes.fake.Fake;
const FixedClock = lanes.fake.FixedClock;

const m5_ultra_costs = [_]Cost{
    .{ .width = 1, .ms = 15.0 },
    .{ .width = 2, .ms = 15.8 },
    .{ .width = 4, .ms = 17.3 },
    .{ .width = 6, .ms = 19.0 },
    .{ .width = 8, .ms = 20.7 },
    .{ .width = 12, .ms = 22.6 },
    .{ .width = 16, .ms = 24.3 },
    .{ .width = 24, .ms = 28.7 },
    .{ .width = 32, .ms = 33.0 },
    .{ .width = 48, .ms = 42.5 },
    .{ .width = 64, .ms = 52.0 },
};

test "prefill warm: tail window gating skips pre-window chunks and warms last prompt row" {
    // 32K prompt with 4K chunks and DFlash2 window+block = 2056: only final chunk overlaps [30712, 32768).
    const prompt_len: usize = 32768;
    const win: usize = 2048;
    const blk: usize = 8;
    try std.testing.expectEqual(@as(usize, 30712), prefill_warm.tailStart(prompt_len, win, blk));
    for ([_]usize{ 4096, 8192, 12288, 16384, 20480, 24576, 28672 }) |end| {
        try std.testing.expect(!prefill_warm.chunkNeedsTaps(end, prompt_len, win, blk));
    }
    try std.testing.expect(prefill_warm.chunkNeedsTaps(32768, prompt_len, win, blk));
    // Warm takeRows includes prompt_len - 1 (including single-token prompt), legacy excludes it.
    try std.testing.expectEqual(@as(u32, 0), prefill_warm.takeRows(0, 1, 1, false));
    try std.testing.expectEqual(@as(u32, 1), prefill_warm.takeRows(0, 1, 1, true));
    try std.testing.expect(prefill_warm.reachedLastRow(0, 1, 1, true));
    try std.testing.expectEqual(@as(u32, 255), prefill_warm.takeRows(0, 256, 256, false));
    try std.testing.expectEqual(@as(u32, 256), prefill_warm.takeRows(0, 256, 256, true));
    try std.testing.expect(prefill_warm.reachedLastRow(0, 256, 256, true));
}

/// Minimal host drafter verifying prefill warm exact greedy parity.
const MockDrafter = struct {
    gpa: std.mem.Allocator,
    warm_last: bool,
    holds: u32 = 0,
    absorbs: u32 = 0,
    post_prefill_absorbs: u32 = 0,
    ends: std.AutoHashMapUnmanaged(*Stream, u64) = .empty,
    held_tok: std.AutoHashMapUnmanaged(*Stream, [7]u32) = .empty,

    fn deinit(self: *MockDrafter) void {
        self.ends.deinit(self.gpa);
        self.held_tok.deinit(self.gpa);
    }

    fn drafter(self: *MockDrafter) lanes.drafter.Drafter {
        return .{ .ptr = self, .vtable = &.{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .held = heldFn, .release = releaseFn } };
    }

    fn tapsFn(_: *anyopaque) []const u32 {
        const t = [_]u32{ 5, 23, 41, 48 };
        return &t;
    }

    fn factsFn(ptr: *anyopaque) lanes.drafter.Facts {
        const self: *MockDrafter = @ptrCast(@alignCast(ptr));
        return .{ .depth = 7, .step_ms = 0.2, .plain_guard = true, .batched = true, .chances = true, .prefill_warm_last_row = self.warm_last };
    }

    fn openFn(ptr: *anyopaque, s: *Stream) anyerror!void {
        const self: *MockDrafter = @ptrCast(@alignCast(ptr));
        try self.ends.put(self.gpa, s, 0);
    }

    fn absorbFn(ptr: *anyopaque, items: []const lanes.drafter.Absorb) anyerror!void {
        const self: *MockDrafter = @ptrCast(@alignCast(ptr));
        self.absorbs += 1;
        for (items) |it| {
            if (it.start == it.stream.prompt_len - 1 and it.features.rows == 1) self.post_prefill_absorbs += 1;
            try self.ends.put(self.gpa, it.stream, it.start + it.features.rows);
        }
    }

    fn holdFn(ptr: *anyopaque, items: []const lanes.drafter.Hold) anyerror!void {
        const self: *MockDrafter = @ptrCast(@alignCast(ptr));
        self.holds += 1;
        for (items) |it| {
            const end = self.ends.get(it.stream) orelse return error.DraftStreamUnknown;
            if (end != it.position - 1) return error.DraftContextGap;
            var toks: [7]u32 = @splat(0);
            const n = @min(@as(usize, it.depth), 7);
            var history: [256]u32 = undefined;
            const hlen = @min(it.tokens.len, 240);
            @memcpy(history[0..hlen], it.tokens[0..hlen]);
            for (0..n) |j| {
                const exact = lanes.fake.next(history[0 .. hlen + j], null, 0);
                // Alternate high-confidence exact drafts and occasional lower-confidence misses.
                const wrong = ((it.position + j) % 5 == 0);
                toks[j] = if (wrong) exact +% 1 else exact;
                history[hlen + j] = toks[j];
            }
            try self.held_tok.put(self.gpa, it.stream, toks);
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const self: *MockDrafter = @ptrCast(@alignCast(ptr));
        for (streams, out) |s, o| {
            const toks = self.held_tok.get(s) orelse return error.DraftStreamUnknown;
            @memcpy(o, toks[0..o.len]);
        }
    }

    fn releaseFn(ptr: *anyopaque, s: *Stream) void {
        const self: *MockDrafter = @ptrCast(@alignCast(ptr));
        _ = self.ends.remove(s);
        _ = self.held_tok.remove(s);
    }
};

/// Thin wrapper adding `prefill_features` streaming to `Fake` so `Drafted.take` runs like Metal prefill.
const StreamedFake = struct {
    inner: Fake,
    drop_prompt_taps: bool = false,

    fn backend(self: *StreamedFake) lanes.backend.Backend {
        const base = self.inner.backend();
        const vt = struct {
            var table: lanes.backend.Backend.VTable = undefined;
            var ready = false;
            fn get(src: *const lanes.backend.Backend.VTable) *const lanes.backend.Backend.VTable {
                if (!ready) {
                    table = src.*;
                    table.prefill_features = prefillFeatures;
                    table.features = featuresFn;
                    ready = true;
                }
                return &table;
            }
            fn featuresFn(ptr: *anyopaque, s: *Stream, taps: []const u32, start: u64, count: u32) anyerror!lanes.backend.Features {
                const sf: *StreamedFake = @ptrCast(@alignCast(ptr));
                if (sf.drop_prompt_taps and start < s.prompt_len) return error.Inkling2TapsNotHeld;
                return sf.inner.backend().features(s, taps, start, count);
            }
            fn prefillFeatures(ptr: *anyopaque, s: *Stream, taps: []const u32, sink: lanes.backend.FeatureSink) anyerror!void {
                const sf: *StreamedFake = @ptrCast(@alignCast(ptr));
                const b = sf.inner.backend();
                try b.prefill(s);
                const ids = s.prompt();
                const from: u64 = s.cached;
                if (ids.len > from) {
                    const n: u32 = @intCast(ids.len - from);
                    const f = try b.features(s, taps, from, n);
                    try sink.take(sink.ptr, s, f, from);
                }
            }
        };
        var out = base;
        out.ptr = self;
        out.vtable = vt.get(base.vtable);
        return out;
    }
};

fn runParity(gpa: std.mem.Allocator, n_streams: usize, enable_warm: bool) !struct { tokens: [8][32]u32, post_prefill_absorbs: u32, holds: u32 } {
    var sf: StreamedFake = .{ .inner = .{ .gpa = gpa } };
    defer sf.inner.deinit();
    var mock: MockDrafter = .{ .gpa = gpa, .warm_last = enable_warm };
    defer mock.deinit();
    var wrapped = try lanes.drafted.Drafted.init(gpa, sf.backend(), mock.drafter());
    defer wrapped.deinit();
    const facts = wrapped.facts(.{ .exact_width = 16, .gpu_tokens = true, .hidden_rows = true, .batch_rows = 64, .max_streams = 16, .streams_exact = true, .window_costs = m5_ultra_costs[0..7], .window_costs_lone = true, .copy_drafts = true });
    var cfg = try Config.init(gpa, facts, 16, 15);
    defer cfg.deinit(gpa);
    var clock: FixedClock = .{};
    var eng = Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
    defer eng.deinit();

    var streams: [8]Stream = undefined;
    defer for (0..n_streams) |i| {
        eng.release(&streams[i]);
        streams[i].deinit(gpa);
    };
    for (0..n_streams) |i| {
        var prompt: [24]u32 = undefined;
        for (&prompt, 0..) |*t, k| t.* = @intCast(5 + ((k + i * 3) % 11));
        streams[i] = try Stream.init(gpa, .{ .id = "p", .prompt = &prompt, .max_new = 32 });
        try eng.addStream(&streams[i]);
    }
    while (eng.activeCount() > 0) try eng.step();
    var out: [8][32]u32 = @splat(@splat(0));
    for (0..n_streams) |i| @memcpy(&out[i], streams[i].emitted()[0..32]);
    return .{ .tokens = out, .post_prefill_absorbs = mock.post_prefill_absorbs, .holds = mock.holds };
}

test "inkling2 speculative decode: prefill warm bit-exact greedy parity across n=1,2,4,8" {
    const gpa = std.testing.allocator;
    for ([_]usize{ 1, 2, 4, 8 }) |n| {
        const base = try runParity(gpa, n, false);
        try std.testing.expectEqual(@as(u32, @intCast(n)), base.post_prefill_absorbs);
        const w_warm = try runParity(gpa, n, true);
        try std.testing.expectEqual(@as(u32, 0), w_warm.post_prefill_absorbs);
        for (0..n) |i| {
            try std.testing.expectEqualSlices(u32, &base.tokens[i], &w_warm.tokens[i]);
        }
    }
}

test "inkling2 speculative decode: max_new=1 skips post-prefill tap read solo and alongside drafted streams" {
    const gpa = std.testing.allocator;
    const p0 = [_]u32{ 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    const p1 = [_]u32{ 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 };
    const plain0 = lanes.fake.next(&p0, null, 0);
    // Solo max_new=1 with warm_last=true and dropped prompt taps (matches metal_exl3 warm_df2 prefill).
    {
        var sf: StreamedFake = .{ .inner = .{ .gpa = gpa }, .drop_prompt_taps = true };
        defer sf.inner.deinit();
        var mock: MockDrafter = .{ .gpa = gpa, .warm_last = true };
        defer mock.deinit();
        var wrapped = try lanes.drafted.Drafted.init(gpa, sf.backend(), mock.drafter());
        defer wrapped.deinit();
        const facts = wrapped.facts(.{ .exact_width = 16, .gpu_tokens = true, .hidden_rows = true, .batch_rows = 64, .max_streams = 16, .streams_exact = true, .window_costs = m5_ultra_costs[0..7], .window_costs_lone = true, .copy_drafts = true });
        var cfg = try Config.init(gpa, facts, 16, 15);
        defer cfg.deinit(gpa);
        var clock: FixedClock = .{};
        var eng = Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
        defer eng.deinit();
        var s = try Stream.init(gpa, .{ .id = "one", .prompt = &p0, .max_new = 1 });
        defer {
            eng.release(&s);
            s.deinit(gpa);
        }
        try eng.addStream(&s);
        while (eng.activeCount() > 0) try eng.step();
        try std.testing.expectEqualSlices(u32, &.{plain0}, s.emitted());
        try std.testing.expectEqual(@as(u32, 0), mock.absorbs);
        try std.testing.expectEqual(@as(u32, 0), mock.holds);
    }
    // Mixed batch: max_new=1 alongside a normal max_new=16 drafted stream in the same engine.
    {
        var sf: StreamedFake = .{ .inner = .{ .gpa = gpa }, .drop_prompt_taps = true };
        defer sf.inner.deinit();
        var mock: MockDrafter = .{ .gpa = gpa, .warm_last = true };
        defer mock.deinit();
        var wrapped = try lanes.drafted.Drafted.init(gpa, sf.backend(), mock.drafter());
        defer wrapped.deinit();
        const facts = wrapped.facts(.{ .exact_width = 16, .gpu_tokens = true, .hidden_rows = true, .batch_rows = 64, .max_streams = 16, .streams_exact = true, .window_costs = m5_ultra_costs[0..7], .window_costs_lone = true, .copy_drafts = true });
        var cfg = try Config.init(gpa, facts, 16, 15);
        defer cfg.deinit(gpa);
        var clock: FixedClock = .{};
        var eng = Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
        defer eng.deinit();
        var s0 = try Stream.init(gpa, .{ .id = "one", .prompt = &p0, .max_new = 1 });
        var s1 = try Stream.init(gpa, .{ .id = "many", .prompt = &p1, .max_new = 16 });
        defer {
            eng.release(&s0);
            eng.release(&s1);
            s0.deinit(gpa);
            s1.deinit(gpa);
        }
        try eng.addStream(&s0);
        try eng.addStream(&s1);
        while (eng.activeCount() > 0) try eng.step();
        try std.testing.expectEqualSlices(u32, &.{plain0}, s0.emitted());
        var expected1: [16]u32 = undefined;
        var hist1: [p1.len + 16]u32 = undefined;
        @memcpy(hist1[0..p1.len], &p1);
        for (0..16) |k| {
            expected1[k] = lanes.fake.next(hist1[0 .. p1.len + k], null, 0);
            hist1[p1.len + k] = expected1[k];
        }
        try std.testing.expectEqualSlices(u32, &expected1, s1.emitted());
        try std.testing.expectEqual(@as(u32, 0), mock.post_prefill_absorbs);
        try std.testing.expect(mock.holds > 0);
    }
}
