//! Non-binding grammar draft hint tests: byte-identical replies, zero masks, envelope drafting, and miss bypass.

const std = @import("std");
const Engine = @import("engine.zig").Engine;
const Config = @import("config.zig").Config;
const sm = @import("stream.zig");
const be = @import("backend.zig");
const fake = @import("fake.zig");
const grammar = @import("grammar.zig");
const draft_hint = @import("draft_hint.zig");
const Drafted = @import("drafted.zig").Drafted;
const Sampling = @import("sampling.zig").Sampling;
const et = @import("engine_test.zig");
const dt = @import("drafted_test.zig");

const gpa = std.testing.allocator;

/// Fixed forced-sequence grammar (for example a tool-call envelope); fill is unreachable when used as a hint.
const Envelope = struct {
    want: []const u32,
    at: usize = 0,
    done: bool = false,
    fill_calls: usize = 0,

    fn rules(e: *Envelope) grammar.Rules {
        return .{ .ptr = e, .vtable = &.{ .accept = accept, .rollback = rollback, .terminated = terminated, .fill = fill, .drafts = drafts, .free = free } };
    }

    fn cast(ptr: *anyopaque) *Envelope {
        return @ptrCast(@alignCast(ptr));
    }

    fn accept(ptr: *anyopaque, t: u32) anyerror!bool {
        const e = cast(ptr);
        if (e.done or e.at >= e.want.len or t != e.want[e.at]) return false;
        e.at += 1;
        if (e.at == e.want.len) e.done = true;
        return true;
    }

    fn rollback(ptr: *anyopaque, n: usize) anyerror!void {
        const e = cast(ptr);
        for (0..n) |_| {
            if (e.done) e.done = false;
            e.at -= 1;
        }
    }

    fn terminated(ptr: *anyopaque) bool {
        return cast(ptr).done;
    }

    fn fill(ptr: *anyopaque, words: []u32) anyerror!void {
        cast(ptr).fill_calls += 1;
        @memset(words, std.math.maxInt(u32));
    }

    fn drafts(ptr: *anyopaque, out: []u32) anyerror!usize {
        const e = cast(ptr);
        if (e.done or e.at >= e.want.len) return 0;
        const n = @min(out.len, e.want.len - e.at);
        @memcpy(out[0..n], e.want[e.at..][0..n]);
        return n;
    }

    fn free(_: *anyopaque) void {}
};

/// Permissive grammar that accepts every token while always hinting a fixed wrong continuation (exercises bypass).
const WrongHint = struct {
    guess: []const u32,
    depth: usize = 0,
    draft_calls: usize = 0,

    fn rules(w: *WrongHint) grammar.Rules {
        return .{ .ptr = w, .vtable = &.{ .accept = accept, .rollback = rollback, .terminated = terminated, .fill = fill, .drafts = drafts, .free = free } };
    }

    fn cast(ptr: *anyopaque) *WrongHint {
        return @ptrCast(@alignCast(ptr));
    }

    fn accept(ptr: *anyopaque, _: u32) anyerror!bool {
        cast(ptr).depth += 1;
        return true;
    }

    fn rollback(ptr: *anyopaque, n: usize) anyerror!void {
        cast(ptr).depth -= n;
    }

    fn terminated(_: *anyopaque) bool {
        return false;
    }

    fn fill(_: *anyopaque, words: []u32) anyerror!void {
        @memset(words, std.math.maxInt(u32));
    }

    fn drafts(ptr: *anyopaque, out: []u32) anyerror!usize {
        const w = cast(ptr);
        w.draft_calls += 1;
        const n = @min(out.len, w.guess.len);
        @memcpy(out[0..n], w.guess[0..n]);
        return n;
    }

    fn free(_: *anyopaque) void {}
};

/// Backend wrapper that asserts no verify window carries masks and first_masked is never invoked.
const NoMaskSpy = struct {
    inner: be.Backend,
    masked_firsts: usize = 0,
    masked_windows: usize = 0,
    masked_hints: usize = 0,
    verify_calls: usize = 0,
    hinted_rows: usize = 0,
    widest_round: usize = 0,

    fn backend(s: *NoMaskSpy) be.Backend {
        var b = s.inner;
        b.ptr = s;
        b.vtable = &vtable;
        return b;
    }

    const vtable: be.Backend.VTable = .{
        .prefill = prefill,
        .first = first,
        .first_masked = firstMasked,
        .queue = queue,
        .read = read,
        .verify = verify,
        .keep = keep,
        .draft = draft,
        .held = held,
        .prepare_features = prepareFeatures,
        .features = features,
        .release = release,
    };

    fn self(ptr: *anyopaque) *NoMaskSpy {
        return @ptrCast(@alignCast(ptr));
    }
    fn prefill(ptr: *anyopaque, s: *sm.Stream) anyerror!void {
        return self(ptr).inner.prefill(s);
    }
    fn first(ptr: *anyopaque, s: *sm.Stream, pos: u64) anyerror!u64 {
        return self(ptr).inner.first(s, pos);
    }
    fn firstMasked(ptr: *anyopaque, s: *sm.Stream, pos: u64, mask: []const u32) anyerror!u64 {
        const x = self(ptr);
        x.masked_firsts += 1;
        return x.inner.vtable.first_masked.?(x.inner.ptr, s, pos, mask);
    }
    fn queue(ptr: *anyopaque, s: *sm.Stream, feed: be.Feed, pos: u64) anyerror!u64 {
        return self(ptr).inner.queue(s, feed, pos);
    }
    fn read(ptr: *anyopaque, h: u64) anyerror!u32 {
        return self(ptr).inner.read(h);
    }
    fn verify(ptr: *anyopaque, ws: []const be.Window, out: []be.Verified) anyerror!void {
        const x = self(ptr);
        x.verify_calls += 1;
        var rows: usize = 0;
        for (ws) |w| {
            rows += w.rows();
            if (w.masks.len > 0) {
                x.masked_windows += 1;
                if (w.stream.draft_hint != null) x.masked_hints += 1;
            }
            if (w.rows() > 1) x.hinted_rows += w.rows() - 1;
        }
        x.widest_round = @max(x.widest_round, rows);
        return x.inner.verify(ws, out);
    }
    fn keep(ptr: *anyopaque, ws: []const be.Window, paths: []const []const u32) anyerror!void {
        return self(ptr).inner.keep(ws, paths);
    }
    fn draft(ptr: *anyopaque, reqs: []const be.DraftRequest) anyerror!void {
        return self(ptr).inner.draft(reqs);
    }
    fn held(ptr: *anyopaque, s: *sm.Stream, out: []u32) anyerror!void {
        return self(ptr).inner.vtable.held.?(self(ptr).inner.ptr, s, out);
    }
    fn prepareFeatures(ptr: *anyopaque, taps: []const u32) anyerror!void {
        if (self(ptr).inner.vtable.prepare_features) |f| return f(self(ptr).inner.ptr, taps);
    }
    fn features(ptr: *anyopaque, s: *sm.Stream, taps: []const u32, start: u64, count: u32) anyerror!be.Features {
        return self(ptr).inner.features(s, taps, start, count);
    }
    fn release(ptr: *anyopaque, s: *sm.Stream) void {
        self(ptr).inner.release(s);
    }
};

fn runPlain(prompt: []const u32, max_new: u32, sampling: ?Sampling, drafts: bool, hint: ?*draft_hint.Hint, spy: *NoMaskSpy) !struct { tokens: []u32, rounds: u64, reason: sm.Reason } {
    var cfg = try et.model();
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    spy.* = .{ .inner = target.backend() };
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, spy.backend(), clock.clock());
    defer engine.deinit();
    var s = try sm.Stream.init(gpa, .{
        .id = "s",
        .prompt = prompt,
        .max_new = max_new,
        .eos = &.{96},
        .sampling = sampling,
        .drafts = drafts,
        .draft_hint = hint,
    });
    defer s.deinit(gpa);
    try engine.addStream(&s);
    while (engine.activeCount() > 0) try engine.step();
    return .{ .tokens = try gpa.dupe(u32, s.emitted()), .rounds = s.rounds, .reason = s.reason };
}

fn runDrafted(prompt: []const u32, max_new: u32, sampling: ?Sampling, drafts: bool, hint: ?*draft_hint.Hint, spy: *NoMaskSpy) !struct { tokens: []u32, rounds: u64, reason: sm.Reason } {
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var head: dt.FakeDrafter = .{ .facts_ = .{ .depth = 4, .step_ms = 0.5, .batched = false } };
    defer head.deinit();
    spy.* = .{ .inner = target.backend() };
    var wrapped = try Drafted.init(gpa, spy.backend(), head.drafter());
    defer wrapped.deinit();
    var cfg = try Config.init(gpa, wrapped.facts(dt.base()), 16, 15);
    defer cfg.deinit(gpa);
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
    defer engine.deinit();
    var s = try sm.Stream.init(gpa, .{
        .id = "s",
        .prompt = prompt,
        .max_new = max_new,
        .eos = &.{96},
        .sampling = sampling,
        .drafts = drafts,
        .draft_hint = hint,
    });
    defer s.deinit(gpa);
    try engine.addStream(&s);
    while (engine.activeCount() > 0) try engine.step();
    return .{ .tokens = try gpa.dupe(u32, s.emitted()), .rounds = s.rounds, .reason = s.reason };
}

test "draft hint: matching envelope accelerates without masking and stays bit-identical (plain & drafted, greedy & seeded)" {
    const prompt = [_]u32{ 3, 1, 4, 1, 5, 9 };
    const samplings = [_]?Sampling{ null, dt.sampled };
    for (samplings) |samp| {
        // First capture the exact unhinted reference reply from Fake.
        var base_spy: NoMaskSpy = undefined;
        const base = try runPlain(&prompt, 24, samp, false, null, &base_spy);
        defer gpa.free(base.tokens);
        try std.testing.expect(base.tokens.len >= 10);

        // Plain stream with a hint matching the target's envelope starting after token 0: zero masks, fewer rounds!
        var env_plain: Envelope = .{ .want = base.tokens[0..8] };
        var hint_plain = draft_hint.Hint.init(env_plain.rules(), null, .{ .miss_limit = 3, .max_draft = 8 });
        var spy_plain: NoMaskSpy = undefined;
        const res_plain = try runPlain(&prompt, 24, samp, true, &hint_plain, &spy_plain);
        defer gpa.free(res_plain.tokens);
        try std.testing.expectEqualSlices(u32, base.tokens, res_plain.tokens);
        try std.testing.expectEqual(@as(usize, 0), spy_plain.masked_firsts);
        try std.testing.expectEqual(@as(usize, 0), spy_plain.masked_windows);
        try std.testing.expectEqual(@as(usize, 0), env_plain.fill_calls);
        try std.testing.expect(hint_plain.proposed_tokens > 0 and hint_plain.accepted_tokens > 0);
        try std.testing.expect(res_plain.rounds < base.rounds);

        // Triggered envelope (activated mid-reply at base.tokens[2], like <tool_call>): activates and accepts!
        var env_trig: Envelope = .{ .want = base.tokens[3..10] };
        var hint_trig = draft_hint.Hint.init(env_trig.rules(), base.tokens[2], .{ .miss_limit = 3, .max_draft = 8 });
        var spy_trig: NoMaskSpy = undefined;
        const res_trig = try runPlain(&prompt, 24, samp, true, &hint_trig, &spy_trig);
        defer gpa.free(res_trig.tokens);
        try std.testing.expectEqualSlices(u32, base.tokens, res_trig.tokens);
        try std.testing.expectEqual(@as(usize, 0), spy_trig.masked_windows);
        try std.testing.expect(hint_trig.accepted_tokens > 0);

        // Drafted stream (beside FakeDrafter): bit-identical with hint on vs off, zero masks!
        var base_d_spy: NoMaskSpy = undefined;
        const base_d = try runDrafted(&prompt, 24, samp, true, null, &base_d_spy);
        defer gpa.free(base_d.tokens);
        try std.testing.expectEqualSlices(u32, base.tokens, base_d.tokens);

        var env_d: Envelope = .{ .want = base.tokens[0..10] };
        var hint_d = draft_hint.Hint.init(env_d.rules(), null, .{ .miss_limit = 3, .max_draft = 8 });
        var spy_d: NoMaskSpy = undefined;
        const res_d = try runDrafted(&prompt, 24, samp, true, &hint_d, &spy_d);
        defer gpa.free(res_d.tokens);
        try std.testing.expectEqualSlices(u32, base.tokens, res_d.tokens);
        try std.testing.expectEqual(@as(usize, 0), spy_d.masked_firsts);
        try std.testing.expectEqual(@as(usize, 0), spy_d.masked_windows);
        try std.testing.expectEqual(@as(usize, 0), env_d.fill_calls);

        // With drafts=false, the hint is ignored and replies remain identical.
        var env_off: Envelope = .{ .want = base.tokens[0..8] };
        var hint_off = draft_hint.Hint.init(env_off.rules(), null, .{});
        var spy_off: NoMaskSpy = undefined;
        const res_off = try runPlain(&prompt, 24, samp, false, &hint_off, &spy_off);
        defer gpa.free(res_off.tokens);
        try std.testing.expectEqualSlices(u32, base.tokens, res_off.tokens);
        try std.testing.expectEqual(@as(u64, 0), hint_off.proposed_tokens);
    }
}

test "draft hint: diverging target never errors and keeps byte-identical tokens without masking" {
    const prompt = [_]u32{ 2, 7, 1, 8, 2, 8 };
    var base_spy: NoMaskSpy = undefined;
    const base = try runPlain(&prompt, 18, dt.sampled, false, null, &base_spy);
    defer gpa.free(base.tokens);

    // Expect a completely incompatible envelope (tokens 90..95) that the target ignores.
    const wrong = [_]u32{ 90, 91, 92, 93, 94, 95 };
    var env: Envelope = .{ .want = &wrong };
    var hint = draft_hint.Hint.init(env.rules(), null, .{ .miss_limit = 2, .max_draft = 6 });
    var spy: NoMaskSpy = undefined;
    const res = try runPlain(&prompt, 18, dt.sampled, true, &hint, &spy);
    defer gpa.free(res.tokens);
    try std.testing.expectEqualSlices(u32, base.tokens, res.tokens);
    try std.testing.expect(res.reason != .@"error");
    try std.testing.expect(hint.diverged and !hint.active);
    try std.testing.expectEqual(@as(usize, 0), spy.masked_windows);
    try std.testing.expectEqual(@as(usize, 0), env.fill_calls);
}

test "draft hint: repeated misses trigger automatic bypass and preserve exact tokens" {
    const prompt = [_]u32{ 5, 4, 3, 2, 1 };
    var base_spy: NoMaskSpy = undefined;
    const base = try runPlain(&prompt, 20, null, false, null, &base_spy);
    defer gpa.free(base.tokens);

    // Choose a token ID guaranteed never to appear in Fake's baseline tokens (vocab is 97, eos is 96).
    const bogus = [_]u32{ 95, 95, 95 };
    var wrong: WrongHint = .{ .guess = &bogus };
    var hint = draft_hint.Hint.init(wrong.rules(), null, .{ .miss_limit = 3, .max_draft = 3 });
    var spy: NoMaskSpy = undefined;
    const res = try runPlain(&prompt, 20, null, true, &hint, &spy);
    defer gpa.free(res.tokens);
    try std.testing.expectEqualSlices(u32, base.tokens, res.tokens);
    try std.testing.expect(hint.bypassed and !hint.active);
    try std.testing.expectEqual(@as(u64, 3), hint.proposed_rounds);
    try std.testing.expectEqual(@as(usize, 3), wrong.draft_calls);
    try std.testing.expect(hint.bypassed_rounds > 0);
    try std.testing.expectEqual(@as(usize, 0), spy.masked_windows);
}

test "draft hint: shared rounds stay within batch_rows on serial and parallel grammar paths" {
    const prompts = [_][]const u32{
        &.{ 3, 1, 4, 1, 5, 9 },
        &.{ 2, 7, 1, 8, 2, 8 },
        &.{ 5, 4, 3, 2, 1 },
        &.{ 1, 1, 2, 3, 5, 8 },
        &.{ 9, 8, 7, 6, 5 },
        &.{ 4, 2, 4, 2, 4 },
        &.{ 7, 3, 6, 2, 5 },
    };
    var alone: [prompts.len][]u32 = undefined;
    var made: usize = 0;
    defer for (alone[0..made]) |tokens| gpa.free(tokens);
    for (prompts, &alone) |p, *tokens| {
        var spy: NoMaskSpy = undefined;
        tokens.* = (try runPlain(p, 24, null, false, null, &spy)).tokens;
        made += 1;
    }
    const words = (fake.vocab + 31) / 32;
    for ([_]usize{ 0, 4 }) |constrained| {
        const count = constrained + 3;
        const most: u32 = @intCast(20 + constrained); // full 16-row hint, partial second, plus constrained peers
        var target: fake.Fake = .{ .gpa = gpa };
        defer target.deinit();
        var spy: NoMaskSpy = .{ .inner = target.backend() };
        var cfg = try Config.init(gpa, .{ .exact_width = 16, .hidden_rows = true, .batch_rows = most, .copy_drafts = false }, 16, 15);
        defer cfg.deinit(gpa);
        var clock: fake.FixedClock = .{};
        var engine = Engine.init(gpa, &cfg, spy.backend(), clock.clock());
        defer engine.deinit();
        var envelopes: [prompts.len]Envelope = undefined;
        var constraints: [4]grammar.Constraint = undefined;
        var hints: [3]draft_hint.Hint = undefined;
        var streams: [prompts.len]sm.Stream = undefined;
        for (0..count) |i| {
            envelopes[i] = .{ .want = alone[i] };
            if (i < constrained) {
                var rules = envelopes[i].rules();
                rules.parallel_walk = true;
                constraints[i] = .init(rules, words, null);
                streams[i] = try sm.Stream.init(gpa, .{ .id = "g", .prompt = prompts[i], .max_new = 24, .eos = &.{96}, .drafts = false, .grammar = &constraints[i] });
            } else {
                hints[i - constrained] = draft_hint.Hint.init(envelopes[i].rules(), null, .{});
                streams[i] = try sm.Stream.init(gpa, .{ .id = "h", .prompt = prompts[i], .max_new = 24, .eos = &.{96}, .draft_hint = &hints[i - constrained] });
            }
        }
        defer for (streams[0..count]) |*s| s.deinit(gpa);
        for (streams[0..count]) |*s| try engine.addStream(s);
        while (engine.activeCount() > 0) try engine.step();
        try std.testing.expectEqual(constrained >= 4, engine.grammar_workers.pool != null);
        try std.testing.expect(spy.hinted_rows > 0);
        try std.testing.expectEqual(@as(usize, most), spy.widest_round);
        try std.testing.expectEqual(@as(usize, 0), spy.masked_hints);
        try std.testing.expectEqual(constrained > 0, spy.masked_windows > 0);
        for (alone[0..count], streams[0..count]) |tokens, *s| try std.testing.expectEqualSlices(u32, tokens, s.emitted());
    }
}
