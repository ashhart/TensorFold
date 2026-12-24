//! Unit and DFlash-2 state-sync tests for greedy tail pattern extrapolation, partial accept, and rollback.
const std = @import("std");
const tp = @import("tail_pattern.zig");
const SuffixLookup = @import("proposer.zig").SuffixLookup;
const Config = @import("config.zig").Config;
const Model = @import("config.zig").Model;
const Cost = @import("config.zig").Cost;
const Engine = @import("engine.zig").Engine;
const sm = @import("stream.zig");
const be = @import("backend.zig");
const fake = @import("fake.zig");
const Drafted = @import("drafted.zig").Drafted;
const fixture = @import("drafted_test.zig");

const t = std.testing;
const gpa = t.allocator;

test "tail_pattern: strict greedy and unmasked eligibility gate" {
    try t.expect(tp.eligible(null, false));
    try t.expect(tp.eligible(.{ .seed = 0, .temperature = 0.0 }, false));
    try t.expect(!tp.eligible(.{ .seed = 0, .temperature = 0.01 }, false));
    try t.expect(!tp.eligible(.{ .seed = 7, .temperature = 0.8 }, false));
    try t.expect(!tp.eligible(null, true));
    try t.expect(!tp.eligible(.{ .seed = 0, .temperature = 0.0 }, true));
}

test "tail_pattern: extrapolates repeat, periodic cycle, tail-truncated suffix cycle, and bounded constant step" {
    var pat: tp.TailPattern = .{};
    try t.expectEqual(@as(usize, 0), (try pat.proposeAfter(&.{ 9, 9, 9, 9, 9 }, &.{}, 15)).len);
    const rep = try pat.proposeAfter(&.{ 3, 9, 9, 9, 9, 9, 9 }, &.{}, 15);
    try t.expectEqual(@as(usize, 15), rep.len);
    for (rep) |v| try t.expectEqual(@as(u32, 9), v);

    const cyc = try pat.proposeAfter(&.{ 100, 4, 5, 6, 4, 5 }, &.{6}, 10);
    try t.expectEqualSlices(u32, &.{ 4, 5, 6, 4, 5, 6, 4, 5, 6, 4 }, cyc);

    var base = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6 });
    defer base.deinit();
    var wrap = tp.Wrapper.init(base.proposer());
    const cyc3 = [_]u32{ 90, 4, 5, 6, 4, 5, 6, 4, 5, 6 };
    try t.expectEqual(@as(usize, 3), (try base.propose(&cyc3, 15)).len);
    const ext = try wrap.proposer().propose(&cyc3, 15);
    try t.expectEqual(@as(usize, 15), ext.len);
    try t.expectEqualSlices(u32, &.{ 4, 5, 6, 4, 5, 6, 4, 5, 6, 4, 5, 6, 4, 5, 6 }, ext);

    const asc = try pat.proposeAfter(&.{ 22, 10, 11, 12, 13 }, &.{}, 15);
    try t.expectEqualSlices(u32, &.{ 14, 15, 16, 17, 18, 19, 20, 21, 22 }, asc);
    const desc = try pat.proposeAfter(&.{ 40, 10, 8, 6, 4 }, &.{}, 15);
    try t.expectEqualSlices(u32, &.{ 2, 0 }, desc);
    try t.expectEqual(@as(usize, 0), (try pat.proposeAfter(&.{ 10, 11, 12, 13 }, &.{}, 15)).len);

    // Strided constant-step (S=3, e.g. BPE lettered/numbered lines `[sep, letter, suffix]`):
    const strided = try pat.proposeAfter(&.{ 500, 100, 45, 200, 100, 46, 200, 100, 47, 200, 100, 48 }, &.{200}, 9);
    try t.expectEqualSlices(u32, &.{ 100, 49, 200, 100, 50, 200, 100, 51, 200 }, strided);

    // Silence window: 2 consecutive zero-accept observations silence proposals for 8 asks, then recover.
    pat.observe(5, 0);
    pat.observe(5, 0);
    for (0..8) |_| try t.expectEqual(@as(usize, 0), (try pat.proposeAfter(&.{ 22, 10, 11, 12, 13 }, &.{}, 15)).len);
    try t.expectEqual(@as(usize, 9), (try pat.proposeAfter(&.{ 22, 10, 11, 12, 13 }, &.{}, 15)).len);
}

const ScriptOracle = struct {
    script: []const u32,
    features_buf: [512]u32 = @splat(0),
    lens: std.AutoHashMapUnmanaged(*const sm.Stream, usize) = .empty,
    verify_calls: usize = 0,
    wide_calls: usize = 0, // windows of 64 rows
    wide_whole: usize = 0, // and those whose every draft was the script's own token
    keep_calls: usize = 0,
    drawn: [512]u32 = @splat(0),
    next_h: u64 = 0,

    fn deinit(o: *ScriptOracle) void {
        o.lens.deinit(gpa);
    }

    fn backend(o: *ScriptOracle) be.Backend {
        return .{
            .ptr = o,
            .chunk_invariant = true,
            .vtable = &.{
                .prefill = prefill,
                .first = first,
                .queue = queue,
                .read = read,
                .verify = verify,
                .keep = keep,
                .draft = draftNone,
                .prepare_features = prep,
                .features = features,
                .release = release,
            },
        };
    }

    fn self(ptr: *anyopaque) *ScriptOracle {
        return @ptrCast(@alignCast(ptr));
    }

    fn tokenAt(o: *const ScriptOracle, pos_after: usize) u32 {
        return if (pos_after < o.script.len) o.script[pos_after] else 95;
    }

    fn recordFeature(o: *ScriptOracle, pos: usize, tok: u32) void {
        if (pos < o.features_buf.len) o.features_buf[pos] = tok;
    }

    fn pushHandle(o: *ScriptOracle, tok: u32) u64 {
        const h = o.next_h;
        o.next_h += 1;
        o.drawn[@intCast(h % o.drawn.len)] = tok;
        return h;
    }

    fn prefill(ptr: *anyopaque, s: *sm.Stream) anyerror!void {
        const o = self(ptr);
        const p = s.prompt();
        for (p, 0..) |tok, i| o.recordFeature(i, tok);
        try o.lens.put(gpa, s, p.len);
    }

    fn first(ptr: *anyopaque, _: *sm.Stream, pos: u64) anyerror!u64 {
        const o = self(ptr);
        return o.pushHandle(o.tokenAt(@intCast(pos)));
    }

    fn queue(ptr: *anyopaque, s: *sm.Stream, feed: be.Feed, pos: u64) anyerror!u64 {
        const o = self(ptr);
        const tok = switch (feed) {
            .value => |v| v,
            .handle => |h| try read(ptr, h),
        };
        o.recordFeature(@intCast(pos - 1), tok);
        try o.lens.put(gpa, s, @intCast(pos));
        return o.pushHandle(o.tokenAt(@intCast(pos)));
    }

    fn read(ptr: *anyopaque, h: u64) anyerror!u32 {
        const o = self(ptr);
        return o.drawn[@intCast(h % o.drawn.len)];
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const o = self(ptr);
        o.verify_calls += 1;
        for (windows, out) |w, res| {
            const base = o.lens.get(w.stream).?;
            o.recordFeature(base, w.pending);
            res.sampled[0] = o.tokenAt(base + 1);
            var landed: usize = 0;
            for (w.tokens, 0..) |dtok, i| {
                o.recordFeature(base + 1 + i, dtok);
                res.drafts[i] = dtok;
                res.sampled[1 + i] = o.tokenAt(base + 2 + i);
                landed += @intFromBool(dtok == res.sampled[i]);
            }
            if (w.rows() > 64) return error.WiderThanAPattern;
            if (w.rows() == 64) o.wide_calls += 1;
            if (w.rows() == 64 and landed == 63) o.wide_whole += 1;
            try o.lens.put(gpa, w.stream, base + w.rows());
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const o = self(ptr);
        o.keep_calls += 1;
        for (windows, paths) |w, path| {
            const cur = o.lens.get(w.stream).?;
            const start = cur - w.rows();
            try o.lens.put(gpa, w.stream, start + path.len);
        }
    }

    fn draftNone(_: *anyopaque, _: []const be.DraftRequest) anyerror!void {}
    fn prep(_: *anyopaque, _: []const u32) anyerror!void {}

    fn features(ptr: *anyopaque, _: *sm.Stream, _: []const u32, start: u64, count: u32) anyerror!be.Features {
        const o = self(ptr);
        return .{
            .space = .host,
            .dtype = .u32,
            .row_bytes = 4,
            .rows = count,
            .buffer = @intFromPtr(&o.features_buf),
            .offset = start * 4,
        };
    }

    fn release(ptr: *anyopaque, s: *sm.Stream) void {
        _ = self(ptr).lens.remove(s);
    }
};

fn buildScript() [80]u32 {
    var s: [80]u32 = @splat(0);
    s[0] = 94;
    s[1] = 1;
    s[2] = 2;
    s[3] = 3;
    s[4] = 10;
    s[5] = 11;
    for (6..28) |i| s[i] = @intCast(6 + i);
    s[28] = 50;
    const tail_seq = [_]u32{
        60, 61, 62, 60, 61, 62,
        60, 61, 62, 60, 61, 62,
        60, 61, 62, 60, 61, 62,
        77, 81, 79, 84, 78, 86,
        82, 89, 83, 91,
    };
    for (tail_seq, 0..) |v, k| s[29 + k] = v;
    for (29 + tail_seq.len..s.len) |i| s[i] = @intCast(40 + (i % 17));
    return s;
}

test "tail_pattern + DFlash-2 skip: 0-ULP plain parity across skipped drafts, partial accept, and mismatch rollback" {
    const script = buildScript();
    const prompt = script[0..6];
    const gen_tokens: u32 = 58;
    const costs = [_]Cost{ .{ .width = 1, .ms = 10.0 }, .{ .width = 16, .ms = 10.5 } };
    const base_model: Model = .{
        .exact_width = 16,
        .first_copy_rows = 16,
        .copy_drafts = true,
        .root_copies = true,
        .copy_match = 6,
        .hidden_rows = true,
        .batch_rows = 16,
        .window_costs = &costs,
    };

    var plain_oracle: ScriptOracle = .{ .script = &script };
    defer plain_oracle.deinit();
    var plain_cfg = try Config.init(gpa, base_model, 16, 15);
    defer plain_cfg.deinit(gpa);
    var clock1: fake.FixedClock = .{};
    var plain_eng = Engine.init(gpa, &plain_cfg, plain_oracle.backend(), clock1.clock());
    defer plain_eng.deinit();
    var plain_s = try sm.Stream.init(gpa, .{ .id = "plain", .prompt = prompt, .max_new = gen_tokens, .drafts = false });
    defer plain_s.deinit(gpa);
    try plain_eng.addStream(&plain_s);
    while (plain_eng.activeCount() > 0) try plain_eng.step();

    var holds_without: u32 = 0;
    var holds_with: u32 = 0;
    for ([_]bool{ false, true }) |with_pattern| {
        var target_oracle: ScriptOracle = .{ .script = &script };
        defer target_oracle.deinit();
        var strict: fixture.Strict = .{ .inner = target_oracle.backend() };
        defer strict.deinit();
        var head: fixture.FakeDrafter = .{ .facts_ = .{ .depth = 6, .step_ms = 0.5 } };
        defer head.deinit();
        var wrapped = try Drafted.init(gpa, strict.backend(), head.drafter());
        defer wrapped.deinit();
        var cfg = try Config.init(gpa, wrapped.facts(base_model), 16, 15);
        defer cfg.deinit(gpa);
        var clock2: fake.FixedClock = .{};
        var eng = Engine.init(gpa, &cfg, wrapped.backend(), clock2.clock());
        defer eng.deinit();
        var lookup = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6 });
        defer lookup.deinit();
        var wrap = tp.Wrapper.init(lookup.proposer());
        const prop = if (with_pattern) wrap.proposer() else lookup.proposer();
        var s = try sm.Stream.init(gpa, .{ .id = "drafted", .prompt = prompt, .max_new = gen_tokens, .drafts = true, .proposer = prop });
        defer s.deinit(gpa);
        try eng.addStream(&s);
        while (eng.activeCount() > 0) {
            try eng.step();
            if (head.lanes.get(&s)) |dlane| {
                try t.expect(dlane.history.items.len <= s.context.items.len);
                try t.expectEqualSlices(u32, s.context.items[0..dlane.history.items.len], dlane.history.items);
            }
        }
        try t.expectEqualSlices(u32, plain_s.emitted(), s.emitted());
        if (with_pattern) holds_with = head.holds else holds_without = head.holds;
    }
    try t.expect(holds_with + 2 <= holds_without);
}

test "tail_pattern: attachable refuses headless, non-root-copy, priced, sampled, and constrained streams" {
    var base = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6 });
    defer base.deinit();
    const unpriced = base.proposer();
    const Priced = struct {
        fn propose(_: *anyopaque, _: []const u32, _: i64) ![]const u32 {
            return &.{};
        }
        fn match(_: *anyopaque) i64 {
            return 0;
        }
    };
    var dummy: u8 = 0;
    const priced: @import("proposer.zig").Proposer = .{
        .ptr = &dummy,
        .vtable = &.{ .propose = Priced.propose, .last_match = Priced.match, .priced = true },
    };

    var no_head = try Config.init(gpa, .{ .exact_width = 16, .root_copies = true }, 16, 15);
    defer no_head.deinit(gpa);
    try t.expect(!tp.attachable(&no_head, unpriced, null, false));

    var no_root = try Config.init(gpa, .{ .exact_width = 16, .mtp = true, .speculate = true, .drafts = 6 }, 16, 15);
    defer no_root.deinit(gpa);
    try t.expect(!tp.attachable(&no_root, unpriced, null, false));

    var full = try Config.init(gpa, .{ .exact_width = 16, .mtp = true, .speculate = true, .drafts = 6, .root_copies = true }, 16, 15);
    defer full.deinit(gpa);
    try t.expect(tp.attachable(&full, unpriced, null, false));
    try t.expect(tp.attachable(&full, unpriced, .{ .seed = 1, .temperature = 0.0 }, false));
    try t.expect(!tp.attachable(&full, priced, null, false));
    try t.expect(!tp.attachable(&full, unpriced, .{ .seed = 1, .temperature = 1.0 }, false));
    try t.expect(!tp.attachable(&full, unpriced, null, true));
}

test "tail_pattern: solo probe suppresses shared multi-stream extrapolation while keeping solo active" {
    const Flag = struct {
        solo: bool = false,
        fn check(ctx: *const anyopaque) bool {
            return @as(*const @This(), @ptrCast(@alignCast(ctx))).solo;
        }
    };
    var flag: Flag = .{ .solo = false };
    var base = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6 });
    defer base.deinit();
    var wrap = tp.Wrapper.initSolo(base.proposer(), .{ .ctx = &flag, .check = Flag.check });
    const prop = wrap.proposer();
    try t.expect(!prop.vtable.priced);

    const chat_num = [_]u32{ 30, 10, 11, 12, 13 };
    try t.expectEqual(@as(usize, 0), (try prop.propose(&chat_num, 15)).len);
    try t.expectEqual(@as(usize, 0), (try prop.proposeAfter(&chat_num, &.{14}, 15)).len);

    flag.solo = true;
    const solo_got = try prop.propose(&chat_num, 15);
    try t.expectEqualSlices(u32, &.{ 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28 }, solo_got);
}

test "tail_pattern: lazy incremental upperBound skips 8192-token prose scan and backs off on 1-of-15 partial misses" {
    var pat: tp.TailPattern = .{};
    var history = try gpa.alloc(u32, 8200);
    defer gpa.free(history);
    for (history[0..8192], 0..) |*tok, i| tok.* = @intCast(100 + ((i * 73 + (i / 7) * 19) % 997));
    history[0] = 4000;

    // Non-strided 8192-token prose round touches neither upperBound nor the prompt prefix.
    try t.expectEqual(@as(usize, 0), (try pat.proposeAfter(history[0..8192], &.{}, 15)).len);
    try t.expectEqual(@as(usize, 0), pat.scanned_len);

    // First strided tail scans the prefix once; the next appended token advances incrementally in O(1).
    history[8192] = 50;
    history[8193] = 51;
    history[8194] = 52;
    history[8195] = 53;
    try t.expectEqual(@as(usize, 15), (try pat.proposeAfter(history[0..8196], &.{}, 15)).len);
    try t.expectEqual(@as(usize, 8196), pat.scanned_len);
    try t.expectEqual(@as(u32, 4000), pat.history_max);

    history[8196] = 5000;
    try t.expectEqual(@as(usize, 0), (try pat.proposeAfter(history[0..8197], &.{}, 15)).len);
    try t.expectEqual(@as(usize, 8196), pat.scanned_len);
    try t.expectEqual(@as(usize, 15), (try pat.proposeAfter(history[0..8197], &.{ 53, 54, 55, 56 }, 15)).len);
    try t.expectEqual(@as(usize, 8197), pat.scanned_len);
    try t.expectEqual(@as(u32, 5000), pat.history_max);

    // Two consecutive 1-of-15 partial-accept misses trigger the 8-ask silence backoff window.
    pat.observe(15, 1);
    pat.observe(15, 1);
    for (0..8) |_| {
        try t.expectEqual(@as(usize, 0), (try pat.proposeAfter(history[0..8196], &.{}, 15)).len);
    }
    try t.expectEqual(@as(usize, 15), (try pat.proposeAfter(history[0..8196], &.{}, 15)).len);
}

/// `step[lane]` more than the token a stride earlier, from `first[lane]` on; the head token is the largest id.
fn fillPattern(out: []u32, largest: u32, first: []const u32, step: []const u32) void {
    out[0] = largest;
    for (out[1..], 0..) |*tok, i| tok.* = first[i % first.len] + step[i % first.len] * @as(u32, @intCast(i / first.len));
}

const Shape = struct { first: []const u32, step: []const u32 };
const shapes = [_]Shape{
    .{ .first = &.{9}, .step = &.{0} },
    .{ .first = &.{ 60, 61, 62 }, .step = &.{ 0, 0, 0 } },
    .{ .first = &.{100}, .step = &.{1} },
    .{ .first = &.{ 700, 44 }, .step = &.{ 1, 0 } },
};

test "tail_pattern: a pattern held for two wide windows drafts 63 tokens at once, one token less drafts 15" {
    var history: [320]u32 = undefined;
    for (shapes) |shape| {
        fillPattern(&history, 5000, shape.first, shape.step);
        var pat: tp.TailPattern = .{};
        pat.widen(64);
        try t.expectEqualSlices(u32, history[128..143], try pat.proposeAfter(history[0..128], &.{}, 127));
        try t.expectEqualSlices(u32, history[129..192], try pat.proposeAfter(history[0..128], history[128..129], 63));
        try t.expectEqualSlices(u32, history[200..263], try pat.proposeAfter(history[0..200], &.{}, 127));
        // A reply with no room for the whole window, and a family that asks for none, keep today's 15.
        try t.expectEqualSlices(u32, history[200..215], try pat.proposeAfter(history[0..200], &.{}, 62));
        var plain: tp.TailPattern = .{};
        plain.widen(16);
        try t.expectEqualSlices(u32, history[200..215], try plain.proposeAfter(history[0..200], &.{}, 127));
    }
    // A count never drafts an id past the history's largest: 62 left are not a whole window, 63 are.
    fillPattern(&history, 100 + 198 + 62, shapes[2].first, shapes[2].step);
    var count: tp.TailPattern = .{};
    count.widen(64);
    try t.expectEqualSlices(u32, history[200..215], try count.proposeAfter(history[0..200], &.{}, 127));
    history[0] += 1;
    try t.expectEqualSlices(u32, history[200..263], try count.proposeAfter(history[0..200], &.{}, 127));
}

test "tail_pattern: a missed wide window doubles the run the next one needs, whole and narrow windows do not" {
    var history: [320]u32 = undefined;
    fillPattern(&history, 5000, shapes[1].first, shapes[1].step);
    var pat: tp.TailPattern = .{};
    pat.widen(64);
    pat.observe(63, 63);
    pat.observe(15, 9);
    try t.expectEqual(@as(usize, 63), (try pat.proposeAfter(history[0..129], &.{}, 127)).len);
    pat.observe(63, 20);
    try t.expectEqual(@as(usize, 15), (try pat.proposeAfter(history[0..256], &.{}, 127)).len);
    try t.expectEqual(@as(usize, 63), (try pat.proposeAfter(history[0..257], &.{}, 127)).len);
}

test "tail_pattern: a verbatim copy of one 16-token cycle gives way to the wide window that repeats it" {
    var history: [200]u32 = undefined;
    for (&history, 0..) |*tok, i| tok.* = @intCast(300 + 7 * (i % 16));
    var base = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6 });
    defer base.deinit();
    var wrap = tp.Wrapper.init(base.proposer());
    try t.expectEqual(@as(usize, 16), (try wrap.proposer().propose(&history, 63)).len);
    wrap.tail.widen(64);
    const got = try wrap.proposer().propose(&history, 63);
    try t.expectEqual(@as(usize, 63), got.len);
    for (got, history.len..) |tok, i| try t.expectEqual(@as(u32, @intCast(300 + 7 * (i % 16))), tok);
}

test "tail_pattern: 64-row windows keep plain decode's tokens through a whole landing and a miss inside one" {
    const costs = [_]Cost{ .{ .width = 1, .ms = 10.0 }, .{ .width = 16, .ms = 10.5 }, .{ .width = 64, .ms = 32.0 } };
    for (shapes) |shape| {
        // 240 pattern tokens, then ids that follow no pattern
        var script: [400]u32 = undefined;
        for (&script, 0..) |*tok, i| tok.* = @intCast(2000 + (i * 73 + (i / 7) * 19) % 997);
        fillPattern(script[10..251], 5000, shape.first, shape.step);
        const prompt = script[0..6];
        var calls: [2]usize = undefined;
        var holds: [2]u32 = undefined;
        for ([_]u32{ 0, 64 }, &calls, &holds) |pattern_rows, *called, *held| {
            var target: ScriptOracle = .{ .script = &script };
            defer target.deinit();
            var strict: fixture.Strict = .{ .inner = target.backend() };
            defer strict.deinit();
            var head: fixture.FakeDrafter = .{ .facts_ = .{ .depth = 6, .step_ms = 0.5 } };
            defer head.deinit();
            var wrapped = try Drafted.init(gpa, strict.backend(), head.drafter());
            defer wrapped.deinit();
            var cfg = try Config.init(gpa, wrapped.facts(.{
                .exact_width = 128,
                .first_copy_rows = 64,
                .pattern_rows = pattern_rows,
                .root_copies = true,
                .copy_match = 6,
                .hidden_rows = true,
                .batch_rows = 128,
                .window_costs = &costs,
            }), 128, 127);
            defer cfg.deinit(gpa);
            var clock: fake.FixedClock = .{};
            var eng = Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
            defer eng.deinit();
            var lookup = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6 });
            defer lookup.deinit();
            var wrap = tp.Wrapper.init(lookup.proposer());
            wrap.tail.widen(cfg.pattern_rows);
            var s = try sm.Stream.init(gpa, .{ .id = "wide", .prompt = prompt, .max_new = 380, .drafts = true, .proposer = wrap.proposer() });
            defer s.deinit(gpa);
            try eng.addStream(&s);
            while (eng.activeCount() > 0) {
                try eng.step();
                const dlane = head.lanes.get(&s) orelse continue;
                try t.expectEqualSlices(u32, s.context.items[0..dlane.history.items.len], dlane.history.items);
            }
            // plain decode of this target is the script itself
            try t.expectEqualSlices(u32, script[prompt.len..][0..380], s.emitted());
            try t.expectEqual(@as(usize, if (pattern_rows == 0) 0 else 2), target.wide_calls);
            try t.expectEqual(@as(usize, if (pattern_rows == 0) 0 else 1), target.wide_whole);
            called.* = target.verify_calls;
            held.* = head.holds;
        }
        try t.expect(calls[1] < calls[0]);
        try t.expect(holds[1] <= holds[0]);
    }
}
