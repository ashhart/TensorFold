//! Drafted wrapper feature-hook forwarding and Recorded-over-Drafted parity without devices.
const std = @import("std");
const be = @import("backend.zig");
const Config = @import("config.zig").Config;
const Cost = @import("config.zig").Cost;
const Engine = @import("engine.zig").Engine;
const Model = @import("config.zig").Model;
const Stream = @import("stream.zig").Stream;
const Sampling = @import("sampling.zig").Sampling;
const SuffixLookup = @import("proposer.zig").SuffixLookup;
const fake = @import("fake.zig");
const Drafted = @import("drafted.zig").Drafted;
const rec = @import("recorder.zig");
const fixture = @import("drafted_test.zig");

const gpa = std.testing.allocator;
const io = std.testing.io;

var costs: [16]Cost = undefined;

fn baseModel() Model {
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 5.0 + 0.8 * @as(f64, @floatFromInt(w)) };
    return .{ .exact_width = 16, .mtp = false, .speculate = false, .window_costs = &costs, .hidden_rows = true, .batch_rows = 32, .max_streams = 8 };
}

test "drafted wrapper forwards prepare_features and features iff the target provides them" {
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var head: fixture.FakeDrafter = .{};
    defer head.deinit();

    const Spy = struct {
        inner: be.Backend,
        prepared: usize = 0,
        last_len: usize = 0,
        fetched: usize = 0,

        fn prep(p: *anyopaque, taps: []const u32) anyerror!void {
            const s: *@This() = @ptrCast(@alignCast(p));
            s.prepared += 1;
            s.last_len = taps.len;
        }
        fn feat(p: *anyopaque, st: *Stream, taps: []const u32, start: u64, count: u32) anyerror!be.Features {
            const s: *@This() = @ptrCast(@alignCast(p));
            s.fetched += 1;
            return s.inner.features(st, taps, start, count);
        }
        fn prefill(p: *anyopaque, st: *Stream) anyerror!void {
            return @as(*@This(), @ptrCast(@alignCast(p))).inner.prefill(st);
        }
        fn first(p: *anyopaque, st: *Stream, pos: u64) anyerror!u64 {
            return @as(*@This(), @ptrCast(@alignCast(p))).inner.first(st, pos);
        }
        fn queue(p: *anyopaque, st: *Stream, feed: be.Feed, pos: u64) anyerror!u64 {
            return @as(*@This(), @ptrCast(@alignCast(p))).inner.queue(st, feed, pos);
        }
        fn read(p: *anyopaque, h: u64) anyerror!u32 {
            return @as(*@This(), @ptrCast(@alignCast(p))).inner.read(h);
        }
        fn verify(p: *anyopaque, w: []const be.Window, o: []be.Verified) anyerror!void {
            return @as(*@This(), @ptrCast(@alignCast(p))).inner.verify(w, o);
        }
        fn keep(p: *anyopaque, w: []const be.Window, paths: []const []const u32) anyerror!void {
            return @as(*@This(), @ptrCast(@alignCast(p))).inner.keep(w, paths);
        }
        fn draft(p: *anyopaque, r: []const be.DraftRequest) anyerror!void {
            return @as(*@This(), @ptrCast(@alignCast(p))).inner.draft(r);
        }
        fn release(p: *anyopaque, st: *Stream) void {
            @as(*@This(), @ptrCast(@alignCast(p))).inner.release(st);
        }
    };

    var spy: Spy = .{ .inner = target.backend() };
    var with_hooks: be.Backend.VTable = .{
        .prefill = Spy.prefill,
        .first = Spy.first,
        .queue = Spy.queue,
        .read = Spy.read,
        .verify = Spy.verify,
        .keep = Spy.keep,
        .draft = Spy.draft,
        .prepare_features = Spy.prep,
        .features = Spy.feat,
        .release = Spy.release,
    };
    var wrapped = try Drafted.init(gpa, .{ .ptr = &spy, .vtable = &with_hooks }, head.drafter());
    defer wrapped.deinit();
    try std.testing.expectEqual(@as(usize, 1), spy.prepared);
    const wb = wrapped.backend();
    try std.testing.expect(wb.vtable.prepare_features != null);
    try std.testing.expect(wb.vtable.features != null);

    const lens_taps = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
    try wb.vtable.prepare_features.?(wb.ptr, &lens_taps);
    try std.testing.expectEqual(@as(usize, 2), spy.prepared);
    try std.testing.expectEqual(@as(usize, 12), spy.last_len);

    var stream = try Stream.init(gpa, .{ .id = "s", .prompt = &.{ 3, 1, 4, 1, 5 }, .max_new = 4, .eos = &.{96} });
    defer stream.deinit(gpa);
    try wb.prefill(&stream);
    defer wb.release(&stream);
    const f = try wb.features(&stream, &lens_taps, 0, 5);
    try std.testing.expectEqual(@as(u32, 5), f.rows);
    try std.testing.expectEqual(be.Features.Space.host, f.space);
    try std.testing.expect(spy.fetched >= 1);

    var without_hooks = target.backend().vtable.*;
    without_hooks.prepare_features = null;
    without_hooks.features = null;
    var bare = try Drafted.init(gpa, .{ .ptr = &target, .vtable = &without_hooks }, head.drafter());
    defer bare.deinit();
    const bb = bare.backend();
    try std.testing.expect(bb.vtable.prepare_features == null);
    try std.testing.expect(bb.vtable.features == null);
}

const Files = struct {
    tok: []u8,
    pos: []u8,
    kind: []u8,
    st: []u8,
    json: []u8,

    fn read(a: std.mem.Allocator, base: []const u8) !Files {
        var f: Files = undefined;
        inline for (.{ "tok", "pos", "kind", "st", "json" }) |ext| {
            const path = try std.fmt.allocPrint(a, "{s}.{s}", .{ base, ext });
            @field(f, ext) = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 24));
        }
        return f;
    }
};

const RunResult = struct {
    tokens: [][]u32,
    files: []Files,
};

fn runCase(a: std.mem.Allocator, drafted: bool, record: bool, stepped: bool, sampling: ?Sampling, restored: u32) !RunResult {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var target: fake.Fake = .{ .gpa = gpa, .prefill_chunks = if (stepped) 3 else 0 };
    defer target.deinit();
    var head: fixture.FakeDrafter = .{};
    defer head.deinit();
    const base_backend = if (stepped) target.stepped() else target.backend();
    var wrapped: ?Drafted = if (drafted) try Drafted.init(gpa, base_backend, head.drafter()) else null;
    defer if (wrapped) |*w| w.deinit();
    const served = if (wrapped) |*w| w.backend() else base_backend;
    const facts = if (wrapped) |*w| w.facts(baseModel()) else baseModel();
    var cfg = try Config.init(gpa, facts, 16, 15);
    defer cfg.deinit(gpa);
    const lens_taps = [_]u32{ 0, 2, 5, 8, 11, 14, 17, 20, 22 };
    var recorder: ?rec.Recorder = if (record) try rec.Recorder.init(gpa, io, dir, &lens_taps) else null;
    defer if (recorder) |*r| r.deinit();
    if (recorder) |*r| r.floor = 0;
    var recorded: ?rec.Recorded = if (recorder) |*r| try rec.Recorded.init(served, r) else null;
    const active_backend = if (recorded) |*r| r.backend() else served;
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, active_backend, clock.clock());
    defer engine.deinit();

    const prompts = [_][]const u32{
        &.{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9 },
        &.{ 2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9 },
    };
    var streams: [prompts.len]Stream = undefined;
    var proposers: [prompts.len]SuffixLookup = undefined;
    var kept: [prompts.len]?*anyopaque = .{ null, null };
    defer for (kept) |k| if (k) |saved| target.drop(saved);
    for (prompts, &streams, &proposers, &kept, 0..) |p, *s, *pr, *k, idx| {
        const res = if (idx == 0) restored else 0;
        if (res > 0) {
            var early = try Stream.init(gpa, .{ .id = "early", .prompt = p[0..res], .max_new = 1, .eos = &.{96} });
            defer early.deinit(gpa);
            const tb = target.backend();
            try tb.prefill(&early);
            k.* = try target.save(&early, res);
            tb.release(&early);
        }
        pr.* = try SuffixLookup.init(gpa, .{ .min_match = 4 });
        s.* = try Stream.init(gpa, .{
            .id = if (idx == 0) "s0" else "s1",
            .prompt = p,
            .max_new = 24,
            .eos = &.{96},
            .sampling = sampling,
            .drafts = drafted,
            .proposer = pr.proposer(),
            .reuse = .{ .saved = k.*, .at = res },
        });
    }
    defer for (&streams, &proposers) |*s, *pr| {
        s.deinit(gpa);
        pr.deinit();
    };
    for (&streams) |*s| if (stepped) {
        var first_step = true;
        while (!try engine.fillStream(s, first_step)) first_step = false;
    } else try engine.addStream(s);
    while (engine.activeCount() > 0) try engine.step();

    const tokens = try a.alloc([]u32, streams.len);
    for (tokens, &streams) |*o, *s| o.* = try a.dupe(u32, s.emitted());
    var files: []Files = &.{};
    if (recorder) |*r| {
        files = try a.alloc(Files, streams.len);
        for (files, 0..) |*f, n| {
            const base = try std.fmt.allocPrint(a, "{s}/{s}/{d}", .{ dir, r.name, n });
            f.* = try Files.read(a, base);
        }
    }
    return .{ .tokens = tokens, .files = files };
}

test "recorded taps and emitted tokens match identically with and without speculative drafting" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const sampled: Sampling = .{ .seed = 11, .temperature = 0.7, .top_k = 0, .top_p = 0.95 };
    for ([_]?Sampling{ null, sampled }) |samp| for ([_]bool{ false, true }) |stepped| for ([_]u32{ 0, 6 }) |restored| {
        const plain_off = try runCase(a, false, false, stepped, samp, restored);
        const plain_on = try runCase(a, false, true, stepped, samp, restored);
        const draft_off = try runCase(a, true, false, stepped, samp, restored);
        const draft_on = try runCase(a, true, true, stepped, samp, restored);
        for (0..plain_off.tokens.len) |i| {
            try std.testing.expectEqualSlices(u32, plain_off.tokens[i], plain_on.tokens[i]);
            try std.testing.expectEqualSlices(u32, plain_off.tokens[i], draft_off.tokens[i]);
            try std.testing.expectEqualSlices(u32, draft_off.tokens[i], draft_on.tokens[i]);
            try std.testing.expectEqualSlices(u8, plain_on.files[i].tok, draft_on.files[i].tok);
            try std.testing.expectEqualSlices(u8, plain_on.files[i].pos, draft_on.files[i].pos);
            try std.testing.expectEqualSlices(u8, plain_on.files[i].kind, draft_on.files[i].kind);
            try std.testing.expectEqualSlices(u8, plain_on.files[i].st, draft_on.files[i].st);
            try std.testing.expectEqualStrings(plain_on.files[i].json, draft_on.files[i].json);
        }
    };
}
