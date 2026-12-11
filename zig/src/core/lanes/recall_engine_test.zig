//! Recall in the round loop on the fake target: copies and grafts from a populated record change no token.
const std = @import("std");
const Config = @import("config.zig").Config;
const Engine = @import("engine.zig").Engine;
const sm = @import("stream.zig");
const fake = @import("fake.zig");
const recall = @import("recall.zig");
const SuffixLookup = @import("proposer.zig").SuffixLookup;
const Proposer = @import("proposer.zig").Proposer;
const win = @import("windows.zig");
const Sampling = @import("sampling.zig").Sampling;

const gpa = std.testing.allocator;

const Case = struct { prompt: []const u32, max_new: u32 = 120, sampling: ?Sampling = null, drafts: bool = true };

const Opts = struct { lone_copies: bool = true, fill_lanes: u32 = 0, own_copies: bool = true, copies: bool = true };

const Out = struct {
    emitted: [][]u32,
    rounds: u64 = 0,
    proposals: u64 = 0, // Recall's copies offered, and their ids landed
    accepted: u64 = 0,
    recall_kept: u64 = 0, // graft rows kept, all sources

    fn deinit(o: Out) void {
        for (o.emitted) |e| gpa.free(e);
        gpa.free(o.emitted);
    }
};

fn model(o: Opts) !Config {
    var costs: [16]@import("config.zig").Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 5.0 + 0.8 * @as(f64, @floatFromInt(w)) };
    var cfg = try Config.init(gpa, .{
        .exact_width = 16,
        .gpu_tokens = true,
        .mtp = true,
        .speculate = true,
        .speculate_early = false,
        .drafts = 4,
        .window_costs = &costs,
        .mtp_step_ms = 0.5,
        .hidden_rows = true,
        .batch_rows = 32,
        .max_streams = 8,
        .draft_streams = true,
        .lone_copies = o.lone_copies,
    }, 16, 15);
    cfg.fill_lanes = o.fill_lanes;
    if (!o.copies) cfg.max_copy = 0; // no copy windows: the head's chain every round, grafts beside it
    return cfg;
}

/// Every case admitted together and stepped until done, each stream reading `shared` when given.
fn run(cases: []const Case, shared: ?*recall.Shared, o: Opts) !Out {
    var cfg = try model(o);
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa, .ranked = o.fill_lanes > 0 };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    const streams = try gpa.alloc(sm.Stream, cases.len);
    defer gpa.free(streams);
    const proposers = try gpa.alloc(SuffixLookup, cases.len);
    defer gpa.free(proposers);
    const readers = try gpa.alloc(recall.Reader, cases.len);
    defer gpa.free(readers);
    for (cases, streams, proposers, readers) |c, *s, *p, *r| {
        p.* = try SuffixLookup.init(gpa, .{ .min_match = 4 });
        r.* = .{ .gpa = gpa, .shared = shared orelse undefined };
        s.* = try sm.Stream.init(gpa, .{
            .id = "s",
            .prompt = c.prompt,
            .max_new = c.max_new,
            .eos = &.{96},
            .sampling = c.sampling,
            .drafts = c.drafts,
            .proposer = if (o.own_copies) p.proposer() else null,
            .recall = if (shared != null) r else null,
        });
    }
    defer for (streams, proposers, readers) |*s, *p, *r| {
        s.deinit(gpa);
        p.deinit();
        r.deinit();
    };
    for (streams) |*s| try engine.addStream(s);
    while (engine.activeCount() > 0) try engine.step();
    var out: Out = .{ .emitted = try gpa.alloc([]u32, cases.len) };
    for (out.emitted, streams, readers) |*e, *s, r| {
        e.* = try gpa.dupe(u32, s.emitted());
        out.rounds += s.rounds;
        out.proposals += r.proposals;
        out.accepted += r.accepted;
        out.recall_kept += s.branch_accepted;
    }
    return out;
}

fn prompt(comptime n: usize, seed: u32) [n]u32 {
    var out: [n]u32 = undefined;
    var x: u32 = seed;
    for (&out) |*t| {
        x = x *% 1103515245 +% 12345;
        t.* = (x >> 16) % 90; // under the eos id 96
    }
    return out;
}

/// The record as the server writes it: the prompt, then its last 32 ids with the reply.
fn remember(shared: *recall.Shared, p: []const u32, reply: []const u32) !void {
    try shared.record.add(p);
    var seg: std.ArrayList(u32) = .empty;
    defer seg.deinit(gpa);
    try seg.appendSlice(gpa, p[p.len -| 32..]);
    try seg.appendSlice(gpa, reply);
    try shared.record.add(seg.items);
}

fn newShared() !recall.Shared {
    return .{ .io = std.testing.io, .record = try recall.Record.init(gpa, 16) };
}

test "a repeated request copies its earlier reply from the record: the same tokens, fewer rounds, greedy and sampled" {
    const p = prompt(40, 7);
    for ([_]?Sampling{ null, .{ .seed = 99, .temperature = 0.8 } }) |sampling| {
        const plain = try run(&.{.{ .prompt = &p, .sampling = sampling, .drafts = false }}, null, .{});
        defer plain.deinit();
        const before = try run(&.{.{ .prompt = &p, .sampling = sampling }}, null, .{});
        defer before.deinit();
        try std.testing.expectEqualSlices(u32, plain.emitted[0], before.emitted[0]);
        var shared = try newShared();
        defer shared.record.deinit();
        try remember(&shared, &p, plain.emitted[0]);
        const with = try run(&.{.{ .prompt = &p, .sampling = sampling }}, &shared, .{});
        defer with.deinit();
        try std.testing.expectEqualSlices(u32, plain.emitted[0], with.emitted[0]);
        try std.testing.expect(with.accepted > 0 and with.rounds < before.rounds);
    }
}

test "a lone stream whose family keeps context copies off still takes Recall's when they pay, exactly" {
    const p = prompt(48, 3);
    const plain = try run(&.{.{ .prompt = &p, .drafts = false }}, null, .{ .lone_copies = false });
    defer plain.deinit();
    const before = try run(&.{.{ .prompt = &p }}, null, .{ .lone_copies = false });
    defer before.deinit();
    var shared = try newShared();
    defer shared.record.deinit();
    try remember(&shared, &p, plain.emitted[0]);
    const with = try run(&.{.{ .prompt = &p }}, &shared, .{ .lone_copies = false });
    defer with.deinit();
    try std.testing.expectEqualSlices(u32, plain.emitted[0], with.emitted[0]);
    try std.testing.expect(with.accepted > 0 and with.rounds < before.rounds);
}

test "concurrent streams reading one record each equal their one-token reply" {
    const ps = [_][40]u32{ prompt(40, 11), prompt(40, 12), prompt(40, 13) };
    var shared = try newShared();
    defer shared.record.deinit();
    var plains: [3][]u32 = undefined;
    var outs: [3]Out = undefined;
    for (&ps, &plains, &outs) |*p, *x, *o| {
        o.* = try run(&.{.{ .prompt = p, .drafts = false }}, null, .{});
        x.* = o.emitted[0];
        try remember(&shared, p, x.*);
    }
    defer for (outs) |o| o.deinit();
    const together = try run(&.{ .{ .prompt = &ps[0] }, .{ .prompt = &ps[1] }, .{ .prompt = &ps[2] } }, &shared, .{});
    defer together.deinit();
    for (plains, together.emitted) |want, got| try std.testing.expectEqualSlices(u32, want, got);
    try std.testing.expect(together.accepted > 0);
}

test "a hostile record of near-miss continuations changes no token, and its bands back off" {
    const p = prompt(40, 21);
    const plain = try run(&.{.{ .prompt = &p, .drafts = false }}, null, .{});
    defer plain.deinit();
    const reply = plain.emitted[0];
    var shared = try newShared();
    defer shared.record.deinit();
    var seg: std.ArrayList(u32) = .empty;
    defer seg.deinit(gpa);
    var j: usize = reply.len - 12;
    while (j > 0) { // the true text to j, a wrong id, then the truth: the newest match always misses at once
        j -= 1;
        seg.clearRetainingCapacity();
        try seg.appendSlice(gpa, &p);
        try seg.appendSlice(gpa, reply[0..j]);
        try seg.append(gpa, (reply[j] + 1) % 90);
        try seg.appendSlice(gpa, reply[j + 1 .. j + 12]);
        try shared.record.add(seg.items);
    }
    const alone: Opts = .{ .own_copies = false }; // Recall's copies only, so every one of them meets the hostile record
    const before = try run(&.{.{ .prompt = &p }}, null, alone);
    defer before.deinit();
    const with = try run(&.{.{ .prompt = &p }}, &shared, alone);
    defer with.deinit();
    try std.testing.expectEqualSlices(u32, reply, with.emitted[0]);
    try std.testing.expectEqual(@as(u64, 0), with.accepted);
    try std.testing.expect(with.proposals <= 6 and with.rounds <= before.rounds + 2); // a few misses, then priced out
    try std.testing.expect(shared.rates.rate(recall.bands.len - 1) < 0.7); // its matches are all 64 ids long
    const again = try run(&.{.{ .prompt = &p }}, &shared, alone); // a later request meets the backed-off band
    defer again.deinit();
    try std.testing.expectEqualSlices(u32, reply, again.emitted[0]);
    try std.testing.expect(again.proposals < with.proposals and again.rounds <= before.rounds + 1);
}

test "Recall's continuations graft beside the head's chain and keep the reply's tokens" {
    const p = prompt(40, 31);
    const o: Opts = .{ .fill_lanes = 12, .copies = false };
    const plain = try run(&.{.{ .prompt = &p, .drafts = false }}, null, o);
    defer plain.deinit();
    const before = try run(&.{.{ .prompt = &p }}, null, o);
    defer before.deinit();
    try std.testing.expectEqualSlices(u32, plain.emitted[0], before.emitted[0]);
    var shared = try newShared();
    defer shared.record.deinit();
    try remember(&shared, &p, plain.emitted[0]);
    const with = try run(&.{.{ .prompt = &p }}, &shared, o);
    defer with.deinit();
    try std.testing.expectEqualSlices(u32, plain.emitted[0], with.emitted[0]);
    try std.testing.expect(with.recall_kept > before.recall_kept and with.rounds < before.rounds);
}

/// A proposer that gives `out` whatever the context, its match always 0; `priced`: Proposer.VTable.priced.
const Stub = struct {
    out: []const u32,
    priced: bool,

    fn propose(ptr: *anyopaque, _: []const u32, max_draft: i64) anyerror![]const u32 {
        const x: *Stub = @ptrCast(@alignCast(ptr));
        return x.out[0..@min(x.out.len, @as(usize, @intCast(@max(0, max_draft))))];
    }
    fn lastMatch(_: *anyopaque) i64 {
        return 0;
    }
    fn proposer(x: *Stub) Proposer {
        const plain: Proposer.VTable = .{ .propose = propose, .last_match = lastMatch };
        const priced: Proposer.VTable = .{ .propose = propose, .last_match = lastMatch, .priced = true };
        return .{ .ptr = x, .vtable = if (x.priced) &priced else &plain };
    }
};

/// A shared round's copy for a stream of `p` drafting with `stub`, a record continuing `p` (tokens gpa-owned).
fn copyWith(stub: *Stub, shared: *recall.Shared, p: []const u32) !win.Copy {
    var cfg = try model(.{});
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    var r: recall.Reader = .{ .gpa = gpa, .shared = shared };
    defer r.deinit();
    var s = try sm.Stream.init(gpa, .{ .id = "s", .prompt = p, .max_new = 16, .eos = &.{96}, .proposer = stub.proposer(), .recall = &r });
    defer s.deinit(gpa);
    engine.alone = false;
    const c = try win.copyProposal(&engine, &s);
    return .{ .tokens = try gpa.dupe(u32, c.tokens), .recalled = c.recalled };
}

test "a priced proposer's copy is taken as it gives it, and its none stands: no gate, no Recall in its place" {
    const p = prompt(40, 5);
    const plain = try run(&.{.{ .prompt = &p, .drafts = false }}, null, .{});
    defer plain.deinit();
    var shared = try newShared();
    defer shared.record.deinit();
    try remember(&shared, &p, plain.emitted[0]);
    var unpriced: Stub = .{ .out = &.{}, .priced = false };
    const fallback = try copyWith(&unpriced, &shared, &p);
    defer gpa.free(fallback.tokens);
    try std.testing.expect(fallback.recalled and fallback.tokens.len >= 2); // an unpriced none: Recall's copy instead
    var none: Stub = .{ .out = &.{}, .priced = true };
    const kept_none = try copyWith(&none, &shared, &p);
    defer gpa.free(kept_none.tokens);
    try std.testing.expect(!kept_none.recalled and kept_none.tokens.len == 0);
    const one: Stub = .{ .out = &.{plain.emitted[0][0]}, .priced = true }; // one token, no match: under every gate
    const kept_one = try copyWith(@constCast(&one), &shared, &p);
    defer gpa.free(kept_one.tokens);
    try std.testing.expect(!kept_one.recalled);
    try std.testing.expectEqualSlices(u32, one.out, kept_one.tokens);
}

/// A no-MTP lane model (like Qwen3.5-2B) with exact width 64 and Recall configured with `params`.
fn runNoMtp(cases: []const Case, shared: ?*recall.Shared, params: recall.Params) !Out {
    var cfg = try Config.init(gpa, .{
        .exact_width = 64,
        .hidden_rows = true,
        .batch_rows = 128,
        .max_streams = 8,
        .streams_exact = true,
        .copy_match = 5,
        .context_copies = true,
    }, 64, 63);
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    const streams = try gpa.alloc(sm.Stream, cases.len);
    defer gpa.free(streams);
    const readers = try gpa.alloc(recall.Reader, cases.len);
    defer gpa.free(readers);
    for (cases, streams, readers) |c, *s, *r| {
        r.* = .{
            .gpa = gpa,
            .shared = shared orelse undefined,
            .params = params,
            .short_head = if (params.shortEnabled()) 1.0 else null,
        };
        s.* = try sm.Stream.init(gpa, .{
            .id = "s",
            .prompt = c.prompt,
            .max_new = c.max_new,
            .eos = &.{96},
            .sampling = c.sampling,
            .drafts = c.drafts,
            .recall = if (shared != null) r else null,
        });
    }
    defer for (streams, readers) |*s, *r| {
        s.deinit(gpa);
        r.deinit();
    };
    for (streams) |*s| try engine.addStream(s);
    while (engine.activeCount() > 0) try engine.step();
    var out: Out = .{ .emitted = try gpa.alloc([]u32, cases.len) };
    for (out.emitted, streams, readers) |*e, *s, r| {
        e.* = try gpa.dupe(u32, s.emitted());
        out.rounds += s.rounds;
        out.proposals += r.proposals;
        out.accepted += r.accepted;
    }
    return out;
}

test "no-MTP short Recall accelerates 10-token overlaps with identical greedy and sampled tokens" {
    const p = prompt(40, 41);
    for ([_]?Sampling{ null, .{ .seed = 99, .temperature = 0.8 } }) |sampling| {
        const plain = try runNoMtp(&.{.{ .prompt = &p, .max_new = 80, .sampling = sampling, .drafts = false }}, null, .{});
        defer plain.deinit();
        var shared = try newShared();
        defer shared.record.deinit();
        // Each past segment can supply a short continuation, but none is long enough for a stock 16-ID match.
        const history = try std.mem.concat(gpa, u32, &.{ &p, plain.emitted[0] });
        defer gpa.free(history);
        var at: usize = p.len;
        while (at < history.len) : (at += 4) {
            try shared.record.add(history[at - 10 .. @min(at + 4, history.len)]);
        }
        const stock = try runNoMtp(&.{.{ .prompt = &p, .max_new = 80, .sampling = sampling }}, &shared, .{});
        defer stock.deinit();
        try std.testing.expectEqualSlices(u32, plain.emitted[0], stock.emitted[0]);
        try std.testing.expectEqual(@as(u64, 0), stock.accepted);
        const short = try runNoMtp(
            &.{.{ .prompt = &p, .max_new = 80, .sampling = sampling }},
            &shared,
            .{ .min_match = 8, .short_max = 8 },
        );
        defer short.deinit();
        try std.testing.expectEqualSlices(u32, plain.emitted[0], short.emitted[0]);
        try std.testing.expect(short.accepted > 0 and short.rounds < stock.rounds);
        try std.testing.expect(shared.rates.short.accepted > 0);
    }
}

test "no-MTP short Recall suppresses split template headers and backs off hostile short matches cleanly" {
    const p = prompt(40, 53);
    const plain = try runNoMtp(&.{.{ .prompt = &p, .max_new = 80, .drafts = false }}, null, .{});
    defer plain.deinit();
    var shared = try newShared();
    defer shared.record.deinit();
    // Two distinct prior replies after the same 9-token prompt suffix: consensus rejects the split header.
    const suffix = p[p.len - 9 ..];
    try shared.record.add(&(suffix[0..9].* ++ [_]u32{ 11, 12, 13, 14 }));
    try shared.record.add(&(suffix[0..9].* ++ [_]u32{ 21, 22, 23, 24 }));
    const long_before = shared.rates.probe_every;
    const with = try runNoMtp(&.{.{ .prompt = &p, .max_new = 80 }}, &shared, .{ .min_match = 8, .short_max = 8 });
    defer with.deinit();
    try std.testing.expectEqualSlices(u32, plain.emitted[0], with.emitted[0]);
    try std.testing.expectEqual(@as(u64, 0), with.proposals);
    try std.testing.expectEqual(long_before, shared.rates.probe_every);
}
