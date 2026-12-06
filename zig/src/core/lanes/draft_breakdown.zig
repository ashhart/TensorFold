//! Per-source speculative draft counters: neural drafter head, context/Recall copies, and grammar tail.
const std = @import("std");
const win = @import("windows.zig");

/// Verify rounds, drafted rows, and accepted rows contributed by one draft source.
pub const Source = struct {
    rounds: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,

    pub fn add(a: *Source, b: Source) void {
        a.rounds += b.rounds;
        a.drafted += b.drafted;
        a.accepted += b.accepted;
    }
};

/// Exact partition of a verify round's draft rows across neural head, copies/grafts, and grammar rows.
pub const Breakdown = struct {
    head: Source = .{},
    copy: Source = .{},
    grammar: Source = .{},

    pub fn add(a: *Breakdown, b: Breakdown) void {
        a.head.add(b.head);
        a.copy.add(b.copy);
        a.grammar.add(b.grammar);
    }

    pub fn draftedTotal(b: Breakdown) u64 {
        return b.head.drafted + b.copy.drafted + b.grammar.drafted;
    }

    pub fn acceptedTotal(b: Breakdown) u64 {
        return b.head.accepted + b.copy.accepted + b.grammar.accepted;
    }
};

/// Partition non-forced window rows ``1..rows`` and accepted ``path[1..]`` into head, copy, and grammar counts.
pub fn classify(kind: win.Kind, rows: usize, branch_from: u32, grammar_from: u32, path: []const u32) Breakdown {
    var out: Breakdown = .{};
    if (rows <= 1 or kind == .forced) return out;
    const own_end: usize = if (grammar_from > 0) @min(@as(usize, grammar_from), rows) else rows;
    if (kind == .head) {
        const head_end: usize = if (branch_from > 0) @min(@as(usize, branch_from), own_end) else own_end;
        if (head_end > 1) {
            out.head.rounds = 1;
            out.head.drafted = head_end - 1;
            for (path[1..]) |r| out.head.accepted += @intFromBool(r > 0 and r < head_end);
        }
        if (head_end < own_end) {
            out.copy.rounds = 1;
            out.copy.drafted = own_end - head_end;
            for (path[1..]) |r| out.copy.accepted += @intFromBool(r >= head_end and r < own_end);
        }
    } else if (kind == .copy or kind == .fill) {
        if (own_end > 1) {
            out.copy.rounds = 1;
            out.copy.drafted = own_end - 1;
            for (path[1..]) |r| out.copy.accepted += @intFromBool(r > 0 and r < own_end);
        }
    }
    if (own_end < rows) {
        out.grammar.rounds = 1;
        out.grammar.drafted = rows - own_end;
        for (path[1..]) |r| out.grammar.accepted += @intFromBool(r >= own_end);
    }
    return out;
}

test "draft breakdown isolates head, grafted copy, standalone copy, and grammar rows exactly" {
    const t = std.testing;
    // Pure head round: 4 head drafts, 3 accepted.
    const h = classify(.head, 5, 0, 0, &.{ 0, 1, 2, 3 });
    try t.expectEqual(Source{ .rounds = 1, .drafted = 4, .accepted = 3 }, h.head);
    try t.expectEqual(Source{}, h.copy);
    try t.expectEqual(Source{}, h.grammar);
    try t.expectEqual(@as(u64, 4), h.draftedTotal());
    try t.expectEqual(@as(u64, 3), h.acceptedTotal());

    // Head + grafted context/Recall copy (rows 1..3 head, rows 4..7 copy), path crosses from head into copy.
    const mixed = classify(.head, 8, 4, 0, &.{ 0, 1, 2, 4, 5 });
    try t.expectEqual(Source{ .rounds = 1, .drafted = 3, .accepted = 2 }, mixed.head);
    try t.expectEqual(Source{ .rounds = 1, .drafted = 4, .accepted = 2 }, mixed.copy);
    try t.expectEqual(Source{}, mixed.grammar);
    try t.expectEqual(@as(u64, 7), mixed.draftedTotal());
    try t.expectEqual(@as(u64, 4), mixed.acceptedTotal());

    // Standalone copy and fill rounds count solely as copy, never head.
    const cp = classify(.copy, 7, 0, 0, &.{ 0, 1, 2, 3, 4 });
    try t.expectEqual(Source{}, cp.head);
    try t.expectEqual(Source{ .rounds = 1, .drafted = 6, .accepted = 4 }, cp.copy);
    const fl = classify(.fill, 4, 0, 0, &.{ 0, 1 });
    try t.expectEqual(Source{}, fl.head);
    try t.expectEqual(Source{ .rounds = 1, .drafted = 3, .accepted = 1 }, fl.copy);

    // Head + grammar tail partitions cleanly without double-counting.
    const hg = classify(.head, 6, 0, 4, &.{ 0, 1, 2, 3, 4 });
    try t.expectEqual(Source{ .rounds = 1, .drafted = 3, .accepted = 3 }, hg.head);
    try t.expectEqual(Source{}, hg.copy);
    try t.expectEqual(Source{ .rounds = 1, .drafted = 2, .accepted = 1 }, hg.grammar);
    try t.expectEqual(@as(u64, 5), hg.draftedTotal());
    try t.expectEqual(@as(u64, 4), hg.acceptedTotal());

    // Grammar-only round and forced/plain rounds.
    const gr = classify(.grammar, 4, 0, 1, &.{ 0, 1, 2 });
    try t.expectEqual(Source{}, gr.head);
    try t.expectEqual(Source{}, gr.copy);
    try t.expectEqual(Source{ .rounds = 1, .drafted = 3, .accepted = 2 }, gr.grammar);
    try t.expectEqual(Breakdown{}, classify(.forced, 4, 0, 0, &.{ 0, 1, 2, 3 }));
    try t.expectEqual(Breakdown{}, classify(.none, 1, 0, 0, &.{0}));
}

test "engine conclude keeps head and copy breakdown equal to total drafted and accepted" {
    const t = std.testing;
    const Config = @import("config.zig").Config;
    const Engine = @import("engine.zig").Engine;
    const Stream = @import("stream.zig").Stream;
    const fake = @import("fake.zig");
    var cfg = try Config.init(t.allocator, .{}, 16, 8);
    defer cfg.deinit(t.allocator);
    var target: fake.Fake = .{ .gpa = t.allocator };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var e = Engine.init(t.allocator, &cfg, target.backend(), clock.clock());
    defer e.deinit();
    var s = try Stream.init(t.allocator, .{ .id = "bd", .prompt = &.{ 1, 2 }, .max_new = 32 });
    defer s.deinit(t.allocator);

    // Round 1: pure head (3 drafted, 2 accepted).
    _ = try e.conclude(&s, .{ .stream = &s, .position = 2, .kind = .head, .held = 3 }, &.{ 10, 11, 99, 13 }, &.{}, &.{ 2, 10, 11, 12 }, &.{ -1, 0, 1, 2 }, &.{ 2, 3, 4, 5 });
    // Round 2: standalone copy (2 drafted, 2 accepted).
    _ = try e.conclude(&s, .{ .stream = &s, .position = 5, .kind = .copy, .tokens = &.{ 20, 21 } }, &.{ 20, 21, 22 }, &.{}, &.{ 99, 20, 21 }, &.{ -1, 0, 1 }, &.{ 5, 6, 7 });
    // Round 3: head + grafted copy (rows 1..2 head, rows 3..4 copy; accepted path takes head row 1 then copy row 3).
    _ = try e.conclude(&s, .{ .stream = &s, .position = 8, .kind = .head, .held = 2, .tokens = &.{ 31, 32 }, .branch_from = 3 }, &.{ 30, 31, 99, 88, 77 }, &.{}, &.{ 22, 30, 40, 31, 32 }, &.{ -1, 0, 1, 1, 3 }, &.{ 8, 9, 10, 10, 11 });

    try t.expectEqual(Source{ .rounds = 2, .drafted = 5, .accepted = 3 }, s.draft_sources.head);
    try t.expectEqual(Source{ .rounds = 2, .drafted = 4, .accepted = 3 }, s.draft_sources.copy);
    try t.expectEqual(Source{}, s.draft_sources.grammar);
    try t.expectEqual(s.drafted, s.draft_sources.draftedTotal());
    try t.expectEqual(s.accepted, s.draft_sources.acceptedTotal());
    try t.expectEqual(s.draft_sources, e.draft_sources);
}
