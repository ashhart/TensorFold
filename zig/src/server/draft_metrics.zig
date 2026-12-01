//! Prometheus text and JSON rendering for per-source speculative draft counters (head, copy, grammar).
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const Allocator = std.mem.Allocator;

/// Render labeled per-source speculative round, draft, and accept counters in Prometheus text format.
pub fn render(w: *std.Io.Writer, prefix: []const u8, bd: api.DraftBreakdown) !void {
    const items = .{
        .{ "head", bd.head },
        .{ "copy", bd.copy },
        .{ "grammar", bd.grammar },
    };
    try w.print("# HELP {s}spec_decode_source_rounds_total Verify rounds with drafts from each source on finished requests.\n", .{prefix});
    try w.print("# TYPE {s}spec_decode_source_rounds_total counter\n", .{prefix});
    inline for (items) |it| try w.print("{s}spec_decode_source_rounds_total{{source=\"{s}\"}} {d}\n", .{ prefix, it[0], it[1].rounds });

    try w.print("# HELP {s}spec_decode_source_draft_tokens_total Draft tokens verified by source on finished requests.\n", .{prefix});
    try w.print("# TYPE {s}spec_decode_source_draft_tokens_total counter\n", .{prefix});
    inline for (items) |it| try w.print("{s}spec_decode_source_draft_tokens_total{{source=\"{s}\"}} {d}\n", .{ prefix, it[0], it[1].drafted });

    try w.print("# HELP {s}spec_decode_source_accepted_tokens_total Draft tokens kept by source on finished requests.\n", .{prefix});
    try w.print("# TYPE {s}spec_decode_source_accepted_tokens_total counter\n", .{prefix});
    inline for (items) |it| try w.print("{s}spec_decode_source_accepted_tokens_total{{source=\"{s}\"}} {d}\n", .{ prefix, it[0], it[1].accepted });
}

/// Encode per-source draft counts and acceptance rates as a JSON object for ``speculative.sources`` and ``/stats``.
pub fn jsonValue(a: Allocator, bd: api.DraftBreakdown) Allocator.Error!json.Value {
    const root = try json.newObject(a);
    try root.put(a, "head", try sourceObject(a, bd.head));
    try root.put(a, "copy", try sourceObject(a, bd.copy));
    try root.put(a, "grammar", try sourceObject(a, bd.grammar));
    return .{ .object = root };
}

fn sourceObject(a: Allocator, s: anytype) Allocator.Error!json.Value {
    const o = try json.newObject(a);
    try o.put(a, "rounds", try json.intValue(a, s.rounds));
    try o.put(a, "drafted", try json.intValue(a, s.drafted));
    try o.put(a, "accepted", try json.intValue(a, s.accepted));
    const rate: f64 = if (s.drafted > 0) @as(f64, @floatFromInt(s.accepted)) / @as(f64, @floatFromInt(s.drafted)) else 0;
    try o.put(a, "acceptance_rate", .{ .float = rate });
    return .{ .object = o };
}

test "draft metrics render labeled Prometheus counters and JSON breakdown by source" {
    const t = std.testing;
    const bd: api.DraftBreakdown = .{
        .head = .{ .rounds = 10, .drafted = 30, .accepted = 15 },
        .copy = .{ .rounds = 4, .drafted = 20, .accepted = 10 },
        .grammar = .{ .rounds = 1, .drafted = 2, .accepted = 2 },
    };
    var out: std.Io.Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    try render(&out.writer, "tensorfold:", bd);
    const text = out.written();
    try t.expect(std.mem.indexOf(u8, text, "tensorfold:spec_decode_source_rounds_total{source=\"head\"} 10\n") != null);
    try t.expect(std.mem.indexOf(u8, text, "tensorfold:spec_decode_source_draft_tokens_total{source=\"head\"} 30\n") != null);
    try t.expect(std.mem.indexOf(u8, text, "tensorfold:spec_decode_source_accepted_tokens_total{source=\"head\"} 15\n") != null);
    try t.expect(std.mem.indexOf(u8, text, "tensorfold:spec_decode_source_draft_tokens_total{source=\"copy\"} 20\n") != null);
    try t.expect(std.mem.indexOf(u8, text, "tensorfold:spec_decode_source_accepted_tokens_total{source=\"copy\"} 10\n") != null);
    try t.expect(std.mem.indexOf(u8, text, "tensorfold:spec_decode_source_accepted_tokens_total{source=\"grammar\"} 2\n") != null);

    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const v = try jsonValue(arena.allocator(), bd);
    const head = v.object.get("head").?.object;
    const copy = v.object.get("copy").?.object;
    try t.expectEqual(@as(i64, 10), head.get("rounds").?.int64().?);
    try t.expectEqual(@as(i64, 30), head.get("drafted").?.int64().?);
    try t.expectEqual(@as(i64, 15), head.get("accepted").?.int64().?);
    try t.expectApproxEqAbs(@as(f64, 0.5), head.get("acceptance_rate").?.float64().?, 1e-9);
    try t.expectEqual(@as(i64, 20), copy.get("drafted").?.int64().?);
    try t.expectApproxEqAbs(@as(f64, 0.5), copy.get("acceptance_rate").?.float64().?, 1e-9);
}
