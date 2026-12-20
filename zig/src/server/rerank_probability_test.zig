//! Tiny rerank probabilities preserve both their nonzero values and their document order.
const std = @import("std");
const fixture = @import("rerank_test.zig");
const t = std.testing;
const Text = fixture.Text;
const Scorer = fixture.Scorer;
const serve = fixture.serve;
const ask = fixture.ask;
const results = fixture.results;

test "rerank: representable tiny probabilities stay nonzero and keep their order" {
    var text: Text = .{};
    var scorer: Scorer = .{ .gpa = t.allocator, .table = &.{
        .{ "smaller", -720.0, 0.0 }, .{ "larger", -710.0, 0.0 }, .{ "zero", -1000.0, 0.0 },
    } };
    defer scorer.deinit();
    const srv = try serve(&text, &scorer);
    defer srv.deinit();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const out = try ask(srv, arena.allocator(), "{\"query\":\"q\",\"documents\":[\"smaller\",\"larger\",\"zero\"]}");
    const rows = results(out);
    try t.expectEqual(@as(i64, 1), rows[0].get("index").?.int64().?);
    try t.expectEqual(@as(i64, 0), rows[1].get("index").?.int64().?);
    try t.expect(rows[0].get("relevance_score").?.float > rows[1].get("relevance_score").?.float);
    try t.expect(rows[1].get("relevance_score").?.float > 0);
    try t.expectEqual(@as(f64, 0), rows[2].get("relevance_score").?.float);
}
