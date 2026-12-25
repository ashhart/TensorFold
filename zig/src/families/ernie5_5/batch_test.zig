//! Shared-window admission must not modify either stream on refusal.
const std = @import("std");

test "a shared verify refuses stale positions, missing halves and bad rows before a write" {
    const t = std.testing;
    var w: @import("weights.zig").Weights = undefined;
    w.config.vocab = 4;
    const model = @import("model.zig");
    var m: model.Model = undefined;
    m.w = &w;
    m.rows = 32;
    m.split = true;
    m.batch_ffn = true;
    m.prompt = null;
    m.halves = null;
    var a: model.Stream = .{ .layers = &.{}, .len = 4, .cap = 5 };
    var b: model.Stream = .{ .layers = &.{}, .len = 1, .cap = 3 };
    var g: @import("batch.zig") = .{};
    try g.add(11, 4, &.{0}, false);
    try g.add(12, 1, &.{ 1, 3 }, false);
    const pair = [_]*model.Stream{ &a, &b };
    try t.expect(m.accepts(&g, &pair));
    try t.expect(!m.accepts(&g, &.{ &b, &a }));
    try t.expect(!m.accepts(&g, &.{&a}));
    b.cap = 2;
    try t.expect(!m.accepts(&g, &pair));
    b.cap = 3;
    g.windows[1].half = true;
    try t.expect(!m.accepts(&g, &pair));
    g.windows[1].half = false;
    g.ids[2] = 4;
    try t.expect(!m.accepts(&g, &pair));
    try t.expectEqual(4, a.len);
    try t.expectEqual(1, b.len);
}

test "prefetch eligibility follows the call's total rows across verify windows" {
    const t = std.testing;
    const Batch = @import("batch.zig");
    const l2pf = @import("l2pf.zig");
    const tokens: [Batch.width]u32 = @splat(1);
    var m: @import("model.zig").Model = undefined;
    m.rows = Batch.max_windows * Batch.width;
    for (1..m.rows + 1) |rows| {
        var group: Batch = .{};
        while (group.rows < rows) {
            const n = @min(tokens.len, rows - group.rows);
            try group.add(group.len, 0, tokens[0..n], false);
        }
        for (group.parts()) |part| try t.expect(l2pf.rowsPrefetch(part.n, m.heads()));
        try t.expectEqual(group.len == 1, l2pf.rowsPrefetch(group.rows, m.heads()));
    }
}
