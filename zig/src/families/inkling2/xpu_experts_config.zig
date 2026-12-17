//! Inkling 2's XPU experts geometry from a config.json: what the kernels take as arguments, and what they refuse.
const std = @import("std");
const config = @import("config.zig");
const X = @import("xpu_experts.zig");

/// The geometry of a config's experts; refuses what the kernels' tiles or lists cannot hold, or other softcaps.
pub fn geometry(t: config.Text) error{Inkling2Geometry}!X.Geometry {
    if (t.gate_cap != X.gate_cap or t.up_cap != X.up_cap) return error.Inkling2Geometry;
    const g: X.Geometry = .{ .hidden = t.hidden, .inter = t.expert_inter, .experts = t.experts, .topk = t.topk };
    try g.check();
    return g;
}

test "a config's experts fit Mini, the tiny Mini and the tiny checkpoint; a width off 128 or a topk past 16 is refused" {
    const fixtures = @import("config_test.zig");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    for ([_][]const u8{ fixtures.mini, fixtures.tiny_mini, fixtures.tiny }) |json| {
        var why: config.Why = .{};
        const c = try config.parse(arena.allocator(), json, &why);
        const g = try geometry(c.text);
        try std.testing.expectEqual(c.text.hidden, g.hidden);
        try std.testing.expect(g.maxRows() >= 4);
    }
    const bad: X.Geometry = .{ .hidden = 256, .inter = 120, .experts = 16, .topk = 8 };
    try std.testing.expectError(error.Inkling2Geometry, bad.check());
    const wide: X.Geometry = .{ .hidden = 256, .inter = 128, .experts = 128, .topk = X.max_topk + 1 };
    try std.testing.expectError(error.Inkling2Geometry, wide.check());
    const most: X.Geometry = .{ .hidden = 256, .inter = 128, .experts = 128, .topk = X.max_topk };
    try most.check();
}
