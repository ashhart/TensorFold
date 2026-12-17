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

/// The prompt GEMM images compiled for a geometry (xpu_contract.zig exp_geometries): Mini's (2304, 1152) and the
/// tiny checkpoint's (256, 256); any other (hidden, expert width) has none, its buffers would not match the image.
pub fn promptImage(g: X.Geometry) ?[]const u8 {
    if (g.hidden == 2304 and g.inter == 1152) return "mini";
    if (g.hidden == 256 and g.inter == 256) return "ckpt";
    return null;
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

test "the prompt images are chosen by hidden and expert width together" {
    try std.testing.expectEqualStrings("mini", promptImage(.{ .hidden = 2304, .inter = 1152, .experts = 128, .topk = 8 }).?);
    try std.testing.expectEqualStrings("ckpt", promptImage(.{ .hidden = 256, .inter = 256, .experts = 16, .topk = 8 }).?);
    try std.testing.expect(promptImage(.{ .hidden = 2304, .inter = 2304, .experts = 128, .topk = 8 }) == null);
    try std.testing.expect(promptImage(.{ .hidden = 256, .inter = 512, .experts = 16, .topk = 8 }) == null);
}
