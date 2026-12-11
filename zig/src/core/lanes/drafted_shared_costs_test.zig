//! Drafter price attachment preserves legacy tables and uses measured shared rows only when supplied.
const std = @import("std");
const lanes = @import("lanes.zig");
const attached = @import("shared_head_cost_check.zig").attached;
const Cost = lanes.config.Cost;
const a = std.testing.allocator;
const t = std.testing;

fn samePrices(expected: *const lanes.Config, actual: *const lanes.Config) !void {
    inline for (.{ "family_costs", "lane_costs", "shared_costs" }) |name| {
        const want = @field(expected, name).slots;
        const got = @field(actual, name).slots;
        try t.expectEqual(want.len, got.len);
        for (want, got) |w, g| try t.expectEqual(w, g);
    }
}

test "drafter shared prices: legacy facts preserve target prices, including an existing shared table" {
    var windows: [16]Cost = undefined;
    for (&windows, 1..) |*c, width| c.* = .{ .width = @intCast(width), .ms = 100 + @as(f64, @floatFromInt(width)) };
    const shared = [_]Cost{ .{ .width = 32, .ms = 180 }, .{ .width = 64, .ms = 260 } };
    for ([_]bool{ false, true }) |priced| {
        const target: lanes.Model = .{ .exact_width = 16, .batch_rows = 64, .window_costs = &windows, .lane_costs = &windows, .shared_costs = if (priced) &shared else &.{} };
        const model = try attached(target, .{ .depth = 3, .step_ms = 0.5 });
        var expected = try lanes.Config.init(a, target, 16, 3);
        defer expected.deinit(a);
        var actual = try lanes.Config.init(a, model, 16, 3);
        defer actual.deinit(a);
        try samePrices(&expected, &actual);
    }
}

test "drafter shared prices: measured shared rounds override target shared rows and retain lone prices" {
    var windows: [16]Cost = undefined;
    for (&windows, 1..) |*c, width| c.* = .{ .width = @intCast(width), .ms = 100 + @as(f64, @floatFromInt(width)) };
    const target_shared = [_]Cost{ .{ .width = 32, .ms = 180 }, .{ .width = 64, .ms = 260 } };
    const measured = [_]Cost{ .{ .width = 32, .ms = 150 }, .{ .width = 64, .ms = 210 } };
    const target: lanes.Model = .{ .exact_width = 16, .batch_rows = 64, .window_costs = &windows, .lane_costs = &windows, .shared_costs = &target_shared };
    const model = try attached(target, .{ .depth = 3, .step_ms = 0.5, .shared_costs = &measured });
    var reference = target;
    reference.shared_costs = &measured;
    var expected = try lanes.Config.init(a, reference, 16, 3);
    defer expected.deinit(a);
    var actual = try lanes.Config.init(a, model, 16, 3);
    defer actual.deinit(a);
    try samePrices(&expected, &actual);
    try t.expectEqual(@as(?f64, 150), actual.shared_costs.get(32));
    try t.expectEqual(@as(?f64, 210), actual.shared_costs.get(64));
    try t.expectEqual(@as(?f64, 116), actual.family_costs.get(16));
    try t.expectEqual(@as(?f64, 116), actual.lane_costs.get(16));
}
