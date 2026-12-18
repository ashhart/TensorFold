//! Day-0 flow-matching schedules: scheduler configs, and the step counts, sigmas and timesteps a request may carry.
const std = @import("std");
const t = std.testing;
const s = @import("scheduler.zig");
const edited = @import("config_test.zig").edited;

pub const sample =
    \\{"_class_name": "FlowMatchEulerDiscreteScheduler", "_diffusers_version": "0.38.0", "base_image_seq_len": 256,
    \\ "base_shift": 0.5, "invert_sigmas": false, "max_image_seq_len": 4096, "max_shift": 1.15, "num_train_timesteps": 1000,
    \\ "shift": 3.0, "shift_terminal": null, "stochastic_sampling": false, "time_shift_type": "exponential",
    \\ "use_beta_sigmas": false, "use_dynamic_shifting": true, "use_exponential_sigmas": false, "use_karras_sigmas": false}
;

test "Day-0 schedule: a full scheduler config parses; a bare one takes the defaults" {
    const c = try s.parse(t.allocator, sample);
    try t.expectEqual(@as(u32, 1000), c.train_steps);
    try t.expectEqual(@as(f64, 3.0), c.shift);
    try t.expect(c.dynamic);
    try t.expectEqual(@as(f64, 0.5), c.base_shift);
    try t.expectEqual(@as(f64, 1.15), c.max_shift);
    try t.expectEqual(@as(u32, 256), c.base_seq);
    try t.expectEqual(@as(u32, 4096), c.max_seq);
    try t.expectEqual(@as(?f64, null), c.terminal);
    try t.expectEqual(s.TimeShift.exponential, c.time_shift);
    const bare = try s.parse(t.allocator, "{\"_class_name\": \"FlowMatchEulerDiscreteScheduler\"}");
    try t.expect(std.meta.eql(bare, s.Config{}));
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ended = try s.parse(t.allocator, try edited(a, sample, "\"shift_terminal\": null", "\"shift_terminal\": 0.02"));
    try t.expectEqual(@as(?f64, 0.02), ended.terminal);
    const linear = try s.parse(t.allocator, try edited(a, sample, "\"exponential\"", "\"linear\""));
    try t.expectEqual(s.TimeShift.linear, linear.time_shift);
    var fixed = try edited(a, sample, "\"use_dynamic_shifting\": true", "\"use_dynamic_shifting\": false");
    fixed = try edited(a, fixed, "\"max_image_seq_len\": 4096", "\"max_image_seq_len\": 16");
    try t.expect(!(try s.parse(t.allocator, fixed)).dynamic);
}

test "Day-0 schedule: the dynamic shift runs from base to max over the latent rows" {
    const c = try s.parse(t.allocator, sample);
    try t.expectEqual(@as(f64, 0.5), try s.mu(&c, 256));
    try t.expectApproxEqAbs(@as(f64, 1.15), try s.mu(&c, 4096), 1e-12);
    try t.expectApproxEqAbs(@as(f64, 0.825), try s.mu(&c, 2176), 1e-12);
    try t.expectError(error.BadSequence, s.mu(&c, 0));
    var fixed = c;
    fixed.dynamic = false;
    try t.expectError(error.NotDynamic, s.mu(&fixed, 256));
}

test "Day-0 schedule: options the contract does not describe, and malformed values, are refused by name" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const named = [_][]const u8{ "use_karras_sigmas", "use_exponential_sigmas", "use_beta_sigmas", "invert_sigmas", "stochastic_sampling" };
    try t.expectEqual(named.len, s.refused.len);
    inline for (named) |key| {
        const text = try edited(a, sample, "\"" ++ key ++ "\": false", "\"" ++ key ++ "\": true");
        try t.expectError(error.UnsupportedScheduler, s.parse(t.allocator, text));
        const typed = try edited(a, sample, "\"" ++ key ++ "\": false", "\"" ++ key ++ "\": 1");
        try t.expectError(error.BadField, s.parse(t.allocator, typed));
    }
    const Case = struct { []const u8, []const u8, anyerror };
    for ([_]Case{
        .{ "FlowMatchEulerDiscreteScheduler", "FlowMatchHeunDiscreteScheduler", error.NotFlowMatch },
        .{ "\"num_train_timesteps\": 1000", "\"num_train_timesteps\": 0", error.BadField },
        .{ "\"num_train_timesteps\": 1000", "\"num_train_timesteps\": 1", error.BadField },
        .{ "\"num_train_timesteps\": 1000", "\"num_train_timesteps\": 1000.5", error.BadField },
        .{ "\"num_train_timesteps\": 1000", "\"num_train_timesteps\": 1048577", error.BadField },
        .{ "\"shift\": 3.0", "\"shift\": 0", error.BadField },
        .{ "\"shift\": 3.0", "\"shift\": -3.0", error.BadField },
        .{ "\"shift\": 3.0", "\"shift\": \"3\"", error.BadField },
        .{ "\"shift_terminal\": null", "\"shift_terminal\": 1", error.BadField },
        .{ "\"shift_terminal\": null", "\"shift_terminal\": 0", error.BadField },
        .{ "\"shift_terminal\": null", "\"shift_terminal\": 1.5", error.BadField },
        .{ "\"exponential\"", "\"cosine\"", error.UnsupportedScheduler },
        .{ "\"time_shift_type\": \"exponential\"", "\"time_shift_type\": 3", error.BadField },
        .{ "\"max_image_seq_len\": 4096", "\"max_image_seq_len\": 256", error.BadShiftWindow },
        .{ "\"max_image_seq_len\": 4096", "\"max_image_seq_len\": 16", error.BadShiftWindow },
        .{ "\"base_image_seq_len\": 256", "\"base_image_seq_len\": 0", error.BadField },
        .{ "\"use_dynamic_shifting\": true", "\"use_dynamic_shifting\": \"yes\"", error.BadField },
        .{ "{\"_class_name\"", "{\"class\"", error.BadConfig },
        .{ "\"use_karras_sigmas\": false}", "\"use_karras_sigmas\": false", error.BadConfig },
    }) |c| {
        const text = try edited(a, sample, c[0], c[1]);
        try t.expectError(c[2], s.parse(t.allocator, text));
    }
}

test "Day-0 schedule: step counts run from 1 to the smaller of 1000 and the trained timesteps" {
    const c: s.Config = .{};
    try t.expectEqual(@as(u32, 1), try s.steps(&c, 1));
    try t.expectEqual(@as(u32, 28), try s.steps(&c, 28));
    try t.expectEqual(s.max_steps, try s.steps(&c, s.max_steps));
    for ([_]u64{ 0, s.max_steps + 1, 1 << 32, std.math.maxInt(u64) }) |n| try t.expectError(error.BadSteps, s.steps(&c, n));
    const long: s.Config = .{ .train_steps = 5000 };
    try t.expectEqual(s.max_steps, try s.steps(&long, s.max_steps));
    try t.expectError(error.BadSteps, s.steps(&long, s.max_steps + 1));
    const short: s.Config = .{ .train_steps = 50 };
    try t.expectEqual(@as(u32, 50), try s.steps(&short, 50));
    try t.expectError(error.BadSteps, s.steps(&short, 51));
}

test "Day-0 schedule: caller sigmas are finite, in (0, 1] and strictly decreasing" {
    try s.sigmas(&.{ 1.0, 0.75, 0.5, 0.25 });
    try s.sigmas(&.{0.5});
    const nan = std.math.nan(f64);
    const inf = std.math.inf(f64);
    for ([_][]const f64{ &.{}, &.{ 1.0, 0.0 }, &.{ 1.5, 0.5 }, &.{ 1.0, nan }, &.{ inf, 0.5 }, &.{ 0.5, 0.5 }, &.{ 0.25, 0.5 }, &.{-0.5} }) |bad|
        try t.expectError(error.BadSigmas, s.sigmas(bad));
    var long: [s.max_steps + 1]f64 = undefined;
    for (&long, 0..) |*x, i| x.* = 1 - @as(f64, @floatFromInt(i)) / 2048;
    try s.sigmas(long[0..s.max_steps]);
    try t.expectError(error.BadSigmas, s.sigmas(&long));
}

test "Day-0 schedule: caller timesteps are finite, in (0, trained timesteps] and strictly decreasing" {
    const c: s.Config = .{};
    try s.timesteps(&c, &.{ 1000, 750.5, 1 });
    const nan = std.math.nan(f64);
    for ([_][]const f64{ &.{}, &.{ 1000.5, 500 }, &.{ 500, 0 }, &.{ 500, -1 }, &.{ 500, nan }, &.{ 500, 500 }, &.{ 250, 500 } }) |bad|
        try t.expectError(error.BadTimesteps, s.timesteps(&c, bad));
    var long: [s.max_steps + 1]f64 = undefined;
    for (&long, 0..) |*x, i| x.* = 1000 - @as(f64, @floatFromInt(i)) * 0.5;
    try s.timesteps(&c, long[0..s.max_steps]);
    try t.expectError(error.BadTimesteps, s.timesteps(&c, &long));
    const short: s.Config = .{ .train_steps = 50 };
    try t.expectError(error.BadTimesteps, s.timesteps(&short, &.{ 51, 10 }));
}

test "Day-0 schedule: hand-built shift endpoints keep the parser's range, so the dynamic shift stays finite" {
    var c: s.Config = .{ .dynamic = true };
    try s.validate(&c);
    try t.expectEqual(c.base_shift, try s.mu(&c, c.base_seq));
    c.base_shift = -999999.5;
    c.max_shift = 1e6;
    try s.validate(&c);
    try t.expectEqual(c.base_shift, try s.mu(&c, c.base_seq));
    try t.expectApproxEqRel(c.max_shift, try s.mu(&c, c.max_seq), 1e-12);
    try t.expect(std.math.isFinite(try s.mu(&c, std.math.maxInt(u32))));
    const big = std.math.floatMax(f64);
    const inf = std.math.inf(f64);
    for ([_][2]f64{ .{ -big, big }, .{ big, -big }, .{ -1e6, 1 }, .{ 0.5, 1e6 + 1 }, .{ -inf, 1 }, .{ 0.5, std.math.nan(f64) } }) |ends| {
        c.base_shift = ends[0];
        c.max_shift = ends[1];
        try t.expectError(error.BadField, s.validate(&c));
    }
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // parsed and hand-built configs agree at each edge of the endpoint range
    for ([_]f64{ -1e6, -999999.5, 1e6, 1000001 }) |x| {
        const text = try edited(a, sample, "\"base_shift\": 0.5", try std.fmt.allocPrint(a, "\"base_shift\": {d}", .{x}));
        const parsed = s.parse(t.allocator, text);
        var hand = try s.parse(t.allocator, sample);
        hand.base_shift = x;
        if (parsed) |p| {
            try t.expectEqual(x, p.base_shift);
            try s.validate(&hand);
        } else |err| try t.expectError(err, s.validate(&hand));
    }
}
