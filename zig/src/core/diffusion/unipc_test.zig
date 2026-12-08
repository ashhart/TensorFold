//! UniPCMultistepScheduler on Wan's flow sigmas: schedules, order transitions, trajectories and refusals.
const std = @import("std");
const unipc = @import("unipc.zig");

const a = std.testing.allocator;
const sample = [_]f32{ 0.1, -0.25, 0.5, 0.75, -1.0, 0.333 };
const model = [_]f32{ 0.05, -0.1, 0.2, -0.3, 0.4, -0.15 };

fn expectDigest(label: []const u8, values: []const f32, want: []const u8) !void {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(values), &digest, .{});
    if (!std.mem.eql(u8, &std.fmt.bytesToHex(digest, .lower), want)) {
        std.debug.print("{s}: got {s}, want {s}\n", .{ label, std.fmt.bytesToHex(digest, .lower), want });
        return error.TestUnexpectedResult;
    }
}

fn run(steps: u32, shift: ?f64, order: u8, in_place: bool, frames: *[6 * 12]f32) !void {
    var scheduler = unipc.UniPCMultistepScheduler.init(.{ .solver_order = order });
    defer scheduler.deinit(a);
    try scheduler.setTimesteps(a, steps, shift);
    var x: [6]f32 = sample;
    for (0..steps) |k| {
        if (in_place) {
            try scheduler.step(a, &x, &model, k, &x);
        } else {
            var next: [6]f32 = undefined;
            try scheduler.step(a, &x, &model, k, &next);
            x = next;
        }
        @memcpy(frames[k * 6 ..][0..6], &x);
    }
}

test "flow sigma grids match the Diffusers reference for Wan's shifts" {
    const cases = [_]struct { label: []const u8, steps: u32, shift: f64, timesteps: []const u8, sigmas: []const u8 }{
        .{ .label = "shift 3", .steps = 10, .shift = 3.0, .timesteps = "6520ee80bd020d61503c909e96e86b65cf852024ec6df1e35648e94dcfb531be", .sigmas = "0a9f24f5b377755a5328d878c926aeebd4369ea2a4bdd67b0eb60e25f41f52d4" },
        .{ .label = "shift 5", .steps = 12, .shift = 5.0, .timesteps = "6b963cbe4203873cf5815b9d5ae20514e2d63d57c8c0c7bc14cadbce007b70db", .sigmas = "17402bde38dac28405bf4f1482710ca288a09db96ed717eaad600621e3c57d7c" },
        .{ .label = "order 1", .steps = 8, .shift = 5.0, .timesteps = "ec29ffff046271c4a21055407f20a103e64bd42b4d781e36fae800f1fe7d5a2d", .sigmas = "09cb83bf9cd0d9fe5bac0da902a13f0f7a3d1308ef21147721f4ef84769f23f9" },
    };
    for (cases) |c| {
        var scheduler = unipc.UniPCMultistepScheduler.init(.{ .solver_order = 2 });
        defer scheduler.deinit(a);
        try scheduler.setTimesteps(a, c.steps, c.shift);
        try expectDigest(c.label, scheduler.timesteps, c.timesteps);
        try expectDigest(c.label, scheduler.sigmas, c.sigmas);
        try std.testing.expectEqual(c.steps, scheduler.timesteps.len);
        try std.testing.expectEqual(c.steps + 1, scheduler.sigmas.len);
        try std.testing.expect(scheduler.sigmas[0] < 1.0);
        try std.testing.expectEqual(@as(f32, 0), scheduler.sigmas[c.steps]);
    }
}

test "a one-step flow schedule runs straight to the x0 prediction" {
    var scheduler = unipc.UniPCMultistepScheduler.init(.{ .solver_order = 2 });
    defer scheduler.deinit(a);
    try scheduler.setTimesteps(a, 1, 3.0);
    try std.testing.expectEqual(@as(usize, 1), scheduler.timesteps.len);
    try std.testing.expectEqual(@as(f32, 0), scheduler.sigmas[1]);
    var out: [6]f32 = undefined;
    try scheduler.step(a, &sample, &model, 0, &out);
    var expected: [6]f32 = undefined;
    for (&expected, sample, model) |*e, s, m| e.* = s - scheduler.sigmas[0] * m;
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&expected), std.mem.sliceAsBytes(&out));
}

test "a one-step schedule with a terminal sigma is refused" {
    var scheduler = unipc.UniPCMultistepScheduler.init(.{ .solver_order = 2, .shift_terminal = 0.1 });
    defer scheduler.deinit(a);
    try std.testing.expectError(error.InvalidShiftTerminal, scheduler.setTimesteps(a, 1, 3.0));
}

test "the order-2 trajectory matches the Diffusers FP32 reference" {
    var frames: [6 * 12]f32 = undefined;
    try run(10, 3.0, 2, false, &frames);
    try expectDigest("order 2 shift 3", frames[0 .. 6 * 10], "02e370b4109128b22dd93b62de33ba1471ce3ea6a3746c9238119f16889d58a9");
    try run(12, 5.0, 2, false, &frames);
    try expectDigest("order 2 shift 5", frames[0 .. 6 * 12], "24315d5d6fab79c19e0fd85b7ad9a73a669367be6f9010969ba8c3580a711eb3");
}

test "the order-1 trajectory matches the Diffusers FP32 reference" {
    var frames: [6 * 12]f32 = undefined;
    try run(8, 5.0, 1, false, &frames);
    try expectDigest("order 1 shift 5", frames[0 .. 6 * 8], "2753849598d74e561792dc4dce100e4cd0f568a51880ed330dce1580ccb3bfd9");
}

test "order 1 starts, order 2 takes over and the last step lowers its order" {
    var scheduler = unipc.UniPCMultistepScheduler.init(.{ .solver_order = 2 });
    defer scheduler.deinit(a);
    try scheduler.setTimesteps(a, 10, 3.0);
    var x: [6]f32 = sample;
    var next: [6]f32 = undefined;
    for (0..10) |k| {
        const expected: usize = if (k == 0 or k == 9) 1 else 2;
        try scheduler.step(a, &x, &model, k, &next);
        try std.testing.expectEqual(expected, scheduler.this_order);
        x = next;
    }
    try std.testing.expectEqual(@as(usize, 10), scheduler.step_index);
    try std.testing.expectEqual(@as(usize, 2), scheduler.lower_order_nums);
}

test "in-place and out-of-place steps are bit-identical" {
    var separate: [6 * 12]f32 = undefined;
    var same: [6 * 12]f32 = undefined;
    try run(12, 5.0, 2, false, &separate);
    try run(12, 5.0, 2, true, &same);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&separate), std.mem.sliceAsBytes(&same));
}

test "reset repeats a run bit for bit and the schedule survives it" {
    var scheduler = unipc.UniPCMultistepScheduler.init(.{ .solver_order = 2 });
    defer scheduler.deinit(a);
    try scheduler.setTimesteps(a, 10, 3.0);
    var first: [6 * 10]f32 = undefined;
    var second: [6 * 10]f32 = undefined;
    for ([_]*[6 * 10]f32{ &first, &second }, 0..) |frames, pass| {
        if (pass == 1) scheduler.reset();
        var x: [6]f32 = sample;
        for (0..10) |k| {
            var next: [6]f32 = undefined;
            try scheduler.step(a, &x, &model, k, &next);
            @memcpy(frames[k * 6 ..][0..6], &next);
            x = next;
        }
    }
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&first), std.mem.sliceAsBytes(&second));
    try std.testing.expectEqual(@as(usize, 10), scheduler.timesteps.len);
}

test "order 3 runs to the final x0 without NaN or Infinity" {
    var scheduler = unipc.UniPCMultistepScheduler.init(.{ .solver_order = 3 });
    defer scheduler.deinit(a);
    try scheduler.setTimesteps(a, 6, 3.0);
    var x: [6]f32 = sample;
    var next: [6]f32 = undefined;
    for (0..6) |k| {
        try scheduler.step(a, &x, &model, k, &next);
        for (next) |v| try std.testing.expect(std.math.isFinite(v));
        x = next;
    }
    try std.testing.expectEqual(@as(usize, 1), scheduler.this_order);
}

test "a shift override builds the other shift's schedule" {
    var scheduler = unipc.UniPCMultistepScheduler.init(.{ .solver_order = 2, .flow_shift = 3.0 });
    defer scheduler.deinit(a);
    try scheduler.setTimesteps(a, 12, 5.0);
    try expectDigest("override shift 5", scheduler.sigmas, "17402bde38dac28405bf4f1482710ca288a09db96ed717eaad600621e3c57d7c");
}

test "a mid-trajectory length change is refused without touching state" {
    var scheduler = unipc.UniPCMultistepScheduler.init(.{ .solver_order = 2 });
    defer scheduler.deinit(a);
    try scheduler.setTimesteps(a, 10, 3.0);
    var x: [6]f32 = sample;
    var next: [6]f32 = undefined;
    try scheduler.step(a, &x, &model, 0, &next);
    x = next;
    const short_sample = [_]f32{ 0.1, 0.2, 0.3, 0.4, 0.5 };
    const short_model = [_]f32{ 0.05, -0.1, 0.2, -0.3, 0.4 };
    var short_out: [5]f32 = undefined;
    try std.testing.expectError(error.LengthMismatch, scheduler.step(a, &short_sample, &short_model, 1, &short_out));
    try std.testing.expectEqual(@as(usize, 1), scheduler.step_index);
    try std.testing.expectEqual(@as(usize, 1), scheduler.history_count);
    try std.testing.expectEqual(@as(usize, 6), scheduler.sample_len);
    try scheduler.step(a, &x, &model, 1, &next);
    try std.testing.expectEqual(@as(usize, 2), scheduler.step_index);
}

test "an x0 overflow is refused before the step state moves, on the first and final steps" {
    const huge = [_]f32{ 3e38, -3e38, 3e38, -3e38, 3e38, -3e38 };
    const huge_model = [_]f32{ -3e38, 3e38, -3e38, 3e38, -3e38, 3e38 };
    var broken = unipc.UniPCMultistepScheduler.init(.{ .solver_order = 2 });
    defer broken.deinit(a);
    var clean = unipc.UniPCMultistepScheduler.init(.{ .solver_order = 2 });
    defer clean.deinit(a);
    try broken.setTimesteps(a, 4, 3.0);
    try clean.setTimesteps(a, 4, 3.0);

    var out: [6]f32 = undefined;
    try std.testing.expectError(error.NonFiniteOutput, broken.step(a, &huge, &huge_model, 0, &out));
    try std.testing.expectEqual(@as(usize, 0), broken.step_index);
    try std.testing.expectEqual(@as(usize, 0), broken.history_count);
    try std.testing.expectEqual(@as(usize, 0), broken.sample_len);

    var clean_x: [6]f32 = sample;
    var clean_next: [6]f32 = undefined;
    var broken_x: [6]f32 = sample;
    var broken_next: [6]f32 = undefined;
    for (0..3) |k| {
        try clean.step(a, &clean_x, &model, k, &clean_next);
        try broken.step(a, &broken_x, &model, k, &broken_next);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&clean_next), std.mem.sliceAsBytes(&broken_next));
        clean_x = clean_next;
        broken_x = broken_next;
    }
    try std.testing.expectError(error.NonFiniteOutput, broken.step(a, &huge, &huge_model, 3, &out));
    try std.testing.expectEqual(@as(usize, 3), broken.step_index);
    try std.testing.expectEqual(@as(usize, 2), broken.history_count);
    try broken.step(a, &broken_x, &model, 3, &broken_next);
    try clean.step(a, &clean_x, &model, 3, &clean_next);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&clean_next), std.mem.sliceAsBytes(&broken_next));
}

test "invalid configurations and steps are refused without leaking" {
    {
        var scheduler = unipc.UniPCMultistepScheduler.init(.{ .solver_order = 2 });
        defer scheduler.deinit(a);
        try std.testing.expectError(error.InvalidStepCount, scheduler.setTimesteps(a, 0, 3.0));
        var out: [6]f32 = undefined;
        try std.testing.expectError(error.ScheduleNotSet, scheduler.step(a, &sample, &model, 0, &out));
    }
    inline for (.{ @as(u8, 0), @as(u8, 4) }) |order| {
        var scheduler = unipc.UniPCMultistepScheduler.init(.{ .solver_order = order });
        defer scheduler.deinit(a);
        try std.testing.expectError(error.InvalidSolverOrder, scheduler.setTimesteps(a, 4, 3.0));
    }
    {
        var scheduler = unipc.UniPCMultistepScheduler.init(.{ .prediction_type = .epsilon });
        defer scheduler.deinit(a);
        try std.testing.expectError(error.UnsupportedPrediction, scheduler.setTimesteps(a, 4, 3.0));
    }
    {
        var scheduler = unipc.UniPCMultistepScheduler.init(.{ .predict_x0 = false });
        defer scheduler.deinit(a);
        try std.testing.expectError(error.UnsupportedPrediction, scheduler.setTimesteps(a, 4, 3.0));
    }
    {
        var scheduler = unipc.UniPCMultistepScheduler.init(.{});
        defer scheduler.deinit(a);
        try std.testing.expectError(error.InvalidShift, scheduler.setTimesteps(a, 4, std.math.nan(f64)));
        try std.testing.expectError(error.InvalidShift, scheduler.setTimesteps(a, 4, 0.0));
    }
    {
        var scheduler = unipc.UniPCMultistepScheduler.init(.{ .solver_order = 2 });
        defer scheduler.deinit(a);
        try scheduler.setTimesteps(a, 4, 3.0);
        var out: [6]f32 = undefined;
        try std.testing.expectError(error.LengthMismatch, scheduler.step(a, &sample, model[0..5], 0, &out));
        try std.testing.expectError(error.StepOutOfRange, scheduler.step(a, &sample, &model, 4, &out));
        try std.testing.expectError(error.StepOutOfOrder, scheduler.step(a, &sample, &model, 1, &out));
        var bad: [6]f32 = sample;
        bad[1] = std.math.inf(f32);
        try std.testing.expectError(error.NonFiniteInput, scheduler.step(a, &bad, &model, 0, &out));
        var bad_model: [6]f32 = model;
        bad_model[3] = std.math.nan(f32);
        try std.testing.expectError(error.NonFiniteInput, scheduler.step(a, &sample, &bad_model, 0, &out));
    }
}
