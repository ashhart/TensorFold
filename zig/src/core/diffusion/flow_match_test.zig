//! FlowMatchEulerDiscreteScheduler against Diffusers' FP32 reference: schedules, trajectories and refusals.
const std = @import("std");
const flow = @import("flow_match.zig");

const a = std.testing.allocator;

fn expectDigest(label: []const u8, values: []const f32, want: []const u8) !void {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(values), &digest, .{});
    if (!std.mem.eql(u8, &std.fmt.bytesToHex(digest, .lower), want)) {
        std.debug.print("{s}: got {s}, want {s}\n", .{ label, std.fmt.bytesToHex(digest, .lower), want });
        return error.TestUnexpectedResult;
    }
}

const ScheduleCase = struct { label: []const u8, steps: u32, config: flow.Config, mu: ?f64, timesteps: []const u8, sigmas: []const u8 };

test "static, dynamic and terminal schedules match the Diffusers FP32 reference" {
    const cases = [_]ScheduleCase{
        .{ .label = "shift 1", .steps = 10, .config = .{ .shift = 1.0 }, .mu = null, .timesteps = "3f08beec786fd9b5e7b7b1aeb7d6b5416b9f45f4e339ce91fc4e635a023d198f", .sigmas = "3fec842647c885b70a1b1c62551da0ed8545f037337bcd2c13126304e7236831" },
        .{ .label = "shift 3", .steps = 10, .config = .{ .shift = 3.0 }, .mu = null, .timesteps = "50143945e4dde573759a5154cff664cc0eb8486db3870b83eb2ab9db8deaf061", .sigmas = "4969bde926368a433eb00c1efe434a3c9f1dd003685c1b97f8a61dd17f9a496c" },
        .{ .label = "shift 5", .steps = 25, .config = .{ .shift = 5.0 }, .mu = null, .timesteps = "bbdf247d4227dec012cf994c93a8df7d3c079d0b43410cf919a5044757ab5829", .sigmas = "e89f24e3f6810f62e324e70a3f7622567798e9e6ced635ba69d52356ebc2b96c" },
        .{ .label = "dynamic exponential", .steps = 20, .config = .{ .use_dynamic_shifting = true }, .mu = 0.8083, .timesteps = "7e4739f0a1ae00a84e292ae24f5658c85458526866cb5e449252cb509fa43a1b", .sigmas = "f189b3d590016d16de330b77aa27d7a2e7f6d1e13de06303e25775e528865f7f" },
        .{ .label = "dynamic linear", .steps = 20, .config = .{ .use_dynamic_shifting = true, .time_shift_type = .linear }, .mu = 0.8083, .timesteps = "7619f7663ae41ae1d65f8f12ef5f519884abe8d8b754ac50742a09a506e50fce", .sigmas = "f744ffc413cebd1aa9dbfdc6f5ecec7de741cee10099b12d42143092783a79ad" },
        .{ .label = "shift terminal", .steps = 20, .config = .{ .shift = 3.0, .shift_terminal = 0.1 }, .mu = null, .timesteps = "d857154bb5233e2c973ca184f74063eac864fb04755d1d5b6748fe8d7a08c69d", .sigmas = "1ea22b20083ca4a6608a7d6dab1ec0f4f6199946107e26287250ad1e1260b168" },
    };
    for (cases) |c| {
        var scheduler = flow.FlowMatchEulerDiscreteScheduler.init(c.config);
        defer scheduler.deinit(a);
        try scheduler.setTimesteps(a, c.steps, c.mu);
        try expectDigest(c.label, scheduler.timesteps, c.timesteps);
        try expectDigest(c.label, scheduler.sigmas, c.sigmas);
        try std.testing.expectEqual(c.steps, scheduler.timesteps.len);
        try std.testing.expectEqual(c.steps + 1, scheduler.sigmas.len);
        try std.testing.expectEqual(@as(f32, 0), scheduler.sigmas[c.steps]);
    }
}

test "custom FP32 sigmas go through Diffusers' static shift" {
    var scheduler = flow.FlowMatchEulerDiscreteScheduler.init(.{ .shift = 3.0 });
    defer scheduler.deinit(a);
    const custom = [_]f32{ 1.0, 0.8, 0.6, 0.4, 0.2 };
    try scheduler.setTimestepsFromSigmas(a, &custom, null);
    try expectDigest("custom timesteps", scheduler.timesteps, "74a9943fd0a14530ef02990a0b6cb62971a2cdbc943e1eae352b40765f7e7e01");
    try expectDigest("custom sigmas", scheduler.sigmas, "f7e617a3c52950ab8fd01c9dd3420f7e9ac93baa28b17e30d40b09d975faacae");
}

const sample = [_]f32{ 0.1, -0.25, 0.5, 0.75, -1.0, 0.333 };
const model = [_]f32{ 0.05, -0.1, 0.2, -0.3, 0.4, -0.15 };

fn run(steps: u32, shift: f64, in_place: bool, frames: *[6 * 10]f32) !void {
    var scheduler = flow.FlowMatchEulerDiscreteScheduler.init(.{ .shift = shift });
    defer scheduler.deinit(a);
    try scheduler.setTimesteps(a, steps, null);
    var x: [6]f32 = sample;
    for (0..steps) |k| {
        if (in_place) {
            try scheduler.step(&x, &model, k, &x);
        } else {
            var next: [6]f32 = undefined;
            try scheduler.step(&x, &model, k, &next);
            x = next;
        }
        @memcpy(frames[k * 6 ..][0..6], &x);
    }
}

test "the Euler trajectory matches the Diffusers FP32 reference" {
    var frames: [6 * 10]f32 = undefined;
    try run(10, 3.0, false, &frames);
    try expectDigest("trajectory", &frames, "2bfb58c66baf2cc86cb14f542d5fa32448e633eb7eaf0b4475cbdacb4689f23b");
    // The reference's last frame, last element.
    try std.testing.expectEqual(@as(u32, 0x3ef74bc7), @as(u32, @bitCast(frames[59])));
}

test "in-place and out-of-place steps are bit-identical" {
    var separate: [6 * 10]f32 = undefined;
    var same: [6 * 10]f32 = undefined;
    try run(10, 3.0, false, &separate);
    try run(10, 3.0, true, &same);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&separate), std.mem.sliceAsBytes(&same));
}

test "one Euler step from sigma 1 subtracts the model output" {
    var scheduler = flow.FlowMatchEulerDiscreteScheduler.init(.{ .shift = 5.0 });
    defer scheduler.deinit(a);
    try scheduler.setTimesteps(a, 1, null);
    var next: [6]f32 = undefined;
    try scheduler.step(&sample, &model, 0, &next);
    var expected: [6]f32 = undefined;
    for (&expected, sample, model) |*e, s, m| e.* = s - m;
    try std.testing.expectEqualSlices(f32, &expected, &next);
    try expectDigest("one step", &next, "73ebcb551eb76b61ae7ae62421cc8e92de576bec888f34489163ab92ce9aca18");
}

test "invalid schedules and steps are refused without leaking" {
    {
        var scheduler = flow.FlowMatchEulerDiscreteScheduler.init(.{});
        defer scheduler.deinit(a);
        try std.testing.expectError(error.InvalidStepCount, scheduler.setTimesteps(a, 0, null));
        var out: [6]f32 = undefined;
        try std.testing.expectError(error.ScheduleNotSet, scheduler.step(&sample, &model, 0, &out));
    }
    inline for (.{ std.math.nan(f64), std.math.inf(f64), -1.0, 0.0 }) |shift| {
        var scheduler = flow.FlowMatchEulerDiscreteScheduler.init(.{ .shift = shift });
        defer scheduler.deinit(a);
        try std.testing.expectError(error.InvalidShift, scheduler.setTimesteps(a, 4, null));
    }
    {
        var scheduler = flow.FlowMatchEulerDiscreteScheduler.init(.{ .use_dynamic_shifting = true });
        defer scheduler.deinit(a);
        try std.testing.expectError(error.MissingMu, scheduler.setTimesteps(a, 4, null));
        try std.testing.expectError(error.NonFiniteMu, scheduler.setTimesteps(a, 4, std.math.nan(f64)));
    }
    {
        var scheduler = flow.FlowMatchEulerDiscreteScheduler.init(.{ .shift_terminal = 1.0 });
        defer scheduler.deinit(a);
        try std.testing.expectError(error.InvalidShiftTerminal, scheduler.setTimesteps(a, 4, null));
    }
    {
        var scheduler = flow.FlowMatchEulerDiscreteScheduler.init(.{});
        defer scheduler.deinit(a);
        try std.testing.expectError(error.EmptySigmas, scheduler.setTimestepsFromSigmas(a, &.{}, null));
        const bad = [_]f32{ 1.0, std.math.nan(f32) };
        try std.testing.expectError(error.NonFiniteSigma, scheduler.setTimestepsFromSigmas(a, &bad, null));
    }
    {
        var scheduler = flow.FlowMatchEulerDiscreteScheduler.init(.{ .shift = 3.0 });
        defer scheduler.deinit(a);
        try scheduler.setTimesteps(a, 4, null);
        var out: [6]f32 = undefined;
        try std.testing.expectError(error.LengthMismatch, scheduler.step(&sample, model[0..5], 0, &out));
        try std.testing.expectError(error.StepOutOfRange, scheduler.step(&sample, &model, 4, &out));
        var nan_sample: [6]f32 = sample;
        nan_sample[2] = std.math.nan(f32);
        try std.testing.expectError(error.NonFiniteInput, scheduler.step(&nan_sample, &model, 0, &out));
        var inf_model: [6]f32 = model;
        inf_model[0] = std.math.inf(f32);
        try std.testing.expectError(error.NonFiniteInput, scheduler.step(&sample, &inf_model, 0, &out));
    }
}

test "one step with a terminal sigma is refused instead of dividing by zero" {
    inline for (.{ 0.0, 0.1 }) |terminal| {
        var scheduler = flow.FlowMatchEulerDiscreteScheduler.init(.{ .shift_terminal = terminal });
        defer scheduler.deinit(a);
        try std.testing.expectError(error.InvalidShiftTerminal, scheduler.setTimesteps(a, 1, null));
    }
    var scheduler = flow.FlowMatchEulerDiscreteScheduler.init(.{ .shift_terminal = 0.1 });
    defer scheduler.deinit(a);
    const custom = [_]f32{ 0.8, 0.5, 1.0 };
    try std.testing.expectError(error.InvalidShiftTerminal, scheduler.setTimestepsFromSigmas(a, &custom, null));
}

test "linear dynamic shifting refuses a non-positive mu and a huge mu leaves no NaN schedule" {
    var linear = flow.FlowMatchEulerDiscreteScheduler.init(.{ .use_dynamic_shifting = true, .time_shift_type = .linear });
    defer linear.deinit(a);
    try std.testing.expectError(error.InvalidShift, linear.setTimesteps(a, 4, 0.0));
    try std.testing.expectError(error.InvalidShift, linear.setTimesteps(a, 4, -1.0));

    var exponential = flow.FlowMatchEulerDiscreteScheduler.init(.{ .use_dynamic_shifting = true });
    defer exponential.deinit(a);
    try exponential.setTimesteps(a, 4, 100.0);
    for (exponential.sigmas) |value| try std.testing.expect(std.math.isFinite(value));
    try std.testing.expectError(error.InvalidShift, exponential.setTimesteps(a, 4, 1000.0));
}
