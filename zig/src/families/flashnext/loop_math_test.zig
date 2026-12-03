const std = @import("std");
const math = @import("loop_math.zig");
const t = std.testing;

fn series(comptime factor: f32, comptime offset: f32) [28]f32 {
    var out: [28]f32 = undefined;
    for (0..7) |j| for (0..4) |i| {
        out[j * 4 + i] = @as(f32, @floatFromInt(j)) * factor * (@as(f32, @floatFromInt(i)) + offset);
    };
    return out;
}

const gsp = series(0.001, 1);
const gsr = series(0.002, -2);
const gmp = series(0.003, -1);
const gmr = series(0.001, 2);
const gp = series(0.002, 1);
const gr = series(0.001, -1);
const dp = series(0.001, -2);
const dr = series(0.002, 1);
const pd = [_]f32{ 0.01, 0.02, 0.02, 0.03, 0.03, 0.04, 0.04, 0.05, 0.05, 0.06, 0.06, 0.07, 0.07, 0.08 };
const rd = [_]f32{ -0.06, -0.04, -0.04, -0.02, -0.02, 0, 0, 0.02, 0.02, 0.04, 0.04, 0.06, 0.06, 0.08 };

fn expectClose(want: []const f32, got: []const f32) !void {
    try t.expectEqual(want.len, got.len);
    for (want, got) |w, g| try t.expectApproxEqAbs(w, g, 2e-5);
}

test "looped Flash Next math: FP32 WorkspaceEntry matches the independent fixture" {
    const p: math.Entry = .{
        .norm_s = &.{ 0.9, 1.1, 1.2, 0.8 },
        .norm_a = &.{ 1.0, 0.95, 1.05, 1.1 },
        .entry_a = &.{ 0.1, -0.2, 0.05, 0.3, -0.15, 0.25, 0.2, -0.05, 0.05, -0.1, 0.2, -0.3, 0.1, 0.15, -0.25, 0.2 },
        .entry_b = &.{ 0.2, -0.1, 0.3, 0.05, -0.25, 0.15, 0.4, -0.2 },
        .g_state_base = &.{ 0.01, -0.02, 0.03, -0.04 },
        .g_state_pass = &gsp,
        .g_state_rem = &gsr,
        .g_mix_base = &.{ 0.02, 0.01, -0.01, 0.03 },
        .g_mix_pass = &gmp,
        .g_mix_rem = &gmr,
    };
    const out = try math.workspaceEntry(t.allocator, p, &.{ 1, 2, 3, 4 }, &.{ 0.5, -1, 2, 1.5 }, 2, 1, 2);
    defer t.allocator.free(out);
    try expectClose(&.{ 1.002537826, 2.097244749, 3.059222138, 4.063614925 }, out);
}

test "looped Flash Next math: core-exit mixer and per-rank LoRA gates match independent fixtures" {
    const p: math.Mixer = .{
        .norm = &.{ 1.1, 0.9, 1.0, 1.2 },
        .mix_a = &.{ 0.2, 0.1, -0.1, 0.3, 0.05, -0.2, 0.25, 0.15 },
        .mix_b = &.{ 0.1, -0.2, 0.2, 0.05, -0.1, 0.3, 0.2, -0.15 },
        .gamma = &.{ 0.01, 0.02, -0.02, 0.03 },
        .gamma_pass = &gp,
        .gamma_rem = &gr,
        .delta_kappa = &.{ 0.1, -0.1, 0.05, -0.05 },
        .dkappa_pass = &dp,
        .dkappa_rem = &dr,
    };
    const out = try math.crossPassMixer(t.allocator, p, &.{ 0.3, -0.4, 0.8, 1.2 }, &.{ 0.5, -1, 2, 1.5 }, 2, 1, 2);
    defer t.allocator.free(out);
    try expectClose(&.{ 0.3294215381, -0.3609177143, 0.8473481899, 1.157830409 }, out);

    const x = [_]f32{ 0.2, -0.1, 0.5, 1.0, 0.3, -0.4 };
    const a = [_]f32{ 0.1, 0.2, -0.1, 0.3, -0.2, 0.05 };
    const b = [_]f32{ 0.2, -0.1, 0.3, 0.05 };
    const pass_d = [_]f32{ 0.01, 0.02, 0.02, 0.03, 0.03, 0.04, 0.04, 0.05, 0.05, 0.06, 0.06, 0.07, 0.07, 0.08 };
    const rem_d = [_]f32{ -0.06, -0.04, -0.04, -0.02, -0.02, 0, 0, 0.02, 0.02, 0.04, 0.04, 0.06, 0.06, 0.08 };
    const delta = try math.loraDelta(t.allocator, &x, 2, 3, &a, &b, 2, 4, .{ .pass_delta = &pass_d, .rem_delta = &rem_d, .pass = 1, .rem = 2 });
    defer t.allocator.free(delta);
    try expectClose(&.{ -0.04163, -0.019185, 0.03468, 0.14266 }, delta);
}

test "looped Flash Next math: malformed shapes and invalid gates are refused" {
    const p: math.Entry = .{
        .norm_s = &.{1},
        .norm_a = &.{1},
        .entry_a = &.{1},
        .entry_b = &.{1},
        .g_state_base = &.{1},
        .g_state_pass = &.{1},
        .g_state_rem = &.{1},
        .g_mix_base = &.{1},
        .g_mix_pass = &.{1},
        .g_mix_rem = &.{1},
    };
    try t.expectError(error.InvalidShape, math.workspaceEntry(t.allocator, p, &.{ 1, 2 }, &.{ 1, 2 }, 1, 0, 0));
    const x = [_]f32{1};
    const a = [_]f32{1};
    const b = [_]f32{1};
    try t.expectError(error.InvalidShape, math.loraDelta(t.allocator, &x, 1, 1, &a, &b, 1, 0, null));
    const bad_pd = [_]f32{0};
    const bad_rd = [_]f32{0};
    try t.expectError(error.InvalidShape, math.loraDelta(t.allocator, &x, 1, 1, &a, &b, 1, 1, .{ .pass_delta = &bad_pd, .rem_delta = &bad_rd, .pass = 1, .rem = 0 }));
}
