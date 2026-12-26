//! Boot-only form transformations, cleanup and automatic KV memory accounting.
const std = @import("std");
test {
    _ = @import("forms_parallel.zig");
    _ = @import("load_pipeline_test.zig");
    _ = @import("boot_plan.zig");
    _ = @import("forms_inplace.zig");
    _ = @import("ex_stacks.zig");
    _ = @import("kv_pool_auto.zig");
    _ = @import("load_test.zig");
    _ = @import("load_chunk_test.zig");
    _ = @import("dev_arena.zig");
    _ = @import("boot_mem.zig");
    _ = @import("embed_mmap.zig");
}

test "auto KV: actual static growth reclaims capacity on a tight unified-memory profile without crossing hard floor" {
    const auto = @import("kv_pool_auto.zig");
    const budget = @import("kv").budget;
    const available = 11.87;
    const old = auto.autoTokens(.{ .avail_bytes = @intFromFloat(available * budget.GiB), .bytes_a_token = 1060, .growth_est_gib = auto.inplace_growth_gib, .split = true, .world = 2 });
    const growth = 2.0;
    const new = auto.autoTokens(.{ .avail_bytes = @intFromFloat(available * budget.GiB), .bytes_a_token = 1060, .growth_est_gib = growth, .split = true, .world = 2 });
    try std.testing.expect(new > old + 1_000_000);
    const pool = @as(f64, @floatFromInt(new)) * 1060 / budget.GiB;
    try std.testing.expect(budget.afterBoot(available, pool, available - growth - pool, 0, budget.zig_dip_gib, 4, new, 1060).ok);
    try std.testing.expectEqual(@as(u64, 0), new % 512);
}

const Model = struct {
    gpa: std.mem.Allocator,
    cfg: @import("config.zig").Config,
    runner: @import("run.zig").Runner,
    weights: @import("cuda_weights.zig").Weights,
    f: @import("forward.zig").Forward,
    slots: u32,
};
const State = @import("forward_prefill.zig").State;
const options = .{ .drafts = false, .prefill_rows = @as(u32, 16), .own_prefill = false };

/// A K2-width single-slot model with no device: enough for the host preview, filled in place for stable pointers.
fn fixture(a: std.mem.Allocator, model: *Model, state: *State) !void {
    const w = try a.create(@import("block.zig").Widths);
    w.* = .{};
    try @import("widths_listing.zig").parseDense(a, w, @embedFile("fixtures/dense-k2.txt"));
    try @import("widths_listing.zig").parseExperts(a, w, @embedFile("fixtures/expert-k2.txt"));
    model.gpa = std.testing.allocator;
    model.cfg = .{};
    model.slots = 1;
    model.weights = .{ .gpa = a };
    model.runner = .{ .gpa = a, .d = undefined, .stream = undefined, .kernels = undefined, .triton = undefined, .weights = &model.weights };
    model.f = @import("forward.zig").Forward.init(a, &model.cfg, w, .{}, &model.runner, undefined);
    state.* = .{};
    model.f.prefill_state = state;
}

test "boot plan preview keeps live programs and bindings untouched" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var model: Model = undefined;
    var state: State = undefined;
    try fixture(arena.allocator(), &model, &state);
    const growth = (try @import("kv_plan_growth.zig").estimate(&model, options, true, true, false, true)).?;
    try t.expect(growth > 1);
    try t.expectEqual(@as(usize, 0), model.f.programs.count());
    try t.expectEqual(@as(usize, 0), model.runner.addrs.count());
    try t.expectEqual(@as(u32, 0), model.f.planned_rows);
    try t.expect(model.f.opts.pool == null);
    try t.expect(state.k4ws.plan == null);
}

test "auto KV: TF_DSV41_KV_PLAN_PREVIEW unset or 0 keeps the measured growth constants" {
    const t = std.testing;
    const auto = @import("kv_pool_auto.zig");
    const growth = @import("kv_plan_growth.zig");
    const env = @import("sys").env;
    defer _ = env.unsetenv(growth.env_name);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var model: Model = undefined;
    var state: State = undefined;
    try fixture(arena.allocator(), &model, &state);
    try t.expect((try growth.estimate(&model, options, true, true, false, true)) != null);
    for ([_]?[:0]const u8{ null, "0" }) |value| {
        if (value) |v| _ = env.setenv(growth.env_name, v, 1) else _ = env.unsetenv(growth.env_name);
        const chosen = try growth.optIn(&model, options, true, true, false, true);
        try t.expect(chosen == null);
        try t.expectEqual(auto.inplace_growth_gib, auto.growthGib(chosen, true, 1));
        try t.expectEqual(auto.default_growth_gib, auto.growthGib(chosen, false, 1));
        try t.expect(auto.growthGib(chosen, false, 2) > auto.default_growth_gib + 0.25);
    }
}

test "auto KV: TF_DSV41_KV_PLAN_PREVIEW=1 prices the pool from the boot-plan preview and refuses other text" {
    const t = std.testing;
    const auto = @import("kv_pool_auto.zig");
    const growth = @import("kv_plan_growth.zig");
    const env = @import("sys").env;
    defer _ = env.unsetenv(growth.env_name);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var model: Model = undefined;
    var state: State = undefined;
    try fixture(arena.allocator(), &model, &state);
    _ = env.setenv(growth.env_name, "1", 1);
    const preview = (try growth.estimate(&model, options, true, true, false, true)).?;
    const chosen = (try growth.optIn(&model, options, true, true, false, true)).?;
    try t.expectEqual(preview, chosen);
    try t.expect(chosen != auto.inplace_growth_gib);
    for ([_]bool{ true, false }) |inplace| try t.expectEqual(chosen, auto.growthGib(chosen, inplace, 1));
    model.slots = 2;
    try t.expect((try growth.optIn(&model, options, true, true, false, true)) == null);
    _ = env.setenv(growth.env_name, "yes", 1);
    try t.expectError(error.InvalidEnvironment, growth.optIn(&model, options, true, true, false, true));
}
