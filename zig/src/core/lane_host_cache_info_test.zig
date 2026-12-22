//! Capability policy survives the production adapters' late cache construction.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const pc = @import("prompt_cache.zig");

test "cache info: init then advertiseCache preserves rewind policy across detach and reattach" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    for ([_]bool{ true, false }) |cuts| {
        const info: api.Info = if (cuts) .{ .lanes = 1 } else .{ .lanes = 1, .rewind_cuts = false };
        var host = LaneHost.init(gpa, std.testing.io, &core, info);
        // Qwen35 and Hy4 build their store after the host; neither supplies prompt_cache at init.
        var store: pc.Store = undefined;
        store.rules = .{ .warm = .on };
        host.advertiseCache(&store);
        var got = host.engine().info();
        try std.testing.expect(got.prompt_cache and got.warm_turns);
        try std.testing.expectEqual(cuts, got.rewind_cuts);
        host.advertiseCache(null);
        got = host.engine().info();
        try std.testing.expect(!got.prompt_cache and !got.warm_turns);
        try std.testing.expect(!got.effectiveRewindCuts());
        host.advertiseCache(&store);
        try std.testing.expectEqual(cuts, host.engine().info().effectiveRewindCuts());
    }
}

test "cache info: init then direct prompt_cache assignment preserves default and explicit opt out" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    // Flash Next batch and Qwen27 attach their cache by assigning the advertised field directly.
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 1 });
    try std.testing.expect(!host.engine().info().prompt_cache);
    try std.testing.expect(!host.engine().info().effectiveRewindCuts());
    host.info_.prompt_cache = true;
    try std.testing.expect(host.engine().info().rewind_cuts);
    try std.testing.expect(host.engine().info().effectiveRewindCuts());
    host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 1, .rewind_cuts = false });
    host.info_.prompt_cache = true;
    try std.testing.expect(!host.engine().info().rewind_cuts);
    try std.testing.expect(!host.engine().info().effectiveRewindCuts());
}

test "cache info: no-cache control and cache present at init use both capability fields" {
    try std.testing.expect(@as(api.Info, .{}).rewind_cuts);
    try std.testing.expect(!@as(api.Info, .{}).effectiveRewindCuts());
    try std.testing.expect((api.Info{ .prompt_cache = true }).effectiveRewindCuts());
    try std.testing.expect(!(api.Info{ .prompt_cache = true, .rewind_cuts = false }).effectiveRewindCuts());
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 1, .prompt_cache = true });
    try std.testing.expect(host.engine().info().effectiveRewindCuts());
}
