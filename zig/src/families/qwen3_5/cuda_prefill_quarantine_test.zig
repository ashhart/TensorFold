const std = @import("std");
const t = std.testing;
const E = @import("cuda_engine.zig");
const lanes = @import("lanes");
const prefill = @import("cuda_prefill.zig");
const Fake = @import("cuda_prefill_test.zig").Fake;

/// A pool quarantined between host-stepped prompt rows must stop before the next engine forward.
pub fn quarantineStopsForward() !void {
    const prompt = try t.allocator.alloc(u32, 2 * E.grid_rows);
    defer t.allocator.free(prompt);
    @memset(prompt, 7);
    var fake_engine: Fake.Engine = .{};
    defer fake_engine.deinit();
    var pages: Fake.Pages = .{};
    var fake: Fake = .{ .e = &fake_engine, .pages = &pages };
    defer fake.deinit();
    var stream = try lanes.Stream.init(t.allocator, .{ .id = "quarantine-between-prefill-cuts", .prompt = prompt, .max_new = 1, .drafts = false });
    defer stream.deinit(t.allocator);

    const first_done = try prefill.step(&fake, &stream, 512);
    try t.expect(!first_done);
    try t.expectEqual(@as(usize, 1), fake_engine.calls.items.len);
    pages.quarantined = true;
    try t.expectError(error.PoolQuarantined, prefill.step(&fake, &stream, 512));
    try t.expectEqual(@as(usize, 1), fake_engine.calls.items.len);
}
