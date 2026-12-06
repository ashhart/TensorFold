//! Synthetic checkpoints and captured memory counts exercise the CLI report without a GPU load.
const std = @import("std");
const F = @import("qwen4").family;
const plan = F.metal_plan;
const command = @import("metal_plan.zig");
const t = std.testing;
const GiB: u64 = 1 << 30;

test "plan: Metal fixture reports the admission verdict at several windows and cache settings" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const fixture = try F.device_fixture.Fixture.open(a, t.io);
    defer fixture.close();
    var p: F.Problem = .{};
    var c = try F.config.parse(a, F.device_fixture.config, &p);
    defer c.deinit();
    const inventory = try plan.inventory(a, t.io, fixture.path, &c, &p);
    for ([_]usize{ 16, 32, 64 }) |context| {
        const baseline = try plan.fit(&c, inventory, .{ .context = @intCast(context), .lanes = 1, .lanes_fixed = true, .prompt_cache_gib = 0 }, GiB, &p);
        const exact = baseline.plan.device + baseline.draw;
        for ([_]u64{ exact - 1, exact, exact + GiB }) |available| {
            for ([_]?f64{ null, 0 }) |cache| {
                const o: plan.Options = .{ .context = @intCast(context), .lanes = 1, .lanes_fixed = true, .prompt_cache_gib = cache };
                const expected: u8 = if (plan.fit(&c, inventory, o, available, &p)) |_| 0 else |_| 1;
                const allocated = if (cache == null) GiB / 2 else 0;
                var out: std.Io.Writer.Allocating = .init(a);
                const code = try command.report(&out.writer, &c, inventory, o, available + 2 * GiB + allocated, allocated, 2 * GiB, &p);
                try t.expectEqual(expected, code);
                if (available == exact) try t.expectEqual(@as(u8, if (cache == null) 1 else 0), code);
                std.debug.print("fixture context={d} available={d} cache={?d}: {s}", .{ context, available, cache, out.written() });
            }
        }
    }
}

test "plan: Metal refuses an unpriced family by name before device or checkpoint access" {
    var out: std.Io.Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    const code = try command.run(t.allocator, t.io, &out.writer, "missing-fixture", "gemma4", .{ .mem_gb = @as(?f64, null), .ram = @as([]const u64, &.{}), .start = plan.Options{} });
    try t.expectEqual(@as(u8, 1), code);
    try t.expect(std.mem.indexOf(u8, out.written(), "gemma4: Metal has no complete pre-load memory plan") != null);
}
