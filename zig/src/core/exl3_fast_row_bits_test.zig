//! A routed row keeps its bits whether it runs alone or beside rows that picked the same experts.
const std = @import("std");
const t = std.testing;
const m = @import("metal");
const ex = @import("exl3_projection.zig");
const fast = @import("exl3_fast.zig");
const sup = @import("exl3_fast_test_support.zig");
const Plan = @import("exl3_fast_plan_test.zig").Plan;

const n_experts = 20;
const max_rows = 30;

/// How many rows each planned job held, by count, so a run that shared no expert cannot pass.
const Shared = [5]usize;

const Cell = struct {
    device: m.Device,
    queue: m.Queue,
    p: *const fast.Pipelines,
    k: usize,
    n: usize,
    picks: usize,
    mats: []const sup.MatrixFixture,
    descs: m.Buffer,
    routes: m.Buffer,
    sources: m.Buffer,
    x: m.Buffer,

    /// Runs rows [first, first + rows) in one call and returns their fp32 sums, then their fp32 outputs.
    fn run(c: Cell, first: usize, rows: usize, wide: bool, shared: ?*Shared) ![]u8 {
        const slots = rows * c.picks;
        const bytes = slots * c.n * 4;
        const y = try c.device.buffer(bytes, m.ResourceOptions.shared);
        defer y.deinit();
        const scratch = try c.device.buffer(try fast.scratchBytes(c.k, c.n, slots, 1), m.ResourceOptions.shared);
        defer scratch.deinit();
        const cb = c.queue.commandBuffer();
        const e = cb.compute(.concurrent);
        for (c.mats) |w| ex.useMatrix(e, w.matrix);
        try fast.encode.encodeIndexed(c.p, e, .{ .descriptors = .{ .buffer = c.descs }, .count = n_experts, .k = c.k, .n = c.n }, .{ .buffer = c.x, .offset = first * c.k * 2 }, .{ .buffer = y }, .{ .buffer = scratch }, .{
            .count = slots,
            .x_stride = c.k,
            .y_stride = c.n,
            .output = .f32,
            .input_ids = .{ .buffer = c.sources },
            .input_rows = rows,
            .routes = .{ .ids = .{ .buffer = c.routes, .offset = first * c.picks * 4 } },
        }, .{ .force_moe128 = wide });
        try sup.complete(cb, e);
        if (shared) |seen| {
            const plan: *const Plan = @ptrCast(@alignCast(scratch.contents() + try fast.partialsOffset(c.k, c.n, slots)));
            var jobs: usize = 0;
            for (plan.ind) |bucket| jobs += bucket[1];
            for (plan.jobs[0..jobs]) |job| seen[job.count] += 1;
        }
        return std.mem.concat(t.allocator, u8, &.{ scratch.contents()[try fast.sumsOffset(c.k, slots)..][0..bytes], y.slice(u8, bytes) });
    }

    /// Fp32 values of `rows` rows that differ between one call and one call a row.
    fn differing(c: Cell, rows: usize, wide: bool, shared: *Shared) !usize {
        const batch = try c.run(0, rows, wide, shared);
        defer t.allocator.free(batch);
        const row_bytes = c.picks * c.n * 4;
        var bad: usize = 0;
        for (0..rows) |r| {
            const alone = try c.run(r, 1, wide, null);
            defer t.allocator.free(alone);
            for ([_]usize{ 0, 1 }) |part| {
                const got = batch[(part * rows + r) * row_bytes ..][0..row_bytes];
                const want = alone[part * row_bytes ..][0..row_bytes];
                for (std.mem.bytesAsSlice(u32, got), std.mem.bytesAsSlice(u32, want)) |a, b| bad += @intFromBool(a != b);
            }
        }
        return bad;
    }
};

test "a routed row's bits do not depend on the other rows in the call, H=4,5,6,8, W=8 and moe128" {
    const device = try m.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var p = try fast.Pipelines.load(device);
    defer p.deinit();
    var prng = std.Random.DefaultPrng.init(0x4d6f45);
    const rng = prng.random();
    var failed: usize = 0;
    for ([_][2]usize{ .{ 128, 256 }, .{ 256, 128 } }) |shape| for ([_]u16{ 4, 5, 6, 8 }) |halves| {
        var mats: [n_experts]sup.MatrixFixture = undefined;
        var made: usize = 0;
        defer for (mats[0..made]) |w| w.deinit();
        const descs = try device.buffer(n_experts * @sizeOf(ex.ExpertDescriptor), m.ResourceOptions.shared);
        defer descs.deinit();
        for (&mats, descs.slice(ex.ExpertDescriptor, n_experts), 0..) |*w, *d, i| {
            w.* = try sup.MatrixFixture.init(device, shape[0], shape[1], halves, .mul1, rng.int(u64), false, i % 2 == 1);
            made += 1;
            d.* = try ex.descriptor(w.matrix);
        }
        const x = try device.buffer(max_rows * shape[0] * 2, m.ResourceOptions.shared);
        defer x.deinit();
        for (x.slice(u16, max_rows * shape[0])) |*v| v.* = sup.bf16(rng.floatNorm(f32));
        // Six picks run a lone row with no plan, as served; sixteen plan it too.
        for ([_]usize{ 6, 16 }) |picks| {
            const routes = try device.buffer(max_rows * picks * 4, m.ResourceOptions.shared);
            defer routes.deinit();
            const sources = try device.buffer(max_rows * picks * 4, m.ResourceOptions.shared);
            defer sources.deinit();
            for (sources.slice(u32, max_rows * picks), 0..) |*s, i| s.* = @intCast(i / picks);
            for (0..max_rows) |r| {
                var ids: [n_experts]u32 = undefined;
                for (&ids, 0..) |*id, i| id.* = @intCast(i);
                rng.shuffle(u32, &ids);
                @memcpy(routes.slice(u32, max_rows * picks)[r * picks ..][0..picks], ids[0..picks]);
            }
            const c: Cell = .{ .device = device, .queue = queue, .p = &p, .k = shape[0], .n = shape[1], .picks = picks, .mats = &mats, .descs = descs, .routes = routes, .sources = sources, .x = x };
            for ([_]bool{ false, true }) |wide| {
                var shared: Shared = @splat(0);
                for ([_]usize{ 3, 5, max_rows }) |rows| {
                    const bad = try c.differing(rows, wide, &shared);
                    if (bad == 0) continue;
                    failed += 1;
                    std.debug.print("FAIL row bits k={d} n={d} H={d} moe128={} picks={d} rows={d}: {d} of {d} fp32 values differ\n", .{ shape[0], shape[1], halves, wide, picks, rows, bad, 2 * rows * picks * shape[1] });
                }
                for (shared[1..]) |jobs| try t.expect(jobs > 0);
            }
        }
    };
    try t.expectEqual(@as(usize, 0), failed);
    std.debug.print("PASS routed row bits alone and batched: H=4,5,6,8 x W=8/moe128 x 6/16 picks x 3/5/{d} rows\n", .{max_rows});
}
