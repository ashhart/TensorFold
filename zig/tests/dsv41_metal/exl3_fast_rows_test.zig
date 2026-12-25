//! A halves-5 mcg layer's fast routed experts: grouping rows by expert keeps each output byte; one row plans none.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const fixture = @import("fixture.zig");

const testing = std.testing;
const lane = pkg.exl3_lane;
const fast = lane.x3_fast;

const hidden = 256;
const width = 384;
const experts = 8;
const topk = 6;
const max_rows = 18;

/// Gate, up and down descriptors of `experts` halves-5 mcg matrices in one table, their bytes in one arena.
const Layer = struct {
    arena: mtl.Buffer,
    table: mtl.Buffer,

    fn init(device: mtl.Device, seed: u64) !Layer {
        const gu = matrixBytes(hidden, width);
        const dn = matrixBytes(width, hidden);
        const arena = try device.buffer(experts * (2 * gu + dn), mtl.ResourceOptions.shared);
        errdefer arena.deinit();
        var prng = std.Random.DefaultPrng.init(seed);
        prng.random().bytes(arena.slice(u8, arena.length()));
        const table = try device.buffer(3 * experts * @sizeOf(fast.ExpertDescriptor), mtl.ResourceOptions.shared);
        var off: usize = 0;
        for (table.slice(fast.ExpertDescriptor, 3 * experts), 0..) |*d, i| {
            const k: usize = if (i < 2 * experts) hidden else width;
            const n: usize = if (i < 2 * experts) width else hidden;
            const trellis = (k / 16) * (n / 16) * 80;
            const scales: [*]f16 = @ptrCast(@alignCast(arena.contents() + off + trellis));
            for (scales[0 .. k + n], 0..) |*v, j| v.* = if ((j + i) % 3 == 0) -0.75 else if (j % 7 == 0) 1.25 else 1.0;
            d.* = .{
                .trellis = arena.gpuAddress() + off,
                .suh = arena.gpuAddress() + off + trellis,
                .svh = arena.gpuAddress() + off + trellis + k * 2,
                .bias = 0,
                .tile_k_stride = (n / 16) * 80,
                .tile_n_stride = 80,
                .halves = 5,
                .codebook = 1,
                .suh_signs = 0,
                .svh_signs = 0,
                .has_bias = 0,
                .reserved = 0,
            };
            off += matrixBytes(k, n);
        }
        return .{ .arena = arena, .table = table };
    }

    fn matrixBytes(k: usize, n: usize) usize {
        return (k / 16) * (n / 16) * 80 + (k + n) * 2;
    }

    fn deinit(l: Layer) void {
        l.arena.deinit();
        l.table.deinit();
    }

    fn tables(l: Layer, h5_mcg: bool) lane.ExpertTables {
        const one = experts * @sizeOf(fast.ExpertDescriptor);
        return .{ .gate = .{ .buf = l.table }, .up = .{ .buf = l.table, .off = one }, .down = .{ .buf = l.table, .off = 2 * one }, .count = experts, .no_mul1 = true, .h5_mcg = h5_mcg };
    }
};

test "dsv41 metal exl3 fast: a halves-5 mcg layer's rows grouped by expert keep the ungrouped output bytes" {
    const a = testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var fp = try fast.Pipelines.loadWith(device, .{ .moe128 = false });
    defer fp.deinit();
    const layer = try Layer.init(device, 0x5eed);
    defer layer.deinit();
    const slots_max = max_rows * topk;
    const scratch_bytes = try fast.moeScratchBytes(hidden, width, slots_max);
    const scratch = try device.buffer(scratch_bytes, mtl.ResourceOptions.shared);
    defer scratch.deinit();
    const x = try device.buffer(max_rows * hidden * 2, mtl.ResourceOptions.shared);
    defer x.deinit();
    const shared = try device.buffer(max_rows * hidden * 2, mtl.ResourceOptions.shared);
    defer shared.deinit();
    const out = try device.buffer(max_rows * hidden * 2, mtl.ResourceOptions.shared);
    defer out.deinit();
    const picks = try device.buffer(slots_max * 4, mtl.ResourceOptions.shared);
    defer picks.deinit();
    const wts = try device.buffer(slots_max * 4, mtl.ResourceOptions.shared);
    defer wts.deinit();
    for (x.slice(u16, max_rows * hidden), shared.slice(u16, max_rows * hidden), 0..) |*v, *s, i| {
        v.* = @truncate(@as(u32, @bitCast((@as(f32, @floatFromInt(i * 37 % 101)) - 50.0) / 64.0)) >> 16);
        s.* = @truncate(@as(u32, @bitCast((@as(f32, @floatFromInt(i * 11 % 53)) - 26.0) / 16.0)) >> 16);
    }
    for (wts.slice(f32, slots_max), 0..) |*v, i| v.* = 0.05 + @as(f32, @floatFromInt(i % 9)) / 32.0;
    // the hyper-connection post's residual streams (4 a row), post and comb factors, and its output streams
    const res = try device.buffer(max_rows * 4 * hidden * 2, mtl.ResourceOptions.shared);
    defer res.deinit();
    const mix = try device.buffer(max_rows * 20 * 4, mtl.ResourceOptions.shared);
    defer mix.deinit();
    const streams = try device.buffer(max_rows * 4 * hidden * 2, mtl.ResourceOptions.shared);
    defer streams.deinit();
    for (res.slice(u16, max_rows * 4 * hidden), 0..) |*v, i| v.* = @truncate(@as(u32, @bitCast((@as(f32, @floatFromInt(i * 13 % 89)) - 44.0) / 32.0)) >> 16);
    for (mix.slice(f32, max_rows * 20), 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i * 7 % 23)) - 11.0) / 16.0;
    const hc: lane.HcPost = .{ .res = .{ .buffer = res }, .post = .{ .buffer = mix }, .comb = .{ .buffer = mix, .offset = max_rows * 4 * 4 }, .out = .{ .buffer = streams } };

    var compared: usize = 0;
    // stride 0: a row picks three experts twice each; 1: neighbours share five experts; 3, 5: jobs of 1 to 4 rows
    for ([_]u32{ 1, 2, 3, 4, 5, 8, 16, 18 }) |rows| for ([_]usize{ 0, 1, 3, 5 }) |stride| for ([_]bool{ false, true }) |post| {
        const slots: usize = rows * topk;
        for (picks.slice(u32, slots), 0..) |*v, i| {
            v.* = @intCast(if (stride == 0) (i / topk + i % topk / 2) % experts else (i / topk * stride + i % topk) % experts);
        }
        var got: [2][]u8 = undefined;
        var planned: [2]bool = undefined;
        for ([_]bool{ false, true }, 0..) |h5, vi| {
            @memset(scratch.slice(u8, scratch_bytes), 0xa5);
            @memset(out.slice(u8, out.length()), 0x5a);
            @memset(streams.slice(u8, streams.length()), 0x5a);
            const pass = fixture.Pass.begin(queue);
            pass.e.useResource(layer.arena, mtl.ResourceUsage.read);
            try lane.expertsFastPost(&fp, pass.e, .{ .buf = x }, layer.tables(h5), .{ .buf = picks }, .{ .buf = wts }, .{ .buf = shared }, .{ .buf = out }, .{ .buf = scratch }, rows, hidden, width, topk, 10.0, true, if (post) hc else null);
            try pass.finish();
            got[vi] = try std.mem.concat(a, u8, &.{ out.slice(u8, out.length()), streams.slice(u8, streams.length()) });
            // the plans sit in the bucketed planner's bytes below the route maps (see expertsFastPost)
            const plan_off = try fast.moeScratchBytes(hidden, width, slots) - 2 * fast.align16(2 * slots * 4) - fast.moe_plan_bytes;
            planned[vi] = !std.mem.allEqual(u8, scratch.contents()[plan_off..][0 .. 2 * fast.moe_rows_plan_bytes], 0xa5);
        }
        defer for (got) |g| a.free(g);
        try testing.expect(!planned[0]);
        try testing.expectEqual(rows >= 2, planned[1]);
        try testing.expectEqualSlices(u8, got[0], got[1]);
        try testing.expect(!std.mem.allEqual(u8, got[1][0 .. rows * hidden * 2], 0x5a));
        try testing.expectEqual(post, !std.mem.allEqual(u8, got[1][out.length()..][0 .. rows * 4 * hidden * 2], 0x5a));
        compared += rows * hidden * @as(usize, if (post) 5 else 1);
    };
    std.debug.print("PASS dsv41 metal exl3 fast rows grouped by expert: {d} BF16 outputs equal the ungrouped launch's\n", .{compared});
}
