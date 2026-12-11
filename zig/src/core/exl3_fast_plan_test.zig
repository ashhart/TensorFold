//! Actual GPU planner readback checks all fields against independent full-width job grouping.
const std = @import("std");
const t = std.testing;
const m = @import("metal");
const ex = @import("exl3_projection.zig");
const fast = @import("exl3_fast.zig");
const sup = @import("exl3_fast_test_support.zig");
pub const Job = extern struct { expert: u32, count: u32, rows: [4]u32 };
pub const Plan = extern struct { ind: [6][4]u32, off: [6]u32, pad: [2]u32, jobs: [768]Job };
fn bucket(d: ex.ExpertDescriptor, count: u32) usize {
    const aligned = d.trellis % 4 == 0 and d.tile_k_stride % 4 == 0 and d.tile_n_stride % 4 == 0;
    if (d.codebook != 2 or !aligned) return 5;
    return switch (d.halves) {
        6 => if (count == 1) 0 else 1,
        5 => 2,
        8 => 3,
        4 => 4,
        else => 5,
    };
}
fn verify(plan: *const Plan, routes: []const u32, desc: []const ex.ExpertDescriptor, wide: bool) !void {
    var jobs: [768]Job = undefined;
    var count: usize = 0;
    for (routes, 0..) |id, row| {
        var found = count;
        for (jobs[0..count], 0..) |j, i| if (j.expert == id and j.count < 4) {
            found = i;
            break;
        };
        if (found == count) {
            jobs[count] = .{ .expert = id, .count = 0, .rows = @splat(0) };
            count += 1;
        }
        jobs[found].rows[jobs[found].count] = @intCast(row);
        jobs[found].count += 1;
    }
    var at: usize = 0;
    for (0..6) |b| {
        try t.expectEqual(@as(u32, @intCast(at)), plan.off[b]);
        const first = at;
        for (jobs[0..count]) |j| if (bucket(desc[j.expert], j.count) == b) {
            try t.expectEqualDeep(j, plan.jobs[at]);
            at += 1;
        };
        const n: u32 = @intCast(at - first);
        try t.expectEqualDeep([4]u32{ if (n == 0) 0 else if (wide) 2 else 16, n, @intFromBool(n > 0), 0 }, plan.ind[b]);
    }
    try t.expectEqual(count, at);
}
test "pure Metal 3.2 planner: 768 slots, hashed/scan maps, full-width IDs and unsupported layouts" {
    try t.expectEqual(fast.moe_plan_bytes, @sizeOf(Plan));
    const device = try m.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var p = try fast.Pipelines.load(device);
    defer p.deinit();
    for ([_]usize{ 16, 70001 }) |experts| {
        const table = try device.buffer(experts * @sizeOf(ex.ExpertDescriptor), m.ResourceOptions.shared);
        defer table.deinit();
        const desc = table.slice(ex.ExpertDescriptor, experts);
        @memset(desc, std.mem.zeroes(ex.ExpertDescriptor));
        for (desc) |*d| {
            d.halves = 4;
            d.codebook = 2;
        }
        desc[1].codebook = 1;
        desc[2].tile_n_stride = 66;
        const ids = try device.buffer(768 * 4, m.ResourceOptions.shared);
        defer ids.deinit();
        const output = try device.buffer(@sizeOf(Plan) + 256, m.ResourceOptions.shared);
        defer output.deinit();
        for ([_]usize{ 1, 2, 3, 4, 223, 224, 225, 767, 768 }) |rows| for ([_]bool{ false, true }) |wide| {
            const routes = ids.slice(u32, rows);
            for (routes, 0..) |*id, i| id.* = if (experts <= 1024) @intCast((i / 4) % experts) else ([_]u32{ 0, 65536, 70000, 65535, 1, 2 })[(i / 4) % 6];
            @memset(output.slice(u8, @sizeOf(Plan) + 256), 0xa5);
            var a = std.mem.zeroes(fast.FastArgs);
            a.rows = @intCast(rows);
            a.experts = @intCast(experts);
            a.n = 256;
            a.splits = if (wide) 128 else 1;
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(p.moe_plan);
            e.setBuffer(ids, 0, 0);
            e.setBuffer(table, 0, 1);
            e.setBuffer(output, 0, 2);
            e.setValue(a, 3);
            e.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
            try sup.complete(cb, e);
            try verify(&output.slice(Plan, 1)[0], routes, desc, wide);
            for (output.slice(u8, @sizeOf(Plan) + 256)[@sizeOf(Plan)..]) |byte| try t.expectEqual(@as(u8, 0xa5), byte);
        };
    }
}
