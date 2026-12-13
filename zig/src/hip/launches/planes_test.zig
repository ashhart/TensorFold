//! The split GDN launches on a recording HIP runtime: each block's (slot, layer) as the kernel derives it.

// tf_gdn_anchor_flush_128 reads slot = z % slots, li = z / slots and AnchorSlot layer_slots[li * slots + slot];
// tf_gdn_replay_* reads slot = z % slots, layer = z / slots, then first, count, desc and keep at slot.
// Every (slot, layer) item of the whole grid must be reached by exactly one block plane, with the data it had.

const std = @import("std");
const abi = @import("../abi.zig");
const runtime = @import("../runtime.zig");
const launch = @import("../launch.zig");
const Launcher = @import("../launches.zig").Launcher;
const anchor = @import("anchor.zig");
const plan = @import("plan.zig");
const planes = @import("planes.zig");

const flush_fn: usize = 0x100;
const replay_fn: usize = 0x200;
const stream_handle: usize = 0x40;

/// A launch as the recording runtime saw it, with the arguments both kernels' plane mapping reads.
const Seen = struct {
    f: usize,
    cfg: launch.Config,
    round: anchor.AnchorRound = .{},
    plan: plan.PlanArgs = .{},
    keep: u64 = 0,
    slots: c_int = 0,
    ints: [5]c_int = @splat(0),
};

const Recorder = struct {
    var seen: [8]Seen = undefined;
    var count: usize = 0;

    fn get(comptime T: type, params: ?[*]?*anyopaque, i: usize) T {
        return @as(*align(1) const T, @ptrCast(params.?[i].?)).*;
    }

    fn record(f: abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, _: abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        if (count == seen.len) return 1;
        var s: Seen = .{
            .f = @intFromPtr(f),
            .cfg = .{ .grid = .{ .x = gx, .y = gy, .z = gz }, .block = .{ .x = bx, .y = by, .z = bz }, .shared = shared },
        };
        if (s.f == flush_fn) {
            s.round = get(anchor.AnchorRound, params, 0);
            s.slots = get(c_int, params, 1);
            for (0..4) |i| s.ints[i] = get(c_int, params, 2 + i);
        } else {
            s.keep = get(u64, params, 0);
            for (0..4) |i| s.ints[i] = get(c_int, params, 1 + i);
            s.plan = get(plan.PlanArgs, params, 5);
            s.slots = get(c_int, params, 6);
        }
        seen[count] = s;
        count += 1;
        return 0;
    }
};

const Rig = struct {
    r: runtime.Runtime,
    l: Launcher,

    fn init(rig: *Rig) void {
        rig.r = undefined;
        rig.r.api.hipModuleLaunchKernel = Recorder.record;
        rig.l = undefined;
        rig.l.r = &rig.r;
        rig.l.plan.gdn_anchor_flush = .{ .r = &rig.r, .handle = @ptrFromInt(flush_fn) };
        rig.l.plan.gdn_replay = .{ .{ .r = &rig.r, .handle = @ptrFromInt(replay_fn) }, .{ .r = &rig.r, .handle = @ptrFromInt(replay_fn) } };
        Recorder.count = 0;
    }

    fn launches(_: *const Rig) []const Seen {
        return Recorder.seen[0..Recorder.count];
    }
};

const dv = 128;
const value_heads = 48;
const key_heads = 16;
const max_window = 16;
const layer_slots_at: u64 = 0x7000_0000;
const round: anchor.AnchorRound = .{ .first = 0x1000, .count = 0x2000, .prev_n = 0x3000, .prev_idx = 0x4000, .layer_slots = layer_slots_at };

/// Flushes `slots` slots of `layers` layers and checks every (layer, slot) entry gets exactly one block plane.
fn expectFlush(slots: usize, layers: usize, launches: usize) !void {
    var rig: Rig = undefined;
    rig.init();
    try anchor.planGdnAnchorFlush(&rig.l, round, slots, layers, key_heads, value_heads, dv, max_window, @ptrFromInt(stream_handle));
    try std.testing.expectEqual(launches, rig.launches().len);
    const hits = try std.testing.allocator.alloc(u8, slots * layers);
    defer std.testing.allocator.free(hits);
    @memset(hits, 0);
    for (rig.launches()) |s| {
        try s.cfg.validate();
        try std.testing.expectEqual(flush_fn, s.f);
        try std.testing.expectEqual(launch.Dim3{ .x = dv / 8, .y = value_heads }, planeXY(s.cfg.grid));
        try std.testing.expectEqual(launch.Dim3{ .x = 32, .y = 8 }, s.cfg.block);
        // per-slot arrays and the shape arguments are the whole grid's in every launch
        try std.testing.expectEqual(round.first, s.round.first);
        try std.testing.expectEqual(round.count, s.round.count);
        try std.testing.expectEqual(round.prev_n, s.round.prev_n);
        try std.testing.expectEqual(round.prev_idx, s.round.prev_idx);
        try std.testing.expectEqualSlices(c_int, &.{ key_heads, value_heads, dv, max_window }, s.ints[0..4]);
        const n: usize = @intCast(s.slots);
        try std.testing.expectEqual(slots, n);
        const entry0 = (s.round.layer_slots - layer_slots_at) / @sizeOf(anchor.AnchorSlot);
        for (0..s.cfg.grid.z) |z| hits[entry0 + (z / n) * n + z % n] += 1;
    }
    for (hits) |h| try std.testing.expectEqual(@as(u8, 1), h);
}

/// The grid's x and y with z set to one, for comparing the launch's unchanged extents.
fn planeXY(d: launch.Dim3) launch.Dim3 {
    return .{ .x = d.x, .y = d.y };
}

test "gdn anchor flush: past grid z, whole layers a launch, each (slot, layer) state exactly once" {
    // the measured overflow: grid (16, 48, 65600) = 64 slots of 1025 linear layers
    try expectFlush(64, 1025, 2);
    try expectFlush(64, 2048, 3);
    try expectFlush(1, 131072, 3);
    try expectFlush(planes.most, 2, 2);
}

test "gdn anchor flush: a grid within z stays the one launch it was" {
    try expectFlush(64, 48, 1);
    try expectFlush(1, planes.most, 1);
    var rig: Rig = undefined;
    rig.init();
    try anchor.planGdnAnchorFlush(&rig.l, round, 64, 48, key_heads, value_heads, dv, max_window, @ptrFromInt(stream_handle));
    try std.testing.expectEqual(round, rig.launches()[0].round);
    try std.testing.expectEqual(@as(u32, 64 * 48), rig.launches()[0].cfg.grid.z);
}

const plan_at: plan.PlanArgs = .{ .pos = 0x1_0000, .slot = 0x2_0000, .first = 0x3_0000, .count = 0x4_0000, .desc = 0x5_0000, .snaps = 0x6_0000, .pages = 3, .pool = 5 };
const keep_at: u64 = 0x8_0000;
const rows = 777;

/// Replays `slots` slots through `layers` layers and checks every (layer, slot) gets exactly one block plane.
fn expectReplay(slots: usize, layers: usize, launches: usize) !void {
    var rig: Rig = undefined;
    rig.init();
    const p: plan.PlanRef = .{ .args = plan_at, .rows = rows, .slots = slots };
    try plan.planGdnReplay(&rig.l, keep_at, p, key_heads, value_heads, 128, dv, layers, @ptrFromInt(stream_handle));
    try std.testing.expectEqual(launches, rig.launches().len);
    const hits = try std.testing.allocator.alloc(u8, slots * layers);
    defer std.testing.allocator.free(hits);
    @memset(hits, 0);
    for (rig.launches()) |s| {
        try s.cfg.validate();
        try std.testing.expectEqual(replay_fn, s.f);
        try std.testing.expectEqual(launch.Dim3{ .x = dv / 8, .y = value_heads }, planeXY(s.cfg.grid));
        try std.testing.expectEqualSlices(c_int, &.{ rows, key_heads, value_heads, dv }, s.ints[0..4]);
        // per-row arrays, the layer snapshots and the descriptor geometry stay the whole round's
        try std.testing.expectEqual(plan_at.pos, s.plan.pos);
        try std.testing.expectEqual(plan_at.slot, s.plan.slot);
        try std.testing.expectEqual(plan_at.snaps, s.plan.snaps);
        try std.testing.expectEqual(plan_at.pages, s.plan.pages);
        try std.testing.expectEqual(plan_at.pool, s.plan.pool);
        // the per-slot arrays all start at the run's first slot
        const slot0 = (s.plan.first - plan_at.first) / @sizeOf(c_int);
        try std.testing.expectEqual(plan_at.count + slot0 * @sizeOf(c_int), s.plan.count);
        try std.testing.expectEqual(plan_at.desc + slot0 * @sizeOf(u64), s.plan.desc);
        try std.testing.expectEqual(keep_at + slot0 * @sizeOf(c_int), s.keep);
        const n: usize = @intCast(s.slots);
        try std.testing.expectEqual(n * layers, s.cfg.grid.z);
        for (0..s.cfg.grid.z) |z| {
            const layer = z / n;
            try std.testing.expect(layer < layers);
            hits[layer * slots + slot0 + z % n] += 1;
        }
    }
    for (hits) |h| try std.testing.expectEqual(@as(u8, 1), h);
}

test "gdn replay: past grid z, every layer of a run of slots a launch, each (slot, layer) exactly once" {
    try expectReplay(64, 1025, 2);
    try expectReplay(128, 1024, 3);
    try expectReplay(planes.most + 1, 1, 2);
    try expectReplay(3, planes.most, 3);
}

test "gdn replay: a grid within z stays the one launch it was" {
    try expectReplay(64, 48, 1);
    var rig: Rig = undefined;
    rig.init();
    const p: plan.PlanRef = .{ .args = plan_at, .rows = rows, .slots = 64 };
    try plan.planGdnReplay(&rig.l, keep_at, p, key_heads, value_heads, 128, dv, 48, @ptrFromInt(stream_handle));
    const s = rig.launches()[0];
    try std.testing.expectEqual(plan_at, s.plan);
    try std.testing.expectEqual(keep_at, s.keep);
    try std.testing.expectEqual(@as(c_int, 64), s.slots);
}

test "gdn launches: the counting stream still launches nothing" {
    var rig: Rig = undefined;
    rig.init();
    const counting = @import("util.zig").counting;
    try anchor.planGdnAnchorFlush(&rig.l, round, 64, 2048, key_heads, value_heads, dv, max_window, counting);
    const p: plan.PlanRef = .{ .args = plan_at, .rows = rows, .slots = 128 };
    try plan.planGdnReplay(&rig.l, keep_at, p, key_heads, value_heads, 128, dv, 1024, counting);
    try std.testing.expectEqual(@as(usize, 0), rig.launches().len);
}
