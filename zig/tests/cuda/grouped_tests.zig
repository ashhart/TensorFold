//! The shared expert plan (cuda/grouped.zig) against experts.route's bytes (oracle/grouped_plan.py).
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const Fixture = @import("fixture.zig").Fixture;
const Gpu = check.Gpu;

const grouped = cuda.grouped;

pub fn plan(gpu: Gpu, dir: []const u8) !void {
    var fx = try Fixture.open(gpu.gpa, gpu.io, dir);
    defer fx.deinit();
    const a = gpu.gpa;
    var mod = try cuda.Module.load(gpu.d, cuda.kernels.experts);
    defer mod.unload();
    const router = try grouped.Router.resolve(mod);
    var stream = try cuda.Stream.init(gpu.d, true);
    defer stream.deinit();
    var it = std.mem.tokenizeScalar(u8, try fx.string("cases"), ',');
    var i: usize = 0;
    while (it.next()) |case| : (i += 1) {
        var f = std.mem.tokenizeScalar(u8, case, ':');
        const rows = try std.fmt.parseInt(usize, f.next().?, 10);
        const slots = try std.fmt.parseInt(usize, f.next().?, 10);
        const experts = try std.fmt.parseInt(usize, f.next().?, 10);
        const tile = try std.fmt.parseInt(usize, f.next().?, 10);
        const pairs = rows * slots;
        const wide = pairs > grouped.small;
        var name: [32]u8 = undefined;
        const picks = try fx.bytes(try std.fmt.bufPrint(&name, "picks{d}", .{i}));
        defer a.free(picks);
        var dpicks = try cuda.DeviceBuffer.fromHost(gpu.d, picks);
        defer dpicks.free();
        var members = try cuda.DeviceBuffer.alloc(gpu.d, pairs * 4);
        defer members.free();
        var items = try cuda.DeviceBuffer.alloc(gpu.d, grouped.maxItems(pairs, experts, 16) * 12);
        defer items.free();
        var counts = try cuda.DeviceBuffer.alloc(gpu.d, 8);
        defer counts.free();
        var rank = try cuda.DeviceBuffer.alloc(gpu.d, (if (wide) pairs else 1) * 4);
        defer rank.free();
        var hist = try cuda.DeviceBuffer.alloc(gpu.d, (if (wide) (pairs + 1023) / 1024 * experts else 1) * 4);
        defer hist.free();
        const p: grouped.Plan = .{ .members = members.ptr, .items = items.ptr, .counts = counts.ptr, .rank = rank.ptr, .hist = hist.ptr };
        try router.route(stream, dpicks.ptr, pairs, experts, tile, p);
        try stream.synchronize();
        const got_counts = try check.download(gpu, counts);
        defer a.free(got_counts);
        const want_counts = try fx.bytes(try std.fmt.bufPrint(&name, "counts{d}", .{i}));
        defer a.free(want_counts);
        try check.sameBytes("plan counts", got_counts, want_counts);
        const n_items: usize = @intCast(std.mem.bytesToValue(i32, got_counts[0..4]));
        const got_items = try check.download(gpu, items);
        defer a.free(got_items);
        const want_items = try fx.bytes(try std.fmt.bufPrint(&name, "items{d}", .{i}));
        defer a.free(want_items);
        try check.sameBytes("plan items", got_items[0 .. n_items * 12], want_items[0 .. n_items * 12]);
        const got_members = try check.download(gpu, members);
        defer a.free(got_members);
        const want_members = try fx.bytes(try std.fmt.bufPrint(&name, "members{d}", .{i}));
        defer a.free(want_members);
        try check.sameBytes("plan members", got_members, want_members);
        check.pass("grouped plan: {d} rows x {d} slots, {d} experts, tile {d} ({s}, {d} items) equal experts.route's bytes", .{ rows, slots, experts, tile, if (wide) "wide" else "one block", n_items });
    }
}

/// One one-block plan's counts, items and members on 0xff-filled scratch; `live` set: routeRows with 8 pairs a row.
fn planBytes(gpu: Gpu, r: grouped.Router, s: cuda.Stream, picks: []const i32, experts: usize, live: ?i32) ![3][]u8 {
    var dpicks = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(picks));
    defer dpicks.free();
    const rows_host: i32 = live orelse 0;
    var rows = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.asBytes(&rows_host));
    defer rows.free();
    var bufs = [3]cuda.DeviceBuffer{ try cuda.DeviceBuffer.alloc(gpu.d, 8), try cuda.DeviceBuffer.alloc(gpu.d, grouped.maxItems(picks.len, experts, 16) * 12), try cuda.DeviceBuffer.alloc(gpu.d, picks.len * 4) };
    defer for (&bufs) |*b| b.free();
    for (bufs) |b| try b.fill8(0xff, s.handle);
    const p: grouped.Plan = .{ .counts = bufs[0].ptr, .items = bufs[1].ptr, .members = bufs[2].ptr, .rank = 0, .hist = 0 };
    if (live != null) try r.routeRows(s, dpicks.ptr, picks.len, experts, 16, p, rows.ptr, 8) else try r.route(s, dpicks.ptr, picks.len, experts, 16, p);
    try s.synchronize();
    var out: [3][]u8 = undefined;
    for (&out, bufs, 0..) |*o, b, i| {
        errdefer for (out[0..i]) |done| gpu.gpa.free(done);
        o.* = try check.download(gpu, b);
    }
    return out;
}

/// #6277: plan_wm and plan_rows_wm against the old planner on invalid IDs (-1, E, 1024) and partial last warps.
pub fn planWm(gpu: Gpu) !void {
    const a = gpu.gpa;
    var mod = try cuda.Module.load(gpu.d, cuda.kernels.experts);
    defer mod.unload();
    const wm = try grouped.Router.resolve(mod);
    var old = wm;
    old.plan_wm = null;
    old.plan_rows_wm = null;
    var stream = try cuda.Stream.init(gpu.d, true);
    defer stream.deinit();
    const experts = 385;
    const bad = [_]i32{ -1, experts, 1024 };
    var prng = std.Random.DefaultPrng.init(6277);
    const Case = struct { pairs: usize, live: ?i32 = null };
    const cases = [_]Case{ .{ .pairs = 33 }, .{ .pairs = 47 }, .{ .pairs = 64 }, .{ .pairs = 65 }, .{ .pairs = 1000 }, .{ .pairs = 1024 }, .{ .pairs = 40, .live = 3 }, .{ .pairs = 1024, .live = 5 }, .{ .pairs = 1024, .live = 0 } };
    for (cases) |cs| {
        const picks = try a.alloc(i32, cs.pairs);
        defer a.free(picks);
        for (picks, 0..) |*p, i| p.* = if (i % 5 == 2) bad[i / 5 % 3] else prng.random().intRangeLessThan(i32, 0, experts);
        const want = try planBytes(gpu, old, stream, picks, experts, cs.live);
        defer for (want) |w| a.free(w);
        const got = try planBytes(gpu, wm, stream, picks, experts, cs.live);
        defer for (got) |g| a.free(g);
        for (got, want, [_][]const u8{ "plan_wm counts", "plan_wm items", "plan_wm members" }) |g, w, what| try check.sameBytes(what, g, w);
        check.pass("grouped plan_wm: {d} pairs (live rows {?d}) with IDs -1, E and 1024 equal the old planner's bytes", .{ cs.pairs, cs.live });
    }
}
