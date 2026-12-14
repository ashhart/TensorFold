//! Full-width held copy tails use the real target verifier and keep callbacks, including keyed sampled draws.
const std = @import("std");
const lanes = @import("lanes");
const twin = @import("twin.zig");
const ln = @import("lanes.zig");
const hs = @import("hybrid_spark.zig");
const calib = @import("calib.zig");
const t = std.testing;

test "Hybrid Spark verifier: full 32/64 rows, sampled shared windows and rejected copy-tail keep" {
    for ([_]usize{ 32, 64 }) |width| {
        for ([_]?lanes.Sampling{ null, .{ .seed = 11, .temperature = 0.7, .top_p = 0.9 } }) |sampling| {
            for ([_]bool{ false, true }) |corrupt| try check(width, sampling, corrupt);
        }
    }
}

fn check(width: usize, sampling: ?lanes.Sampling, corrupt: bool) !void {
    const a = t.allocator;
    const target = try twin.Twin.init(a, .{}, 2);
    defer target.deinit();
    const drafter = try twin.Drafter.init(a, target, 2);
    defer drafter.deinit();
    var costs = try @import("costs.zig").defaults(a, 64);
    defer costs.deinit(a);
    const x = try ln.Lanes.init(a, target.target(), drafter.pass(), costs, .{ .shape = drafter.shape, .slots = 2, .depth = .{ .cap = width - 1, .hybrid = .{ .enabled = true, .max_rows = width, .contains = true } } });
    defer x.deinit();
    const b = x.backend();
    const prompts = [_][]const u32{ &.{ 3, 1, 4, 1, 5, 9 }, &.{ 2, 7, 1, 8, 2, 8 } };
    var ss: [2]lanes.Stream = undefined;
    var windows: [2]lanes.backend.Window = undefined;
    var results: [2]lanes.backend.Verified = undefined;
    var sampled: [2][64]u32 = undefined;
    var drafts: [2][63]u32 = undefined;
    var positions: [2][64]u64 = undefined;
    var wants: [2][]u32 = undefined;
    for (&ss, prompts, 0..) |*s, prompt, j| {
        s.* = try lanes.Stream.init(a, .{ .id = "hybrid", .prompt = prompt, .max_new = 80, .sampling = sampling });
        try b.prefill(s);
        const reference = try twin.Twin.init(a, .{}, 1);
        defer reference.deinit();
        wants[j] = try reference.serial(0, prompt, @intCast(width + 1), sampling, null);
        const st = x.state(s).?;
        // An exact held MTP prefix and context-copy tail; the independent target still verifies every row.
        @memcpy(st.held[0 .. width - 1], wants[j][1..width]);
        st.n = @intCast(width - 1);
        st.mtp_n = 5;
        st.hybrid.last_from_ctx = true;
        if (corrupt) st.held[width - 6] = (st.held[width - 6] + 1) % target.dims.vocab;
        for (positions[j][0..width], 0..) |*p, i| p.* = prompt.len + 1 + i;
        windows[j] = .{ .stream = s, .pending = wants[j][0], .held = st.n, .tokens = &.{}, .parents = null, .positions = positions[j][0..width] };
        results[j] = .{ .sampled = sampled[j][0..width], .drafts = drafts[j][0 .. width - 1] };
    }
    defer for (&ss, wants) |*s, want| {
        b.release(s);
        s.deinit(a);
        a.free(want);
    };
    try b.verify(&windows, &results);
    try t.expectEqual(2 * width, target.widest);
    var path: [64]u32 = undefined;
    for (&path, 0..) |*p, i| p.* = @intCast(i);
    var kept: [2][]const u32 = undefined;
    for (results, wants, 0..) |r, want, j| {
        var n: usize = 1;
        while (n < width and r.drafts[n - 1] == r.sampled[n - 1]) : (n += 1) {}
        try t.expectEqual(if (corrupt) width - 5 else width, n);
        try t.expectEqualSlices(u32, want[1 .. n + 1], r.sampled[0..n]);
        kept[j] = path[0..n];
    }
    try b.keep(&windows, &kept);
    for (&ss, kept) |*s, path_| {
        const st = x.state(s).?;
        try t.expectEqual(s.prompt().len + path_.len, st.len);
        try t.expectEqual(@as(u32, 0), st.hybrid.last_len);
        try t.expect(st.hybrid.ctx_tried > 0 and st.hybrid.ctx_kept > 0);
        if (corrupt) try t.expect(st.hybrid.ctx_tried > st.hybrid.ctx_kept);
    }
}

test "Hybrid Spark graft: all available 32/64-row tail positions are appended without displacing MTP" {
    var c = try calib.Calibration.init(t.allocator, 5);
    defer c.deinit(t.allocator);
    for ([_]usize{ 32, 64 }) |width| {
        var ctx: [80]u32 = undefined;
        for (&ctx, 0..) |*v, i| v.* = @intCast(100 + i);
        var held: [hs.max_linear]u32 = @splat(0);
        var conf: [hs.max_linear]f64 = @splat(0.9);
        @memcpy(held[0..5], ctx[1..6]);
        var n: u32 = 5;
        var state: hs.State = .{};
        state.extend(.{ .enabled = true, .max_rows = width, .contains = true }, &ctx, ctx[0], &held, &conf, &n, @intCast(width - 1), &c);
        try t.expect(state.last_from_ctx);
        try t.expectEqual(width - 1, n);
        try t.expectEqualSlices(u32, ctx[1..width], held[0..n]);
    }
}
