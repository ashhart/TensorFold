//! GLM's MTP head at its real fifteen-step chain: copies keep the rates' depth and price sampled draws by the rates.
const std = @import("std");
const lanes = @import("lanes");
const a = std.testing.allocator;

fn noCopy(_: *anyopaque, _: *const lanes.depth.Who) bool {
    return false;
}

test "CUDA lane copies: GLM's head keeps its rates' depth at fifteen drafts, copies on or off, greedy or sampled" {
    const f = @import("glm_cuda");
    var target: f.engine.Engine = undefined;
    target.gpa = a;
    target.mtp = true;
    target.drafter = null;
    // timed windows near three GB10s' (28.7 ms at one row, about 5 ms a row more) and a 1.46 ms head step
    var k: f.lane_costs.Kept = .{ .ms = undefined, .step_ms = 1.46, .fact = 1 };
    for (&k.ms, f.lane_costs.widths) |*m, w| m.* = 28.7 + 5.1 * @as(f64, @floatFromInt(w - 1));
    var unused: u8 = 0;
    const probe: lanes.depth.Probe = .{ .ptr = &unused, .copy = noCopy };
    for ([_]?f64{ null, 0.5 }) |confidence| for ([_]bool{ false, true }) |copies| {
        var b: f.lanes.Lanes = .{ .x = .{ .e = &target, .link = undefined }, .mtp_confidence = confidence };
        defer b.lanes.deinit(a);
        b.costs = f.lane_costs.table(k);
        var cfg = try lanes.Config.init(a, b.factsWithCopies(.{ .copies = copies }), f.lanes.max_rows, f.engine.max_drafts);
        defer cfg.deinit(a);
        var fake: lanes.fake.Fake = .{ .gpa = a };
        defer fake.deinit();
        var clock: lanes.fake.FixedClock = .{};
        var e = lanes.Engine.init(a, &cfg, fake.backend(), clock.clock());
        defer e.deinit();
        try std.testing.expectEqual(@as(u32, 15), e.rule.most_drafts);
        try std.testing.expectEqual(confidence != null, e.rule.node_probabilities);
        var states: [4]?lanes.depth.State = @splat(null);
        defer for (&states) |*s| if (s.*) |*x| x.deinit(a);
        for ([_]bool{ false, true }, 0..) |sampled, i| {
            const asked: lanes.depth.Who = .{ .state = &states[2 * i], .draft_room = 100, .finished = false, .forced = false, .sampled = sampled };
            const rated: lanes.depth.Who = .{ .state = &states[2 * i + 1], .draft_room = 100, .finished = false, .forced = false, .sampled = sampled };
            const want = try e.rule.depth(rated);
            try std.testing.expect(want < 15); // the rates' depth at these prices: not the whole chain
            try std.testing.expectEqual(want, try e.rule.headDepth(&asked, null, probe));
        }
    };
}

const Fixture = struct {
    fn draft(ptr: *anyopaque, requests: []const lanes.backend.DraftRequest) !void {
        const b: *@import("glm_cuda").lanes.Lanes = @ptrCast(@alignCast(ptr));
        for (requests) |r| {
            const l = try b.claim(r.stream);
            l.held_n = r.depth;
            @memset(l.chances[0..l.held_n], 1);
        }
    }
};

test "CUDA lane copies: GLM sampled MTP uses depth rates before observing draws and leaves copies to the core" {
    const f = @import("glm_cuda");
    var target: f.engine.Engine = undefined;
    target.gpa = a;
    target.mtp = true;
    target.drafter = null;
    for ([_]bool{ false, true }) |copies| for ([_]bool{ false, true }) |sampled| {
        var b: f.lanes.Lanes = .{ .x = .{ .e = &target, .link = undefined }, .mtp_confidence = 0.5 };
        defer b.lanes.deinit(a);
        var cfg = try lanes.Config.init(a, b.factsWithCopies(.{ .copies = copies }), f.lanes.max_rows, f.engine.max_drafts);
        defer cfg.deinit(a);
        var backend = b.backend();
        var vt = backend.vtable.*;
        vt.draft = Fixture.draft;
        backend.vtable = &vt;
        var clock: lanes.fake.FixedClock = .{};
        var e = lanes.Engine.init(a, &cfg, backend, clock.clock());
        defer e.deinit();
        e.alone = true;
        var s = try lanes.Stream.init(a, .{ .id = "chance", .prompt = &.{1}, .max_new = 64, .sampling = if (sampled) .{ .seed = 5, .temperature = 1.0 } else null });
        defer s.deinit(a);
        try lanes.Engine.testing.askDrafts(&e, &.{.{ .stream = &s, .depth = 15, .position = 1, .follow = &.{}, .rows = null, .start = 0 }});
        const prior = try e.rule.rates(lanes.windows.who(&s));
        var out: [15]f64 = undefined;
        try std.testing.expectEqual(!(sampled and copies), try backend.vtable.probabilities.?(backend.ptr, &s, &out));
        const chances = try lanes.windows.nodeChances(&e, &s, 15);
        var expected: f64 = 1;
        for (chances, 0..) |c, i| {
            if (sampled) expected *= prior[@min(i, prior.len - 1)];
            try std.testing.expectApproxEqAbs(expected, c, 1e-12);
        }
        const held = try f.copy_policy.held(&b, &s, a);
        if (sampled or !copies) try std.testing.expect(held == null) else try std.testing.expectEqual(@as(u32, 15), held.?.count);
        // The window prices the offer after the backend has published it.
        try std.testing.expectEqual(@as(u32, 15), s.next.?.count);
    };
}

test "CUDA lane copies: GLM sampled scores read each packed row's pick and normalize over the vocabulary" {
    const chance = @import("glm_cuda").mtp_chance;
    var words: [2 * lanes.logprob.words]u32 = @splat(0);
    words[0] = @bitCast(@as(f32, @log(4.0)));
    words[1] = @bitCast(@as(f32, 0));
    words[lanes.logprob.words] = words[0];
    words[lanes.logprob.words + 1] = @bitCast(@as(f32, @log(3.0)));
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), chance.share(&words, 0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), chance.share(&words, 1), 1e-6);
}

test "CUDA lane copies: sampled MTP learns per stream and depth only through the first miss" {
    const f = @import("glm_cuda");
    var target: f.engine.Engine = undefined;
    target.gpa = a;
    target.drafter = null;
    var b: f.lanes.Lanes = .{ .x = .{ .e = &target, .link = undefined }, .mtp_confidence = 0.5 };
    defer b.lanes.deinit(a);
    var s = try lanes.Stream.init(a, .{ .id = "price", .prompt = &.{1}, .max_new = 64, .sampling = .{ .seed = 5, .temperature = 1 } });
    defer s.deinit(a);
    const l = try b.claim(&s);
    l.held_n = 3;
    @memset(l.chances[0..3], 0.75);
    const prior = &lanes.config.default_prior;
    const drafts = [_]u32{ 1, 2, 3 };
    const backend = b.backend();
    const read = backend.vtable.probabilities.?;
    var out: [4]f64 = undefined;
    const ctl: lanes.mtp_policy.Controls = .{ .floor = b.mtp_confidence };
    for (0..drafts.len) |_| {
        l.calibration.observe(&l.chances, &drafts, &drafts, prior);
        l.chances[1] = 0.25;
        l.calibration.observe(&l.chances, &drafts, &.{ 1, 9, 3 }, prior);
        l.chances[1] = 0.75;
    }
    try std.testing.expect(try read(backend.ptr, &s, &out));
    try std.testing.expectEqual(@as(usize, 3), ctl.prefix(&out));
    try std.testing.expectEqual(@as(f64, 0), out[3]);
    const strong = out;
    l.chances[1] = 0.25;
    try std.testing.expect(try read(backend.ptr, &s, &out));
    try std.testing.expectEqual(@as(usize, 1), ctl.prefix(&out));
    try std.testing.expectEqual(strong[0], out[0]);
    const rate = (lanes.depth.Constants{}).depth_rate;
    var third = prior[2];
    for (0..drafts.len) |_| third += rate * (1 - third);
    try std.testing.expectApproxEqAbs(third, out[2] / out[1], 1e-12);
    try std.testing.expectEqual(prior[0], l.calibration.estimate(0, 0.5, prior));
    var other = try lanes.Stream.init(a, .{ .id = "other", .prompt = &.{1}, .max_new = 64, .sampling = s.sampling });
    defer other.deinit(a);
    const fresh = try b.claim(&other);
    fresh.held_n = 1;
    fresh.chances[0] = 0.75;
    try std.testing.expect(try read(backend.ptr, &other, &out));
    try std.testing.expectEqual(prior[0], out[0]);
    b.mtp_confidence = null;
    try std.testing.expect(!try read(backend.ptr, &other, &out));
}
