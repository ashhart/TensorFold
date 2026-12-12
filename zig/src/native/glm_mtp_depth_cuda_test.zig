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

const Placeholder = struct {
    fn draft(ptr: *anyopaque, requests: []const lanes.backend.DraftRequest) !void {
        const b: *@import("glm_cuda").lanes.Lanes = @ptrCast(@alignCast(ptr));
        for (requests) |r| {
            const l = try b.claim(r.stream);
            l.held_n = r.depth;
            @memset(l.chances[0..l.held_n], 1); // what a sampled draw's pick records: no softmax was read
        }
    }
};

test "CUDA lane copies: GLM's sampled MTP drafts report no chance with copies, so windows price them by rates; without, the held prefix goes whole" {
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
        vt.draft = Placeholder.draft;
        backend.vtable = &vt;
        var clock: lanes.fake.FixedClock = .{};
        var e = lanes.Engine.init(a, &cfg, backend, clock.clock());
        defer e.deinit();
        e.alone = true;
        var s = try lanes.Stream.init(a, .{ .id = "chance", .prompt = &.{1}, .max_new = 64, .sampling = if (sampled) .{ .seed = 5, .temperature = 1.0 } else null });
        defer s.deinit(a);
        try lanes.Engine.testing.askDrafts(&e, &.{.{ .stream = &s, .depth = 15, .position = 1, .follow = &.{}, .rows = null, .start = 0 }});
        var out: [15]f64 = undefined;
        try std.testing.expectEqual(!(sampled and copies), try backend.vtable.probabilities.?(backend.ptr, &s, &out));
        const chances = try lanes.windows.nodeChances(&e, &s, 15);
        // greedy: the head's own chances (all 1 here); sampled: with copies the rates' chain, without the held prefix whole
        for (chances) |c| try std.testing.expect(if (sampled and copies) c < 1 else c == 1);
        const held = try f.copy_policy.held(&b, &s, a);
        if (sampled or !copies) try std.testing.expect(held == null) else try std.testing.expectEqual(@as(u32, 15), held.?.count);
        // a sampled stream's held offer is the head's chain, uncut by placeholder chances
        try std.testing.expectEqual(@as(u32, 15), s.next.?.count);
    };
}
