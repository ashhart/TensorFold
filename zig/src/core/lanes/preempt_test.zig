//! Host fuzz and invariant tests for byte-exact lane preemption under KV page pool pressure.
const std = @import("std");
const grammar = @import("grammar.zig");
const pf = @import("preempt_fake.zig");
const preempt = @import("preempt.zig");
const sm = @import("stream.zig");
const Stream = sm.Stream;

const t = std.testing;
const gpa = t.allocator;
const Solo = struct { tokens: []u32, reason: sm.Reason };

fn runSolo(spec: sm.Spec, gram_salt: ?usize) !Solo {
    const r = try pf.Rig.create(gpa, 3, 4, 128);
    defer r.destroy();
    var sp = spec;
    var mg: pf.ModGrammar = .{ .salt = gram_salt orelse 0 };
    var gc = mg.constraint();
    if (gram_salt != null) sp.grammar = &gc;
    var s = try Stream.init(gpa, sp);
    defer s.deinit(gpa);
    try r.e.addStream(&s);
    while (r.e.activeCount() > 0) try r.e.step();
    try t.expectEqual(pf.freshRec(s.context.items[0..@intCast(s.cache_len)]), r.target.final_rec.get(&s).?);
    return .{ .tokens = try gpa.dupe(u32, s.emitted()), .reason = s.reason };
}

test "preempt: 8, 16 and 24 concurrent streams under tight KV pool match solo runs byte-for-byte" {
    const ids = [_][]const u8{
        "s00", "s01", "s02", "s03", "s04", "s05", "s06", "s07",
        "s08", "s09", "s10", "s11", "s12", "s13", "s14", "s15",
        "s16", "s17", "s18", "s19", "s20", "s21", "s22", "s23",
    };
    const think_close = [_]u32{ 55, 56 };
    for ([_]usize{ 8, 16, 24 }) |count| {
        var prompts: [24][4]u32 = undefined;
        var specs: [24]sm.Spec = undefined;
        var solos: [24]Solo = undefined;
        var built: usize = 0;
        defer for (solos[0..built]) |x| gpa.free(x.tokens);
        for (0..count) |i| {
            prompts[i] = .{ @intCast((i * 3 + 1) % pf.vocab), @intCast((i * 5 + 2) % pf.vocab), @intCast((i * 7 + 3) % pf.vocab), @intCast((i + 11) % pf.vocab) };
            const has_gram = (i % 4 == 3);
            const has_think = (i % 5 == 2) and !has_gram;
            specs[i] = .{
                .id = ids[i],
                .prompt = &prompts[i],
                .max_new = @intCast(12 + (i % 5) * 4),
                .eos = &.{63},
                .sampling = if (i % 2 == 1) .{ .seed = 100 + i * 17, .temperature = 0.9, .top_p = 0.95 } else null,
                .penalties = if (i % 3 == 0) .{ .presence = 0.5, .frequency = 0.25 } else .{},
                .drafts = (i % 3 != 2),
                .think_budget = if (has_think) 6 else 0,
                .think_close = if (has_think) &think_close else &.{},
                .think_end = if (has_think) 56 else -1,
            };
            solos[i] = try runSolo(specs[i], if (has_gram) i + 1 else null);
            built += 1;
        }
        const r = try pf.Rig.create(gpa, 3, 16, @intCast(count + 8));
        defer r.destroy();
        var mgs: [24]pf.ModGrammar = undefined;
        var gcs: [24]grammar.Constraint = undefined;
        var streams: [24]Stream = undefined;
        var made: usize = 0;
        defer for (streams[0..made]) |*s| s.deinit(gpa);
        for (0..count) |i| {
            var sp = specs[i];
            if (i % 4 == 3) {
                mgs[i] = .{ .salt = i + 1 };
                gcs[i] = mgs[i].constraint();
                sp.grammar = &gcs[i];
            }
            streams[i] = try Stream.init(gpa, sp);
            made += 1;
            try r.e.addStream(&streams[i]);
        }
        var guard: usize = 0;
        while (r.e.activeCount() > 0) : (guard += 1) {
            try t.expect(guard < 4000);
            try r.e.step();
        }
        try t.expect(r.e.preempt.evictions > 0 and r.e.preempt.evictions == r.e.preempt.readmissions);
        try t.expectEqual(@as(u32, 0), r.target.used_pages);
        try t.expectEqual(@as(usize, 0), r.target.live_swaps);
        for (0..count) |i| {
            try t.expectEqual(solos[i].reason, streams[i].reason);
            try t.expectEqualStrings("", streams[i].problem);
            try t.expectEqualSlices(u32, solos[i].tokens, streams[i].emitted());
            try t.expectEqual(pf.freshRec(streams[i].context.items[0..@intCast(streams[i].cache_len)]), r.target.final_rec.get(&streams[i]).?);
        }
    }
}

test "preempt: victim selects most pages with newest-admitted tie-break and readmits FIFO" {
    const r = try pf.Rig.create(gpa, 0, 8, 32);
    defer r.destroy();
    const p4 = [_]u32{ 2, 4, 6, 8 };
    const p8 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var s0 = try Stream.init(gpa, .{ .id = "old4", .prompt = &p4, .max_new = 6, .drafts = false });
    defer s0.deinit(gpa);
    var s1 = try Stream.init(gpa, .{ .id = "big8a", .prompt = &p8, .max_new = 6, .drafts = false });
    defer s1.deinit(gpa);
    var s2 = try Stream.init(gpa, .{ .id = "big8b", .prompt = &p8, .max_new = 6, .drafts = false });
    defer s2.deinit(gpa);
    try r.e.addStream(&s0);
    try r.e.addStream(&s1);
    try r.e.addStream(&s2);
    try t.expectEqual(&s2, preempt.selectVictim(&r.e).?);
    try t.expect(try preempt.evict(&r.e, &s2));
    try t.expectEqual(&s1, preempt.selectVictim(&r.e).?);
    try t.expect(try preempt.evict(&r.e, &s1));
    try t.expectEqual(@as(?*Stream, null), preempt.selectVictim(&r.e));
    r.e.preempt.policy = .{ .hysteresis_margin = 2, .cooldown_rounds = 3 };
    r.e.preempt.committed_rounds = 2;
    try preempt.readmit(&r.e);
    try t.expectEqual(@as(usize, 0), r.target.restore_order.items.len);
    r.e.preempt.committed_rounds = 3;
    try preempt.readmit(&r.e);
    try t.expectEqual(@as(usize, 2), r.target.restore_order.items.len);
    try t.expectEqualStrings("big8b", r.target.restore_order.items[0]);
    try t.expectEqualStrings("big8a", r.target.restore_order.items[1]);
}

test "preempt: anti-thrash hysteresis bounds evictions under sustained pressure" {
    const r = try pf.Rig.create(gpa, 2, 12, 20);
    defer r.destroy();
    r.e.preempt.policy = .{ .hysteresis_margin = 3, .cooldown_rounds = 3 };
    const ids = [_][]const u8{ "h0", "h1", "h2", "h3", "h4", "h5", "h6", "h7", "h8", "h9" };
    var prompts: [10][4]u32 = undefined;
    var streams: [10]Stream = undefined;
    var made: usize = 0;
    defer for (streams[0..made]) |*s| s.deinit(gpa);
    for (0..10) |i| {
        prompts[i] = .{ @intCast(i + 1), @intCast(i + 2), @intCast(i + 3), @intCast(i + 4) };
        streams[i] = try Stream.init(gpa, .{ .id = ids[i], .prompt = &prompts[i], .max_new = 18 });
        made += 1;
        try r.e.addStream(&streams[i]);
    }
    var guard: usize = 0;
    while (r.e.activeCount() > 0) : (guard += 1) {
        try t.expect(guard < 500);
        try r.e.step();
    }
    try t.expect(r.e.preempt.evictions > 0 and r.e.preempt.evictions <= 40);
    try t.expectEqual(r.e.preempt.evictions, r.e.preempt.readmissions);
    for (streams[0..10]) |s| try t.expectEqual(@as(usize, 18), s.emitted().len);
}

test "preempt: 1-bit swap corruption refuses restore cleanly and never serves corrupt tokens" {
    const p4 = [_]u32{ 2, 4, 6, 8 };
    const p8 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const solo = try runSolo(.{ .id = "peer", .prompt = &p4, .max_new = 10, .drafts = false }, null);
    defer gpa.free(solo.tokens);
    const r = try pf.Rig.create(gpa, 0, 4, 5);
    defer r.destroy();
    r.target.corrupt_next_swap = true;
    r.e.preempt.policy = .{ .hysteresis_margin = 0, .cooldown_rounds = 1 };
    var peer = try Stream.init(gpa, .{ .id = "peer", .prompt = &p4, .max_new = 10, .drafts = false });
    defer peer.deinit(gpa);
    var victim = try Stream.init(gpa, .{ .id = "victim", .prompt = &p8, .max_new = 10, .drafts = false });
    defer victim.deinit(gpa);
    try r.e.addStream(&peer);
    try r.e.addStream(&victim);
    var before_len: usize = 0;
    var saw = false;
    while (r.e.activeCount() > 0) {
        if (victim.paused and before_len == 0) before_len = victim.emitted().len;
        r.e.step() catch |err| {
            try t.expectEqual(error.SwapDigestMismatch, err);
            saw = true;
            continue;
        };
    }
    try t.expect(saw and victim.finished and victim.reason == .@"error" and victim.emitted().len == before_len);
    try t.expectEqual(@as(u64, 1), r.e.preempt.restore_errors);
    try t.expectEqualSlices(u32, solo.tokens, peer.emitted());
    try t.expectEqual(@as(usize, 0), r.target.live_swaps);
}

test "preempt: lone active stream never deadlocks and cancelled or shutdown paused streams leak zero" {
    const p4 = [_]u32{ 2, 4, 6, 8 };
    {
        const r = try pf.Rig.create(gpa, 0, 4, 2);
        defer r.destroy();
        var lone = try Stream.init(gpa, .{ .id = "lone", .prompt = &p4, .max_new = 20, .drafts = false });
        defer lone.deinit(gpa);
        try r.e.addStream(&lone);
        while (r.e.activeCount() > 0) try r.e.step();
        try t.expectEqual(@as(u64, 0), r.e.preempt.evictions);
        try t.expectEqual(sm.Reason.length, lone.reason);
    }
    const Flag = struct {
        on: bool = false,
        fn check(p: *anyopaque) bool {
            return @as(*const @This(), @ptrCast(@alignCast(p))).on;
        }
    };
    var flag: Flag = .{};
    const r = try pf.Rig.create(gpa, 0, 4, 6);
    defer r.destroy();
    var a = try Stream.init(gpa, .{ .id = "a", .prompt = &p4, .max_new = 20, .drafts = false });
    defer a.deinit(gpa);
    var b = try Stream.init(gpa, .{ .id = "b", .prompt = &p4, .max_new = 20, .drafts = false });
    defer b.deinit(gpa);
    var c = try Stream.init(gpa, .{ .id = "c", .prompt = &p4, .max_new = 20, .drafts = false, .cancel_check = .{ .ptr = &flag, .check = Flag.check } });
    defer c.deinit(gpa);
    try r.e.addStream(&a);
    try r.e.addStream(&b);
    try r.e.addStream(&c);
    try t.expect(try preempt.evict(&r.e, &b));
    try t.expect(try preempt.evict(&r.e, &c));
    r.e.discard(&b);
    try t.expectEqual(sm.Reason.cancelled, b.reason);
    flag.on = true;
    try r.e.step();
    try t.expect(c.finished and c.reason == .cancelled and r.target.live_swaps == 0);
    try t.expect(try preempt.evict(&r.e, &a));
    try t.expectEqual(@as(usize, 1), r.target.live_swaps);
}

test "preempt: full-memory pinned pages never livelock and readmit smaller fitting paused streams" {
    const p12 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const p4 = [_]u32{ 2, 4, 6, 8 };
    const solo_small = try runSolo(.{ .id = "small", .prompt = &p4, .max_new = 4, .drafts = false }, null);
    defer gpa.free(solo_small.tokens);

    const r = try pf.Rig.create(gpa, 0, 4, 8);
    defer r.destroy();
    r.e.preempt.policy = .{ .hysteresis_margin = 0, .cooldown_rounds = 1 };

    var big = try Stream.init(gpa, .{ .id = "big", .prompt = &p12, .max_new = 6, .drafts = false });
    defer big.deinit(gpa);
    var small = try Stream.init(gpa, .{ .id = "small", .prompt = &p4, .max_new = 4, .drafts = false });
    defer small.deinit(gpa);
    try r.e.addStream(&big);
    try r.e.addStream(&small);
    try t.expect(try preempt.evict(&r.e, &big));
    try t.expect(try preempt.evict(&r.e, &small));

    // Pin 6 of 8 pages (2 free): big needs 3 pages (<= total 8, > free 2), small needs 1 page (fits!).
    r.target.used_pages += 6;
    defer r.target.used_pages -= 6;

    var guard: usize = 0;
    while (r.e.activeCount() > 0) : (guard += 1) {
        try t.expect(guard < 64);
        try r.e.step();
    }
    try t.expectEqual(sm.Reason.length, small.reason);
    try t.expectEqualSlices(u32, solo_small.tokens, small.emitted());
    try t.expect(big.finished and big.reason == .length);
    try t.expectEqual(@as(usize, 0), r.target.live_swaps);
}

test "preempt: non-committing rounds do not count as cooldown progress and full-pool soak finishes cleanly" {
    const p8 = [_]u32{ 1, 3, 5, 7, 9, 11, 13, 15 };
    const p4 = [_]u32{ 2, 4, 6, 8 };
    const solo_b = try runSolo(.{ .id = "b", .prompt = &p4, .max_new = 8, .drafts = false }, null);
    defer gpa.free(solo_b.tokens);

    const r = try pf.Rig.create(gpa, 0, 4, 6);
    defer r.destroy();
    r.e.preempt.policy = .{ .hysteresis_margin = 0, .cooldown_rounds = 2 };

    var a = try Stream.init(gpa, .{ .id = "a", .prompt = &p8, .max_new = 6, .drafts = false });
    defer a.deinit(gpa);
    var b = try Stream.init(gpa, .{ .id = "b", .prompt = &p4, .max_new = 8, .drafts = false });
    defer b.deinit(gpa);
    try r.e.addStream(&a);
    try r.e.addStream(&b);
    try t.expect(try preempt.evict(&r.e, &b));

    // Simulate a non-committing step: steps advances, but committed_rounds stays 0 so b stays in cooldown.
    r.e.steps += 5;
    try preempt.readmit(&r.e);
    try t.expect(b.paused);
    try t.expectEqual(@as(u64, 0), r.e.preempt.committed_rounds);

    // One real committing step advances committed_rounds to 1 (still < cooldown 2), second to 2 (readmits b).
    try r.e.step();
    try t.expectEqual(@as(u64, 1), r.e.preempt.committed_rounds);
    try t.expect(b.paused);
    try r.e.step();
    try t.expectEqual(@as(u64, 2), r.e.preempt.committed_rounds);
    try r.e.step();
    try t.expect(!b.paused);

    var guard: usize = 0;
    while (r.e.activeCount() > 0) : (guard += 1) {
        try t.expect(guard < 128);
        try r.e.step();
    }
    try t.expectEqualSlices(u32, solo_b.tokens, b.emitted());
    try t.expectEqual(@as(usize, 0), r.target.live_swaps);

    // Full-memory host-KV soak: 12 concurrent streams on a tiny 5-page pool with 2 pages permanently pinned.
    const soak = try pf.Rig.create(gpa, 0, 4, 5);
    defer soak.destroy();
    soak.e.preempt.policy = .{ .hysteresis_margin = 0, .cooldown_rounds = 1 };
    soak.target.used_pages += 2;
    defer soak.target.used_pages -= 2;
    var prompts: [12][4]u32 = undefined;
    var list: [12]Stream = undefined;
    var made: usize = 0;
    defer for (list[0..made]) |*s| s.deinit(gpa);
    for (0..12) |i| {
        prompts[i] = .{ @intCast((i * 3 + 1) % pf.vocab), @intCast((i * 5 + 2) % pf.vocab), @intCast((i * 7 + 3) % pf.vocab), @intCast((i + 9) % pf.vocab) };
        list[i] = try Stream.init(gpa, .{ .id = "soak", .prompt = &prompts[i], .max_new = 6, .drafts = false });
        made += 1;
        soak.e.addStream(&list[i]) catch {
            list[i].finished = true;
            list[i].reason = .length;
        };
    }
    var soak_steps: usize = 0;
    while (soak.e.activeCount() > 0) : (soak_steps += 1) {
        try t.expect(soak_steps < 256);
        try soak.e.step();
    }
    try t.expectEqual(@as(usize, 0), soak.target.live_swaps);
}
