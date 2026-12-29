//! Shared tree rounds that fail or repeat: staging left alone in flight, lanes by a refusal, ranks by a second keep.
const std = @import("std");
const lanes = @import("lanes");
const lone = @import("cuda_nvfp4_tree_test.zig");
const pair = @import("cuda_nvfp4_pair_tree_test.zig");
const be = lanes.backend;
const t = std.testing;
const Hand = pair.Hand;

/// Two filled replies and the hand-fed windows of their next shared round.
const Round = struct {
    r: *lone.Rig,
    b: be.Backend,
    prompts: [2][30]u32,
    want: [2][]u32,
    s: [2]lanes.Stream,
    hands: [2]Hand = @splat(.{ .parents = &.{}, .path = &.{} }),
    windows: [2]be.Window = undefined,
    out: [2]be.Verified = undefined,

    fn init(x: *Round) !void {
        const r = try lone.Rig.init(.{ .shares = true });
        x.* = .{ .r = r, .b = r.mg.backend(), .prompts = .{ lone.promptOf(30, 3), lone.promptOf(30, 11) }, .want = undefined, .s = undefined };
        for (&x.prompts, &x.want, &x.s, [_]usize{ 30, 23 }) |*p, *w, *s, n| {
            w.* = try lone.serial(p[0..n], 40);
            s.* = try lanes.Stream.init(t.allocator, .{ .id = "hand", .prompt = p[0..n], .max_new = 40 });
            try x.b.vtable.prefill(x.b.ptr, s);
        }
    }

    fn deinit(x: *Round) void {
        for (&x.s) |*s| {
            x.b.release(s);
            s.deinit(t.allocator);
        }
        for (x.want) |w| t.allocator.free(w);
        x.r.deinit();
    }

    fn lane(x: *Round, i: usize) @TypeOf(x.r.mg.lanes_map.getPtr(&x.s[0]).?) {
        return x.r.mg.lanes_map.getPtr(&x.s[i]).?;
    }

    fn feed(x: *Round, kinds: [2]Hand.Kind) !void {
        for (&x.hands, &x.windows, &x.out, &x.s, x.want, kinds, 0..) |*h, *w, *o, *s, text, kind, i| {
            w.* = try h.window(s, text, @intCast(x.lane(i).len), kind);
            o.* = .{ .sampled = h.sampled[0..w.rows()], .drafts = h.drafts[0 .. w.rows() - 1] };
        }
    }

    fn verify(x: *Round) !void {
        return x.b.vtable.verify(x.b.ptr, &x.windows, &x.out);
    }

    fn keep(x: *Round) !void {
        return x.b.vtable.keep(x.b.ptr, &x.windows, &.{ x.hands[0].path, x.hands[1].path });
    }

    fn expectState(x: *Round) !void {
        for (0..2) |i| try pair.expectState(x.r, x.lane(i).slot, x.want[i], @intCast(x.lane(i).len));
    }
};

test "muse_glimmer paired trees: a verify or keep failing at any call waits for its uploads; one that runs waits as before" {
    var x: Round = undefined;
    try x.init();
    defer x.deinit();
    const gpu = x.r.gpu;
    const lens = [_]u64{ x.lane(0).len, x.lane(1).len };
    gpu.overwritten = 0;
    var failed: usize = 0;
    // the round after each failure stages other parents, masks and positions over the failed one's
    while (true) : (failed += 1) {
        try x.feed(if (failed % 2 == 0) .{ .moved, .in_place } else .{ .in_place, .moved });
        gpu.waits = 0;
        gpu.fail_in = failed;
        if (x.verify()) |_| break else |err| try t.expectEqual(error.NotReady, err);
        try t.expectEqual(@as(usize, 0), gpu.uploads.items.len);
    }
    try t.expect(failed > 50 and gpu.fail_in != null);
    try t.expectEqual(@as(usize, 1), gpu.waits); // the picks'
    var kept: usize = 0;
    while (true) : (kept += 1) {
        gpu.fail_in = null;
        for (0..2, lens) |i, len| x.lane(i).len = len;
        try x.feed(.{ .moved, .moved });
        try x.verify();
        gpu.waits = 0;
        gpu.fail_in = kept;
        if (x.keep()) |_| break else |err| try t.expectEqual(error.NotReady, err);
        try t.expectEqual(@as(usize, 0), gpu.uploads.items.len);
    }
    try t.expect(kept > 5 and gpu.fail_in != null);
    try t.expectEqual(@as(usize, 0), gpu.waits);
    gpu.fail_in = null;
    try x.expectState();
    // a lone tree's pass, and the top-k launch a sampled one queues behind it
    x.s[0].sampling = .{ .seed = 9, .temperature = 0.8, .top_k = 4 };
    try t.expect(x.r.mg.topk.?.canUse(x.s[0].sampling.?, 6));
    try x.feed(.{ .moved, .moved });
    const passed = gpu.ran(.argmax);
    var alone: usize = 0;
    while (gpu.ran(.argmax) < passed + 3) : (alone += 1) {
        gpu.fail_in = alone;
        x.b.vtable.verify(x.b.ptr, x.windows[0..1], x.out[0..1]) catch |err| try t.expectEqual(error.NotReady, err);
        try t.expectEqual(@as(usize, 0), gpu.uploads.items.len);
    }
    try t.expect(alone > 30);
    gpu.fail_in = null;
}

test "muse_glimmer paired trees: a shared draft failing at any call waits for its uploads, and the next one drafts" {
    var x: Round = undefined;
    try x.init();
    defer x.deinit();
    const gpu = x.r.gpu;
    for (x.want, gpu.refs[0..2]) |w, *ref| ref.* = w;
    var asks: [2]be.DraftRequest = undefined;
    for (&asks, &x.s, x.want, 0..) |*a, *s, text, i| {
        const len = x.lane(i).len;
        a.* = .{ .stream = s, .follow = text[@intCast(len)..][0..1], .rows = null, .start = len, .position = len + 1, .depth = 15 };
    }
    var failed: usize = 0;
    while (true) : (failed += 1) {
        gpu.fail_in = failed;
        if (x.b.vtable.draft(x.b.ptr, &asks)) |_| break else |err| try t.expectEqual(error.NotReady, err);
        try t.expectEqual(@as(usize, 0), gpu.uploads.items.len);
        for (0..2) |i| try t.expectEqual(@as(usize, 0), x.lane(i).held_count);
    }
    try t.expect(failed > 20 and gpu.fail_in != null);
    gpu.fail_in = null;
    for (0..2) |i| try t.expect(x.lane(i).held_is_tree and x.lane(i).held_count == 15);
}

test "muse_glimmer paired trees: a round refused for its second window leaves both lanes and an unapplied keep alone" {
    const Bad = enum { stream, twice, held, outputs, wide, parents, orphan, positions, chain_positions, token, rows, context };
    var x: Round = undefined;
    try x.init();
    defer x.deinit();
    for ([_]bool{ false, true }) |verified| {
        if (verified) {
            try x.feed(.{ .moved, .moved });
            try x.verify();
        }
        const kept = x.hands;
        for (0..2) |i| x.r.mg.slot_snap_id[i] = 7 + i;
        for (std.enums.values(Bad)) |bad| {
            const len = x.lane(0).base;
            const was = [_]@TypeOf(x.lane(0).*){ x.lane(0).*, x.lane(1).* };
            var rows: [2][6]u32 = undefined;
            for (0..2) |i| @memcpy(rows[i][0..was[i].rows.items.len], was[i].rows.items);
            var y = x; // its own hands and windows, so the verified ones stay for the keep
            for (&y.windows, &x.s, &y.hands, x.want, &y.out, 0..) |*w, *s, *h, text, *o, i| {
                w.* = try h.window(s, text, @intCast(x.lane(i).len), .in_place);
                o.* = .{ .sampled = h.sampled[0..w.rows()], .drafts = h.drafts[0 .. w.rows() - 1] };
            }
            const w = &y.windows[1];
            var stranger: lanes.Stream = undefined;
            const wide: [16]u32 = @splat(1);
            const fan = [_]i32{-1} ++ @as([16]i32, @splat(0));
            var after: [17]u64 = @splat(x.lane(1).len + 2);
            after[0] -= 1;
            var sampled: [17]u32 = undefined;
            var drafts: [16]u32 = undefined;
            const context = x.r.kv.plan.context;
            defer x.r.kv.plan.context = context;
            const logit_rows = x.r.engine.max_logit_rows;
            defer x.r.engine.max_logit_rows = logit_rows;
            const want: anyerror = switch (bad) {
                .stream => e: {
                    w.stream = &stranger;
                    break :e error.UnknownStream;
                },
                .twice => e: {
                    w.* = y.windows[0];
                    break :e error.BadChain;
                },
                .held => e: {
                    w.held = 1;
                    break :e error.BadWindow;
                },
                .outputs => e: {
                    y.out[1].drafts = y.out[1].drafts[1..];
                    break :e error.BadWindow;
                },
                .wide => e: {
                    w.tokens = &wide;
                    w.parents = &fan;
                    w.positions = &after;
                    y.out[1] = .{ .sampled = &sampled, .drafts = &drafts };
                    break :e error.BadWindow;
                },
                .parents => e: {
                    w.parents = w.parents.?[1..];
                    break :e error.BadWindow;
                },
                .orphan => e: {
                    w.parents = &.{ -1, 0, 3, 2, 0 };
                    break :e error.BadWindow;
                },
                .positions => e: {
                    y.hands[1].positions[4] += 1;
                    break :e error.PositionMismatch;
                },
                .chain_positions => e: {
                    w.parents = null;
                    break :e error.PositionMismatch;
                },
                .token => e: {
                    w.pending = lone.vocab;
                    break :e error.InvalidConfig;
                },
                .rows => e: {
                    x.r.engine.max_logit_rows = 9;
                    break :e error.BadWindow;
                },
                .context => e: {
                    x.r.kv.plan.context = @intCast(x.lane(1).len + 4);
                    break :e if (x.lane(0).len + 5 > x.lane(1).len + 4) error.PastContext else unreachable;
                },
            };
            try t.expectError(want, x.b.vtable.verify(x.b.ptr, &y.windows, &y.out));
            try t.expectEqual(len, x.lane(0).base);
            for (was, 0..) |l, i| {
                const now = x.lane(i);
                inline for (.{ "len", "base", "has_last_logits", "kept_applied", "last_was_tree", "last_row_off", "last_wrote_taps", "held_count" }) |name|
                    try t.expectEqual(@field(l, name), @field(now, name));
                try t.expectEqualSlices(u32, rows[i][0..l.rows.items.len], now.rows.items);
                try t.expectEqual(7 + i, x.r.mg.slot_snap_id[i]);
            }
        }
        if (!verified) continue;
        x.hands = kept;
        try x.keep();
        try x.expectState();
    }
}

test "muse_glimmer paired trees: a kept path teaches its ranks once, whether the drafter's request or keep applies it" {
    var x: Round = undefined;
    try x.init();
    defer x.deinit();
    for ([_]bool{ false, true }) |drafted| {
        try x.feed(.{ .moved, .in_place });
        const before = [_]@TypeOf(x.lane(0).ranks){ x.lane(0).ranks, x.lane(1).ranks };
        try x.verify();
        if (drafted) for (&x.s, x.hands, 0..) |*s, h, i| {
            const base = x.lane(i).base;
            try x.b.vtable.draft(x.b.ptr, &.{.{ .stream = s, .follow = &.{1}, .rows = h.path, .start = base, .position = base + h.path.len + 1, .depth = 0 }});
        };
        for (0..3) |_| try x.keep();
        for (before, x.hands, 0..) |ranks, h, i| {
            var once = ranks;
            once.note(h.parents, h.path);
            try t.expectEqualSlices(f64, &once.landed, &x.lane(i).ranks.landed);
            try t.expect(!std.mem.eql(f64, &ranks.landed, &once.landed));
        }
    }
}
