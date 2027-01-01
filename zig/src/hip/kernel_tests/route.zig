//! tf_moe_route's plans: each expert's pairs cut into items of its tile, the stacked shared expert's of its own.
const std = @import("std");
const rig = @import("rig.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;
const moe_plan = @import("../moe.zig");

/// tf_moe_route's plan of `picks`, checked: pairs in pick order, items of at most each expert's tile, then empty.
fn expectRoute(t: anytype, o: anytype, picks: []const i32, experts: usize, tile: usize, shared: ?usize, shared_tile: usize, capacity: usize) ![]i32 {
    const pairs = picks.len;
    var dev_picks = try t.upload(picks);
    defer dev_picks.free();
    var members = try t.alloc(pairs * 4);
    defer members.free();
    var items = try t.alloc(capacity * 12);
    defer items.free();
    try o.moeRoute(at(dev_picks), pairs, experts, tile, shared, shared_tile, at(members), at(items), capacity);
    try t.stream.synchronize();
    const gm = try rig.download(i32, members);
    defer gpa.free(gm);
    const gi = try rig.download(i32, items);
    errdefer gpa.free(gi);
    var place: usize = 0;
    var slot: usize = 0;
    for (0..experts) |e| {
        const start = place;
        var left: usize = 0;
        for (picks, 0..) |p, i| if (p == e) {
            try std.testing.expectEqual(@as(i32, @intCast(i)), gm[place]);
            place += 1;
            left += 1;
        };
        const cut = if (shared != null and shared.? == e) shared_tile else tile;
        var first = start;
        while (left > 0) : (slot += 1) {
            const take = @min(left, cut);
            try std.testing.expectEqualSlices(i32, &.{ @intCast(e), @intCast(first), @intCast(take) }, gi[slot * 3 ..][0..3]);
            first += take;
            left -= take;
        }
    }
    // the slots past the plan are empty items
    try std.testing.expect(slot <= capacity);
    for (slot..capacity) |s| try std.testing.expectEqual(@as(i32, 0), gi[s * 3 + 2]);
    return gi;
}

test "the MoE route sorts pairs by expert, stably, into items of at most a tile, the shared expert's of its own" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    const o = t.ops(&t.on);
    var rng: rig.Rng = .{ .state = 0x2017E };
    const none = std.math.maxInt(usize);
    // experts, pairs, tile, the shared expert (`none`: every expert takes the tile) and its tile
    for ([_][5]usize{
        .{ 257, 512, 16, none, 0 },
        .{ 128, 37, 4, none, 0 },
        .{ 64, 1000, 64, none, 0 },
        .{ 513, 11, 8, none, 0 },
        .{ 513, 2816, 8, none, 0 },
        // expert 0 fills most: a shared tile above and below the routed one; the last id, where empty slots clamp
        .{ 257, 512, 8, 0, 128 },
        .{ 513, 2816, 32, 0, 16 },
        .{ 257, 512, 8, 256, 128 },
    }) |shape| {
        const experts = shape[0];
        const pairs = shape[1];
        const tile = shape[2];
        const shared: ?usize = if (shape[3] == none) null else shape[3];
        const shared_tile = if (shared == null) tile else shape[4];
        const picks = try gpa.alloc(i32, pairs);
        defer gpa.free(picks);
        // a skewed pick so some experts fill several tiles and others none
        for (picks) |*p| p.* = @intCast(@min(experts - 1, (rng.next() >> 40) % 16 * (rng.next() >> 50) % experts));
        const counts = try gpa.alloc(usize, experts);
        defer gpa.free(counts);
        @memset(counts, 0);
        for (picks) |p| counts[@intCast(p)] += 1;
        var capacity: usize = 0;
        for (counts, 0..) |c, e| {
            const cut = if (shared != null and shared.? == e) shared_tile else tile;
            capacity += (c + cut - 1) / cut;
        }
        capacity += 3;
        gpa.free(try expectRoute(t, o, picks, experts, tile, shared, shared_tile, capacity));
    }
}

/// Each row's top-k distinct routed experts, half from six hot ones, then the shared one, as tf_moe_select writes them.
fn drawPicks(rng: *rig.Rng, picks: []i32, routed: usize, top_k: usize) void {
    const slots = top_k + 1;
    for (0..picks.len / slots) |r| {
        const row = picks[r * slots ..][0..slots];
        for (row[0..top_k], 0..) |*e, k| {
            const pool: u64 = if (k < top_k / 2) 6 else routed;
            while (true) {
                e.* = @intCast(rng.next() % pool);
                if (std.mem.indexOfScalar(i32, row[0..k], e.*) == null) break;
            }
        }
        row[top_k] = @intCast(routed);
    }
}

/// The most rows an item of the plan holds, and how many items the routed experts and the shared one fill.
const Items = struct { most: usize = 0, routed: usize = 0, shared: usize = 0 };

fn itemsOf(gi: []const i32, capacity: usize, shared: usize) Items {
    var n: Items = .{};
    for (0..capacity) |s| {
        const count: usize = @intCast(@max(gi[s * 3 + 2], 0));
        if (count == 0) continue;
        n.most = @max(n.most, count);
        if (gi[s * 3] == shared) n.shared += 1 else n.routed += 1;
    }
    return n;
}

/// The items the routed experts of `picks` fill at `tile` pairs an item.
fn cutsAt(picks: []const i32, routed: usize, tile: usize) usize {
    var n: usize = 0;
    for (0..routed) |e| n += (std.mem.count(i32, picks, &.{@intCast(e)}) + tile - 1) / tile;
    return n;
}

test "a 33 to 63 row prompt plan: every expert whole where the GEMM tile starts at 33, routed 8-row items at 64" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var o = t.ops(&t.on);
    var rng: rig.Rng = .{ .state = 0x3161 };
    const gemm_rows = 128;
    // routed experts, top-k and the prompt's rows: the 35B-A3B's 256 below 64 rows and past, Flash Next's 512
    for ([_][3]usize{ .{ 256, 8, 33 }, .{ 256, 8, 40 }, .{ 256, 8, 56 }, .{ 256, 8, 63 }, .{ 256, 8, 64 }, .{ 256, 8, 130 }, .{ 512, 10, 41 } }) |shape| {
        const routed = shape[0];
        const top_k = shape[1];
        const rows = shape[2];
        const experts = routed + 1;
        const slots = top_k + 1;
        const picks = try gpa.alloc(i32, rows * slots);
        defer gpa.free(picks);
        drawPicks(&rng, picks, routed, top_k);
        // the hot experts hold more than 8 pairs, so the two starts plan differently below 64 rows
        const used = cutsAt(picks, routed, rows);
        try std.testing.expect(cutsAt(picks, routed, 8) > used);
        const capacity = moe_plan.capacity(moe_plan.bucket(rows) * slots, experts);
        // a prompt pass on a card that starts the GEMM tile at 33 (gfx1151) and on one left at 64
        o.prefill = true;
        for ([_]usize{ 33, 64 }) |from| {
            const tile = moe_plan.tileOf(rows, false, true, from);
            try std.testing.expectEqual(@as(usize, if (rows < from) 8 else gemm_rows), tile);
            if (from == moe_plan.card_prompt_from) try std.testing.expectEqual(tile, moe_plan.tileFor(o, rows));
            const gi = try expectRoute(t, o, picks, experts, tile, routed, moe_plan.sharedTileFor(o, rows), capacity);
            defer gpa.free(gi);
            const n = itemsOf(gi, capacity, routed);
            try std.testing.expectEqual(cutsAt(picks, routed, tile), n.routed);
            // from the start up to 127 rows every routed expert is one item; the shared one is whole on both cards
            if (rows >= from and rows < gemm_rows) try std.testing.expectEqual(used, n.routed);
            try std.testing.expectEqual((rows + gemm_rows - 1) / gemm_rows, n.shared);
            // the launches' m is the most rows an item holds
            try std.testing.expectEqual(n.most, @min(moe_plan.itemRowsOf(rows, false, true, true, from), rows));
        }
        // decode and the MTP draft head (neither switch) and a lane round keep the 8-row tile below 64, shared too
        o.prefill = false;
        for ([_]bool{ false, true }) |window| {
            o.window = window;
            const tile = moe_plan.tileFor(o, rows);
            try std.testing.expectEqual(@as(usize, if (rows < 64 or window) 8 else gemm_rows), tile);
            try std.testing.expectEqual(tile, moe_plan.sharedTileFor(o, rows));
            const gi = try expectRoute(t, o, picks, experts, tile, routed, tile, capacity);
            defer gpa.free(gi);
            const n = itemsOf(gi, capacity, routed);
            try std.testing.expectEqual(n.most, @min(moe_plan.itemRowsFor(o, rows, true), rows));
        }
        o.window = false;
    }
}

test "tf_moe_select_route matches baseline tf_moe_select + tf_moe_route bit-for-bit on mixed-NaN logits" {
    const t = try Rig.open(1 << 24);
    defer t.close();
    const st = t.stream.handle;
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    const top_k: usize = 8;
    const slots: usize = top_k + 1;
    var rng: rig.Rng = .{ .state = 0x5E1EC7 };
    for ([_][2]usize{ .{ 32, 64 }, .{ 64, 256 } }) |cfg| {
        const rows = cfg[0];
        const experts = cfg[1];
        const e_tot = experts + 1;
        const pairs = rows * slots;
        const cap = @import("../moe_exl3.zig").groupedCapacity(rows, top_k, experts);
        const logits = try gpa.alloc(f32, rows * e_tot);
        defer gpa.free(logits);
        for (logits) |*v| v.* = rng.unit() * 4.0;
        // Row 0: NaN at expert 0, finite elsewhere (reproduces mixed-NaN divergence on lane 0).
        logits[0] = nan;
        // Row 1: NaNs at expert 0, wave boundaries 31/32, and last expert; finite elsewhere.
        for ([_]usize{ 0, 31, 32, experts - 1 }) |e| logits[e_tot + e] = nan;
        // Row 2: -NaN at expert 0, -inf at expert 1, ties and signed zeros among finite experts.
        logits[2 * e_tot + 0] = -nan;
        logits[2 * e_tot + 1] = -inf;
        logits[2 * e_tot + 2] = -0.0;
        logits[2 * e_tot + 3] = 0.0;
        logits[2 * e_tot + 4] = 2.5;
        logits[2 * e_tot + 5] = 2.5;
        // Row 3: fewer than top_k finite experts (4 finite, rest NaN including expert 0).
        for (0..experts) |e| logits[3 * e_tot + e] = nan;
        for ([_]usize{ 5, 19, 37, 51 }, [_]f32{ 1.0, 3.0, 2.0, 0.5 }) |e, v| logits[3 * e_tot + e] = v;
        // Row 4: all-NaN routed experts (picks stay in range, weights stay NaN).
        for (0..experts) |e| logits[4 * e_tot + e] = nan;
        // Row 5: +inf at expert 7 alongside NaN at expert 0.
        logits[5 * e_tot + 0] = nan;
        logits[5 * e_tot + 7] = inf;
        var d_logits = try t.upload(logits);
        defer d_logits.free();
        var d_pick_a = try t.alloc(pairs * 4);
        defer d_pick_a.free();
        var d_wts_a = try t.alloc(pairs * 4);
        defer d_wts_a.free();
        var d_mem_a = try t.alloc(pairs * 4);
        defer d_mem_a.free();
        var d_itm_a = try t.alloc(cap * 12);
        defer d_itm_a.free();
        var d_pick_b = try t.alloc(pairs * 4);
        defer d_pick_b.free();
        var d_wts_b = try t.alloc(pairs * 4);
        defer d_wts_b.free();
        var d_mem_b = try t.alloc(pairs * 4);
        defer d_mem_b.free();
        var d_itm_b = try t.alloc(cap * 12);
        defer d_itm_b.free();
        try t.on.tf_moe_select_route(@ptrFromInt(at(d_logits)), @ptrFromInt(at(d_pick_a)), @ptrFromInt(at(d_wts_a)), @ptrFromInt(at(d_mem_a)), @ptrFromInt(at(d_itm_a)), @intCast(cap), @intCast(rows), @intCast(experts), top_k, 16, @intCast(experts), @intCast(rows), st);
        try t.off.tf_moe_select(@ptrFromInt(at(d_logits)), @ptrFromInt(at(d_pick_b)), @ptrFromInt(at(d_wts_b)), null, null, 0, @intCast(rows), @intCast(experts), top_k, st);
        try t.off.tf_moe_route(@ptrFromInt(at(d_pick_b)), @intCast(pairs), @intCast(e_tot), 16, @intCast(experts), @intCast(rows), @ptrFromInt(at(d_mem_b)), @ptrFromInt(at(d_itm_b)), @intCast(cap), st);
        try t.stream.synchronize();
        const pa = try rig.download(i32, d_pick_a);
        defer gpa.free(pa);
        const pb = try rig.download(i32, d_pick_b);
        defer gpa.free(pb);
        try std.testing.expectEqualSlices(i32, pb, pa);
        const wa = try rig.download(f32, d_wts_a);
        defer gpa.free(wa);
        const wb = try rig.download(f32, d_wts_b);
        defer gpa.free(wb);
        for (wb, wa) |want, got| {
            if (std.math.isNan(want)) {
                try std.testing.expect(std.math.isNan(got));
            } else {
                try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
            }
        }
        for (0..3) |r| for (0..top_k) |k| {
            try std.testing.expect(pa[r * slots + k] != 0);
            try std.testing.expect(std.math.isFinite(wa[r * slots + k]));
        };
        for (0..top_k) |k| try std.testing.expect(std.math.isFinite(wa[3 * slots + k]));
        const ma = try rig.download(i32, d_mem_a);
        defer gpa.free(ma);
        const mb = try rig.download(i32, d_mem_b);
        defer gpa.free(mb);
        try std.testing.expectEqualSlices(i32, mb, ma);
        const ia = try rig.download(i32, d_itm_a);
        defer gpa.free(ia);
        const ib = try rig.download(i32, d_itm_b);
        defer gpa.free(ib);
        try std.testing.expectEqualSlices(i32, ib, ia);
    }
}
