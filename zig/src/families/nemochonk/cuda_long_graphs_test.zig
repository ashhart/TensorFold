//! Long-context NemoChonk CUDA graphs on a recording driver: each replay runs exactly its step's eager launches.
const std = @import("std");
const t = std.testing;
const cuda = @import("cuda");
const abi = cuda.abi;
const kt = @import("cuda/kernel_types.zig");
const seq = @import("cuda/kernels_seq.zig");
const long = @import("cuda/forward_graphs_long.zig");
const fg = @import("cuda/forward_graphs.zig");
const fx = @import("cuda_long_graphs_fake.zig");

const topk = fx.topk;
const Launch = fx.Launch;
const h_scores = fx.h_scores;
const Fake = fx.Fake;
const fakeK = fx.fakeK;
const stream = fx.stream;
const wide_layers = fx.wide_layers;
const Pass = fx.Pass;
const eagerAt = fx.eagerAt;
const cachedAt = fx.cachedAt;
const same = fx.same;
const scoresOf = fx.scoresOf;
const long_positions = fx.long_positions;
const expectNoLeaks = fx.expectNoLeaks;

test "routes: decode, verify (1..8 segs), fused, draft_chain and mtp_top4 stay on graphs past dsa_topk" {
    const g = long.Gate{ .enabled = true, .long_off = false, .topk = topk };
    for ([_]u32{ 2049, 4096, 32768, 131072 }) |active| {
        try t.expectEqual(long.Route.long, long.decodeRoute(g, active - 1, 1, 1, true));
        for (1..17) |rows| try t.expectEqual(long.Route.long, long.verifyRoute(g, active - 1, 1, @intCast(rows), false));
        for ([_]u32{ 2, 4, 8 }) |nseg| try t.expectEqual(long.Route.long, long.verifyRoute(g, active - 1, nseg, @max(nseg, 8), false));
        try t.expectEqual(long.Route.long, long.fusedRoute(g, active - 1, 4, 3, 4, active - 2));
        try t.expectEqual(long.Route.long, long.fusedRoute(g, active - 1, 3, 0, 3, active));
        try t.expectEqual(long.Route.long, long.draftChainRoute(g, 3, 4, active));
        try t.expectEqual(long.Route.long, long.mtpTop4Route(g, active - 1, 4, true, true));
        try t.expectEqual(long.Route.long, long.mtpTop4Route(g, active - 1, 4, false, true));
    }
    try t.expectEqual(long.Route.short, long.decodeRoute(g, 2047, 1, 1, true));
    try t.expectEqual(long.Route.short, long.verifyRoute(g, 2047, 1, 16, false));
    try t.expectEqual(long.Route.short, long.verifyRoute(g, 2047, 4, 8, false));
    try t.expectEqual(long.Route.short, long.fusedRoute(g, 100, 4, 3, 4, 90));
    try t.expectEqual(long.Route.short, long.draftChainRoute(g, 3, 4, 2042));
    try t.expectEqual(long.Route.short, long.mtpTop4Route(g, 2047, 8, true, true));
}

test "routes: unsupported shapes, switches and mixed sparse passes run eagerly" {
    const on = long.Gate{ .enabled = true, .long_off = false, .topk = topk };
    const off = long.Gate{ .enabled = false, .long_off = false, .topk = topk };
    const missed = long.Gate{ .enabled = true, .long_off = true, .topk = topk };
    try t.expectEqual(long.Route.eager, long.decodeRoute(off, 4095, 1, 1, true));
    try t.expectEqual(long.Route.eager, long.decodeRoute(missed, 4095, 1, 1, true));
    try t.expectEqual(long.Route.short, long.decodeRoute(missed, 100, 1, 1, true));
    try t.expectEqual(long.Route.eager, long.decodeRoute(on, 4095, 2, 1, true));
    try t.expectEqual(long.Route.eager, long.decodeRoute(on, 4095, 1, 2, true));
    try t.expectEqual(long.Route.eager, long.decodeRoute(on, 4095, 1, 1, false));
    try t.expectEqual(long.Route.eager, long.verifyRoute(on, 4095, 1, 17, false));
    try t.expectEqual(long.Route.eager, long.verifyRoute(on, 4095, 0, 4, false));
    try t.expectEqual(long.Route.eager, long.verifyRoute(on, 4095, 9, 9, false));
    try t.expectEqual(long.Route.eager, long.verifyRoute(on, 4095, 5, 4, false));
    try t.expectEqual(long.Route.eager, long.verifyRoute(on, 4095, 1, 4, true));
    try t.expectEqual(long.Route.eager, long.fusedRoute(on, 4095, 4, 7, 3, 4000));
    try t.expectEqual(long.Route.eager, long.fusedRoute(on, 4095, 17, 3, 3, 4000));
    // The MTP prefix still dense while the target is sparse (and the reverse): kernels differ per call, so eager.
    try t.expectEqual(long.Route.eager, long.fusedRoute(on, 2050, 4, 3, 4, 2040));
    try t.expectEqual(long.Route.eager, long.fusedRoute(on, 2046, 4, 3, 4, 2044));
    // Straddling the parallel top-k threshold (8192): kernels differ per call, so eager.
    try t.expectEqual(long.Route.eager, long.fusedRoute(on, 8192, 4, 3, 4, 8185));
    try t.expectEqual(long.Route.eager, long.fusedRoute(on, 8191, 4, 3, 4, 8188));
    try t.expectEqual(long.Route.long, long.fusedRoute(on, 8191, 4, 3, 4, 8180));
    try t.expectEqual(long.Route.long, long.fusedRoute(on, 8200, 4, 3, 4, 8190));
    try t.expectEqual(long.Route.eager, long.fusedRoute(missed, 4095, 4, 3, 4, 4000));
    // Draft chain and MTP top-4 guards: off, long_off, bounds, missing head, and boundary straddles.
    try t.expectEqual(long.Route.eager, long.draftChainRoute(off, 3, 4, 4000));
    try t.expectEqual(long.Route.eager, long.draftChainRoute(missed, 3, 4, 4000));
    try t.expectEqual(long.Route.eager, long.draftChainRoute(on, 0, 4, 4000));
    try t.expectEqual(long.Route.eager, long.draftChainRoute(on, 9, 4, 4000));
    try t.expectEqual(long.Route.eager, long.draftChainRoute(on, 3, 9, 4000));
    try t.expectEqual(long.Route.eager, long.draftChainRoute(on, 3, 4, 2045));
    try t.expectEqual(long.Route.eager, long.draftChainRoute(on, 3, 4, 8188));
    try t.expectEqual(long.Route.long, long.draftChainRoute(on, 3, 4, 8186));
    try t.expectEqual(long.Route.long, long.draftChainRoute(on, 3, 4, 8190));
    try t.expectEqual(long.Route.eager, long.mtpTop4Route(off, 4095, 4, true, true));
    try t.expectEqual(long.Route.eager, long.mtpTop4Route(missed, 4095, 4, true, true));
    try t.expectEqual(long.Route.eager, long.mtpTop4Route(on, 4095, 4, true, false));
    try t.expectEqual(long.Route.eager, long.mtpTop4Route(on, 4095, 0, true, true));
    try t.expectEqual(long.Route.eager, long.mtpTop4Route(on, 4095, 5, false, true));
    try t.expectEqual(long.Route.eager, long.mtpTop4Route(on, 4095, 9, true, true));
}

test "plan: one entry per eager indexer launch, chunked by ix_rows_max, in eager order" {
    Fake.install();
    const k = fakeK();
    var step = long.Step{ .max_pos = 0 };
    var got: [512]Launch = undefined;
    var plan_buf: [long.max_nodes]long.Launch = undefined;
    for ([_]u32{ 1, 3, 4, 8, 16, 64 }) |ixm| for (1..17) |rows| {
        const p = Pass{ .k = &k, .step = &step, .rows = @intCast(rows), .ix_rows_max = ixm };
        const st = long.Step{ .max_pos = 5000 + @as(u32, @intCast(rows)) };
        const sc = scoresOf(try eagerAt(p, &step, st), &got);
        const want = long.plan(&plan_buf, p.shape()) orelse {
            try t.expect(sc.len > long.max_nodes);
            continue;
        };
        try t.expectEqual(sc.len, want.len);
        for (sc, want) |l, w| {
            const cfg = seq.ixScoresConfig(long.activeLen(w, st), w.rows);
            try t.expectEqual(cfg.grid.x, l.grid[0]);
            try t.expectEqual(w.rows, l.grid[1]);
            const da = std.mem.bytesToValue(kt.DsaArgs, l.bytes[40..72]);
            try t.expectEqual(w.rows, da.rows);
            try t.expectEqual(w.row_base, da.row_base);
            try t.expectEqual(w.mrows, std.mem.readInt(u64, l.bytes[24..32], .little));
        }
    };
}

fn replayCase(p: Pass, step: *long.Step, key: fg.GraphKey, steps: []const long.Step) !void {
    var gc = fg.GraphCache{ .gpa = t.allocator };
    var prev_by_par: [2]?long.Step = .{ null, null };
    var slot_by_par: [2]?usize = .{ null, null };
    for (steps) |st| {
        var k_step = key;
        const par = st.max_pos + 1 > seq.dsa_topk_par_thresh;
        k_step.par_topk = par;
        const pi: usize = @intFromBool(par);
        const want = try eagerAt(p, step, st);
        try t.expect(want.len > 0);
        const sets_before = Fake.sets;
        const graph_before = Fake.graph_launches;
        const eager_before = Fake.eager_launches;
        const got = try cachedAt(&gc, k_step, p, step, st);
        try t.expect(same(want, got));
        try t.expectEqual(graph_before + 1, Fake.graph_launches);
        try t.expectEqual(eager_before, Fake.eager_launches);
        if (slot_by_par[pi] == null) {
            slot_by_par[pi] = gc.len - 1;
            try t.expectEqual(sets_before, Fake.sets);
        } else if (prev_by_par[pi]) |ps| {
            const h = gc.held[slot_by_par[pi].?].?;
            var moved: usize = 0;
            for (h.launches[0..h.n]) |l| moved += @intFromBool((long.activeLen(l, ps) + 3) / 4 != (long.activeLen(l, st) + 3) / 4);
            try t.expectEqual(sets_before + moved, Fake.sets);
        }
        try t.expect(gc.len <= 2);
        try t.expectEqual(gc.len, Fake.execs_made);
        try t.expect(gc.held[slot_by_par[pi].?] != null);
        prev_by_par[pi] = st;
    }
    try expectNoLeaks(&gc);
}

test "replay: decode and verify graphs launch exactly the eager launches at every long-context step" {
    const k = fakeK();
    var step = long.Step{ .max_pos = 0 };
    var steps: [long_positions.len]long.Step = undefined;
    for (long_positions, &steps) |mp, *s| s.* = .{ .max_pos = mp };
    const cases = [_]struct { rows: u32, ixm: u32, foreign: bool }{
        .{ .rows = 1, .ixm = 64, .foreign = false },
        .{ .rows = 1, .ixm = 1, .foreign = true },
        .{ .rows = 2, .ixm = 64, .foreign = false },
        .{ .rows = 5, .ixm = 4, .foreign = true },
        .{ .rows = 16, .ixm = 3, .foreign = false },
        .{ .rows = 16, .ixm = 16, .foreign = true },
    };
    for (cases) |c| {
        Fake.install();
        Fake.foreign = c.foreign;
        const p = Pass{ .k = &k, .step = &step, .rows = c.rows, .ix_rows_max = c.ixm };
        const kind: @FieldType(fg.GraphKey, "kind") = if (c.rows == 1) .decode_r1 else .verify_single;
        try replayCase(p, &step, .{ .kind = kind, .p1 = @intCast(c.rows), .long_ctx = true }, &steps);
    }
}

test "replay: fused MTP + verify graphs follow the target and MTP positions" {
    const k = fakeK();
    var step = long.Step{ .max_pos = 0 };
    const cases = [_]struct { sync: u32, depth: u32, mtp_ix: bool }{
        .{ .sync = 3, .depth = 4, .mtp_ix = true },
        .{ .sync = 0, .depth = 3, .mtp_ix = true },
        .{ .sync = 6, .depth = 6, .mtp_ix = true },
        .{ .sync = 2, .depth = 3, .mtp_ix = false },
    };
    for (cases) |c| {
        Fake.install();
        const p = Pass{ .k = &k, .step = &step, .rows = c.depth + 1, .ix_rows_max = 4, .sync_rows = c.sync, .depth = c.depth, .mtp_ix = c.mtp_ix };
        var steps: [long_positions.len]long.Step = undefined;
        for (long_positions, &steps, 0..) |mp, *s, i| s.* = .{ .max_pos = mp + 8, .mtp_pos = mp + @as(u32, @intCast(i % 3)) };
        const g = long.Gate{ .enabled = true, .long_off = false, .topk = topk };
        for (steps) |s| try t.expectEqual(long.Route.long, long.fusedRoute(g, s.max_pos, p.rows, c.sync, c.depth, s.mtp_pos));
        try replayCase(p, &step, .{ .kind = .fused_mtp, .p1 = @intCast(c.sync), .p2 = @intCast(c.depth), .long_ctx = true }, &steps);
    }
}

test "replay: long-context draft_chain, mtp_top4, and multi-segment verify graphs match eager" {
    const k = fakeK();
    var step = long.Step{ .max_pos = 0 };
    // 1. Standalone linear MTP draft chain past dsa_topk.
    {
        Fake.install();
        const p = Pass{ .k = &k, .step = &step, .layers = &.{}, .rows = 0, .ix_rows_max = 4, .sync_rows = 3, .depth = 4, .mtp_ix = true };
        var steps: [long_positions.len]long.Step = undefined;
        for (long_positions, &steps) |mp, *s| s.* = .{ .max_pos = mp + 2, .mtp_pos = mp };
        try replayCase(p, &step, .{ .kind = .draft_chain, .p1 = 3, .p2 = 4, .long_ctx = true }, &steps);
    }
    // 2. Single MTP top-4 draft step past dsa_topk.
    {
        Fake.install();
        const mtp_layer = [_]fx.Layer{.ix};
        const p = Pass{ .k = &k, .step = &step, .layers = &mtp_layer, .rows = 4, .ix_rows_max = 4 };
        var steps: [long_positions.len]long.Step = undefined;
        for (long_positions, &steps) |mp, *s| s.* = .{ .max_pos = mp };
        try replayCase(p, &step, .{ .kind = .mtp_top4, .p1 = 4, .p2 = 1, .long_ctx = true }, &steps);
    }
    // 3. Multi-segment verify keys distinguish nseg = 1, 2, 4 in the same GraphCache.
    {
        Fake.install();
        var gc = fg.GraphCache{ .gpa = t.allocator };
        const p = Pass{ .k = &k, .step = &step, .rows = 4 };
        const st = long.Step{ .max_pos = 4095 };
        for ([_]u8{ 1, 2, 4 }) |nseg| {
            const want = try eagerAt(p, &step, st);
            const got = try cachedAt(&gc, .{ .kind = .verify_single, .p1 = 4, .nseg = nseg, .long_ctx = true }, p, &step, st);
            try t.expect(same(want, got));
        }
        try t.expectEqual(@as(usize, 3), gc.len);
        try expectNoLeaks(&gc);
    }
}

test "planted controls: a wrong captured grid, a wrong plan, a stale step and a corrupt node are all caught" {
    const k = fakeK();
    var step = long.Step{ .max_pos = 0 };
    const key = fg.GraphKey{ .kind = .verify_single, .p1 = 4, .long_ctx = true };
    const st = long.Step{ .max_pos = 9000 };

    // A capture whose indexer grid is not eager's (layer 3 at active_len + 4): refused, eager from then on.
    Fake.install();
    var gc = fg.GraphCache{ .gpa = t.allocator };
    const planted = Pass{ .k = &k, .step = &step, .rows = 4, .plant = 3 };
    const want = try eagerAt(planted, &step, st);
    const got = try cachedAt(&gc, key, planted, &step, st);
    try t.expect(same(want, got));
    try t.expect(gc.long_off);
    try t.expectEqual(@as(usize, 0), gc.len);
    try t.expectEqual(@as(usize, 0), Fake.execs_made);
    try t.expectEqual(long.Route.eager, long.verifyRoute(.{ .enabled = gc.enabled, .long_off = gc.long_off, .topk = topk }, st.max_pos, 1, 4, false));
    try expectNoLeaks(&gc);

    // A plan that chunks rows differently from the eager pass: refused.
    Fake.install();
    gc = .{ .gpa = t.allocator };
    const good = Pass{ .k = &k, .step = &step, .rows = 4, .ix_rows_max = 2 };
    var off_plan = good;
    off_plan.ix_rows_max = 3;
    var plan_buf: [long.max_nodes]long.Launch = undefined;
    var h: long.Held = .{};
    step = st;
    try cuda.graph.beginCapture(stream(), .thread_local);
    try good.run();
    var g = try cuda.graph.endCapture(stream());
    try t.expectError(error.LongGraphMismatch, long.index(t.allocator, g, k.dsa_ix_scores, long.plan(&plan_buf, off_plan.shape()).?, st, &h));
    try t.expectError(error.LongGraphMismatch, long.index(t.allocator, g, k.dsa_ix_scores, long.plan(&plan_buf, good.shape()).?, .{ .max_pos = st.max_pos + 4 }, &h));
    try long.index(t.allocator, g, k.dsa_ix_scores, long.plan(&plan_buf, good.shape()).?, st, &h);
    g.deinit();

    // A replay is compared with eager at its own step: a stale or shifted step does not pass.
    _ = try cachedAt(&gc, key, good, &step, st);
    const at_st = try cachedAt(&gc, key, good, &step, st);
    @memcpy(Fake.dev[1024..][0..at_st.len], at_st);
    const replayed = Fake.dev[1024..][0..at_st.len];
    try t.expect(same(try eagerAt(good, &step, st), replayed));
    try t.expect(!same(try eagerAt(good, &step, .{ .max_pos = st.max_pos + 4 }), replayed));
    try t.expect(!same(try eagerAt(good, &step, .{ .max_pos = st.max_pos - 4 }), replayed));

    // A node whose executable grid went wrong behind the cache is caught by the comparison at once.
    const x = &Fake.execs[0];
    for (x.l[0..x.n]) |*l| if (@intFromPtr(l.func) == h_scores) {
        l.grid[0] += 1;
        break;
    };
    const bad = try cachedAt(&gc, key, good, &step, st);
    @memcpy(Fake.dev[1024..][0..bad.len], bad);
    try t.expect(!same(try eagerAt(good, &step, st), Fake.dev[1024..][0..bad.len]));
    try expectNoLeaks(&gc);
}

test "fallbacks: off, full, oversized and refused graphs run eagerly and leak nothing" {
    const k = fakeK();
    var step = long.Step{ .max_pos = 0 };
    const st = long.Step{ .max_pos = 40000 };
    const p = Pass{ .k = &k, .step = &step, .layers = &wide_layers, .rows = 16, .ix_rows_max = 1 };

    // More indexer launches than a held graph carries (16 rows, one at a time, 9 layers): eager, no capture.
    Fake.install();
    var gc = fg.GraphCache{ .gpa = t.allocator };
    const key = fg.GraphKey{ .kind = .verify_single, .p1 = 16, .long_ctx = true };
    try t.expect(same(try eagerAt(p, &step, st), try cachedAt(&gc, key, p, &step, st)));
    try t.expectEqual(@as(usize, 0), Fake.graphs_made);
    try expectNoLeaks(&gc);

    // The driver refuses to instantiate: graphs off, the step eager, the held table freed.
    Fake.install();
    Fake.instantiate_result = 800;
    gc = .{ .gpa = t.allocator };
    const q = Pass{ .k = &k, .step = &step, .rows = 1 };
    const key1 = fg.GraphKey{ .kind = .decode_r1, .p1 = 1, .long_ctx = true };
    try t.expect(same(try eagerAt(q, &step, st), try cachedAt(&gc, key1, q, &step, st)));
    try t.expect(!gc.enabled);
    try t.expectEqual(long.Route.eager, long.decodeRoute(.{ .enabled = gc.enabled, .long_off = gc.long_off, .topk = topk }, st.max_pos, 1, 1, true));
    try expectNoLeaks(&gc);

    // A full cache takes no new graph: eager, nothing captured.
    Fake.install();
    gc = .{ .gpa = t.allocator };
    gc.len = gc.keys.len;
    for (&gc.keys) |*kk| kk.* = .{ .kind = .mtp_top4 };
    try t.expect(same(try eagerAt(q, &step, st), try cachedAt(&gc, key1, q, &step, st)));
    try t.expectEqual(@as(usize, 0), Fake.graphs_made);
    gc.len = 0;
    try expectNoLeaks(&gc);
}

test "deinit releases every long-context executable and node table" {
    const k = fakeK();
    var step = long.Step{ .max_pos = 0 };
    Fake.install();
    var gc = fg.GraphCache{ .gpa = t.allocator };
    for ([_]u32{ 1, 2, 3, 4 }) |rows| {
        const p = Pass{ .k = &k, .step = &step, .rows = rows };
        const kind: @FieldType(fg.GraphKey, "kind") = if (rows == 1) .decode_r1 else .verify_single;
        _ = try cachedAt(&gc, .{ .kind = kind, .p1 = @intCast(rows), .long_ctx = true }, p, &step, .{ .max_pos = 70000 });
    }
    try t.expectEqual(@as(usize, 4), gc.len);
    try t.expectEqual(@as(usize, 4), Fake.execs_made);
    try t.expectEqual(@as(usize, 0), Fake.graphs_destroyed);
    try expectNoLeaks(&gc);
    try t.expectEqualStrings("egegegeg", Fake.destroyed[0..Fake.destroyed_len]);
    for (gc.held) |h| try t.expect(h == null);
}

test "the graph cache's decode, verify, fused, draft_chain and mtp_top4 entry points analyze" {
    _ = &fg.GraphCache.runTargetDecode1;
    _ = &fg.GraphCache.runVerifySingle;
    _ = &fg.GraphCache.runFusedMtpVerifyEx;
    _ = &fg.GraphCache.runDraftChain;
    _ = &fg.GraphCache.runMtpTop4;
}

const decode_key = fg.GraphKey{ .kind = .decode_r1, .p1 = 1, .long_ctx = true };

test "lifetime: capture at max_pos 4095 (grid.x 1024), replay at 4096 (grid.x 1025) sets live source nodes" {
    const k = fakeK();
    var step = long.Step{ .max_pos = 0 };
    Fake.install();
    var gc = fg.GraphCache{ .gpa = t.allocator };
    const p = Pass{ .k = &k, .step = &step, .rows = 1 };
    var buf: [512]Launch = undefined;
    const want = try eagerAt(p, &step, .{ .max_pos = 4095 });
    const got = try cachedAt(&gc, decode_key, p, &step, .{ .max_pos = 4095 });
    try t.expect(same(want, got));
    for (scoresOf(got, &buf)) |l| try t.expectEqual(@as(c_uint, 1024), l.grid[0]);
    // The source graph is held with its executable and node table, not destroyed on return.
    const h = gc.held[0].?;
    try t.expectEqual(@as(usize, 8), h.n);
    try t.expectEqual(@as(usize, 1), Fake.graphs_made);
    try t.expectEqual(@as(usize, 0), Fake.graphs_destroyed);
    try t.expect(Fake.graphLive(h.graph.?));
    try t.expectEqual(gc.execs[0].handle, h.exec.?.handle);

    const want2 = try eagerAt(p, &step, .{ .max_pos = 4096 });
    const sets0 = Fake.sets;
    const graph0 = Fake.graph_launches;
    const eager0 = Fake.eager_launches;
    const got2 = try cachedAt(&gc, decode_key, p, &step, .{ .max_pos = 4096 });
    try t.expect(same(want2, got2));
    const sc = scoresOf(got2, &buf);
    try t.expectEqual(@as(usize, 8), sc.len);
    for (sc) |l| try t.expectEqual(@as(c_uint, 1025), l.grid[0]);
    try t.expectEqual(sets0 + 8, Fake.sets);
    try t.expectEqual(graph0 + 1, Fake.graph_launches);
    try t.expectEqual(eager0, Fake.eager_launches);
    try t.expect(!gc.long_off);
    try t.expectEqual(@as(usize, 0), Fake.stale_uses);

    // deinit: the executable, then its source graph, each exactly once
    try expectNoLeaks(&gc);
    try t.expectEqualStrings("eg", Fake.destroyed[0..Fake.destroyed_len]);
}

test "lifetime: the recording driver refuses a destroyed graph's nodes and a second destroy" {
    const k = fakeK();
    var step = long.Step{ .max_pos = 4095 };
    Fake.install();
    const p = Pass{ .k = &k, .step = &step, .rows = 1 };
    try cuda.graph.beginCapture(stream(), .thread_local);
    try p.run();
    var g = try cuda.graph.endCapture(stream());
    var exec = try g.instantiate();
    var nodes: [64]cuda.graph.Node = undefined;
    const ns = try g.nodes(&nodes);
    var kp: abi.KernelNodeParams = undefined;
    try t.expectEqual(abi.success, Fake.drv.api.cuGraphKernelNodeGetParams_v2(ns[0], &kp));
    // the order the first patch used: the source graph destroyed while its node handles are still held
    g.deinit();
    try t.expect(!Fake.graphLive(g));
    try t.expectEqual(@as(abi.Result, 400), Fake.drv.api.cuGraphExecKernelNodeSetParams_v2(exec.handle, ns[0], &kp));
    try t.expectEqual(@as(abi.Result, 400), Fake.drv.api.cuGraphKernelNodeGetParams_v2(ns[0], &kp));
    try t.expectEqual(@as(usize, 2), Fake.stale_uses);
    // an executable still launches without its source graph, as on a device
    try exec.launchOn(stream());
    try t.expectEqual(@as(abi.Result, 400), Fake.drv.api.cuGraphDestroy(g.handle));
    exec.deinit();
    try t.expectEqual(@as(abi.Result, 400), Fake.drv.api.cuGraphExecDestroy(exec.handle));
    try t.expectEqual(@as(usize, 2), Fake.double_destroys);
}

test "lifetime: a failed indexer update latches long_off, runs that step eagerly and leaks nothing" {
    const k = fakeK();
    var step = long.Step{ .max_pos = 0 };
    Fake.install();
    var gc = fg.GraphCache{ .gpa = t.allocator };
    const p = Pass{ .k = &k, .step = &step, .rows = 1 };
    _ = try cachedAt(&gc, decode_key, p, &step, .{ .max_pos = 4095 });
    // a refused update that `check` returns without an error log (any other code is handled the same way)
    Fake.set_result = abi.error_not_ready;
    const want = try eagerAt(p, &step, .{ .max_pos = 4096 });
    const graph0 = Fake.graph_launches;
    const eager0 = Fake.eager_launches;
    const got = try cachedAt(&gc, decode_key, p, &step, .{ .max_pos = 4096 });
    try t.expect(same(want, got));
    try t.expectEqual(graph0, Fake.graph_launches);
    try t.expectEqual(eager0 + want.len, Fake.eager_launches);
    try t.expect(gc.long_off);
    try t.expectEqual(long.Route.eager, long.decodeRoute(.{ .enabled = gc.enabled, .long_off = gc.long_off, .topk = topk }, 4096, 1, 1, true));
    try t.expectEqual(@as(usize, 1), gc.len);
    try expectNoLeaks(&gc);
    try t.expectEqualStrings("eg", Fake.destroyed[0..Fake.destroyed_len]);
}

test "lifetime: every partial capture frees the held table and destroys what it made" {
    const k = fakeK();
    var step = long.Step{ .max_pos = 0 };
    const st = long.Step{ .max_pos = 4095 };
    const p = Pass{ .k = &k, .step = &step, .rows = 1 };
    const Case = struct { fail_index: usize = std.math.maxInt(usize), fail: bool = false, upload: abi.Result = 0, err: anyerror, graphs: usize, order: []const u8 };
    const cases = [_]Case{
        .{ .fail_index = 0, .err = error.OutOfMemory, .graphs = 0, .order = "" },
        .{ .fail_index = 1, .err = error.OutOfMemory, .graphs = 1, .order = "g" },
        .{ .fail = true, .err = error.PlantedPass, .graphs = 1, .order = "g" },
        .{ .upload = abi.error_not_ready, .err = error.NotReady, .graphs = 1, .order = "eg" },
    };
    for (cases) |c| {
        Fake.install();
        Fake.upload_result = c.upload;
        var fa = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = c.fail_index });
        var gc = fg.GraphCache{ .gpa = fa.allocator() };
        var q = p;
        q.fail = c.fail;
        try t.expectError(c.err, cachedAt(&gc, decode_key, q, &step, st));
        try t.expectEqual(@as(usize, 0), gc.len);
        try t.expectEqual(c.graphs, Fake.graphs_made);
        try expectNoLeaks(&gc);
        try t.expectEqualStrings(c.order, Fake.destroyed[0..Fake.destroyed_len]);
        try t.expectEqual(fa.allocations, fa.deallocations);
    }
}
