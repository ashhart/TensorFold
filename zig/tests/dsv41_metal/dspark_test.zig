//! The DSpark drafter on Metal: every stage within its float64 bound, rows and slots at once == alone, bit for bit.
const std = @import("std");
const pkg = @import("dsv41_metal");
const host = @import("dsv41");
const fixture = @import("fixture.zig");
const fixture_ds = @import("fixture_ds.zig");
const probe = @import("probe.zig");
const check = @import("check_dspark.zig");

const testing = std.testing;
const Ds = fixture_ds.Ds;
const Out = fixture_ds.Out;
const st = pkg.dspark_stage;
const limit = 1280;

fn copy(comptime T: type, a: std.mem.Allocator, r: probe.Ref, n: usize) ![]T {
    return a.dupe(T, @as([*]const T, @ptrCast(@alignCast(r.buf.contents() + r.off)))[0..n]);
}

fn probeOf(a: std.mem.Allocator, ds: *Ds, stage: usize, rows: usize) probe.Probe {
    const c = &ds.r.c;
    return .{ .a = a, .r = ds.r, .w = &ds.w.stages[stage], .rows = rows, .p0 = 0, .moe = .{ c.dspark_experts, c.dspark_topk } };
}

/// Main rows from `start` into `slot`, each stage's step checked after its own launch; returns the failures.
fn ingestChecked(a: std.mem.Allocator, ds: *Ds, slot: u32, start: u64, n: u32, seed: u64) !usize {
    const c = &ds.r.c;
    const buf = try ds.taps(start, n, seed);
    defer buf.deinit();
    try ds.pass.plan.writeIngest(c, slot, start, n);
    const refs = ds.pass.plan.ingestRefs();
    const cx = ds.pass.ctx(n);
    var at: [16]i32 = undefined;
    var dest: [16]i32 = undefined;
    for (0..n) |r| {
        at[r] = @intCast(start + r);
        dest[r] = @intCast(pkg.dspark_plan.ringRow(c, slot, start + r));
    }
    var bad: usize = 0;
    {
        const pass = fixture.Pass.begin(ds.r.queue);
        try st.mainRows(&cx, pass.e, &ds.w, .{ .buf = buf }, .{ .buf = ds.pass.quant });
        try pass.finish();
        var pb = probeOf(a, ds, 0, n);
        defer pb.deinit();
        try check.mainRows(&pb, ds, .{ .buf = buf });
        bad += pb.report();
    }
    for (ds.w.stages, 0..) |*w, i| {
        const hq = try copy(u16, a, ds.r.s.hq, n * c.hidden);
        defer a.free(hq);
        const pass = fixture.Pass.begin(ds.r.queue);
        try st.keys(&cx, pass.e, w, ds.r.s.hq, ds.pass.rings[i], refs.pos, refs.dest);
        try pass.finish();
        var pb = probeOf(a, ds, i, n);
        defer pb.deinit();
        try check.keysOf(&pb, ds, i, at[0..n], dest[0..n]);
        bad += pb.report();
    }
    ds.pass.runs[slot].land(start, n);
    return bad;
}

/// 1 when the named stage went red (a planted fault caught), printed either way.
fn red(pb: *const probe.Probe, name: []const u8) usize {
    for (pb.stages.items) |s| if (std.mem.eql(u8, s.name, name)) {
        std.debug.print("control {s} (layer {d}): {d} of {d} values red\n", .{ name, pb.at orelse pb.w.layer, s.bad, s.n });
        return @intFromBool(s.bad > 0);
    };
    return 0;
}

/// A launch run stage by stage, each checked after its pass, then the chain; `controls` plants three faults instead.
fn stagewise(a: std.mem.Allocator, ds: *Ds, asks: []const pkg.dspark.Ask, cx: check.Ctx, controls: bool) !usize {
    const c = &ds.r.c;
    const H = c.hidden;
    var l = try ds.pass.prepare(asks);
    const R = l.rows;
    var bad: usize = 0;
    {
        const pass = fixture.Pass.begin(ds.r.queue);
        try ds.pass.encodeEmbed(pass.e, &l);
        try pass.finish();
        var pb = probeOf(a, ds, 0, R);
        defer pb.deinit();
        try check.embed(&pb, ds, &l);
        bad += pb.report();
    }
    for (0..ds.w.stages.len) |i| {
        const s = i % 2;
        const x = try copy(u16, a, ds.pass.b.streams[s], R * 4 * H);
        defer a.free(x);
        const pre = try copy(f32, a, ds.pass.b.pres[s], R * 4);
        defer a.free(pre);
        const pass = fixture.Pass.begin(ds.r.queue);
        try ds.pass.encodeStage(pass.e, &l, i);
        try pass.finish();
        if (controls and i == 1) {
            const ring = ds.pass.rings[i].slice(u16, ds.pass.opt.slots * pkg.dspark_plan.poolRows(c) * c.head_dim);
            const row = pkg.dspark_plan.ringRow(c, asks[0].slot, asks[0].start - 1) * c.head_dim;
            for (ring[row..][0..c.head_dim]) |*v| v.* ^= 0x8000;
        }
        const sink: [*]f32 = @ptrCast(@alignCast(ds.w.stages[i].arena.contents() + ds.w.stages[i].sink.off));
        const sink0 = sink[0];
        if (controls and i == 2) sink[0] = sink0 + 4;
        var pb = probeOf(a, ds, i, R);
        defer pb.deinit();
        try check.stage(&pb, ds, &l, i, x, pre, cx);
        sink[0] = sink0;
        bad += if (controls) red(&pb, "drafter attention") else pb.report();
    }
    const last = ds.w.stages.len % 2;
    const xl = try copy(u16, a, ds.pass.b.streams[last], R * 4 * H);
    defer a.free(xl);
    const pl = try copy(f32, a, ds.pass.b.pres[last], R * 4);
    defer a.free(pl);
    {
        const pass = fixture.Pass.begin(ds.r.queue);
        try ds.pass.encodeHead(pass.e, &l);
        try pass.finish();
        var pb = probeOf(a, ds, 0, R);
        pb.at = c.layers + c.mtp_layers;
        defer pb.deinit();
        try check.head(&pb, ds, xl, pl);
        bad += pb.report();
    }
    const outs = try a.alloc(Out, asks.len);
    defer a.free(outs);
    const props = try a.alloc(pkg.dspark.Proposal, asks.len);
    defer a.free(props);
    for (outs, props) |*o, *pr| {
        o.* = try Out.init(a, c);
        pr.* = o.proposal();
    }
    defer for (outs) |o| o.deinit(a);
    try ds.pass.finish(&l, props);
    if (controls) outs[0].drafts[2] = (outs[0].drafts[2] + 1) % c.vocab;
    var pb = probeOf(a, ds, 0, R);
    defer pb.deinit();
    try check.chain(&pb, ds, &l, outs);
    bad += if (controls) red(&pb, "chain drafts") else pb.report();
    return bad;
}

fn history(a: std.mem.Allocator, ds: *Ds, seed: u64) !usize {
    var bad: usize = 0;
    // slot 0: 200 rows, more than a window (the ring wraps; the first 72 are never read)
    try ds.ingest(0, 0, 200, seed);
    // slot 1: 37 rows through the production ingest, then 3 more with every stage checked
    try ds.ingest(1, 0, 37, seed);
    bad += try ingestChecked(a, ds, 1, 37, 3, seed);
    // slot 2: a context that restarts at position 500 (rows before it are not on the device)
    try ds.ingest(2, 500, 20, seed);
    return bad;
}

test "dsv41 metal dspark: every stage of the drafter within its float64 bound (ingest of main rows, 3 slots in a launch)" {
    const a = testing.allocator;
    const ds = try Ds.init(a, testing.io, limit, 61, 3);
    defer ds.deinit();
    var bad = try history(a, ds, 5);
    const asks = [_]pkg.dspark.Ask{ Ds.ask(0, 17, 200, null), Ds.ask(1, 90, 40, null), Ds.ask(2, 33, 520, null) };
    const first = [_]u64{ 72, 0, 500 };
    const count = [_]u32{ 128, 40, 20 };
    for (asks, first, count) |k, f, n| {
        const got = ds.pass.context(k.slot, k.start);
        try testing.expectEqual(f, got.first);
        try testing.expectEqual(n, got.count);
    }
    bad += try stagewise(a, ds, &asks, .{ .first = &first, .count = &count }, false);
    try testing.expectEqual(@as(usize, 0), bad);
}

test "dsv41 metal dspark: planted faults turn their checks red (a context key, a sink, a draft)" {
    const a = testing.allocator;
    const ds = try Ds.init(a, testing.io, limit, 62, 3);
    defer ds.deinit();
    _ = try history(a, ds, 6);
    const asks = [_]pkg.dspark.Ask{Ds.ask(0, 21, 200, null)};
    const caught = try stagewise(a, ds, &asks, .{ .first = &.{72}, .count = &.{128} }, true);
    std.debug.print("{s} dsv41 metal dspark controls: {d} of 3 planted faults red\n", .{ if (caught == 3) "PASS" else "FAIL", caught });
    try testing.expectEqual(@as(usize, 3), caught);
}

test "dsv41 metal dspark: an EXL3 target's release-format drafter runs the FP8 and MXFP4 stages within their float64 bounds" {
    const a = testing.allocator;
    var c = fixture.dsparkConfig();
    c.format = .exl3;
    const ds = try Ds.initWith(a, testing.io, c, limit, 63, 3, .{ .drafter = .release_fp8 });
    defer ds.deinit();
    // the target's layers and head are trellis groups; the drafter's stages and main_proj stay the release's
    for (ds.r.layers) |*w| try testing.expect(w.x3 != null);
    try testing.expect(ds.r.top.?.head_x3 != null);
    for (ds.w.stages) |*w| try testing.expect(w.x3 == null and w.wq_a.k == c.hidden);
    try testing.expect(ds.w.main_proj_x3 == null and ds.w.head == null);
    try testing.expectEqual(@as(u32, @intCast(c.dspark_targets.len)) * c.hidden, ds.w.mainProjK());
    var bad = try history(a, ds, 7);
    const asks = [_]pkg.dspark.Ask{ Ds.ask(0, 17, 200, null), Ds.ask(1, 90, 40, null), Ds.ask(2, 33, 520, null) };
    bad += try stagewise(a, ds, &asks, .{ .first = &.{ 72, 0, 500 }, .count = &.{ 128, 40, 20 } }, false);
    try testing.expectEqual(@as(usize, 0), bad);
}

fn ringBytes(ds: *const Ds, slot: u32, stage: usize) []const u8 {
    const c = &ds.r.c;
    const row = c.head_dim * 2;
    const pool = pkg.dspark_plan.poolRows(c);
    return ds.pass.rings[stage].contents()[slot * pool * row ..][0 .. c.window * row];
}

fn proposeOne(a: std.mem.Allocator, ds: *Ds, k: pkg.dspark.Ask) !Out {
    const o = try Out.init(a, &ds.r.c);
    var p = [1]pkg.dspark.Proposal{o.proposal()};
    try ds.pass.propose(&.{k}, &p);
    return o;
}

test "dsv41 metal dspark: R rows ingested in one launch equal the same rows one at a time, R = 1..16" {
    const a = testing.allocator;
    const ds = try Ds.init(a, testing.io, limit, 63, 2);
    defer ds.deinit();
    var bad: usize = 0;
    for (1..17) |rows| {
        const at: u64 = 300 + 7 * rows;
        for ([_]u32{ 0, 1 }) |slot| {
            ds.pass.reset(slot);
            try ds.ingest(slot, at - 60, 60, 70 + rows);
        }
        // slot 0 takes the rows in one launch, slot 1 one launch a row
        try ds.ingest(0, at, rows, 70 + rows);
        for (0..rows) |i| try ds.ingest(1, at + i, 1, 70 + rows);
        var differ: usize = 0;
        for (0..ds.w.stages.len) |s| for (ringBytes(ds, 0, s), ringBytes(ds, 1, s)) |p, q| {
            differ += @intFromBool(p != q);
        };
        const p = at + rows;
        const o0 = try proposeOne(a, ds, Ds.ask(0, 11, p, null));
        defer o0.deinit(a);
        const o1 = try proposeOne(a, ds, Ds.ask(1, 11, p, null));
        defer o1.deinit(a);
        differ += o0.diff(o1);
        std.debug.print("{s} dsv41 metal dspark ingest: {d} rows a launch vs one: {d} values differ (ring bytes, then the drafts after)\n", .{ if (differ == 0) "PASS" else "FAIL", rows, differ });
        bad += differ;
    }
    try testing.expectEqual(@as(usize, 0), bad);
}

test "dsv41 metal dspark: a window ingested before its commit and cut by it leaves the rings and drafts of the kept rows" {
    const a = testing.allocator;
    const ds = try Ds.init(a, testing.io, limit, 68, 2);
    defer ds.deinit();
    var bad: usize = 0;
    for ([_]u32{ 0, 1, 2, 3 }) |kept| {
        const at: u64 = 400 + 9 * kept;
        for ([_]u32{ 0, 1 }) |slot| {
            ds.pass.reset(slot);
            try ds.ingest(slot, at - 200, 200, 90);
        }
        // slot 0: the window's five rows land first; the commit keeps the first kept + 1 (its ingest again, or none)
        try ds.ingest(0, at, 5, 91);
        if (kept % 2 == 0) try ds.ingest(0, at, kept + 1, 91);
        // slot 1: only the kept rows, ever
        try ds.ingest(1, at, kept + 1, 91);
        const p = at + kept + 1;
        const o0 = try proposeOne(a, ds, Ds.ask(0, 11, p, null));
        defer o0.deinit(a);
        const o1 = try proposeOne(a, ds, Ds.ask(1, 11, p, null));
        defer o1.deinit(a);
        var differ = o0.diff(o1);
        for (0..ds.w.stages.len) |s| for (ringBytes(ds, 0, s), ringBytes(ds, 1, s)) |x, y| {
            differ += @intFromBool(x != y);
        };
        std.debug.print("{s} dsv41 metal dspark cut window: {d} of 5 rows kept ({s}): {d} values differ (rings, drafts)\n", .{ if (differ == 0) "PASS" else "FAIL", kept + 1, if (kept % 2 == 0) "ingested again" else "the pass alone", differ });
        bad += differ;
    }
    try testing.expect(ds.pass.undo.restored > 0);
    try testing.expectEqual(@as(usize, 0), bad);
}

/// Every ring buffer's bytes for `slots` slots, stage after stage, into `out`.
fn ringsInto(ds: *const Ds, slots: usize, out: []u8) void {
    const size = slots * @as(usize, pkg.dspark_plan.poolRows(&ds.r.c)) * ds.r.c.head_dim * 2;
    for (ds.pass.rings, 0..) |ring, s| @memcpy(out[s * size ..][0..size], ring.contents()[0..size]);
}

test "dsv41 metal dspark undo: two slots save and settle a window across the ring's end, every byte as a CPU copy" {
    const mtl = @import("metal");
    const a = testing.allocator;
    const ds = try Ds.init(a, testing.io, limit, 72, 2);
    defer ds.deinit();
    const c = &ds.r.c;
    const u = &ds.pass.undo;
    const R = pkg.dspark_plan.max_rows;
    const row = @as(usize, c.head_dim) * 2;
    const size = 2 * @as(usize, pkg.dspark_plan.poolRows(c)) * row;
    const stages = ds.pass.rings.len;
    try testing.expect(stages > 1);
    const before = try a.alloc(u8, stages * size);
    defer a.free(before);
    const want = try a.alloc(u8, stages * size);
    defer a.free(want);
    const got = try a.alloc(u8, stages * size);
    defer a.free(got);
    var prng = std.Random.DefaultPrng.init(4904);
    const rnd = prng.random();
    const win: u64 = c.window;
    const n: u32 = 5;
    var bad: usize = 0;
    // slot 0's window starts window-2 .. window+2 rows into a turn of the ring; slot 1's one row later
    for (0..5) |j| for (0..n + 1) |kept| {
        const starts = [2]u64{ 3 * win - 2 + j, 3 * win - 1 + j };
        for (ds.pass.rings) |ring| rnd.bytes(ring.contents()[0..size]);
        ringsInto(ds, 2, before);
        for (u.spans) |*sp| sp.* = null;
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = ds.r.queue.commandBuffer();
            for (starts, 0..) |at, slot| u.encodeSettleAndSave(cb, @intCast(slot), at, at, n);
            cb.commit();
            cb.wait();
        }
        // the saved rows are the rows before, row for row
        for (starts, 0..) |at, slot| for (0..stages) |s| for (0..n) |r| {
            const ring_at = s * size + @as(usize, pkg.dspark_plan.ringRow(c, @intCast(slot), at + r)) * row;
            const saved_at = ((slot * stages + s) * R + r) * row;
            bad += @intFromBool(!std.mem.eql(u8, u.saved.contents()[saved_at..][0..row], before[ring_at..][0..row]));
        };
        // the ingest overwrites both windows (here from the CPU); its commit keeps the first `kept` rows of each
        for (starts, 0..) |at, slot| for (ds.pass.rings) |ring| for (0..n) |r| {
            rnd.bytes(ring.contents()[@as(usize, pkg.dspark_plan.ringRow(c, @intCast(slot), at + r)) * row ..][0..row]);
        };
        ringsInto(ds, 2, want);
        for (starts, 0..) |at, slot| for (0..stages) |s| for (kept..n) |r| {
            const ring_at = s * size + @as(usize, pkg.dspark_plan.ringRow(c, @intCast(slot), at + r)) * row;
            @memcpy(want[ring_at..][0..row], before[ring_at..][0..row]);
        };
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = ds.r.queue.commandBuffer();
            for (starts, 0..) |at, slot| _ = u.encodeSettle(cb, @intCast(slot), at + kept);
            cb.commit();
            cb.wait();
        }
        ringsInto(ds, 2, got);
        var differ: usize = 0;
        for (got, want) |x, y| differ += @intFromBool(x != y);
        if (differ > 0) std.debug.print("FAIL dsv41 metal dspark undo: start {d} into the ring, {d} of {d} rows kept: {d} bytes differ\n", .{ starts[0] % win, kept, n, differ });
        bad += differ;
    };
    try testing.expectEqual(@as(usize, 0), bad);
}

fn sampled(p: u64) host.dspark.Params {
    return .{ .seed = 0x5eed + p, .pos0 = p + 1, .top_k = 40, .sampled = true, .temperature = 0.9, .top_p = 0.95, .min_p = 0.01 };
}

/// `n` slots proposed in one pass and each alone: results and the block keys' rings bit for bit.
fn together(a: std.mem.Allocator, ds: *Ds, asks: []const pkg.dspark.Ask) !usize {
    const c = &ds.r.c;
    const n = asks.len;
    const outs = try a.alloc(Out, 2 * n);
    defer a.free(outs);
    for (outs) |*o| o.* = try Out.init(a, c);
    defer for (outs) |o| o.deinit(a);
    const props = try a.alloc(pkg.dspark.Proposal, n);
    defer a.free(props);
    for (props, outs[0..n]) |*p, o| p.* = o.proposal();
    try ds.pass.propose(asks, props);
    // the block rows of every slot after the joint pass
    const pool = pkg.dspark_plan.poolRows(c);
    const row = c.head_dim * 2;
    const blocks = try a.alloc(u8, n * ds.w.stages.len * c.dspark_block * row);
    defer a.free(blocks);
    var w: usize = 0;
    for (asks) |k| {
        for (0..ds.w.stages.len) |s| {
            const src = ds.pass.rings[s].contents()[(k.slot * pool + c.window) * row ..][0 .. c.dspark_block * row];
            @memcpy(blocks[w..][0..src.len], src);
            w += src.len;
        }
    }
    var differ: usize = 0;
    for (asks, 0..) |k, i| {
        const alone = try proposeOne(a, ds, k);
        defer alone.deinit(a);
        differ += alone.diff(outs[i]);
        var at: usize = 0;
        for (asks, 0..) |k2, j2| {
            for (0..ds.w.stages.len) |s| {
                const len = c.dspark_block * row;
                if (j2 == i) {
                    const now = ds.pass.rings[s].contents()[(k2.slot * pool + c.window) * row ..][0..len];
                    for (now, blocks[at..][0..len]) |p, q| differ += @intFromBool(p != q);
                }
                at += len;
            }
        }
    }
    return differ;
}

test "dsv41 metal dspark: 2 and 3 slots in one pass equal each alone (greedy and sampled)" {
    const a = testing.allocator;
    const ds = try Ds.init(a, testing.io, limit, 64, 3);
    defer ds.deinit();
    _ = try history(a, ds, 7);
    var bad: usize = 0;
    const greedy = [_]pkg.dspark.Ask{ Ds.ask(0, 17, 200, null), Ds.ask(1, 90, 40, null), Ds.ask(2, 33, 520, null) };
    const samp = [_]pkg.dspark.Ask{ Ds.ask(0, 17, 200, sampled(200)), Ds.ask(1, 90, 40, sampled(40)), Ds.ask(2, 33, 520, sampled(520)) };
    const cases = [_]struct { []const pkg.dspark.Ask, []const u8 }{
        .{ greedy[0..2], "2 slots greedy" }, .{ greedy[0..3], "3 slots greedy" },
        .{ samp[0..2], "2 slots sampled" },  .{ samp[1..3], "2 slots sampled (slots 1, 2)" },
        .{ samp[0..3], "3 slots sampled" },
    };
    for (cases) |cs| {
        const d = try together(a, ds, cs[0]);
        std.debug.print("{s} dsv41 metal dspark {s}: {d} values differ from each slot alone\n", .{ if (d == 0) "PASS" else "FAIL", cs[1], d });
        bad += d;
    }
    // more asks than a launch holds: two launches, still each alone
    try testing.expectError(error.DuplicateSlot, ds.pass.prepare(&.{ greedy[0], greedy[0] }));
    try testing.expectError(error.Slots, ds.pass.prepare(&.{ greedy[0], greedy[1], greedy[2], greedy[0] }));
    try testing.expectEqual(@as(usize, 0), bad);
}

test "dsv41 metal dspark: a pass of more asks than a launch holds splits into launches, each ask the same as alone" {
    const a = testing.allocator;
    const ds = try Ds.init(a, testing.io, limit, 65, 4);
    defer ds.deinit();
    for (0..4) |s| try ds.ingest(@intCast(s), 0, 30 + 11 * s, 8);
    var asks: [4]pkg.dspark.Ask = undefined;
    for (&asks, 0..) |*k, s| k.* = Ds.ask(@intCast(s), @intCast(40 + s), 30 + 11 * s, null);
    const outs = try a.alloc(Out, 8);
    defer a.free(outs);
    for (outs) |*o| o.* = try Out.init(a, &ds.r.c);
    defer for (outs) |o| o.deinit(a);
    var props: [4]pkg.dspark.Proposal = undefined;
    for (&props, outs[0..4]) |*p, o| p.* = o.proposal();
    try ds.pass.propose(&asks, &props);
    var differ: usize = 0;
    for (asks, 0..) |k, i| {
        const alone = try proposeOne(a, ds, k);
        defer alone.deinit(a);
        differ += alone.diff(outs[i]);
    }
    std.debug.print("{s} dsv41 metal dspark 4 asks (launches of {d} slots): {d} values differ from each alone\n", .{ if (differ == 0) "PASS" else "FAIL", ds.pass.group(), differ });
    try testing.expectEqual(@as(usize, 0), differ);
}

/// One launch's encodeAll in an encoder of `kind`: its logits and hf bytes (block keys rewrite the same values).
fn launchBytes(a: std.mem.Allocator, ds: *Ds, l: *const pkg.dspark.Launch, kind: @import("metal").DispatchType) ![]u8 {
    const c = &ds.r.c;
    const pool = @import("metal").objc.Pool.push();
    defer pool.pop();
    const cb = ds.r.queue.commandBuffer();
    const e = cb.compute(kind);
    try ds.pass.encodeAll(e, l);
    e.end();
    cb.commit();
    cb.wait();
    const nl = l.rows * c.vocab * 4;
    const nh = l.rows * c.hidden * 2;
    const out = try a.alloc(u8, nl + nh);
    @memcpy(out[0..nl], ds.pass.b.bytes(ds.pass.b.logits, nl));
    @memcpy(out[nl..], ds.pass.b.bytes(ds.pass.b.hf, nh));
    return out;
}

test "dsv41 metal dspark: a launch in one concurrent encoder equals it in a serial one (1 and 3 slots, 10 runs each)" {
    const a = testing.allocator;
    const ds = try Ds.init(a, testing.io, limit, 67, 3);
    defer ds.deinit();
    _ = try history(a, ds, 9);
    const asks = [_]pkg.dspark.Ask{ Ds.ask(0, 17, 200, null), Ds.ask(1, 90, 40, null), Ds.ask(2, 33, 520, null) };
    var differ: usize = 0;
    for ([_]usize{ 1, 3 }) |m| {
        const l = try ds.pass.prepare(asks[0..m]);
        const want = try launchBytes(a, ds, &l, .serial);
        defer a.free(want);
        for (0..10) |_| {
            const got = try launchBytes(a, ds, &l, .concurrent);
            defer a.free(got);
            for (want, got) |x, y| differ += @intFromBool(x != y);
        }
    }
    std.debug.print("{s} dsv41 metal dspark concurrent launch: {d} bytes differ from the serial encoder\n", .{ if (differ == 0) "PASS" else "FAIL", differ });
    try testing.expectEqual(@as(usize, 0), differ);
}

test "dsv41 metal dspark: refusals (rows past the taps, a position past the tables, a draft block with no drafter)" {
    const a = testing.allocator;
    const ds = try Ds.init(a, testing.io, limit, 66, 2);
    defer ds.deinit();
    const buf = try ds.taps(0, 4, 1);
    defer buf.deinit();
    try testing.expectError(error.NotAPrefix, ds.pass.ingest(0, 0, .{ .buf = buf, .rows = 4 }, &.{ 0, 2 }));
    try testing.expectError(error.NotAPrefix, ds.pass.ingest(0, 0, .{ .buf = buf, .rows = 4 }, &.{ 3, 4 }));
    try testing.expectError(error.Slots, ds.pass.ingest(5, 0, .{ .buf = buf, .rows = 4 }, &.{0}));
    try testing.expectError(error.PastLimit, ds.pass.prepare(&.{Ds.ask(0, 1, ds.r.tables.positions - 2, null)}));
    var c = fixture.dsparkConfig();
    try pkg.pipelines.check(&c);
    c.dspark_experts = 12;
    try testing.expectError(error.UnsupportedDspark, pkg.pipelines.check(&c));
}

test "dsv41 metal dspark: decode-ahead headroom at limit - 2 and limit matches float64" {
    const a = testing.allocator;
    const ds = try Ds.init(a, testing.io, limit, 73, 1);
    defer ds.deinit();
    try ds.ingest(0, limit - 40, 38, 74);
    const ask_near = [_]pkg.dspark.Ask{Ds.ask(0, 19, limit - 2, null)};
    const got_near = ds.pass.context(0, limit - 2);
    try testing.expectEqual(@as(u64, limit - 40), got_near.first);
    try testing.expectEqual(@as(u32, 38), got_near.count);
    try testing.expectEqual(
        @as(usize, 0),
        try stagewise(a, ds, &ask_near, .{ .first = &.{got_near.first}, .count = &.{got_near.count} }, false),
    );
    try ds.ingest(0, limit - 2, 2, 75);
    const ask_at = [_]pkg.dspark.Ask{Ds.ask(0, 23, limit, null)};
    const got_at = ds.pass.context(0, limit);
    try testing.expectEqual(@as(u64, limit - 40), got_at.first);
    try testing.expectEqual(@as(u32, 40), got_at.count);
    try testing.expectEqual(
        @as(usize, 0),
        try stagewise(a, ds, &ask_at, .{ .first = &.{got_at.first}, .count = &.{got_at.count} }, false),
    );
}

test "dsv41 metal dspark: a block of 7 with a narrow 5: the narrow pass equals a block of 5's, a wide one makes 7 drafts" {
    const a = testing.allocator;
    var c7 = fixture.dsparkConfig();
    c7.dspark_block = 7;
    const d7 = try Ds.initWith(a, testing.io, c7, limit, 69, 1, .{ .narrow = 5 });
    defer d7.deinit();
    const d5 = try Ds.initWith(a, testing.io, fixture.dsparkConfig(), limit, 69, 1, .{});
    defer d5.deinit();
    var bad: usize = 0;
    var wide_live: usize = 0;
    for (0..3) |round| {
        const at: u64 = 420 + 23 * round;
        for ([_]*Ds{ d7, d5 }) |d| {
            d.pass.reset(0);
            try d.ingest(0, at - 180, 180, 70 + round);
        }
        const ask = Ds.ask(0, @intCast(9 + round), at, if (round == 2) sampled(at) else null);
        // a narrow pass (the slot's last window verified fewer than 5 drafts)
        d7.pass.note(0, 3);
        const o7 = try Out.init(a, &c7);
        defer o7.deinit(a);
        var p7 = [1]pkg.dspark.Proposal{.{ .drafts = o7.drafts, .conf = o7.conf }};
        try d7.pass.propose(&.{ask}, &p7);
        const o5 = try proposeOne(a, d5, ask);
        defer o5.deinit(a);
        for (o7.drafts[0..5], o5.drafts) |x, y| bad += @intFromBool(x != y);
        for (o7.conf[0..5], o5.conf) |x, y| bad += @intFromBool(@as(u32, @bitCast(x)) != @as(u32, @bitCast(y)));
        for (o7.conf[5..]) |q| bad += @intFromBool(q != 0);
        // a wide pass (the last window verified 5): seven drafts, each with a confidence
        d7.pass.note(0, 6);
        try d7.pass.propose(&.{ask}, &p7);
        for (o7.conf) |q| wide_live += @intFromBool(q > 0);
    }
    std.debug.print("{s} dsv41 metal dspark narrow passes: {d} values differ from a block of 5's; {d} of 21 wide confidences set\n", .{ if (bad == 0 and wide_live == 21) "PASS" else "FAIL", bad, wide_live });
    try testing.expectEqual(@as(usize, 0), bad);
    try testing.expectEqual(@as(usize, 21), wide_live);
}
