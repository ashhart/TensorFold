//! tf-inkling2-logprobs-xpu: logprob rows and decision scores served through the lanes against the forward's logits.
const std = @import("std");
const lanes = @import("lanes");
const r = @import("inkling2_run");
const open = @import("inkling2_forward_open.zig");
const bar = @import("inkling2_forward_bar.zig");

const Row = lanes.logprob.Row;
const sampled: lanes.Sampling = .{ .seed = 37, .temperature = 0.8, .top_k = 64, .top_p = 0.95 };
/// The reference drives the forward in windows of this many rows; the lanes serve in `served_rows` (fitted).
const prompt_rows = 64;
const served_rows = 2048;
const lane_slots = 4;
const spare_slots = 2;

const B = r.backend.Backend(open.dev, open.X.Loaded);

const Rig = struct { gpa: std.mem.Allocator, o: *open.Opened, b: *B, unpadded: u32, vocab: u32 };

fn pass(name: []const u8) void {
    std.debug.print("LOGPROBS {s}: PASS\n", .{name});
}

fn fail(name: []const u8, comptime fmt: []const u8, args: anytype) error{LogprobsMismatch} {
    std.debug.print("LOGPROBS {s}: MISMATCH " ++ fmt ++ "\n", .{name} ++ args);
    return error.LogprobsMismatch;
}

fn wide(w: u16) f64 {
    return @as(f32, @bitCast(@as(u32, w) << 16));
}

/// The row written out again with a full sort (logit descending, id ascending) instead of the library's insertion.
fn indep(gpa: std.mem.Allocator, raw: []const u16, pick: u32, k: u8) !Row {
    var top: f64 = -std.math.inf(f64);
    for (raw) |w| top = @max(top, wide(w));
    var sum: f64 = 0;
    for (raw) |w| sum += @exp(wide(w) - top);
    const lse: f32 = @floatCast(top + @log(sum));
    const ids = try gpa.alloc(u32, raw.len);
    defer gpa.free(ids);
    for (ids, 0..) |*x, i| x.* = @intCast(i);
    std.mem.sort(u32, ids, raw, struct {
        fn less(rw: []const u16, a: u32, b: u32) bool {
            const x = wide(rw[a]);
            const y = wide(rw[b]);
            return x > y or (x == y and a < b);
        }
    }.less);
    var out: Row = .{ .token = pick, .logprob = @as(f32, @floatCast(wide(raw[pick]))) - lse, .count = @min(k, lanes.logprob.max_top) };
    for (0..out.count) |i| {
        out.ids[i] = ids[i];
        out.logprobs[i] = @as(f32, @floatCast(wide(raw[ids[i]]))) - lse;
    }
    return out;
}

fn sameRow(name: []const u8, at: usize, want: Row, got: Row) !void {
    const lp_ok = @as(u32, @bitCast(want.logprob)) == @as(u32, @bitCast(got.logprob)) or (std.math.isNan(want.logprob) and std.math.isNan(got.logprob));
    if (want.token != got.token or !lp_ok or want.count != got.count) return fail(name, "row {d}: token {d}/{d} logprob {e}/{e} count {d}/{d}", .{ at, want.token, got.token, want.logprob, got.logprob, want.count, got.count });
    for (0..want.count) |i| {
        if (want.ids[i] != got.ids[i] or @as(u32, @bitCast(want.logprobs[i])) != @as(u32, @bitCast(got.logprobs[i])))
            return fail(name, "row {d} best {d}: id {d}/{d} logprob {e}/{e}", .{ at, i, want.ids[i], got.ids[i], want.logprobs[i], got.logprobs[i] });
    }
}

const Direct = struct {
    rows: []Row,
    tops: []u32, // the forward's own argmax of each row
};

/// The forward driven directly over `prompt` then `tokens` (fed one a step), each row read back raw.
fn direct(rg: *const Rig, prompt: []const u32, tokens: []const u32, k: u8) !Direct {
    const o = rg.o;
    const gpa = rg.gpa;
    const slot = (try o.pool.acquire()) orelse return error.NoFreeSlot;
    defer o.pool.release(slot);
    const raw = try gpa.alloc(u16, rg.unpadded);
    defer gpa.free(raw);
    const rows = try gpa.alloc(Row, tokens.len);
    errdefer gpa.free(rows);
    const tops = try gpa.alloc(u32, tokens.len);
    errdefer gpa.free(tops);
    var at: usize = 0;
    while (at < prompt.len) {
        const end = @min(prompt.len, at + prompt_rows);
        const head: r.forward.Head = if (end == prompt.len) .{ .head0 = @intCast(end - at - 1), .heads = 1 } else .{};
        try open.F.run(&o.kern, o.stream, o.loaded, &o.view.state, &o.x, o.experts(), &.{.{ .slot = slot, .p0 = @intCast(at), .tokens = prompt[at..end] }}, head);
        at = end;
    }
    for (tokens, 0..) |t, i| {
        if (i > 0) try open.F.run(&o.kern, o.stream, o.loaded, &o.view.state, &o.x, o.experts(), &.{.{ .slot = slot, .p0 = @intCast(prompt.len + i - 1), .tokens = tokens[i - 1 .. i] }}, .{ .heads = 1 });
        var id: i32 = 0;
        try o.stream.synchronize();
        try o.stream.copy(&id, o.x.top_id, 4);
        try o.stream.copy(raw.ptr, o.x.logits, 2 * raw.len);
        try o.stream.synchronize();
        tops[i] = @intCast(id);
        rows[i] = try indep(gpa, raw, t, k);
    }
    return .{ .rows = rows, .tops = tops };
}

fn config(rg: *const Rig) !lanes.Config {
    var cfg = try lanes.Config.init(rg.gpa, rg.b.facts(), served_rows, r.backend.window_rows);
    cfg.timed = false;
    return cfg;
}

const Served = struct { tokens: []u32, rows: []Row };

fn freeServed(rg: *const Rig, s: Served) void {
    rg.gpa.free(s.tokens);
    rg.gpa.free(s.rows);
}

fn serve(rg: *const Rig, prompt: []const u32, n: u32, sampling: ?lanes.Sampling, k: ?u8) !Served {
    return serveWith(rg, prompt, n, sampling, k, null);
}

fn serveWith(rg: *const Rig, prompt: []const u32, n: u32, sampling: ?lanes.Sampling, k: ?u8, proposer: ?lanes.proposer.Proposer) !Served {
    var s = try lanes.Stream.init(rg.gpa, .{ .id = "logprobs", .prompt = prompt, .max_new = n, .sampling = sampling, .drafts = proposer != null, .logprobs = k });
    defer s.deinit(rg.gpa);
    if (proposer) |q| s.proposer = q;
    var cfg = try config(rg);
    defer cfg.deinit(rg.gpa);
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(rg.gpa, &cfg, rg.b.backend(), clock.clock());
    defer e.deinit();
    try e.addStream(&s);
    while (!s.finished) try e.step();
    if (s.reason != .length) return error.ServingDidNotFinish;
    return .{ .tokens = try rg.gpa.dupe(u32, s.emitted()), .rows = try rg.gpa.dupe(Row, s.rows.items) };
}

/// Rows served are the rows over the forward's own logits, and the best id is its argmax.
fn rowsAreTheForwards(rg: *const Rig, name: []const u8, prompt: []const u32, sampling: ?lanes.Sampling, k: u8) !void {
    const got = try serve(rg, prompt, 12, sampling, k);
    defer freeServed(rg, got);
    if (got.rows.len != got.tokens.len) return fail(name, "{d} rows for {d} tokens", .{ got.rows.len, got.tokens.len });
    const want = try direct(rg, prompt, got.tokens, k);
    defer rg.gpa.free(want.rows);
    defer rg.gpa.free(want.tops);
    for (want.rows, got.rows, want.tops, 0..) |w, g, top, i| {
        try sameRow(name, i, w, g);
        if (w.count > 0 and w.ids[0] != top) return fail(name, "row {d}: best id {d} where the forward's argmax is {d}", .{ i, w.ids[0], top });
    }
    pass(name);
}

/// The same tokens with logprobs on and off (greedy and seeded).
fn tokensUnchanged(rg: *const Rig, prompt: []const u32) !void {
    for ([_]?lanes.Sampling{ null, sampled }) |sp| {
        const off = try serve(rg, prompt, 12, sp, null);
        defer freeServed(rg, off);
        const on = try serve(rg, prompt, 12, sp, 5);
        defer freeServed(rg, on);
        if (!std.mem.eql(u32, off.tokens, on.tokens)) return fail("tokens with and without logprobs", "{any} / {any}", .{ off.tokens, on.tokens });
        const zero = try serve(rg, prompt, 12, sp, 0);
        defer freeServed(rg, zero);
        if (!std.mem.eql(u32, off.tokens, zero.tokens)) return fail("tokens with and without logprobs", "k=0 {any} / {any}", .{ off.tokens, zero.tokens });
    }
    pass("tokens identical with logprobs on (k 5 and 0) and off, greedy and seeded");
}

/// Four streams with logprobs in one engine: each one's tokens and rows are its solo run's.
fn concurrent(rg: *const Rig, ids: []const u32) !void {
    const cuts = [lane_slots][2]usize{ .{ 0, 257 }, .{ 17, @min(ids.len, 1042) }, .{ 300, @min(ids.len, 900) }, .{ 5, 70 } };
    const ks = [lane_slots]u8{ 3, 20, 0, 7 };
    var solo: [lane_slots]Served = undefined;
    var made: usize = 0;
    defer for (solo[0..made]) |x| freeServed(rg, x);
    for (cuts, 0..) |c, i| {
        solo[i] = try serve(rg, ids[c[0]..c[1]], 10, if (i % 2 == 0) null else sampled, ks[i]);
        made += 1;
    }
    var streams: [lane_slots]lanes.Stream = undefined;
    var opened: usize = 0;
    defer for (streams[0..opened]) |*x| x.deinit(rg.gpa);
    for (cuts, 0..) |c, i| {
        streams[i] = try lanes.Stream.init(rg.gpa, .{ .id = "concurrent", .prompt = ids[c[0]..c[1]], .max_new = 10, .sampling = if (i % 2 == 0) null else sampled, .drafts = false, .logprobs = ks[i] });
        opened += 1;
    }
    var cfg = try config(rg);
    defer cfg.deinit(rg.gpa);
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(rg.gpa, &cfg, rg.b.backend(), clock.clock());
    defer e.deinit();
    for (&streams) |*x| try e.addStream(x);
    var live = true;
    while (live) {
        try e.step();
        live = false;
        for (&streams) |*x| live = live or !x.finished;
    }
    for (&streams, solo, 0..) |*x, want, i| {
        if (x.reason != .length) return error.ServingDidNotFinish;
        if (!std.mem.eql(u32, want.tokens, x.emitted())) return fail("concurrent = solo with logprobs", "stream {d} tokens", .{i});
        if (want.rows.len != x.rows.items.len) return fail("concurrent = solo with logprobs", "stream {d} rows", .{i});
        for (want.rows, x.rows.items, 0..) |w, g, j| try sameRow("concurrent = solo with logprobs", j, w, g);
    }
    pass("concurrent = solo with logprobs (k 3, 20, 0, 7; two greedy, two seeded)");
}

/// A decision's label logits and logsumexp through the score hook equal a direct scoring of the forward.
fn decisions(rg: *const Rig, ids: []const u32, name: []const u8, between: ?*lanes.Stream) !void {
    const o = rg.o;
    const gpa = rg.gpa;
    const labels = [_]u32{ 0, 1, 7, 100, 5000, rg.unpadded - 1, 261 };
    var got: [labels.len]f64 = undefined;
    const bk = rg.b.backend();
    const lse = try bk.vtable.score.?(bk.ptr, ids, &labels, &got, true);
    // direct: the prompt in 64-row windows, then the last row
    const raw = try gpa.alloc(u16, rg.unpadded);
    defer gpa.free(raw);
    const slot = (try o.pool.acquire()) orelse return error.NoFreeSlot;
    defer o.pool.release(slot);
    var at: usize = 0;
    while (at < ids.len) {
        const end = @min(ids.len, at + prompt_rows);
        const head: r.forward.Head = if (end == ids.len) .{ .head0 = @intCast(end - at - 1), .heads = 1 } else .{};
        try open.F.run(&o.kern, o.stream, o.loaded, &o.view.state, &o.x, o.experts(), &.{.{ .slot = slot, .p0 = @intCast(at), .tokens = ids[at..end] }}, head);
        at = end;
    }
    try o.stream.synchronize();
    try o.stream.copy(raw.ptr, o.x.logits, 2 * raw.len);
    try o.stream.synchronize();
    var top: f64 = -std.math.inf(f64);
    for (raw) |w| top = @max(top, wide(w));
    var sum: f64 = 0;
    for (raw) |w| sum += @exp(wide(w) - top);
    const want_lse = top + @log(sum);
    if (@as(u64, @bitCast(lse)) != @as(u64, @bitCast(want_lse))) return fail(name, "logsumexp {e} / {e}", .{ lse, want_lse });
    for (labels, got) |l, g| {
        if (@as(u64, @bitCast(g)) != @as(u64, @bitCast(wide(raw[l])))) return fail(name, "label {d}: {e} / {e}", .{ l, g, wide(raw[l]) });
    }
    const without = try bk.vtable.score.?(bk.ptr, ids, &labels, &got, false);
    if (without != 0) return fail(name, "mass off gave {e}", .{without});
    _ = between;
    pass(name);
}

/// A score asked between two rounds of a live stream answers as an idle one and leaves the stream as it was.
fn decidedWhileServing(rg: *const Rig, ids: []const u32) !void {
    const prompt = ids[0..200];
    const solo = try serve(rg, prompt, 10, null, 3);
    defer freeServed(rg, solo);
    var s = try lanes.Stream.init(rg.gpa, .{ .id = "decided", .prompt = prompt, .max_new = 10, .drafts = false, .logprobs = 3 });
    defer s.deinit(rg.gpa);
    var cfg = try config(rg);
    defer cfg.deinit(rg.gpa);
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(rg.gpa, &cfg, rg.b.backend(), clock.clock());
    defer e.deinit();
    try e.addStream(&s);
    var asked = false;
    while (!s.finished) {
        try e.step();
        if (!asked and s.emitted().len >= 3) {
            try decisions(rg, ids[100..400], "decision between two rounds of a live stream = direct scoring", &s);
            asked = true;
        }
    }
    if (!asked) return error.ScoreNeverAsked;
    if (!std.mem.eql(u32, solo.tokens, s.emitted())) return fail("score between rounds", "the stream's tokens changed", .{});
    for (solo.rows, s.rows.items, 0..) |w, g, j| try sameRow("score between rounds", j, w, g);
    pass("a score between rounds leaves the stream's tokens and rows as its solo run's");
}

/// Priced copies that alternate whole matches, a first-row rejection and a prefix match.
const Copier = struct {
    prompt_len: usize,
    plain: []const u32,
    out: [4]u32 = undefined,
    calls: usize = 0,

    fn propose(ptr: *anyopaque, context: []const u32, most: i64) anyerror![]const u32 {
        const c: *@This() = @ptrCast(@alignCast(ptr));
        const n = context.len - c.prompt_len;
        if (n >= c.plain.len or most < 2) return &.{};
        const count = @min(c.out.len, @min(c.plain.len - n, @as(usize, @intCast(most))));
        for (c.out[0..count], 0..) |*token, i| token.* = c.plain[n + i];
        const mode = c.calls % 3;
        if (mode == 1 and count >= 2) c.out[0] = if (c.out[0] == 0) 1 else 0;
        if (mode == 2 and count >= 2) c.out[1] = if (c.out[1] == 0) 1 else 0;
        c.calls += 1;
        return c.out[0..count];
    }

    fn proposer(c: *Copier) lanes.proposer.Proposer {
        return .{ .ptr = c, .vtable = &.{ .propose = propose, .last_match = struct {
            fn f(_: *anyopaque) i64 {
                return 1;
            }
        }.f, .priced = true } };
    }
};

/// Copied drafts verify in windows of several rows: the tokens and the rows are the plain run's.
fn copied(rg: *const Rig, prompt: []const u32, sampling: ?lanes.Sampling, name: []const u8) !void {
    const plain = try serve(rg, prompt, 12, sampling, 5);
    defer freeServed(rg, plain);
    var copier: Copier = .{ .prompt_len = prompt.len, .plain = plain.tokens };
    const got = try serveWith(rg, prompt, 12, sampling, 5, copier.proposer());
    defer freeServed(rg, got);
    if (!std.mem.eql(u32, plain.tokens, got.tokens)) return fail(name, "tokens {any} / {any}", .{ plain.tokens, got.tokens });
    if (plain.rows.len != got.rows.len) return fail(name, "{d} rows / {d}", .{ plain.rows.len, got.rows.len });
    for (plain.rows, got.rows, 0..) |w, g, i| try sameRow(name, i, w, g);
    if (copier.calls == 0) return error.CopyCaseMissing;
    pass(name);
}

/// A grammar that allows a quarter of the ids, a different quarter each step and phase.
const Cycle = struct {
    phase: u32,
    at: u32 = 0,

    fn ok(phase: u32, step: u32, id: usize) bool {
        return (id + phase + 3 * step) % 4 == 0;
    }

    fn cast(ptr: *anyopaque) *Cycle {
        return @ptrCast(@alignCast(ptr));
    }

    fn accept(ptr: *anyopaque, token: u32) anyerror!bool {
        const c = cast(ptr);
        if (!ok(c.phase, c.at, token)) return false;
        c.at += 1;
        return true;
    }

    fn rollback(ptr: *anyopaque, n: usize) anyerror!void {
        cast(ptr).at -= @intCast(n);
    }

    fn terminated(_: *anyopaque) bool {
        return false;
    }

    fn fill(ptr: *anyopaque, words: []u32) anyerror!void {
        const c = cast(ptr);
        @memset(words, 0);
        for (0..words.len * 32) |id| if (ok(c.phase, c.at, id)) {
            words[id / 32] |= @as(u32, 1) << @intCast(id % 32);
        };
    }

    fn drafts(_: *anyopaque, _: []u32) anyerror!usize {
        return 0;
    }

    fn free(ptr: *anyopaque) void {
        std.heap.page_allocator.destroy(cast(ptr));
    }

    fn make(rg: *const Rig, phase: u32) !*lanes.grammar.Constraint {
        const c = try std.heap.page_allocator.create(Cycle);
        c.* = .{ .phase = phase };
        const g = try rg.gpa.create(lanes.grammar.Constraint);
        g.* = lanes.grammar.Constraint.init(.{ .ptr = c, .vtable = &.{ .accept = accept, .rollback = rollback, .terminated = terminated, .fill = fill, .drafts = drafts, .free = free } }, (rg.vocab + 31) / 32, null);
        return g;
    }
};

fn serveGrammar(rg: *const Rig, prompt: []const u32, n: u32, sampling: ?lanes.Sampling, k: ?u8, phase: u32) !Served {
    const g = try Cycle.make(rg, phase);
    defer g.deinit(rg.gpa);
    var s = try lanes.Stream.init(rg.gpa, .{ .id = "grammar", .prompt = prompt, .max_new = n, .sampling = sampling, .drafts = false, .logprobs = k, .grammar = g });
    defer s.deinit(rg.gpa);
    var cfg = try config(rg);
    defer cfg.deinit(rg.gpa);
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(rg.gpa, &cfg, rg.b.backend(), clock.clock());
    defer e.deinit();
    try e.addStream(&s);
    while (!s.finished) try e.step();
    if (s.reason != .length) return error.ServingDidNotFinish;
    return .{ .tokens = try rg.gpa.dupe(u32, s.emitted()), .rows = try rg.gpa.dupe(Row, s.rows.items) };
}

/// The constraint applied over the forward's rows step by step: the largest allowed logit, the lower id on a tie.
fn constrainedDirect(rg: *const Rig, prompt: []const u32, n: usize, phase: u32, out: []u32) !void {
    const o = rg.o;
    const slot = (try o.pool.acquire()) orelse return error.NoFreeSlot;
    defer o.pool.release(slot);
    const raw = try rg.gpa.alloc(u16, rg.unpadded);
    defer rg.gpa.free(raw);
    var at: usize = 0;
    while (at < prompt.len) {
        const end = @min(prompt.len, at + prompt_rows);
        const head: r.forward.Head = if (end == prompt.len) .{ .head0 = @intCast(end - at - 1), .heads = 1 } else .{};
        try open.F.run(&o.kern, o.stream, o.loaded, &o.view.state, &o.x, o.experts(), &.{.{ .slot = slot, .p0 = @intCast(at), .tokens = prompt[at..end] }}, head);
        at = end;
    }
    for (0..n) |i| {
        if (i > 0) try open.F.run(&o.kern, o.stream, o.loaded, &o.view.state, &o.x, o.experts(), &.{.{ .slot = slot, .p0 = @intCast(prompt.len + i - 1), .tokens = out[i - 1 .. i] }}, .{ .heads = 1 });
        try o.stream.synchronize();
        try o.stream.copy(raw.ptr, o.x.logits, 2 * raw.len);
        try o.stream.synchronize();
        var best: usize = 0;
        var found = false;
        for (raw, 0..) |w, id| {
            if (!Cycle.ok(phase, @intCast(i), id)) continue;
            if (!found or wide(w) > wide(raw[best])) best = id;
            found = true;
        }
        out[i] = @intCast(best);
    }
}

/// A constrained greedy run is the constraint over the forward's own rows, with the forward's logprob rows.
fn grammarRun(rg: *const Rig, prompt: []const u32, phase: u32) !void {
    const name = "grammar-constrained run = the constraint over the forward's rows";
    const got = try serveGrammar(rg, prompt, 12, null, 3, phase);
    defer freeServed(rg, got);
    const want = try rg.gpa.alloc(u32, 12);
    defer rg.gpa.free(want);
    try constrainedDirect(rg, prompt, 12, phase, want);
    if (!std.mem.eql(u32, want, got.tokens)) return fail(name, "{any} / {any}", .{ want, got.tokens });
    const plain = try serve(rg, prompt, 12, null, null);
    defer freeServed(rg, plain);
    if (std.mem.eql(u32, plain.tokens, got.tokens)) return fail(name, "the constraint changed nothing", .{});
    const rows = try direct(rg, prompt, got.tokens, 3);
    defer rg.gpa.free(rows.rows);
    defer rg.gpa.free(rows.tops);
    for (rows.rows, got.rows, 0..) |w, g, i| try sameRow(name, i, w, g);
    pass(name);
}

/// Four streams (three constrained, two of them seeded, one plain with logprobs) in one engine equal their solo runs.
fn masksConcurrent(rg: *const Rig, ids: []const u32) !void {
    const name = "concurrent = solo with masks";
    const cuts = [lane_slots][2]usize{ .{ 0, 257 }, .{ 17, @min(ids.len, 1042) }, .{ 300, @min(ids.len, 900) }, .{ 5, 70 } };
    var solo: [lane_slots]Served = undefined;
    var made: usize = 0;
    defer for (solo[0..made]) |x| freeServed(rg, x);
    for (cuts, 0..) |c, i| {
        solo[i] = if (i == 3) try serve(rg, ids[c[0]..c[1]], 10, null, 3) else try serveGrammar(rg, ids[c[0]..c[1]], 10, if (i == 1) sampled else null, 3, @intCast(i));
        made += 1;
    }
    var streams: [lane_slots]lanes.Stream = undefined;
    var gs: [lane_slots]?*lanes.grammar.Constraint = @splat(null);
    var opened: usize = 0;
    defer for (streams[0..opened], gs[0..opened]) |*x, g| {
        x.deinit(rg.gpa);
        if (g) |c| c.deinit(rg.gpa);
    };
    for (cuts, 0..) |c, i| {
        if (i != 3) gs[i] = try Cycle.make(rg, @intCast(i));
        streams[i] = try lanes.Stream.init(rg.gpa, .{ .id = "masked", .prompt = ids[c[0]..c[1]], .max_new = 10, .sampling = if (i == 1) sampled else null, .drafts = false, .logprobs = 3, .grammar = gs[i] });
        opened += 1;
    }
    var cfg = try config(rg);
    defer cfg.deinit(rg.gpa);
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(rg.gpa, &cfg, rg.b.backend(), clock.clock());
    defer e.deinit();
    for (&streams) |*x| try e.addStream(x);
    var live = true;
    while (live) {
        try e.step();
        live = false;
        for (&streams) |*x| live = live or !x.finished;
    }
    for (&streams, solo, 0..) |*x, want, i| {
        if (x.reason != .length) return error.ServingDidNotFinish;
        if (!std.mem.eql(u32, want.tokens, x.emitted())) return fail(name, "stream {d} tokens", .{i});
        for (want.rows, x.rows.items, 0..) |w, g, j| try sameRow(name, j, w, g);
        if (i != 3) for (x.emitted(), 0..) |tk, step| if (!Cycle.ok(@intCast(i), @intCast(step), tk)) return fail(name, "stream {d} token {d} is outside its constraint", .{ i, step });
    }
    pass("concurrent = solo with masks (two greedy, one seeded, one plain; every token inside its constraint)");
}

/// A packed decision's logits are each branch's score over the same labels, and its argmax is the score's.
fn packedDecision(rg: *const Rig, ids: []const u32) !void {
    const name = "decide = score's logits and argmax over the same labels";
    const bk = rg.b.backend();
    const trunk = ids[0..150];
    const branches = [_][]const u32{ ids[150..160], ids[160..163], ids[300..340] };
    const counts = [_]usize{ 4, 3, 5 };
    const labels = [_]u32{ 0, 11, 700, 4000, 5, 6, 9000, 1, 2, 3, 70000, rg.unpadded - 1 };
    var got: [labels.len]f64 = undefined;
    var problem: []const u8 = "";
    try bk.vtable.decide.?(bk.ptr, trunk, &branches, &counts, &labels, &got, &problem);
    var at: usize = 0;
    for (branches, counts, 0..) |br, n, bi| {
        const full = try std.mem.concat(rg.gpa, u32, &.{ trunk, br });
        defer rg.gpa.free(full);
        var want: [8]f64 = undefined;
        _ = try bk.vtable.score.?(bk.ptr, full, labels[at..][0..n], want[0..n], false);
        for (want[0..n], got[at..][0..n], 0..) |w, g, j| {
            if (@as(u64, @bitCast(w)) != @as(u64, @bitCast(g))) return fail(name, "branch {d} label {d}: {e} / {e}", .{ bi, j, w, g });
        }
        var a: usize = 0;
        var b: usize = 0;
        for (1..n) |j| {
            if (want[j] > want[a]) a = j;
            if (got[at + j] > got[at + b]) b = j;
        }
        if (a != b) return fail(name, "branch {d} argmax {d} / {d}", .{ bi, a, b });
        at += n;
    }
    // refusals name their problem and run nothing
    const bad = [_]u32{ 0, rg.unpadded };
    var out: [2]f64 = undefined;
    if (bk.vtable.decide.?(bk.ptr, trunk, branches[0..1], &.{2}, &bad, &out, &problem)) |_| return fail(name, "a label outside the vocabulary ran", .{}) else |e| {
        if (e != error.Refused or problem.len == 0) return fail(name, "refusal was {s} with problem '{s}'", .{ @errorName(e), problem });
    }
    pass(name);
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var args = try init.minimal.args.iterateAllocator(gpa);
    defer args.deinit();
    _ = args.skip();
    const dir = args.next() orelse return error.Usage;
    const ref = args.next() orelse return error.Usage;
    const prompt = args.next() orelse return error.Usage;
    const ordinal: ?u32 = if (args.next()) |o| try std.fmt.parseInt(u32, o, 10) else null;
    const raw = try bar.readIds(gpa, io, ref, prompt);
    defer gpa.free(raw);
    const ids = try gpa.alloc(u32, raw.len);
    defer gpa.free(ids);
    for (ids, raw) |*x, v| x.* = @intCast(v);
    const context: u32 = @intCast(std.mem.alignForward(usize, ids.len + 64, 256));
    const o = try open.Opened.open(gpa, io, dir, ordinal, context, lane_slots + spare_slots, served_rows, 0, true, null);
    defer o.deinit();
    const g = try r.glue.Geometry.fromText(o.c.text);
    var b = B.init(gpa, .{ .stream = o.stream, .k = &o.kern, .loaded = &o.loaded, .x = &o.x, .ex = o.experts(), .pool = &o.pool, .state = &o.view.state, .context = context, .vocab = g.vocab, .unpadded = g.unpadded_vocab });
    defer b.deinit();
    const rg: Rig = .{ .gpa = gpa, .o = o, .b = &b, .unpadded = g.unpadded_vocab, .vocab = g.vocab };
    const head = ids[0..@min(ids.len, 600)];
    try rowsAreTheForwards(&rg, "greedy rows (k 5) = forward's logits", head, null, 5);
    try rowsAreTheForwards(&rg, "greedy rows (k 20) = forward's logits", head[0..64], null, 20);
    try rowsAreTheForwards(&rg, "seeded rows (k 3) = forward's logits", head, sampled, 3);
    try rowsAreTheForwards(&rg, "greedy rows (k 0) = forward's logits", head[0..64], null, 0);
    try tokensUnchanged(&rg, head);
    try concurrent(&rg, ids);
    try copied(&rg, ids[0..64], null, "copied drafts with logprobs = plain rows (greedy)");
    try copied(&rg, ids[0..64], sampled, "copied drafts with logprobs = plain rows (seeded)");
    try decisions(&rg, head, "decision scores = direct scoring (600-token prompt)", null);
    try decisions(&rg, head[0..1], "decision scores = direct scoring (1-token prompt)", null);
    try decidedWhileServing(&rg, ids);
    try grammarRun(&rg, head[0..200], 0);
    try grammarRun(&rg, head[0..200], 1);
    try masksConcurrent(&rg, ids);
    try packedDecision(&rg, ids);
    std.debug.print("LOGPROBS ALL PASS\n", .{});
}
