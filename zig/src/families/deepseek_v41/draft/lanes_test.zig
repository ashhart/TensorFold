//! The lane engine on the CPU twin with DeepSeek's backend: drafted == serial across sampling, sharing, trees, depths.
const std = @import("std");
const lanes = @import("lanes");
const twin = @import("twin.zig");
const ln = @import("lanes.zig");
const costs_mod = @import("costs.zig");
const depth = @import("depth.zig");
const spec_mod = @import("spec.zig");

const gpa = std.testing.allocator;

const Case = struct { prompt: []const u32, max_new: u32 = 60, sampling: ?lanes.Sampling = null, drafts: bool = true, copies: bool = false };

const Setup = struct { priced: bool = false, copy_first: bool = false, siblings: u32 = 0, joint: u2 = 1, skip: bool = true, costs: Prices = .served, slots: u32 = 4, dims: twin.Dims = .{}, depth: depth.Settings = .{}, spec: bool = false, spec_nucleus: bool = false, lane_alloc: bool = false, draft_temp_scale: f64 = 1.0, draft_temp_adapt: bool = false };

const Prices = enum { served, flat, cheap };

/// A measured TP=2 cost table: rows 1-16, the wide buckets 24/32/48/64, the pass and slot ms.
pub fn servedCosts(alloc: std.mem.Allocator) !costs_mod.Costs {
    const rows = [_]f64{ 21.954, 26.573, 31.977, 36.158, 40.852, 44.776, 47.237, 51.089, 57.951, 59.663, 60.793, 62.458, 69.962, 70.85, 70.971, 72.362 };
    const slot: f64 = 0.83; // the buckets were logged without the slot overhead: put back
    const wide = [_]costs_mod.Point{ .{ .rows = 24, .ms = @as(f64, 100.2) + slot }, .{ .rows = 32, .ms = @as(f64, 115.2) + slot }, .{ .rows = 48, .ms = @as(f64, 147.1) + 2 * slot }, .{ .rows = 64, .ms = @as(f64, 196.3) + 3 * slot } };
    return costs_mod.measured(alloc, &rows, &wide, 3.61, 0.83);
}

const Run = struct {
    out: [][]u32,
    drafted: u64,
    accepted: u64,
    zero: u64,
    trees: u64,
    sib_wins: u64,
    joint: u64,
    kept: [16]u64, // drafts kept by position (depth.Stats)
    widest: usize, // the most rows one forward held
    rows: u64, // all verify rows: priced copies must not submit every match whole
    passes: u64, // DSpark proposal passes: root copies skip these
    window_hash: u64, // exact allocated-width sequence for same-control replay
    expanded: u64,
    spec: spec_mod.Stats = .{}, // the speculative pass's counts (Setup.spec)

    fn deinit(r: Run) void {
        for (r.out) |o| gpa.free(o);
        gpa.free(r.out);
    }
};

fn run(cases: []const Case, setup: Setup) !Run {
    const t = try twin.Twin.init(gpa, setup.dims, setup.slots + 1);
    defer t.deinit();
    const d = try twin.Drafter.init(gpa, t, setup.slots + 1);
    defer d.deinit();
    var c = switch (setup.costs) {
        .served => try servedCosts(gpa),
        .flat => try costs_mod.defaults(gpa, 64),
        .cheap => cheap: { // rows nearly free: every draft pays, so windows fill
            const v = try gpa.alloc(f64, 64);
            for (v, 0..) |*x, r| x.* = 20.0 + 0.01 * @as(f64, @floatFromInt(r));
            break :cheap costs_mod.Costs{ .verify = v, .draft = 1.0 };
        },
    };
    defer c.deinit(gpa);
    const x = try ln.Lanes.init(gpa, t.target(), d.pass(), c, .{ .shape = d.shape, .siblings = setup.siblings, .slots = setup.slots, .depth = d: {
        var set = setup.depth;
        set.joint = setup.joint;
        set.skip = setup.skip;
        break :d set;
    }, .spec = .{ .on = setup.spec, .nucleus = setup.spec_nucleus }, .draft_temp_scale = setup.draft_temp_scale, .draft_temp_adapt = setup.draft_temp_adapt, .copy_first = setup.copy_first, .lane_alloc = setup.lane_alloc });
    defer x.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var cfg = try lanes.Config.init(gpa, try x.model(arena.allocator(), 64), 16, 15);
    defer cfg.deinit(gpa);
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(gpa, &cfg, x.backend(), clock.clock());
    defer e.deinit();
    x.attach(&e);
    const streams = try gpa.alloc(lanes.Stream, cases.len);
    defer gpa.free(streams);
    const props = try gpa.alloc(lanes.SuffixLookup, cases.len);
    defer gpa.free(props);
    const lookup = @import("lookup.zig");
    const planner = lookup.Planner.init(.{ .plan = true, .copy_drafter = true }, &c, true);
    const priced = try gpa.alloc(lookup.Proposer, if (setup.priced) cases.len else 0);
    defer gpa.free(priced);
    var owned: usize = 0;
    defer for (priced[0..owned]) |*prop| prop.deinit();
    for (cases, streams, props, 0..) |cs, *s, *p, i| {
        if (setup.priced) {
            priced[i] = try lookup.Proposer.init(&planner, gpa, cs.prompt, &.{});
            owned += 1;
        }
        p.* = try lanes.SuffixLookup.init(gpa, .{ .min_match = 4 });
        s.* = try lanes.Stream.init(gpa, .{ .id = "s", .prompt = cs.prompt, .max_new = cs.max_new, .sampling = cs.sampling, .drafts = cs.drafts, .proposer = if (setup.priced) priced[i].proposer() else if (cs.copies) p.proposer() else null });
    }
    defer for (streams, props) |*s, *p| {
        s.deinit(gpa);
        p.deinit();
    };
    for (streams) |*s| try e.addStream(s);
    while (e.activeCount() > 0) try e.step();
    const spec_stats: spec_mod.Stats = if (x.spec) |sp| sp.stats else .{};
    const out = try gpa.alloc([]u32, cases.len);
    for (out, streams) |*o, *s| o.* = try gpa.dupe(u32, s.emitted());
    return .{ .out = out, .drafted = e.drafted, .accepted = e.accepted, .zero = x.policy.depth.stats.zero, .trees = x.policy.trees, .sib_wins = x.policy.sib_wins, .joint = x.policy.depth.stats.joint[0], .kept = x.policy.depth.stats.kept, .widest = t.widest, .rows = t.rows, .passes = d.passes, .window_hash = t.window_hash, .expanded = x.policy.depth.expanded_rounds, .spec = spec_stats };
}

/// The twin's own serial decode of a case (no lanes at all).
fn serial(cs: Case, dims: twin.Dims) ![]u32 {
    const t = try twin.Twin.init(gpa, dims, 1);
    defer t.deinit();
    return t.serial(0, cs.prompt, cs.max_new, cs.sampling, null);
}

fn expectSerial(cases: []const Case, r: Run, dims: twin.Dims) !void {
    for (cases, r.out) |cs, got| {
        const want = try serial(cs, dims);
        defer gpa.free(want);
        try std.testing.expectEqualSlices(u32, want, got);
    }
}

const p1 = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4 };
const p2 = [_]u32{ 2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9, 0, 4, 5 };
const p3 = [_]u32{ 10, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30 };
const hot: lanes.Sampling = .{ .seed = 11, .temperature = 0.8, .top_k = 0, .top_p = 0.9 };
const warm: lanes.Sampling = .{ .seed = 5, .temperature = 1.0, .top_k = 20, .top_p = 0.95, .min_p = 0.02 };

test "code acceptance expansion preserves greedy and T0.7 keyed engine replies" {
    var expanded: u64 = 0;
    for ([_]twin.Dims{ .{}, .{ .bigram = 8.0, .head = 0.08 } }) |dims| {
        for ([_]?lanes.Sampling{ null, .{ .seed = 11, .temperature = 0.7, .top_p = 0.9 } }) |s| {
            const cases = [_]Case{ .{ .prompt = &p1, .sampling = s, .max_new = 160 }, .{ .prompt = &p2, .sampling = s, .max_new = 130 }, .{ .prompt = &p3, .sampling = s, .max_new = 150 }, .{ .prompt = &p2, .sampling = s, .max_new = 140 } };
            const old = try run(&cases, .{ .dims = dims });
            defer old.deinit();
            const new = try run(&cases, .{ .dims = dims, .depth = .{ .code_accept = true } });
            defer new.deinit();
            try expectSerial(&cases, new, dims);
            for (old.out, new.out) |a, b| try std.testing.expectEqualSlices(u32, a, b);
            expanded += new.expanded;
            const old_lone = try run(cases[0..1], .{ .dims = dims, .slots = 1 });
            defer old_lone.deinit();
            const new_lone = try run(cases[0..1], .{ .dims = dims, .slots = 1, .depth = .{ .code_accept = true } });
            defer new_lone.deinit();
            try expectSerial(cases[0..1], new_lone, dims);
            try std.testing.expectEqualSlices(u32, old_lone.out[0], new_lone.out[0]);
            try std.testing.expectEqual(@as(u64, 0), new_lone.expanded);
            try std.testing.expectEqual(old_lone.drafted, new_lone.drafted);
            try std.testing.expectEqual(old_lone.accepted, new_lone.accepted);
            try std.testing.expectEqualSlices(u64, &old_lone.kept, &new_lone.kept);
        }
    }
    try std.testing.expect(expanded > 0); // token equality must exercise the changed policy
}

test "low acceptance engine streams keep the old policy" {
    const dims: twin.Dims = .{ .bigram = 0.2, .head = 1.0 };
    const cases = [_]Case{ .{ .prompt = &p1, .max_new = 80 }, .{ .prompt = &p2, .max_new = 80, .sampling = .{ .seed = 7, .temperature = 0.7 } } };
    const old = try run(&cases, .{ .dims = dims });
    defer old.deinit();
    const new = try run(&cases, .{ .dims = dims, .depth = .{ .code_accept = true } });
    defer new.deinit();
    try std.testing.expectEqual(@as(u64, 0), new.expanded);
    try std.testing.expectEqual(old.drafted, new.drafted);
    for (old.out, new.out) |a, b| try std.testing.expectEqualSlices(u32, a, b);
    try expectSerial(&cases, new, dims);
}

test "drafted rounds commit the serial decode, greedy and keyed sampling" {
    for ([_]?lanes.Sampling{ null, hot, warm }) |s| {
        const cases = [_]Case{.{ .prompt = &p1, .sampling = s, .max_new = 80 }};
        const r = try run(&cases, .{});
        defer r.deinit();
        try expectSerial(&cases, r, .{});
        try std.testing.expect(r.accepted > 0 and r.kept[1] > 0); // windows kept two drafts and more
        const plain = try run(&.{.{ .prompt = &p1, .sampling = s, .max_new = 80, .drafts = false }}, .{});
        defer plain.deinit();
        try std.testing.expectEqualSlices(u32, plain.out[0], r.out[0]);
        try std.testing.expectEqual(@as(u64, 0), plain.drafted);
    }
}

test "a confident drafter keeps whole blocks and stays serial" {
    const dims: twin.Dims = .{ .bigram = 8.0, .head = 0.08 };
    const cases = [_]Case{ .{ .prompt = &p3, .max_new = 120 }, .{ .prompt = &p1, .sampling = warm, .max_new = 120 } };
    const r = try run(&cases, .{ .dims = dims });
    defer r.deinit();
    try expectSerial(&cases, r, dims);
    try std.testing.expect(r.kept[3] > 0 and r.accepted * 10 >= r.drafted * 8);
}

test "shared rounds commit what each stream commits alone, every joint mode" {
    const cases = [_]Case{ .{ .prompt = &p1 }, .{ .prompt = &p2, .sampling = hot, .max_new = 45 }, .{ .prompt = &p3, .copies = true }, .{ .prompt = &p2, .drafts = false, .max_new = 30 } };
    for ([_]u2{ 0, 1, 2 }) |mode| {
        const r = try run(&cases, .{ .joint = mode });
        defer r.deinit();
        try expectSerial(&cases, r, .{});
        if (mode > 0) try std.testing.expect(r.joint > 0);
    }
}

test "first-position trees keep the serial decode" {
    var trees: u64 = 0;
    var wins: u64 = 0;
    for ([_]?lanes.Sampling{ null, hot }) |s| {
        const cases = [_]Case{.{ .prompt = &p2, .sampling = s, .max_new = 120 }};
        const r = try run(&cases, .{ .siblings = 2 });
        defer r.deinit();
        try expectSerial(&cases, r, .{});
        trees += r.trees;
        wins += r.sib_wins;
    }
    try std.testing.expect(trees > 0 and wins > 0);
}

test "zero depth under an overconfident head keeps the serial decode" {
    const dims: twin.Dims = .{ .conf = 0.3 };
    for ([_]u2{ 1, 2 }) |mode| {
        const cases = [_]Case{ .{ .prompt = &p2, .max_new = 100 }, .{ .prompt = &p1, .sampling = hot, .max_new = 60 } };
        const r = try run(cases[0..1], .{ .dims = dims, .joint = mode });
        defer r.deinit();
        try expectSerial(cases[0..1], r, dims);
        try std.testing.expect(r.zero > 0);
        const shared = try run(&cases, .{ .dims = dims, .joint = mode });
        defer shared.deinit();
        try expectSerial(&cases, shared, dims);
    }
}

test "shared forwards past 32 rows (Python's 64) keep every stream serial" {
    const dims: twin.Dims = .{ .bigram = 8.0, .head = 0.08, .block = 10 }; // a wider block than V4.1's 5 fills the rows
    const flat = [_]u32{ 7, 3, 9, 1 };
    const cases = [_]Case{ .{ .prompt = &p1, .max_new = 90 }, .{ .prompt = &p2, .max_new = 90 }, .{ .prompt = &p3, .max_new = 90 }, .{ .prompt = &flat, .max_new = 90 }, .{ .prompt = &p1, .sampling = warm, .max_new = 90 }, .{ .prompt = &p2, .sampling = hot, .max_new = 90 } };
    const r = try run(&cases, .{ .dims = dims, .slots = 6, .costs = .cheap, .depth = .{ .cap = 10 } });
    defer r.deinit();
    try expectSerial(&cases, r, dims);
    try std.testing.expect(r.widest > 32 and r.widest <= 64);
}

test "the speculative pass runs on chain rounds (held drafts read back as host tokens) and changes no draft" {
    // chain held drafts come back as host tokens, so those windows are DSpark rounds and nearly all are speculated
    for ([_]?lanes.Sampling{ null, warm }) |smp| {
        const cases = [_]Case{.{ .prompt = &p1, .sampling = smp, .max_new = 120 }};
        const off = try run(&cases, .{ .slots = 1 });
        defer off.deinit();
        const on = try run(&cases, .{ .slots = 1, .spec = true });
        defer on.deinit();
        try expectSerial(&cases, on, .{});
        try std.testing.expectEqualSlices(u32, off.out[0], on.out[0]);
        try std.testing.expectEqual(off.drafted, on.drafted);
        try std.testing.expectEqual(off.accepted, on.accepted);
        try std.testing.expectEqualSlices(u64, &off.kept, &on.kept);
        const st = on.spec;
        try std.testing.expect(st.launched > 0 and st.hit > 0);
        // 120 tokens in rounds of up to 6: dozens of chain rounds, each speculated
        try std.testing.expect(st.launched >= 20 and st.hit + st.missed() == st.launched);
    }
}
test "Draft state: every draft depth preserves plain output and concurrent equals solo for greedy and keyed draws" {
    const dims: twin.Dims = .{ .block = 15, .bigram = 10, .head = 0.08 };
    for (0..16) |cap| {
        for ([_]?lanes.Sampling{ null, hot }) |sampling| {
            const cases = [_]Case{ .{ .prompt = &p1, .sampling = sampling, .max_new = 36 }, .{ .prompt = &p2, .sampling = sampling, .max_new = 36 } };
            const setup: Setup = .{ .dims = dims, .costs = .cheap, .depth = .{ .cap = cap, .skip = false } };
            const both = try run(&cases, setup);
            defer both.deinit();
            try expectSerial(&cases, both, dims);
            for (cases, 0..) |cs, i| {
                const one = try run(&.{cs}, setup);
                defer one.deinit();
                try std.testing.expectEqualSlices(u32, one.out[0], both.out[i]);
            }
            if (cap > 0) try std.testing.expect(both.drafted > 0);
        }
    }
}

test "lane allocator: priced copies preserve serial tokens and the same control replays the same widths" {
    const cases = [_]Case{
        .{ .prompt = &p3, .copies = true, .max_new = 120 },
        .{ .prompt = &p2, .copies = true, .sampling = warm, .max_new = 100 },
    };
    const setup: Setup = .{ .slots = 2, .lane_alloc = true };
    const off = try run(&cases, .{ .slots = 2 });
    defer off.deinit();
    const on = try run(&cases, setup);
    defer on.deinit();
    const replay = try run(&cases, setup);
    defer replay.deinit();
    try expectSerial(&cases, on, .{});
    for (off.out, on.out, replay.out) |a, b, c| {
        try std.testing.expectEqualSlices(u32, a, b);
        try std.testing.expectEqualSlices(u32, b, c);
    }
    try std.testing.expect(on.passes < off.passes); // root copies did not run and discard DSpark proposals
    try std.testing.expect(on.rows < off.rows); // learned copy rates trimmed verified copy rows
    // rank 0's control replay, never independent clocks
    try std.testing.expectEqual(on.window_hash, replay.window_hash);
    try std.testing.expectEqual(on.rows, replay.rows);
    try std.testing.expectEqual(on.passes, replay.passes);
}

test "draft_temp_scale preserves exact serial parity at T>0 with spec active" {
    var p: [40]u32 = undefined;
    for (&p, 0..) |*x, i| x.* = @intCast((i * 7 + 13) % 40);
    for ([_]lanes.Sampling{ hot, warm }) |smp| {
        const c: Case = .{ .prompt = &p, .max_new = 64, .sampling = smp };
        const want = try serial(c, .{});
        defer gpa.free(want);
        for ([_]f64{ 0.0, 0.5, 0.7, 1.0, 1.3 }) |scale| {
            var r = try run(&.{c}, .{ .spec = true, .draft_temp_scale = scale });
            defer r.deinit();
            try std.testing.expectEqualSlices(u32, want, r.out[0]);
            try std.testing.expectEqual(@as(u64, 0), r.spec.miss.get(.inputs));
        }
    }
}

test "draft_temp_adapt preserves exact serial parity at T>0 with spec active" {
    const cases = [_]Case{
        .{ .prompt = &p1, .sampling = hot, .max_new = 40 },
        .{ .prompt = &p2, .sampling = .{ .temperature = 0.6, .top_p = 0.9, .seed = 7 }, .max_new = 40 },
    };
    for (cases) |c| {
        for ([_]f64{ 0.7, 1.0 }) |scale| {
            const nucleus = spec_mod.isNucleus(c.sampling);
            const baseline = try run(&.{c}, .{ .spec = true, .spec_nucleus = nucleus, .draft_temp_scale = scale });
            defer baseline.deinit();
            const adapted = try run(&.{c}, .{ .spec = true, .spec_nucleus = nucleus, .draft_temp_scale = scale, .draft_temp_adapt = true });
            defer adapted.deinit();
            for ([_]Run{ baseline, adapted }) |r| {
                try expectSerial(&.{c}, r, .{});
                try std.testing.expect(r.spec.launched > 0 and r.spec.hit > 0);
                try std.testing.expectEqual(r.spec.launched, r.spec.hit + r.spec.missed());
                try std.testing.expectEqual(@as(u64, 0), r.spec.miss.get(.inputs));
            }
            for (baseline.out, adapted.out) |a, b| try std.testing.expectEqualSlices(u32, a, b);
        }
    }
}

test "33 to 64 concurrent slots succeed without TooManySlots and match solo bit for bit" {
    const iface = @import("iface.zig");
    try std.testing.expectEqual(@as(u32, 64), iface.max_slots);
    var prompts: [64][5]u32 = undefined;
    var cases: [64]Case = undefined;
    for (0..64) |i| {
        prompts[i] = .{ 2, @intCast(3 + (i % 29)), @intCast(7 + ((i * 5) % 31)), @intCast(1 + (i % 17)), @intCast(4 + (i / 16)) };
        cases[i] = .{ .prompt = &prompts[i], .max_new = 14, .sampling = if (i % 3 == 0) hot else null };
    }
    for ([_]u32{ 33, 64 }) |slots| {
        const r = try run(cases[0..slots], .{ .slots = slots, .costs = .flat, .spec = true, .depth = .{ .plain_streams = 0 } });
        defer r.deinit();
        try expectSerial(cases[0..slots], r, .{});
        try std.testing.expect(r.widest >= slots);
    }
    const t = try twin.Twin.init(gpa, .{}, 65);
    defer t.deinit();
    const d = try twin.Drafter.init(gpa, t, 65);
    defer d.deinit();
    var prices = try costs_mod.defaults(gpa, 64);
    defer prices.deinit(gpa);
    try std.testing.expectError(error.BadOptions, ln.Lanes.init(gpa, t.target(), d.pass(), prices, .{ .shape = d.shape, .slots = 65 }));
}

test "roundPieces and roundFinals accept 33 to 64 slots and reject 65 with TooManySlots" {
    const iface = @import("iface.zig");
    const Rec = struct {
        pieces_seen: usize = 0,
        replays_seen: usize = 0,
        last_piece_slot: u32 = 0,
        last_replay_slot: u32 = 0,
        fn prefill(_: *anyopaque, _: u32, _: []const u32, _: ?lanes.Sampling, _: u64) anyerror!u32 {
            return 1;
        }
        fn window(_: *anyopaque, _: []const iface.Segment, _: [][]u32) anyerror!void {}
        fn keep(_: *anyopaque, _: u32, _: []const u32) anyerror!void {}
        fn taps(_: *anyopaque, _: u32) iface.Taps {
            return .{ .address = 0, .rows = 0, .stride = 0 };
        }
        fn release(_: *anyopaque, _: u32) void {}
        fn begin(_: *anyopaque, _: u32, _: []const u32) anyerror!iface.Target.Begun {
            return .{ .at = 0 };
        }
        fn piece(_: *anyopaque, _: u32, _: []const u32, _: u64, _: u64, _: bool) anyerror!void {}
        fn finish(_: *anyopaque, _: u32, _: []const u32, _: ?lanes.Sampling, _: u64) anyerror!u32 {
            return 1;
        }
        fn pieces(ptr: *anyopaque, list: []const iface.Target.Piece) anyerror!void {
            const r: *@This() = @ptrCast(@alignCast(ptr));
            r.pieces_seen = list.len;
            r.last_piece_slot = list[list.len - 1].slot;
        }
        fn replays(ptr: *anyopaque, list: []const iface.Target.Final) anyerror!void {
            const r: *@This() = @ptrCast(@alignCast(ptr));
            r.replays_seen = list.len;
            r.last_replay_slot = list[list.len - 1].slot;
        }
        const vt: iface.Target.VTable = .{ .prefill = prefill, .window = window, .keep = keep, .taps = taps, .release = release, .begin = begin, .piece = piece, .finish = finish, .pieces = pieces, .replays = replays };
    };
    var rec: Rec = .{};
    const t = try twin.Twin.init(gpa, .{}, 64);
    defer t.deinit();
    const d = try twin.Drafter.init(gpa, t, 64);
    defer d.deinit();
    var prices = try costs_mod.defaults(gpa, 64);
    defer prices.deinit(gpa);
    const x = try ln.Lanes.init(gpa, .{ .ptr = &rec, .vtable = &Rec.vt }, d.pass(), prices, .{ .shape = d.shape, .slots = 64 });
    defer x.deinit();
    const be = x.backend();
    var streams: [64]lanes.Stream = undefined;
    var ptrs: [65]*lanes.Stream = undefined;
    var pcs: [65]lanes.backend.Backend.Piece = undefined;
    const prompt = [_]u32{ 1, 2, 3, 4 };
    for (&streams, 0..) |*s, i| {
        s.* = try lanes.Stream.init(gpa, .{ .id = "p", .prompt = &prompt, .max_new = 4 });
        _ = try be.vtable.begin.?(be.ptr, s);
        ptrs[i] = s;
        pcs[i] = .{ .stream = s, .start = 0, .end = 4, .save = false };
    }
    defer for (&streams) |*s| {
        be.vtable.release(be.ptr, s);
        s.deinit(gpa);
    };
    ptrs[64] = &streams[0];
    pcs[64] = pcs[0];
    for ([_]usize{ 33, 64 }) |n| {
        try be.vtable.pieces.?(be.ptr, pcs[0..n]);
        try std.testing.expectEqual(n, rec.pieces_seen);
        try std.testing.expectEqual(@as(u32, @intCast(n - 1)), rec.last_piece_slot);
        try be.vtable.finals.?(be.ptr, ptrs[0..n]);
        try std.testing.expectEqual(n, rec.replays_seen);
        try std.testing.expectEqual(@as(u32, @intCast(n - 1)), rec.last_replay_slot);
    }
    try std.testing.expectError(error.TooManySlots, be.vtable.pieces.?(be.ptr, &pcs));
    try std.testing.expectError(error.TooManySlots, be.vtable.finals.?(be.ptr, &ptrs));
}

test "copy first skips neural proposals for priced lookup hits and preserves serial tokens" {
    var repeated: [32]u32 = undefined;
    for (&repeated, 0..) |*token, i| token.* = @intCast(10 * (1 + i % 4));
    for ([_]?lanes.Sampling{ null, warm }) |sampling| {
        const cases = [_]Case{.{ .prompt = &repeated, .sampling = sampling, .max_new = 50 }};
        const off = try run(&cases, .{ .priced = true });
        defer off.deinit();
        const on = try run(&cases, .{ .priced = true, .copy_first = true });
        defer on.deinit();
        try expectSerial(&cases, on, .{});
        try std.testing.expectEqualSlices(u32, off.out[0], on.out[0]);
        try std.testing.expect(on.passes < off.passes);
    }
}
