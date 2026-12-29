//! Which forward prices each Muse-Glimmer target format hands the lanes, and what they make of two NVFP4 streams.
const std = @import("std");
const lanes = @import("lanes");
const costs = @import("cuda_tree.zig");
const tree = @import("cuda_nvfp4_tree_test.zig");
const Cost = lanes.config.Cost;
const t = std.testing;

test "window costs: NVFP4 has its own table, Q4 and EXL3 keep theirs, and a narrow cap keeps only its widths" {
    for (std.enums.values(tree.Format)) |format| {
        const r = try tree.Rig.init(.{ .format = format });
        defer r.deinit();
        const cap = r.mg.windowCap();
        const got = r.mg.facts().window_costs;
        const want: []const Cost = if (format == .nvfp4) &costs.nvfp4_window_costs else &costs.df_window_costs;
        try t.expectEqualSlices(Cost, if (cap > 16) want else want[0..16], got);
    }
    for ([_]bool{ false, true }) |nvfp4| {
        try t.expectEqual(@as(usize, 9), costs.windowCosts(nvfp4, 9, 16).len);
        try t.expectEqual(@as(usize, 16), costs.windowCosts(nvfp4, 16, 16).len);
        try t.expectEqual(@as(u32, if (nvfp4) 17 else 32), costs.windowCosts(nvfp4, 17, 16)[16].width);
    }
}

test "window costs: NVFP4 prices every lone width, a step at each wider row tile, and past 64 rows by the row" {
    const table = &costs.nvfp4_window_costs;
    for (table[0..16], 1..) |c, width| try t.expectEqual(@as(u32, @intCast(width)), c.width);
    for (table[0 .. table.len - 1], table[1..]) |a, b| try t.expect(a.width < b.width and a.ms < b.ms);
    var shared = try lanes.allocate.extendCosts(t.allocator, table, 128);
    defer shared.deinit(t.allocator);
    for ([_]struct { i64, f64 }{ .{ 1, 69.5 }, .{ 16, 72.4 }, .{ 17, 77.4 }, .{ 32, 79.6 }, .{ 33, 87.0 }, .{ 64, 92.2 }, .{ 128, 184.4 } }) |c| {
        try t.expectApproxEqAbs(c[1], shared.get(c[0]).?, 1e-9);
    }
}

/// The wall clock of an NVFP4 round: the last target pass at its measured cost, then the assistant's.
const RoundClock = struct {
    r: *tree.Rig,
    prices: *const lanes.table.Table,
    drafter_ms: f64,

    fn clock(c: *RoundClock) lanes.backend.Clock {
        return .{ .ptr = c, .vtable = &.{ .start = start, .elapsed_ms = elapsed } };
    }

    fn start(_: *anyopaque) void {}

    fn elapsed(ptr: *anyopaque, _: lanes.backend.Mark) f64 {
        const c: *RoundClock = @ptrCast(@alignCast(ptr));
        return c.prices.get(@intCast(c.r.gpu.pass_rows)).? + c.drafter_ms;
    }
};

const Settled = struct { rows: usize, fixed_ms: f64 };

/// Two streams whose drafts each land with `chance`, priced by `table` (null: the backend's own), after seven rounds.
fn settled(table: ?[]const Cost, chance: f64, drafter_ms: f64) !Settled {
    const r = try tree.Rig.init(.{});
    defer r.deinit();
    var real = try lanes.allocate.extendCosts(t.allocator, &costs.nvfp4_window_costs, 128);
    defer real.deinit(t.allocator);
    var clock: RoundClock = .{ .r = r, .prices = &real, .drafter_ms = drafter_ms };
    var m = r.mg.facts();
    if (table) |own| m.window_costs = own;
    var cfg = try lanes.Config.init(t.allocator, m, @intCast(r.mg.windowCap()), 15);
    defer cfg.deinit(t.allocator);
    var e = lanes.Engine.init(t.allocator, &cfg, r.mg.backend(), clock.clock());
    defer e.deinit();
    const prompts = [2][40]u32{ tree.promptOf(40, 3), tree.promptOf(40, 11) };
    var wants: [2][]u32 = undefined;
    var streams: [2]lanes.Stream = undefined;
    for (&prompts, &wants, &streams, 0..) |*p, *want, *s, i| {
        want.* = try tree.serial(p, 170);
        r.gpu.refs[i] = want.*;
        s.* = try lanes.Stream.init(t.allocator, .{ .id = "s", .prompt = p, .max_new = 150 });
    }
    defer for (&wants, &streams) |want, *s| {
        s.deinit(t.allocator);
        t.allocator.free(want);
    };
    for (&streams) |*s| try e.addStream(s);
    for (0..7) |_| {
        for (&streams) |*s| @memset(try e.rule.rates(lanes.windows.who(s)), chance);
        try e.step();
    }
    for (&streams, wants) |*s, want| try t.expectEqualSlices(u32, want[40..][0..s.emitted().len], s.emitted());
    return .{ .rows = r.gpu.pass_rows, .fixed_ms = e.rule.fixedMs(2, false) };
}

test "window costs: two NVFP4 streams keep whole 16-row windows that the INT4 table trims" {
    for ([_]f64{ 11.0, 22.5 }) |drafter_ms| {
        try t.expectEqual(@as(usize, 32), (try settled(null, 0.87, drafter_ms)).rows);
        const trimmed = (try settled(&costs.df_window_costs, 0.87, drafter_ms)).rows;
        try t.expect(trimmed < 28);
        // drafts that seldom land are still cut, to the width the forward runs at least
        try t.expect((try settled(null, 0.5, drafter_ms)).rows <= 16);
    }
}

/// Rows a round of `streams` chains takes from `prices` when each draft lands with `chance` after the one before it.
fn allotted(prices: []const Cost, streams: usize, chance: f64, fixed_ms: f64) !usize {
    var table = try lanes.allocate.extendCosts(t.allocator, prices, 128);
    defer table.deinit(t.allocator);
    var chain: [15]f64 = undefined;
    for (&chain, 1..) |*p, n| p.* = std.math.pow(f64, chance, @floatFromInt(n));
    const ones: [4]u32 = @splat(1);
    const chains: [4][]const f64 = @splat(&chain);
    const counts = try lanes.allocate.allocateDrafts(t.allocator, ones[0..streams], chains[0..streams], &table, fixed_ms, 128, .{ .step_ms = 0.02 });
    defer t.allocator.free(counts);
    var rows = streams;
    for (counts) |n| rows += n;
    return rows;
}

test "window costs: NVFP4 rounds stop at a full row tile, never just past it as they do without its step" {
    const table = &costs.nvfp4_window_costs;
    // the same table with one tile's first width left out, so its step is spread over the whole tile
    const no17 = table[0..16].* ++ table[17..].*;
    const no33 = table[0..18].* ++ table[19..].*;
    for ([_]struct { without: []const Cost, streams: usize, fixed_ms: f64, tile: usize }{
        .{ .without = &no17, .streams = 2, .fixed_ms = 14.6, .tile = 16 },
        .{ .without = &no33, .streams = 3, .fixed_ms = 38.0, .tile = 32 },
    }) |x| {
        var past: usize = 0;
        for (50..99) |percent| {
            const chance = @as(f64, @floatFromInt(percent)) / 100;
            const rows = try allotted(table, x.streams, chance, x.fixed_ms);
            try t.expect(rows <= x.tile or rows > x.tile + 4);
            const loose = try allotted(x.without, x.streams, chance, x.fixed_ms);
            past += @intFromBool(loose > x.tile and loose <= x.tile + 4);
        }
        try t.expect(past > 0);
    }
}

test "window costs: a lone NVFP4 stream verifies the same 16-row trees whichever table prices it" {
    const prompt = tree.promptOf(40, 3);
    const want = try tree.serial(&prompt, 120);
    defer t.allocator.free(want);
    var stock: [3]u64 = undefined;
    for ([_][]const Cost{ &costs.df_window_costs, &costs.nvfp4_window_costs }, 0..) |table, i| {
        const r = try tree.Rig.init(.{ .shares = true });
        defer r.deinit();
        r.gpu.refs[0] = want;
        var m = r.mg.facts();
        m.window_costs = table;
        var cfg = try lanes.Config.init(t.allocator, m, @intCast(r.mg.windowCap()), 15);
        defer cfg.deinit(t.allocator);
        var clock: lanes.fake.FixedClock = .{};
        var e = lanes.Engine.init(t.allocator, &cfg, r.mg.backend(), clock.clock());
        defer e.deinit();
        var s = try lanes.Stream.init(t.allocator, .{ .id = "lone", .prompt = &prompt, .max_new = 90 });
        defer s.deinit(t.allocator);
        try e.addStream(&s);
        try e.step();
        while (!s.finished) {
            try e.step();
            if (!s.finished) try t.expectEqual(@as(usize, 16), r.gpu.pass_rows);
        }
        try t.expectEqualSlices(u32, want[40..][0..90], s.emitted());
        try t.expectEqual(@as(u64, 0), r.dr.pair.?.passes);
        const made = [3]u64{ e.drafted, e.accepted, r.gpu.walks.items.len };
        if (i == 0) stock = made else try t.expectEqual(stock, made);
    }
}

test "window costs: rounds teach the lanes the assistant's fixed pass, whatever mtp_step_ms says" {
    for ([_]f64{ 11.0, 22.5 }) |drafter_ms| {
        // 15 steps of 0.02 ms are the head's share, the rest is the round's fixed cost
        try t.expectApproxEqAbs(drafter_ms, (try settled(null, 0.87, drafter_ms)).fixed_ms, 0.35);
    }
}

/// A shared round's rows for both streams, the tokens it commits a stream, and its speed, once rates have settled.
const Speed = struct { rows: f64 = 0, tokens: f64 = 0, per_second: f64 = 0, at: [33]u32 = @splat(0) }; // `at`: rounds by rows

/// Two streams whose candidates land with the chance their walk gives them, the lanes starting from that chance.
fn speed(odds: f64, trees: bool) !Speed {
    const r = try tree.Rig.init(.{ .context = 640, .shares = true, .chains = !trees });
    defer r.deinit();
    r.gpu.odds = odds;
    var real = try lanes.allocate.extendCosts(t.allocator, &costs.nvfp4_window_costs, 128);
    defer real.deinit(t.allocator);
    var clock: RoundClock = .{ .r = r, .prices = &real, .drafter_ms = 11 };
    var cfg = try lanes.Config.init(t.allocator, r.mg.facts(), @intCast(r.mg.windowCap()), 15);
    defer cfg.deinit(t.allocator);
    var e = lanes.Engine.init(t.allocator, &cfg, r.mg.backend(), clock.clock());
    defer e.deinit();
    const prompts = [2][40]u32{ tree.promptOf(40, 3), tree.promptOf(40, 11) };
    var wants: [2][]u32 = undefined;
    var streams: [2]lanes.Stream = undefined;
    for (&prompts, &wants, &streams, 0..) |*p, *want, *s, i| {
        want.* = try tree.serial(p, 470);
        r.gpu.refs[i] = want.*;
        s.* = try lanes.Stream.init(t.allocator, .{ .id = "s", .prompt = p, .max_new = 440 });
    }
    defer for (&wants, &streams) |want, *s| {
        s.deinit(t.allocator);
        t.allocator.free(want);
    };
    for (&streams) |*s| {
        @memset(try e.rule.rates(lanes.windows.who(s)), odds);
        try e.addStream(s);
    }
    for (0..10) |_| try e.step();
    const from = streams[0].emitted().len + streams[1].emitted().len;
    var out: Speed = .{};
    var rounds: f64 = 0;
    var ms: f64 = 0;
    while (streams[0].emitted().len < 400 and streams[1].emitted().len < 400) : (rounds += 1) {
        try e.step();
        out.at[r.gpu.pass_rows] += 1;
        out.rows += @floatFromInt(r.gpu.pass_rows);
        ms += clock.prices.get(@intCast(r.gpu.pass_rows)).? + clock.drafter_ms;
    }
    const got: f64 = @floatFromInt(streams[0].emitted().len + streams[1].emitted().len - from);
    for (&streams, wants) |*s, want| try t.expectEqualSlices(u32, want[40..][0..s.emitted().len], s.emitted());
    out.rows /= rounds;
    out.tokens = got / rounds / 2;
    out.per_second = got / ms * 1000;
    return out;
}

test "window costs: two streams' trees fill the 32-row tile where chains fall back to 16 rows, and never stop just past 16" {
    for ([_]struct { odds: f64, chains: [2]f64, trees: [2]f64 }{
        .{ .odds = 0.9, .chains = .{ 32, 32 }, .trees = .{ 32, 32 } }, // so likely that the walk grows a chain
        .{ .odds = 0.7, .chains = .{ 16, 24 }, .trees = .{ 30, 32 } },
        .{ .odds = 0.5, .chains = .{ 12, 17 }, .trees = .{ 30, 32 } },
        .{ .odds = 0.4, .chains = .{ 8, 16 }, .trees = .{ 18, 32 } }, // some rounds whole, some at 16
        .{ .odds = 0.1, .chains = .{ 2, 8 }, .trees = .{ 4, 16 } },
    }) |x| {
        const chains = try speed(x.odds, false);
        const trees = try speed(x.odds, true);
        for ([_]Speed{ chains, trees }, [_][2]f64{ x.chains, x.trees }) |got, want| {
            if (got.rows < want[0] or got.rows > want[1]) std.debug.print("{d}: {d} rows, not {any}\n", .{ x.odds, got.rows, want });
            try t.expect(got.rows >= want[0] and got.rows <= want[1]);
            for (got.at[17..21]) |n| try t.expectEqual(@as(u32, 0), n);
        }
        try t.expect(trees.per_second >= chains.per_second and trees.tokens >= chains.tokens);
    }
}
