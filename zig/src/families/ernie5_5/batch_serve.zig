//! Shared verify forwards and their startup measurements use the same TP call and row layout.
const std = @import("std");
const lanes = @import("lanes");
const be = lanes.backend;
const model = @import("model.zig");
const Batch = @import("batch.zig");
const backend = @import("backend.zig");
const Ernie = backend.Ernie;
const Lane = backend.Lane;

pub const Prices = struct {
    enabled: bool = false, // the switch both ranks agreed on, only for TP=2
    costs: [Batch.width + 2]lanes.config.Cost = undefined,
    len: usize = 0,

    fn candidate(prices: *const Prices, x: *const Ernie) ?Batch.Format {
        if (!prices.enabled or x.link == null or x.max_streams < 2 or x.m.w.draft == null) return null;
        return Batch.Format.of(x.m.w);
    }

    pub fn configure(prices: *Prices, x: *Ernie, io: std.Io, facts: *lanes.Model) !void {
        const format = prices.candidate(x) orelse return;
        const p = @min(x.max_streams, Batch.max_windows);
        // Only a configuration that will time shared windows needs the peer's format.
        try x.tell(.{ .batch_format = format });
        if (!try x.agree(true)) return error.RankIdentityMismatch;
        x.m.batch_ffn = true;
        const t0 = std.Io.Clock.awake.now(io);
        try prices.measure(x, io, p);
        x.parallel = p;
        prices.apply(facts, p);
        std.log.info("ernie5_5: shared FFN on {d} streams, {d} verify widths in {d:.2} ms", .{ p, prices.len, elapsed(io, t0) });
    }

    fn apply(prices: *const Prices, facts: *lanes.Model, p: u32) void {
        facts.max_streams = p;
        facts.hidden_rows = true;
        facts.streams_exact = true;
        facts.batch_rows = p * Batch.width;
        facts.window_costs_lone = true;
        facts.lone_verify_costs = true;
        facts.shared_costs = prices.costs[0..prices.len];
    }

    fn measure(prices: *Prices, x: *Ernie, io: std.Io, p: usize) !void {
        var states: [Batch.max_windows]model.Stream = undefined;
        var streams: [Batch.max_windows]*model.Stream = undefined;
        var ids: [Batch.max_windows]u64 = undefined;
        var opened: usize = 0;
        // Return the calibration streams' single pages in stack order on both ranks.
        defer while (opened != 0) {
            opened -= 1;
            x.close(streams[opened], ids[opened]);
        };
        var tokens: [Batch.max_windows * (Batch.width + 1)]u32 = undefined;
        for (&tokens, 0..) |*id, i| id.* = @intCast(i * 7919 % x.m.w.config.vocab);
        for (0..p) |i| {
            const o = try x.openStream(1 + Batch.width, .price);
            states[i] = o.st;
            ids[i] = o.id;
            streams[i] = &states[i];
            opened += 1;
            const prefix = tokens[i..][0..1];
            try x.tell(.{ .feed = .{ .id = o.id, .ids = prefix } });
            try x.m.feed(streams[i], prefix);
        }
        prices.len = 0;
        for (p..p * Batch.width + 1) |rows| {
            if (!sample(p, rows)) continue;
            prices.costs[prices.len].width = @intCast(rows);
            prices.len += 1;
        }
        const costs = prices.costs[0..prices.len];
        const rows: Rows = .{ .x = x, .io = io, .streams = &streams, .ids = ids[0..p], .tokens = tokens[p..], .costs = costs };
        var ms: [3][Batch.width + 2]f64 = undefined;
        try lanes.cost_rule.steadyWindows(rows, ms[0][0..costs.len], ms[1][0..costs.len], ms[2][0..costs.len]);
        for (costs, ms[0][0..costs.len]) |*c, m| c.ms = m;
    }

    const Rows = struct {
        x: *Ernie,
        io: std.Io,
        streams: *const [Batch.max_windows]*model.Stream,
        ids: []const u64,
        tokens: []const u32,
        costs: []const lanes.config.Cost,

        pub fn time(t: Rows, index: usize) !f64 {
            const x = t.x;
            const p = t.ids.len;
            const streams = t.streams;
            const rows = t.costs[index].width;
            var b: Batch = .{};
            for (t.ids, 0..) |id, i| {
                const n = rows / p + @as(usize, @intFromBool(i < rows % p));
                try b.add(id, 1, t.tokens[b.rows..][0..n], false);
            }
            const took = timed: {
                try x.m.waiter.synchronize(x.m.s);
                const start = std.Io.Clock.awake.now(t.io);
                try startBatch(x, &b, streams[0..p]);
                for (b.parts(), streams[0..p]) |part, st| try x.m.head(st, part.offset, part.n, part.half);
                try x.m.waiter.synchronize(x.m.s);
                break :timed elapsed(t.io, start);
            };
            if (!std.math.isFinite(took) or took <= 0) return error.InvalidVerifyPrice;
            for (streams[0..p], t.ids) |st, id| {
                try x.tell(.{ .rewind = .{ .id = id, .len = 1 } });
                try x.m.rewind(st, 1);
            }
            return took;
        }
    };
};

fn elapsed(io: std.Io, start: anytype) f64 {
    return @as(f64, @floatFromInt(start.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e6;
}

fn sample(p: usize, rows: usize) bool {
    return rows % p == 0 or rows == 16 or rows == 17;
}

test "shared pricing needs two ranks, room for two streams, DSpark and one supported expert format" {
    const t = std.testing;
    const weights = @import("weights.zig");
    var layers: [3]weights.Layer = undefined;
    layers[0].ffn = .{ .dense = undefined };
    for (layers[1..]) |*l| {
        l.ffn = .{ .moe = undefined };
        l.ffn.moe.tfq6 = null;
    }
    var w: weights.Weights = .{ .gpa = t.allocator, .config = undefined, .layers = &layers };
    w.config.layers = layers.len;
    w.config.moe.dense_layers = 1;
    var m: model.Model = undefined;
    m.w = &w;
    var x: Ernie = undefined;
    x.m = &m;
    x.max_streams = 4;
    var prices: Prices = .{ .enabled = true };
    var link: @import("tp.zig").Session = undefined;
    x.link = &link;
    try t.expect(prices.candidate(&x) == null);
    w.draft = @as(weights.Draft, undefined);
    x.link = null;
    try t.expect(prices.candidate(&x) == null);
    x.link = &link;
    x.max_streams = 1;
    try t.expect(prices.candidate(&x) == null);
    x.max_streams = 2;
    try t.expect(prices.candidate(&x) == .mxfp4);
    prices.enabled = false;
    try t.expect(prices.candidate(&x) == null);
    prices.enabled = true;
    var a8: @import("cuda").tfq6.MoeLayer = undefined;
    a8.prefers_a8 = true;
    layers[1].ffn.moe.tfq6 = a8;
    try t.expect(prices.candidate(&x) == null);
    layers[2].ffn.moe.tfq6 = a8;
    try t.expect(prices.candidate(&x) == .a8);
    layers[2].ffn.moe.tfq6.?.prefers_a8 = false;
    try t.expect(prices.candidate(&x) == null);
}

test "shared price points include the tile change, leave the lone table intact and fit the pool" {
    const t = std.testing;
    const alone = [_]lanes.config.Cost{.{ .width = 1, .ms = 1 }};
    for (2..5) |p| {
        var prices: Prices = .{};
        for (p..p * Batch.width + 1) |rows| {
            if (!sample(p, rows)) continue;
            prices.costs[prices.len] = .{ .width = @intCast(rows), .ms = @floatFromInt(rows) };
            prices.len += 1;
        }
        var facts: lanes.Model = .{ .exact_width = Batch.width, .window_costs = &alone };
        prices.apply(&facts, @intCast(p));
        try t.expectEqual(p, facts.shared_costs[0].width);
        try t.expectEqual(p * Batch.width, facts.shared_costs[prices.len - 1].width);
        try t.expectEqual(([_]usize{ 8, 10, 9 })[p - 2], prices.len);
        try t.expectEqualSlices(lanes.config.Cost, &alone, facts.window_costs);
        try t.expect(facts.hidden_rows and facts.streams_exact and facts.window_costs_lone and facts.lone_verify_costs);
    }
}

/// Check all positions and lanes before sending the one command that starts a shared forward.
fn startBatch(x: *Ernie, b: *const Batch, streams: []const *model.Stream) !void {
    if (!x.m.accepts(b, streams)) return error.BadPlan;
    try x.tell(.{ .batch = b.* });
    if (!try x.agree(true)) return error.PeerRefusedBatch;
    x.fed = null;
    try x.m.batchBody(b, streams);
}

pub fn shared(x: *Ernie, windows: []const be.Window, out: []be.Verified) !void {
    var group: Batch = .{};
    var streams: [Batch.max_windows]*model.Stream = undefined;
    var owners: [Batch.max_windows]*Lane = undefined;
    if (windows.len > x.parallel or windows.len > streams.len) return error.ChainWindows;
    for (windows, out, 0..) |w, o, i| {
        const l = try x.validate(w, o);
        var ids: [model.window_rows]u32 = undefined;
        ids[0] = w.pending;
        @memcpy(ids[1..w.rows()], w.tokens);
        try group.add(l.id, l.len, ids[0..w.rows()], x.halves and l.sampling == null);
        streams[i] = &l.st;
        owners[i] = l;
    }
    try startBatch(x, &group, streams[0..group.len]);
    const round: Round = .{ .x = x, .parts = group.parts(), .owners = &owners, .windows = windows, .out = out };
    try eachWindow(round, group.len);
}

const Round = struct {
    x: *Ernie,
    parts: []const Batch.Part,
    owners: []const *Lane,
    windows: []const be.Window,
    out: []be.Verified,

    fn head(r: Round, i: usize) !void {
        const p = r.parts[i];
        try r.x.m.head(&r.owners[i].st, p.offset, p.n, p.half);
    }

    fn read(r: Round, i: usize) !void {
        try r.x.finish(r.owners[i], r.windows[i], r.out[i], r.parts[i].half, r.parts[i].offset);
    }
};

/// The other rank runs every window's head, so a window that cannot be read returns its error after the last head.
fn eachWindow(round: anytype, n: usize) !void {
    var failed: ?anyerror = null;
    for (0..n) |i| {
        try round.head(i);
        round.read(i) catch |e| {
            if (failed == null) failed = e;
        };
    }
    if (failed) |e| return e;
}

test "a window that cannot be read leaves no head of the round out" {
    const Fake = struct {
        heads: *usize,
        bad: []const ?anyerror,

        fn head(f: @This(), _: usize) !void {
            f.heads.* += 1;
        }

        fn read(f: @This(), i: usize) !void {
            if (f.bad[i]) |e| return e;
        }
    };
    for ([_][3]?anyerror{
        .{ null, null, null },
        .{ error.NonFiniteLogits, null, error.HalfPick },
        .{ null, null, error.HalfPick },
    }, [_]?anyerror{ null, error.NonFiniteLogits, error.HalfPick }) |bad, want| {
        var heads: usize = 0;
        const got = eachWindow(Fake{ .heads = &heads, .bad = &bad }, bad.len);
        if (want) |e| try std.testing.expectError(e, got) else try got;
        try std.testing.expectEqual(bad.len, heads);
    }
}

test "both ranks schedule the same head gathers even after a window read fails" {
    const t = std.testing;
    const tp = @import("tp.zig");
    const halves = @import("halves.zig");
    const vocab = 512;
    const Trace = struct {
        group: *const Batch,
        stream: *const model.Stream,
        split: bool,
        calls: [Batch.max_windows]halves.Plan = undefined,
        count: usize = 0,

        fn head(r: *@This(), i: usize) !void {
            const p = r.group.windows[i];
            r.calls[r.count] = halves.plan(halves.window(r.stream, p.half), r.split, p.n, vocab);
            r.count += 1;
        }

        fn read(r: *@This(), i: usize) !void {
            if (i == (r.group.len - 1) / 2) return error.NonFiniteLogits;
        }
    };
    var wire: std.ArrayList(i64) = .empty;
    defer wire.deinit(t.allocator);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(t.allocator);
    const tokens: [Batch.width]u32 = @splat(1);
    const Fake = struct {
        pub fn openFor(_: @This(), cap: usize) !model.Stream {
            if (cap == 0) return error.NoRoom;
            return .{ .layers = &.{}, .cap = cap };
        }
    };
    // A refused open or an interrupted measurement must not change the next stream's head.
    const Case = struct { tp.Purpose, bool };
    for ([_]Case{ .{ .price, false }, .{ .serve, false }, .{ .price, true }, .{ .serve, true } }, 0..) |case, id| {
        const purpose, const split = case;
        const opening: tp.Open = .{ .id = id, .cap = tokens.len, .purpose = purpose };
        try tp.encode(t.allocator, .{ .open = opening }, &wire);
        const remote = (try tp.decode(t.allocator, wire.items, &ids)).open;
        const local = try opening.start(Fake{});
        const peer = try remote.start(Fake{});
        try t.expectEqual(purpose, local.purpose);
        try t.expectEqual(purpose, peer.purpose);
        var refused = opening;
        refused.cap = 0;
        try t.expectError(error.NoRoom, refused.start(Fake{}));
        try t.expect(halves.plan(.prompt, split, 1, vocab) == .whole);
        for (1..Batch.max_windows + 1) |n| {
            for (0..(@as(usize, 1) << @intCast(n))) |mask| {
                var group: Batch = .{};
                for (0..n) |i| {
                    const greedy = mask & (@as(usize, 1) << @intCast(i)) != 0;
                    try group.add(i, 0, tokens[0 .. 1 + (mask + i) % tokens.len], split and greedy);
                }
                const row: tp.Call.Rows = .{ .id = 0, .ids = group.tokens(group.windows[0]) };
                const lone: tp.Call = if (group.windows[0].half) .{ .greedy = row } else .{ .window = row };
                const op: tp.Call = if (n > 1) .{ .batch = group } else lone;
                try tp.encode(t.allocator, op, &wire);
                const received = try tp.decode(t.allocator, wire.items, &ids);
                var rank0: Trace = .{ .group = &group, .stream = &local, .split = split };
                try t.expectError(error.NonFiniteLogits, eachWindow(&rank0, n));
                try t.expectEqual(n, rank0.count);
                if (n > 1) try t.expectEqual(n, received.batch.len);
                for (group.parts(), 0..) |p, i| {
                    const rank1 = switch (received) {
                        .greedy => |r| halves.plan(.greedy, split, r.ids.len, vocab),
                        .window => |r| halves.plan(halves.window(&peer, false), split, r.ids.len, vocab),
                        .batch => |*b| both: {
                            const w = b.windows[i];
                            break :both halves.plan(halves.window(&peer, w.half), split, w.n, vocab);
                        },
                        else => return error.UnexpectedOp,
                    };
                    const want: halves.Plan = if (!split or (purpose == .price and !p.half))
                        .whole
                    else if (p.half)
                        .{ .picks = halves.words * model.window_rows }
                    else
                        .{ .logits = p.n * (vocab / 2) };
                    try t.expectEqualDeep(want, rank0.calls[i]);
                    try t.expectEqualDeep(want, rank1);
                }
            }
        }
    }
}
