const std = @import("std");
const t = std.testing;
const a = t.allocator;
const Api = @import("core").api;
const L = @import("core").lanes;
const fixture = @import("qwen27_dflash").fixtures;
const lt = @import("dflash2_lanes_test.zig");
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const D = @import("numeric_lanes_test.zig").D;
const A = @import("lanes_adapter.zig").Adapter(@import("engine.zig").Engine(n.G), D, L);

const Box = struct {
    done: std.atomic.Value(bool) = .init(false),
    tokens: [32]u32 = undefined,
    count: usize = 0,
    failed: bool = false,
    fn event(raw: *anyopaque, _: Api.Id, e: *const Api.Event) void {
        const b: *@This() = @ptrCast(@alignCast(raw));
        switch (e.*) {
            .tokens => |ids| {
                if (ids.len > b.tokens.len - b.count) {
                    b.failed = true;
                    return;
                }
                @memcpy(b.tokens[b.count..][0..ids.len], ids);
                b.count += ids.len;
            },
            .finished => |end| {
                b.failed = b.failed or end.reason == .failed;
                b.done.store(true, .release);
            },
            else => {},
        }
    }
    fn wait(b: *@This()) !void {
        const until = std.Io.Timestamp.now(t.io, .awake).addDuration(.fromSeconds(20));
        while (!b.done.load(.acquire)) {
            if (std.Io.Timestamp.now(t.io, .awake).nanoseconds > until.nanoseconds) return error.DFlashStartupTimeout;
            try std.Io.sleep(t.io, .fromMilliseconds(1), .awake);
        }
        try t.expect(!b.failed);
    }
};
const Gate = struct {
    ready: std.atomic.Value(bool) = .init(false),
    fn wait(raw: *anyopaque) !void {
        const gate: *@This() = @ptrCast(@alignCast(raw));
        const until = std.Io.Timestamp.now(t.io, .awake).addDuration(.fromSeconds(20));
        while (!gate.ready.load(.acquire)) {
            if (std.Io.Timestamp.now(t.io, .awake).nanoseconds > until.nanoseconds) return error.DFlashGateTimeout;
            try std.Io.sleep(t.io, .fromMilliseconds(1), .awake);
        }
    }
};
const Record = struct {
    core: *L.Engine,
    inner: *const fn (*anyopaque, []const L.drafter.Absorb, []const L.drafter.Hold) anyerror!void,
    lone: usize = 0,
    max_holds: usize = 0,
    var active: ?*@This() = null;
    fn round(raw: *anyopaque, absorbs: []const L.drafter.Absorb, holds: []const L.drafter.Hold) !void {
        const r = active.?;
        if (holds.len > 0) r.lone += 1;
        r.max_holds = @max(r.max_holds, holds.len);
        return r.inner(raw, absorbs, holds);
    }
};
const Prices = @import("dflash2_prices.zig").Prices(L);
const example = "35,39,44,48,54,59,61,65,10.5";

fn startup(streams: usize, input: ?[]const u8) !void {
    var f = try lt.Fx.open(streams);
    defer f.deinit();
    var unused: lt.Taps = .{ .adapter = undefined };
    defer unused.deinit();
    const plain = try lt.replies(&f, streams, .{}, &unused);
    defer lt.free(plain);
    var store = try fixture.Store.initConfig(a, lt.draftConfig());
    defer store.deinit();
    lt.seed(&store);
    var graph = try store.graph(a);
    defer graph.deinit();
    var drawer: D = .{};
    var adapter = try A.init(a, f.e, &drawer);
    defer adapter.deinitDrained();
    var platform: lt.Platform = .{ .b = f.b };
    const served = try lt.Serve.open(a, &platform, f.e, &adapter, &graph, 7, 0.01);
    defer served.deinit();
    var target = adapter.facts();
    @import("native_host.zig").configureDflash(&served.drafter, target, false);
    var problem: @import("config.zig").Problem = .{};
    const prices = if (input) |raw| try Prices.init(raw, target.exact_width, false, &problem) else null;
    if (prices) |*table| table.install(&target, &served.drafter);
    var drafter = served.drafter.drafter();
    var vtable = drafter.vtable.*;
    vtable.draft_round = Record.round;
    drafter.vtable = &vtable;
    var wrapped = try L.drafted.Drafted.init(a, adapter.backend(), drafter);
    defer wrapped.deinit();
    const facts = wrapped.facts(target);
    try t.expectEqual(streams > 1, facts.streams_exact);
    try t.expect(!facts.shared_heads);
    var config = try L.Config.init(a, facts, 8, 7);
    defer config.deinit(a);
    config.timed = false;
    var log = L.events.Log.init(a);
    defer log.deinit();
    var clock: L.backend.WallClock = .{ .io = t.io };
    var core = L.Engine.init(a, &config, wrapped.backend(), clock.clock());
    defer core.deinit();
    try config.checkSharedPrices();
    try t.expect(config.shared_costs.empty() and config.lone_copies and config.max_copy == 7);
    if (input != null) {
        try t.expect(facts.window_costs_lone and facts.fixed_draft_block);
        for ([_]f64{ 35, 39, 44, 48, 54, 59, 61, 65 }, 1..) |ms, w| {
            const depth: i64 = @intCast(w - 1);
            try t.expectEqual(ms, config.family_costs.get(depth + 1).?);
            try t.expectEqual(ms + @as(f64, if (depth == 0) 0 else 10.5), (try core.rule.roundCost(depth, null)).?);
        }
    } else {
        try t.expect(config.family_costs.empty());
        try t.expectEqual(0.01, config.mtp_step_ms);
    }
    core.log = &log;
    var record = Record{ .core = &core, .inner = served.drafter.drafter().vtable.draft_round.? };
    Record.active = &record;
    defer Record.active = null;
    var host = Api.LaneHost.init(a, t.io, &core, .{ .name = "qwen4", .lanes = @intCast(streams) });
    var gate: Gate = .{};
    host.on_thread = .{ .ctx = &gate, .run = Gate.wait };
    try host.start();
    var stopped = false;
    defer if (!stopped) host.stop();
    errdefer gate.ready.store(true, .release);
    const prompt = [_]u32{ 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    const request: Api.Request = .{ .prompt = &prompt, .max_tokens = 20, .drafts = true };
    var boxes: [4]Box = @splat(.{});
    const engine = host.engine();
    for (boxes[0..streams], 0..) |*b, i| try engine.submit(i + 1, &request, .{ .ctx = b, .event = Box.event });
    gate.ready.store(true, .release);
    for (boxes[0..streams], plain) |*b, expected| {
        try b.wait();
        try t.expectEqualSlices(u32, expected, b.tokens[0..b.count]);
    }
    var alone: Box = .{};
    try engine.submit(99, &request, .{ .ctx = &alone, .event = Box.event });
    try alone.wait();
    try t.expectEqualSlices(u32, plain[0], alone.tokens[0..alone.count]);
    host.stop();
    stopped = true;
    try t.expect(record.lone > 0);
    try t.expectEqual(@as(usize, 1), record.max_holds);
    var shared_budgets: usize = 0;
    for (log.events.items) |event| {
        var budgets = false;
        var depths: ?[]const i64 = null;
        for (event) |field| {
            if (std.mem.eql(u8, field.k, "ev") and field.v == .str) budgets = std.mem.eql(u8, field.v.str, "budgets");
            if (std.mem.eql(u8, field.k, "depths") and field.v == .i64s) depths = field.v.i64s;
        }
        if (budgets) if (depths) |values| if (values.len > 1) {
            shared_budgets += 1;
            for (values) |depth| try t.expectEqual(@as(i64, 0), depth);
        };
    }
    if (streams == 4) try t.expect(shared_budgets > 0);
}
test "Qwen4 DFlash2 startup: actual lane host boots at one and four slots; lone drafts and safe shared replies" {
    try startup(1, null);
    try startup(4, null);
}

test "Qwen4 DFlash2 startup: lone measured prices charge a full block once at one and four slots; shared rounds stay unpriced" {
    try startup(1, example);
    try startup(4, example);
}

test "Qwen4 DFlash2 startup: refuse narrow verification and preserve existing prices" {
    var p: @import("config.zig").Problem = .{};
    try t.expectError(error.UnsupportedQwen4, Prices.init(example, 4, false, &p));
    try t.expect(std.mem.startsWith(u8, p.name(), "TF_QWEN4_DFLASH_PRICES_MS"));
    const prices = try Prices.init(example, 16, false, &p);
    var d = struct { lone_only: bool = true, depth: u32 = 7, entries: []const u8 = "a", step_ms: f64 = 2 }{};
    var m: L.Model = .{ .exact_width = 16 };
    m.window_costs = &.{.{ .width = 1, .ms = 77 }};
    prices.install(&m, &d);
    try t.expect(m.window_costs.len == 1 and d.step_ms == 2);
}

test "Qwen4 DFlash2 startup: same first acceptance, different suffix yield, copy still competes" {
    var p: @import("config.zig").Problem = .{};
    const prices = try Prices.init(example, 16, false, &p);
    var d = struct { lone_only: bool = true, depth: u32 = 7, entries: []const u8 = "a", step_ms: f64 = 2 }{};
    var m: L.Model = .{ .exact_width = 16, .mtp = true, .drafts = 7, .speculate = true, .speculate_early = false, .fixed_draft_block = true, .shared_heads = false };
    prices.install(&m, &d);
    m.mtp_step_ms = d.step_ms;
    var config = try L.Config.init(a, m, 16, 15);
    defer config.deinit(a);
    var target: L.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: L.fake.FixedClock = .{};
    var core = L.Engine.init(a, &config, target.backend(), clock.clock());
    defer core.deinit();
    var lookup = try L.SuffixLookup.init(a, .{ .min_match = 4 });
    defer lookup.deinit();
    var s = try L.Stream.init(a, .{ .id = "test", .prompt = &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8 }, .max_new = 16, .proposer = lookup.proposer() });
    defer s.deinit(a);
    var who = L.windows.who(&s);
    const rates = try core.rule.rates(who);
    @memset(rates, 0.0);
    rates[0] = 0.85;
    try t.expectEqual(1, try core.rule.depth(who));
    @memset(rates[1..], 1.0);
    try t.expectEqual(7, try core.rule.depth(who));
    who.draft_room = 3;
    try t.expectEqual(2, try core.rule.depth(who));
    try t.expectEqual(15, config.max_copy);
    try t.expect((try L.windows.copyProposal(&core, &s)).tokens.len > 0);
    try t.expect(try core.rule.headDepth(&who, null, L.windows.probe(&core)) <= 1);
}
