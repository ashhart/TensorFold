//! The real gate, commit, drain, settle and arm under every schedule a small stream allows, weak stores included.
const std = @import("std");
const mc = @import("model_check");
const cb = @import("control_block.zig");
const host = @import("host.zig");
const ring = @import("ring.zig");
const round = @import("round.zig");
const tree_round = @import("../tree_round.zig");

const slots = 4;
const budget = 7;
const window = 3;
const page_rows = 5;
const burst_rounds = 3;
const prompt_rows = 1;
const vocab = 32;
const decoy = vocab - 1;

/// The shipped consumer, or one of two mistakes that the search has to find.
const Consumer = enum { shipped, trusts_any_word, frees_before_reading };

/// What went wrong inside a step; held in the state so that a counterexample ends on it.
const Broken = enum { overwrote_unread, wrong_token, counters_apart, leftover_ran, unsettled, no_progress };

/// One point of a schedule. Token k of the serial reply is k + 1, so the pending token is always `emitted`.
const Point = struct {
    stop_at: ?u8 = null,
    fault_at: ?u8 = null,
    consumer: Consumer = .shipped,
    launch: u8 = 1,
    phase: cb.Phase = .running,
    head: u8 = 0,
    emitted: u8 = 0,
    rounds: u8 = 0,
    undrafted: bool = false,
    kv_pages: u8 = 1,
    words: [slots]u32 = @splat(0),
    /// Ring stores the device has made and the host cannot see yet; they land one by one, in any order.
    flying: [slots]u32 = @splat(0),
    tail: u8 = 0,
    /// The tail as the device sees it, which may be an older one.
    seen_tail: u8 = 0,
    yield: bool = false,
    cancel: bool = false,
    /// Requests the host may still raise, each at any moment.
    yields: u8 = 1,
    cancels: u8 = 0,
    delivered: u8 = 0,
    end: ?cb.Phase = null,
    over: bool = false,
    broken: ?Broken = null,
};

const Move = struct {
    kind: enum { round, leftover, land, drain, free, read, tail_seen, yield, cancel, relaunch },
    n: u8 = 0,
    wild: bool = false,
};

/// The halts some schedule reached, so a configuration that skips one fails the test.
var reached: [20]bool = @splat(false);

/// How many tokens serial steps deliver for this case, and why they stop.
fn serial(s: Point) struct { tokens: u8, end: cb.Phase } {
    var k: u8 = 0;
    while (k < budget) : (k += 1) {
        if (s.fault_at == k) return .{ .tokens = k, .end = .fault };
        if (s.stop_at == k) return .{ .tokens = k + 1, .end = .eos };
    }
    return .{ .tokens = budget, .end = .length };
}

fn blockOf(s: Point) cb.DecodeControlBlock {
    const kv_rows = prompt_rows + @as(u32, s.emitted);
    var block: cb.DecodeControlBlock = .{
        .setup = .{
            .ring = 0,
            .kv_table = 0,
            .seed = 0,
            .ring_slots = slots,
            .vocab = vocab,
            .page_rows = page_rows,
            .kv_pages = s.kv_pages,
            .budget = budget,
            .burst_rounds = burst_rounds,
            .window = window,
            .stop_count = @intFromBool(s.stop_at != null),
        },
        .device = .{
            .state = cb.stateWord(s.launch, s.phase),
            .head = s.head,
            .emitted = s.emitted,
            .rounds = s.rounds,
            .draw_at = kv_rows + 1,
            .kv_rows = kv_rows,
            .pending = s.emitted,
            .fault = if (s.phase == .fault) @backingInt(cb.Fault.nonfinite) else 0,
            .undrafted = @intFromBool(s.undrafted),
        },
        .host = .{ .tail = s.seen_tail, .yield = @intFromBool(s.yield), .cancel = @intFromBool(s.cancel) },
    };
    if (s.stop_at) |k| block.setup.stops[0] = k + 1;
    return block;
}

/// Holds the device's ring stores in flight, and notices one aimed at a record the host has not taken.
const Stores = struct {
    s: *Point,

    pub fn put(self: Stores, index: u32, word: u32) void {
        const slot = index % slots;
        if (index -% self.s.tail >= slots or self.s.flying[slot] != 0) self.s.broken = .overwrote_unread;
        self.s.flying[slot] = word;
    }
};

/// One round encoded for `launch`: `good` right drafts, then a wrong one whose own row is nonfinite when `wild`.
fn deviceRound(s: *Point, launch: u24, good: u8, wild: bool) !void {
    var block = blockOf(s.*);
    const device = &block.device;
    const stores: Stores = .{ .s = s };
    const rows = round.open(&block.setup, device, &block.host, launch, good + 2, stores);
    if (rows > 0) {
        var tokens: [window]u32 = undefined;
        var parents: [window]i32 = undefined;
        var picks: [window]tree_round.Pick = undefined;
        for (0..rows) |r| {
            const k = s.emitted + @as(u8, @intCast(r));
            tokens[r] = if (r <= good) k else decoy;
            parents[r] = @as(i32, @intCast(r)) - 1;
            const nonfinite = s.fault_at == k or (wild and r == good + 1);
            picks[r] = if (nonfinite) .{ .nonfinite = 1 } else .{ .token = k + 1 };
        }
        const stops = block.setup.stops[0..block.setup.stop_count];
        const verdict = try tree_round.oracle(device.round, tokens[0..rows], parents[0..rows], picks[0..rows], stops);
        round.commit(&block.setup, device, launch, &verdict, stores);
    }
    const kept = device.emitted - s.emitted;
    const kv_rows = prompt_rows + device.emitted;
    const counted = device.kv_rows == kv_rows and device.draw_at == kv_rows + 1 and device.pending == device.emitted;
    const granted = kv_rows <= @as(u32, s.kv_pages) * page_rows;
    if (!counted or !granted or @popCount(device.accept_mask) != kept) s.broken = .counters_apart;
    s.phase = std.enums.fromInt(cb.Phase, device.state & 0xff) orelse return error.NoSuchPhase;
    s.head = @intCast(device.head);
    s.emitted = @intCast(device.emitted);
    s.rounds = @intCast(device.rounds);
    s.undrafted = device.undrafted != 0;
}

/// The host's handle as it stands in `s`, over a block and a ring it may change.
fn streamOf(s: Point, block: *cb.DecodeControlBlock, words: []u32) host.Stream {
    block.host.tail = s.tail;
    return .{
        .block = block,
        .words = words,
        .stage = .launched,
        .launch = s.launch,
        .delivered = s.delivered,
        .end = s.end,
    };
}

fn hostDrain(s: *Point, most: usize) !void {
    var block = blockOf(s.*);
    var words = s.words;
    var stream = streamOf(s.*, &block, &words);
    var out: [slots]u32 = undefined;
    const got = try stream.drain(out[0..most]);
    for (got.tokens, s.delivered..) |id, k| {
        if (id != k + 1) s.broken = .wrong_token;
    }
    s.tail = @intCast(block.host.tail);
    s.delivered = @intCast(stream.delivered);
    s.end = stream.end;
}

/// Takes the slot's word at face value, as the two mistaken consumers do.
fn readUnchecked(s: *Point) void {
    const word = s.words[s.tail % slots];
    if ((word >> 24) & 1 != 0) {
        s.end = std.enums.fromInt(cb.Phase, word & 0xff);
    } else {
        s.delivered += 1;
        if (word & 0xff_ffff != s.delivered) s.broken = .wrong_token;
    }
    s.tail += 1;
}

/// The launch has completed: settle it, then arm the next one with a page more if the last is full.
fn hostRelaunch(s: *Point) !void {
    var block = blockOf(s.*);
    var words = s.words;
    var stream = streamOf(s.*, &block, &words);
    const settled = stream.settle() catch {
        s.broken = .unsettled;
        return;
    };
    const full = @as(u32, s.kv_pages) * page_rows <= settled.kv_rows;
    const kv_pages = s.kv_pages + @intFromBool(full);
    const launch = stream.arm(kv_pages) catch |err| switch (err) {
        error.StreamOver, error.Cancelled => {
            s.over = true;
            return;
        },
        else => return err,
    };
    s.launch = @intCast(launch);
    s.phase = .running;
    s.rounds = @intCast(block.device.rounds);
    s.kv_pages = kv_pages;
    s.seen_tail = s.tail;
    s.yield = block.host.yield != 0;
    s.end = stream.end;
}

/// Grows with every move and is bounded, so no schedule runs for ever.
fn progress(s: Point) u32 {
    var landed: u32 = s.head;
    for (s.flying) |word| landed -= @intFromBool(word != 0);
    const launched = @as(u32, s.launch) * (burst_rounds + 2) + s.rounds + @intFromBool(s.phase.halted());
    return launched + landed + s.tail + s.seen_tail + (2 - s.yields - s.cancels) + @intFromBool(s.over);
}

const Schedules = struct {
    pub const State = Point;
    pub const Action = Move;

    pub fn next(s: Point, out: *mc.Successors(Point, Move)) !void {
        reached[@backingInt(s.phase)] = true;
        if (s.over) return;
        if (s.phase == .running) for (0..window) |good| for ([_]bool{ false, true }) |wild| {
            var to = s;
            try deviceRound(&to, s.launch, @intCast(good), wild);
            try emit(out, s, .{ .kind = .round, .n = @intCast(good), .wild = wild }, to);
        };
        for ([_]u24{ s.launch - 1, s.launch }) |launch| {
            if (launch == s.launch and s.phase == .running) continue;
            var to = s;
            try deviceRound(&to, launch, 1, false);
            if (std.meta.eql(to, s)) continue;
            to.broken = .leftover_ran;
            try emit(out, s, .{ .kind = .leftover }, to);
        }
        for (s.flying, 0..) |word, slot| if (word != 0) {
            var to = s;
            to.words[slot] = word;
            to.flying[slot] = 0;
            try emit(out, s, .{ .kind = .land, .n = @intCast(slot) }, to);
        };
        if (s.end == null) try consume(s, out);
        if (s.seen_tail < s.tail) {
            var to = s;
            to.seen_tail = s.tail;
            try emit(out, s, .{ .kind = .tail_seen }, to);
        }
        if (s.yields > 0) {
            var to = s;
            to.yields -= 1;
            to.yield = true;
            try emit(out, s, .{ .kind = .yield }, to);
        }
        if (s.cancels > 0) {
            var to = s;
            to.cancels -= 1;
            to.cancel = true;
            try emit(out, s, .{ .kind = .cancel }, to);
        }
        if (s.end != null and s.phase.halted() and std.mem.allEqual(u32, &s.flying, 0)) {
            var to = s;
            try hostRelaunch(&to);
            try emit(out, s, .{ .kind = .relaunch }, to);
        }
    }

    fn consume(s: Point, out: *mc.Successors(Point, Move)) !void {
        const word = s.words[s.tail % slots];
        switch (s.consumer) {
            .shipped => for ([_]u8{ 1, slots }) |most| {
                var to = s;
                try hostDrain(&to, most);
                if (to.tail != s.tail) try emit(out, s, .{ .kind = .drain, .n = most }, to);
            },
            .trusts_any_word => if (word != 0) {
                var to = s;
                readUnchecked(&to);
                try emit(out, s, .{ .kind = .read }, to);
            },
            .frees_before_reading => {
                var to = s;
                if (s.seen_tail > s.tail) {
                    readUnchecked(&to);
                    try emit(out, s, .{ .kind = .read }, to);
                } else if ((try ring.decode(word, s.tail, slots)) != null) {
                    to.seen_tail = s.tail + 1;
                    try emit(out, s, .{ .kind = .free }, to);
                }
            },
        }
    }

    fn emit(out: *mc.Successors(Point, Move), from: Point, move: Move, to: Point) !void {
        var checked = to;
        if (to.broken == null and progress(to) <= progress(from)) checked.broken = .no_progress;
        try out.emit(move, checked);
    }

    pub fn invariant(s: Point) ?[]const u8 {
        if (s.broken) |broken| return @tagName(broken);
        const want = serial(s);
        if (s.delivered > want.tokens) return "token_past_the_end";
        if (!s.over) return null;
        const end = s.end orelse return "over_without_an_end";
        if (end == .cancelled or end.resumable()) return if (s.cancel) null else "stopped_early";
        return if (s.delivered == want.tokens and end == want.end) null else "wrong_end";
    }

    pub fn isTerminalAllowed(s: Point) bool {
        return s.over;
    }
};

const gpa = std.testing.allocator;
const bounds: mc.Config = .{ .max_states = 1 << 18, .max_depth = 256 };

/// Searches every schedule from `first` and prints the shortest one that breaks an invariant or gets stuck.
fn expectSound(first: Point) !void {
    const result = try mc.explore(Schedules, gpa, first, bounds);
    defer result.deinit(gpa);
    switch (result) {
        .ok => |stats| try std.testing.expectEqual(@as(usize, 0), stats.depth_cut),
        .invariant_failed, .deadlock => |failure| {
            std.debug.print("{s} after:\n", .{failure.reason});
            for (failure.trace.actions) |move| std.debug.print("  {any}\n", .{move});
            return error.ScheduleBroken;
        },
        .state_limit_exceeded => return error.TooManyStates,
    }
}

test "every schedule delivers the serial reply once and in order, ends as serial steps end, and finishes" {
    reached = @splat(false);
    try expectSound(.{ .cancels = 1 });
    for (0..budget) |k| {
        const at: u8 = @intCast(k);
        try expectSound(.{ .stop_at = at });
        try expectSound(.{ .fault_at = at });
    }
    for (std.enums.values(cb.Phase)) |phase| {
        if (phase.halted() and !reached[@backingInt(phase)]) return error.HaltNeverReached;
    }
}

test "the search finds a consumer that trusts any word, and one that frees a slot before reading it" {
    for ([_]Consumer{ .trusts_any_word, .frees_before_reading }) |consumer| {
        const result = try mc.explore(Schedules, gpa, .{ .consumer = consumer }, bounds);
        defer result.deinit(gpa);
        try std.testing.expect(result == .invariant_failed);
    }
}

test "the search starts from the block that open and arm leave" {
    var block: cb.DecodeControlBlock = undefined;
    var words: [slots]u32 = undefined;
    var stream = try host.Stream.open(&block, &words, .{
        .ring_address = 0,
        .table_address = 0,
        .vocab = vocab,
        .page_rows = page_rows,
        .budget = budget,
        .burst_rounds = burst_rounds,
        .window = window,
        .stops = &.{3},
        .kv_rows = prompt_rows,
        .pending = 0,
    });
    const first: Point = .{ .stop_at = 2 };
    try std.testing.expectEqual(@as(u24, first.launch), try stream.arm(first.kv_pages));
    const start = blockOf(first);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&start), std.mem.asBytes(&block));
    try std.testing.expectEqualSlices(u32, &first.words, &words);
}
