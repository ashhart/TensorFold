//! The ring, the gate, the commit and the host's handle at their edges: wraps, refusals, halts and faults.
const std = @import("std");
const cb = @import("control_block.zig");
const host = @import("host.zig");
const ring = @import("ring.zig");
const round = @import("round.zig");
const tree_round = @import("../tree_round.zig");
const t = std.testing;

const page_rows = 8;
const options: host.Options = .{
    .ring_address = 0,
    .table_address = 0,
    .vocab = 100,
    .page_rows = page_rows,
    .budget = 50,
    .burst_rounds = 4,
    .window = 5,
    .stops = &.{ 7, 9 },
    .kv_rows = 2,
    .pending = 1,
};

test "a ring's laps keep its records apart across the index wrap" {
    var words: [4]u32 = undefined;
    const slots: ring.Slots = .{ .words = &words };
    var tail: u32 = 0xffff_fffa;
    var head = tail;
    for (0..4) |i| {
        const earlier = head - 4 + @as(u32, @intCast(i));
        slots.put(earlier, ring.encode(earlier, 4, .{ .token = 99 }));
    }
    const consumer: ring.Consumer = .{ .words = &words, .tail = &tail };
    var out: [8]u32 = undefined;
    var sent: u32 = 0;
    for (0..12) |turn| {
        const first = sent;
        for (0..turn % 5) |_| {
            slots.put(head, ring.encode(head, 4, .{ .token = sent }));
            head +%= 1;
            sent += 1;
        }
        const got = try consumer.drain(&out);
        try t.expectEqual(@as(usize, turn % 5), got.tokens.len);
        for (got.tokens, first..) |id, want| try t.expectEqual(@as(u32, @intCast(want)), id);
        try t.expect(got.end == null and tail == head);
    }
}

test "a drain stops at the end record, leaves what does not fit, and refuses a phase that ends nothing" {
    var words: [8]u32 = @splat(0);
    var tail: u32 = 0;
    const slots: ring.Slots = .{ .words = &words };
    const consumer: ring.Consumer = .{ .words = &words, .tail = &tail };
    for (0..3) |i| slots.put(@intCast(i), ring.encode(@intCast(i), 8, .{ .token = @intCast(10 + i) }));
    slots.put(3, ring.encode(3, 8, .{ .end = .kv_full }));
    slots.put(4, ring.encode(4, 8, .{ .token = 13 }));
    var out: [3]u32 = undefined;
    const tokens = try consumer.drain(&out);
    try t.expectEqualSlices(u32, &.{ 10, 11, 12 }, tokens.tokens);
    try t.expect(tokens.end == null and tail == 3);
    const end = try consumer.drain(&out);
    try t.expect(end.tokens.len == 0 and end.end.? == .kv_full and tail == 4);
    try t.expectError(error.BadRingRecord, ring.decode(ring.encode(0, 8, .{ .end = .running }), 0, 8));
    try t.expectError(error.BadRingRecord, ring.decode(ring.encode(0, 8, .{ .end = .fault }) + 1, 0, 8));
}

test "open names each thing it refuses" {
    const Edit = struct {
        fn refuse(want: anyerror, slots: usize, o: host.Options) !void {
            var block: cb.DecodeControlBlock = undefined;
            var words: [8]u32 = undefined;
            try t.expectError(want, host.Stream.open(&block, words[0..slots], o));
        }
    };
    try Edit.refuse(error.BadRingSize, 1, options);
    try Edit.refuse(error.BadRingSize, 6, options);
    var o = options;
    o.vocab = cb.max_vocab + 1;
    try Edit.refuse(error.BadVocab, 8, o);
    o = options;
    o.pending = o.vocab;
    try Edit.refuse(error.BadPendingToken, 8, o);
    o = options;
    o.page_rows = 0;
    try Edit.refuse(error.BadPageRows, 8, o);
    o = options;
    o.budget = 0;
    try Edit.refuse(error.NothingToDecode, 8, o);
    o = options;
    o.window = tree_round.max_rows + 1;
    try Edit.refuse(error.BadWindow, 8, o);
    o = options;
    o.stops = &.{100};
    try Edit.refuse(error.BadStopToken, 8, o);
    const many: [cb.max_stops + 1]u32 = @splat(3);
    o.stops = &many;
    try Edit.refuse(error.TooManyStops, 8, o);
}

/// Runs one round over the pending row alone, whose pick is `token`.
fn single(block: *cb.DecodeControlBlock, words: []u32, launch: u24, token: u32) !void {
    const slots: ring.Slots = .{ .words = words };
    if (round.open(&block.setup, &block.device, &block.host, launch, 1, slots) == 0) return;
    const stops = block.setup.stops[0..block.setup.stop_count];
    const picks = [_]tree_round.Pick{.{ .token = token }};
    const verdict = try tree_round.oracle(block.device.round, &.{block.device.pending}, &.{-1}, &picks, stops);
    round.commit(&block.setup, &block.device, launch, &verdict, slots);
}

test "arm and settle refuse to run out of order or past the stream's end" {
    var block: cb.DecodeControlBlock = undefined;
    var words: [8]u32 = undefined;
    var out: [8]u32 = undefined;
    var stream = try host.Stream.open(&block, &words, options);
    try t.expectError(error.NothingLaunched, stream.settle());
    try t.expectError(error.NoKvRoom, stream.arm(0));
    try t.expectError(error.TooManyPages, stream.arm(1 << 29));
    const first = try stream.arm(2);
    try t.expectError(error.LaunchNotSettled, stream.arm(2));
    for ([_]u32{ 11, 12, 13 }) |token| try single(&block, &words, first, token);
    try t.expectEqualSlices(u32, &.{ 11, 12, 13 }, (try stream.drain(&out)).tokens);
    try t.expectError(error.EndNotDrained, stream.settle());
    try single(&block, &words, first, 14);
    try t.expectEqual(cb.Phase.burst_done, (try stream.drain(&out)).end.?);
    block.device.emitted += 1;
    try t.expectError(error.BlockDisagrees, stream.settle());
    block.device.emitted -= 1;
    const settled = try stream.settle();
    try t.expect(settled.kv_rows == 6 and settled.draw_at == 7 and settled.pending == 14 and settled.emitted == 4);
    try t.expectError(error.PagesTakenBack, stream.arm(1));
    const second = try stream.arm(2);
    try single(&block, &words, second, 9);
    const last = try stream.drain(&out);
    try t.expectEqualSlices(u32, &.{9}, last.tokens);
    try t.expectEqual(cb.Phase.eos, (try stream.settle()).phase);
    try t.expectError(error.StreamOver, stream.arm(2));
}

test "a gate with every reason to halt takes cancel, then yield, then the ring, then the cache" {
    for ([_]cb.Phase{ .cancelled, .yielded, .ring_full, .kv_full }, 0..) |phase, passed| {
        var block: cb.DecodeControlBlock = undefined;
        var words: [4]u32 = undefined;
        var stream = try host.Stream.open(&block, &words, options);
        const launch = try stream.arm(1);
        if (passed < 1) stream.cancel();
        if (passed < 2) stream.requestYield();
        if (passed < 3) block.device.head = 3;
        block.device.kv_rows = page_rows;
        const slots: ring.Slots = .{ .words = &words };
        try t.expectEqual(@as(u32, 0), round.open(&block.setup, &block.device, &block.host, launch, 5, slots));
        try t.expectEqual(cb.stateWord(launch, phase), block.device.state);
    }
}

test "a gate opens no more rows than the window, the budget, the ring and the cache allow" {
    const Limit = struct {
        head: u32 = 0,
        emitted: u32 = 0,
        kv_rows: u32 = 0,
        undrafted: u32 = 0,
        drafted: u32 = 9,
        rows: u32,
    };
    for ([_]Limit{
        .{ .rows = 5 },
        .{ .drafted = 0, .rows = 1 },
        .{ .drafted = 3, .rows = 3 },
        .{ .emitted = 46, .rows = 4 },
        .{ .head = 5, .rows = 2 },
        .{ .kv_rows = 5, .rows = 3 },
        .{ .undrafted = 1, .rows = 1 },
    }) |limit| {
        var block: cb.DecodeControlBlock = undefined;
        var words: [8]u32 = undefined;
        var stream = try host.Stream.open(&block, &words, options);
        const launch = try stream.arm(1);
        block.device.head = limit.head;
        block.device.emitted = limit.emitted;
        block.device.kv_rows = limit.kv_rows;
        block.device.undrafted = limit.undrafted;
        const slots: ring.Slots = .{ .words = &words };
        const rows = round.open(&block.setup, &block.device, &block.host, launch, limit.drafted, slots);
        try t.expectEqual(limit.rows, rows);
        const match: tree_round.Match = .{ .rows = rows, .vocab = 100, .budget = 50 - limit.emitted, .eos_count = 2 };
        try t.expectEqual(match, block.device.round);
    }
}

test "one round can keep all 64 rows" {
    const rows = tree_round.max_rows;
    var block: cb.DecodeControlBlock = undefined;
    var words: [128]u32 = undefined;
    var out: [128]u32 = undefined;
    var o = options;
    o.budget = 80;
    o.window = rows;
    o.stops = &.{};
    var stream = try host.Stream.open(&block, &words, o);
    const launch = try stream.arm(16);
    var tokens: [rows]u32 = undefined;
    var parents: [rows]i32 = undefined;
    var picks: [rows]tree_round.Pick = undefined;
    for (&tokens, &parents, &picks, 0..) |*token, *parent, *pick, r| {
        token.* = options.pending + @as(u32, @intCast(r));
        parent.* = @as(i32, @intCast(r)) - 1;
        pick.* = .{ .token = token.* + 1 };
    }
    const slots: ring.Slots = .{ .words = &words };
    try t.expectEqual(@as(u32, rows), round.open(&block.setup, &block.device, &block.host, launch, rows, slots));
    const verdict = try tree_round.oracle(block.device.round, &tokens, &parents, &picks, &.{});
    round.commit(&block.setup, &block.device, launch, &verdict, slots);
    try t.expectEqual(@as(u64, std.math.maxInt(u64)), block.device.accept_mask);
    const got = try stream.drain(&out);
    try t.expectEqual(@as(usize, rows), got.tokens.len);
    for (got.tokens, picks) |id, pick| try t.expectEqual(pick.token, id);
}

test "a verdict no correct kernel gives faults the stream by name and publishes no token" {
    const invalid = @backingInt(tree_round.Stop.invalid);
    const Verdict = struct { result: tree_round.Result, fault: cb.Fault };
    for ([_]Verdict{
        .{ .result = .{ .status = 99 }, .fault = .bad_result },
        .{ .result = .{}, .fault = .bad_result },
        .{ .result = .{ .status = @backingInt(tree_round.Status.bad_tree), .stop = invalid }, .fault = .bad_tree },
        .{ .result = .{ .status = @backingInt(tree_round.Status.bad_pick), .stop = invalid }, .fault = .bad_pick },
    }) |verdict| {
        var block: cb.DecodeControlBlock = undefined;
        var words: [8]u32 = undefined;
        var out: [8]u32 = undefined;
        var stream = try host.Stream.open(&block, &words, options);
        const launch = try stream.arm(1);
        const slots: ring.Slots = .{ .words = &words };
        try t.expectEqual(@as(u32, 4), round.open(&block.setup, &block.device, &block.host, launch, 4, slots));
        round.commit(&block.setup, &block.device, launch, &verdict.result, slots);
        const got = try stream.drain(&out);
        try t.expect(got.tokens.len == 0 and got.end.? == .fault);
        const settled = try stream.settle();
        try t.expect(settled.fault == verdict.fault and settled.kv_rows == options.kv_rows and settled.emitted == 0);
        try t.expectError(error.StreamOver, stream.arm(1));
    }
}
