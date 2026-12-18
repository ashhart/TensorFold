//! Owner ask 3 (PR 5102): a second live stream is refused at admission, unaffected first run; bytes stay identical.
const std = @import("std");
const Stream = @import("stream.zig").Stream;
const dr = @import("drafter.zig");
const be = @import("backend.zig");
const fixture = @import("drafted_test.zig");
const fake = @import("fake.zig");
const sm = @import("stream.zig");
const Config = @import("config.zig").Config;
const Engine = @import("engine.zig").Engine;
const SuffixLookup = @import("proposer.zig").SuffixLookup;
const Drafted = @import("drafted.zig").Drafted;

const gpa = std.testing.allocator;

test "a second drafted stream is refused at admission; the first stays alive and byte-identical" {
    // the live request's own tokens: the same drafted case runs alone under the wrapper
    const solo = try fixture.run(&.{.{ .prompt = &fixture.p1 }}, .wrapped, false);
    defer fixture.freeOut(solo);

    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var head: fixture.FakeDrafter = .{ .facts_ = .{ .depth = 6, .step_ms = 0.5, .one_stream = true } };
    defer head.deinit();
    var wrapped = try Drafted.init(gpa, target.backend(), head.drafter());
    defer wrapped.deinit();
    const m = fixture.base();
    var cfg = try Config.init(gpa, wrapped.facts(m), 16, 15);
    defer cfg.deinit(gpa);
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
    defer engine.deinit();

    var pa = try SuffixLookup.init(gpa, .{ .min_match = 4 });
    defer pa.deinit();
    var a = try sm.Stream.init(gpa, .{ .id = "a", .prompt = &fixture.p1, .max_new = 40, .eos = &.{96}, .proposer = pa.proposer() });
    defer a.deinit(gpa);
    try engine.addStream(&a); // the live drafted request: its prompt pass ran, the drafter opened it

    // the second request's whole cost is the refusal: no target launch, no drafter open, and the

    // live stream's lane exactly as it stood (the old shape rejected it inside target forward,

    // after partial work, taking the active request down with it).
    const prefills = target.prefill_count;
    var pb = try SuffixLookup.init(gpa, .{ .min_match = 4 });
    defer pb.deinit();
    var b = try sm.Stream.init(gpa, .{ .id = "b", .prompt = &fixture.p2, .max_new = 40, .eos = &.{96}, .proposer = pb.proposer() });
    defer b.deinit(gpa);
    try std.testing.expectError(error.DrafterBusy, engine.addStream(&b));
    try std.testing.expectEqual(prefills, target.prefill_count); // no launch for b, and none replayed for a
    try std.testing.expectEqual(@as(u32, 1), head.opens);
    try std.testing.expectEqual(@as(usize, 1), wrapped.lanes.count()); // a lives on, untouched

    while (engine.activeCount() > 0) try engine.step();
    try std.testing.expect(a.finished);
    try std.testing.expectEqualSlices(u32, solo.tokens[0], a.emitted()); // byte-identical

    // the lane freed with the live request: the next request is admitted and drafts fine
    var pc = try SuffixLookup.init(gpa, .{ .min_match = 4 });
    defer pc.deinit();
    var c = try sm.Stream.init(gpa, .{ .id = "c", .prompt = &fixture.p2, .max_new = 40, .eos = &.{96}, .proposer = pc.proposer() });
    defer c.deinit(gpa);
    try engine.addStream(&c);
    while (engine.activeCount() > 0) try engine.step();
    try std.testing.expect(c.finished);
    const plain = try fixture.run(&.{.{ .prompt = &fixture.p2, .drafts = false }}, .plain, false);
    defer fixture.freeOut(plain);
    try std.testing.expectEqualSlices(u32, plain.tokens[0], c.emitted()); // drafted equals one-token decode
}

test "admission is inert without the drafter's one-stream fact" {
    for ([_]bool{ false, true }) |batched| {
        const both = try fixture.run(&.{ .{ .prompt = &fixture.p1 }, .{ .prompt = &fixture.p2 } }, .wrapped, batched);
        defer fixture.freeOut(both);
        const one = try fixture.run(&.{.{ .prompt = &fixture.p1, .drafts = false }}, .plain, false);
        defer fixture.freeOut(one);
        const two = try fixture.run(&.{.{ .prompt = &fixture.p2, .drafts = false }}, .plain, false);
        defer fixture.freeOut(two);
        // no one_stream fact: both streams draft side by side, each still reaching its own decode
        try std.testing.expectEqualSlices(u32, one.tokens[0], both.tokens[0]);
        try std.testing.expectEqualSlices(u32, two.tokens[0], both.tokens[1]);
        try std.testing.expectEqual(@as(u32, 2), both.head.opens);
    }
}
// Maintainer mixture ask A2 (PR 5102): the one-stream guard refuses BOTH mixture orders —

// an undrafted newcomer beside a drafted walk, and a drafted newcomer beside an undrafted

// one — before any target work, and the incumbent's completion tokens stay byte-identical.

test "an undrafted newcomer is refused beside a drafted walk; the incumbent byte-identical" {
    const solo = try fixture.run(&.{.{ .prompt = &fixture.p1 }}, .wrapped, false);
    defer fixture.freeOut(solo);

    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var head: fixture.FakeDrafter = .{ .facts_ = .{ .depth = 6, .step_ms = 0.5, .one_stream = true } };
    defer head.deinit();
    var wrapped = try Drafted.init(gpa, target.backend(), head.drafter());
    defer wrapped.deinit();
    const m = fixture.base();
    var cfg = try Config.init(gpa, wrapped.facts(m), 16, 15);
    defer cfg.deinit(gpa);
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
    defer engine.deinit();

    var pa = try SuffixLookup.init(gpa, .{ .min_match = 4 });
    defer pa.deinit();
    var a = try sm.Stream.init(gpa, .{ .id = "a", .prompt = &fixture.p1, .max_new = 40, .eos = &.{96}, .proposer = pa.proposer() });
    defer a.deinit(gpa);
    try engine.addStream(&a); // the drafted incumbent: the drafter opened it

    const prefills = target.prefill_count;
    var pb = try SuffixLookup.init(gpa, .{ .min_match = 4 });
    defer pb.deinit();
    var b = try sm.Stream.init(gpa, .{ .id = "b", .prompt = &fixture.p2, .max_new = 40, .eos = &.{96}, .drafts = false, .proposer = pb.proposer() });
    defer b.deinit(gpa);
    try std.testing.expectError(error.DrafterBusy, engine.addStream(&b)); // the mixture refused before any target work
    try std.testing.expectEqual(prefills, target.prefill_count); // no launch for b, and none replayed for a
    try std.testing.expectEqual(@as(u32, 1), head.opens);
    try std.testing.expectEqual(@as(usize, 1), wrapped.lanes.count()); // a lives on, untouched

    while (engine.activeCount() > 0) try engine.step();
    try std.testing.expect(a.finished);
    try std.testing.expectEqualSlices(u32, solo.tokens[0], a.emitted()); // byte-identical

    // it ended: an undrafted newcomer is admitted (recovery unchanged for either kind)
    var pc = try SuffixLookup.init(gpa, .{ .min_match = 4 });
    defer pc.deinit();
    var c = try sm.Stream.init(gpa, .{ .id = "c", .prompt = &fixture.p2, .max_new = 40, .eos = &.{96}, .drafts = false, .proposer = pc.proposer() });
    defer c.deinit(gpa);
    try engine.addStream(&c);
    while (engine.activeCount() > 0) try engine.step();
    try std.testing.expect(c.finished);
    const plain = try fixture.run(&.{.{ .prompt = &fixture.p2, .drafts = false }}, .plain, false);
    defer fixture.freeOut(plain);
    try std.testing.expectEqualSlices(u32, plain.tokens[0], c.emitted());
}

test "a drafted newcomer is refused beside a live undrafted stream; the incumbent byte-identical" {
    const solo = try fixture.run(&.{.{ .prompt = &fixture.p1, .drafts = false }}, .plain, false);
    defer fixture.freeOut(solo);

    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var head: fixture.FakeDrafter = .{ .facts_ = .{ .depth = 6, .step_ms = 0.5, .one_stream = true } };
    defer head.deinit();
    var wrapped = try Drafted.init(gpa, target.backend(), head.drafter());
    defer wrapped.deinit();
    const m = fixture.base();
    var cfg = try Config.init(gpa, wrapped.facts(m), 16, 15);
    defer cfg.deinit(gpa);
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
    defer engine.deinit();

    var pa = try SuffixLookup.init(gpa, .{ .min_match = 4 });
    defer pa.deinit();
    var a = try sm.Stream.init(gpa, .{ .id = "a", .prompt = &fixture.p1, .max_new = 40, .eos = &.{96}, .drafts = false, .proposer = pa.proposer() });
    defer a.deinit(gpa);
    try engine.addStream(&a); // the undrafted incumbent: the drafter never engages

    const prefills = target.prefill_count;
    var pb = try SuffixLookup.init(gpa, .{ .min_match = 4 });
    defer pb.deinit();
    var b = try sm.Stream.init(gpa, .{ .id = "b", .prompt = &fixture.p2, .max_new = 40, .eos = &.{96}, .proposer = pb.proposer() });
    defer b.deinit(gpa);
    try std.testing.expectError(error.DrafterBusy, engine.addStream(&b)); // the same refusal, reversed mixture order
    try std.testing.expectEqual(prefills, target.prefill_count); // no launch for b, and none replayed for a
    try std.testing.expectEqual(@as(u32, 0), head.opens);
    try std.testing.expectEqual(@as(usize, 0), wrapped.lanes.count());

    while (engine.activeCount() > 0) try engine.step();
    try std.testing.expect(a.finished);
    try std.testing.expectEqualSlices(u32, solo.tokens[0], a.emitted()); // the incumbent byte-identical

    // it ended: a drafted newcomer is admitted and drafts fine (recovery unchanged)
    var pc = try SuffixLookup.init(gpa, .{ .min_match = 4 });
    defer pc.deinit();
    var c = try sm.Stream.init(gpa, .{ .id = "c", .prompt = &fixture.p2, .max_new = 40, .eos = &.{96}, .proposer = pc.proposer() });
    defer c.deinit(gpa);
    try engine.addStream(&c);
    while (engine.activeCount() > 0) try engine.step();
    try std.testing.expect(c.finished);
    const plain = try fixture.run(&.{.{ .prompt = &fixture.p2, .drafts = false }}, .plain, false);
    defer fixture.freeOut(plain);
    try std.testing.expectEqualSlices(u32, plain.tokens[0], c.emitted()); // drafted equals one-token decode
}

// Maintainer ask 1 (PR 5102 leg F1): refuse the second undrafted request at admission; incumbent byte-identical.
test "a second undrafted request is refused before target work under a one_stream drafter" {
    const solo = try fixture.run(&.{.{ .prompt = &fixture.p1, .drafts = false }}, .plain, false);
    defer fixture.freeOut(solo);

    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var head: fixture.FakeDrafter = .{ .facts_ = .{ .depth = 6, .step_ms = 0.5, .one_stream = true } };
    defer head.deinit();
    var wrapped = try Drafted.init(gpa, target.backend(), head.drafter());
    defer wrapped.deinit();
    const m = fixture.base();
    var cfg = try Config.init(gpa, wrapped.facts(m), 16, 15);
    defer cfg.deinit(gpa);
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
    defer engine.deinit();

    var pa = try SuffixLookup.init(gpa, .{ .min_match = 4 });
    defer pa.deinit();
    var a = try sm.Stream.init(gpa, .{ .id = "a", .prompt = &fixture.p1, .max_new = 40, .eos = &.{96}, .drafts = false, .proposer = pa.proposer() });
    defer a.deinit(gpa);
    try engine.addStream(&a); // the undrafted incumbent alone: no drafter open

    const prefills = target.prefill_count;
    var pb = try SuffixLookup.init(gpa, .{ .min_match = 4 });
    defer pb.deinit();
    var b = try sm.Stream.init(gpa, .{ .id = "b", .prompt = &fixture.p2, .max_new = 40, .eos = &.{96}, .drafts = false, .proposer = pb.proposer() });
    defer b.deinit(gpa);
    try std.testing.expectError(error.DrafterBusy, engine.addStream(&b)); // refused whole, before target work
    try std.testing.expectEqual(prefills, target.prefill_count); // no launch for b, and none replayed for a
    try std.testing.expectEqual(@as(u32, 0), head.opens);
    try std.testing.expectEqual(@as(usize, 0), wrapped.lanes.count());

    while (engine.activeCount() > 0) try engine.step();
    try std.testing.expect(a.finished);
    try std.testing.expectEqualSlices(u32, solo.tokens[0], a.emitted()); // the incumbent byte-identical

    // the incumbent ended: a later undrafted request is admitted (recovery unchanged for either kind)
    var pc = try SuffixLookup.init(gpa, .{ .min_match = 4 });
    defer pc.deinit();
    var c = try sm.Stream.init(gpa, .{ .id = "c", .prompt = &fixture.p2, .max_new = 40, .eos = &.{96}, .drafts = false, .proposer = pc.proposer() });
    defer c.deinit(gpa);
    try engine.addStream(&c);
    while (engine.activeCount() > 0) try engine.step();
    try std.testing.expect(c.finished);
    const plain = try fixture.run(&.{.{ .prompt = &fixture.p2, .drafts = false }}, .plain, false);
    defer fixture.freeOut(plain);
    try std.testing.expectEqualSlices(u32, plain.tokens[0], c.emitted()); // undrafted equals its solo run
}

test "two undrafted streams still serve fine without the one-stream fact: the gate never engages" {
    const one = try fixture.run(&.{.{ .prompt = &fixture.p1, .drafts = false }}, .plain, false);
    defer fixture.freeOut(one);
    const two = try fixture.run(&.{.{ .prompt = &fixture.p2, .drafts = false }}, .plain, false);
    defer fixture.freeOut(two);
    const both = try fixture.run(&.{ .{ .prompt = &fixture.p1, .drafts = false }, .{ .prompt = &fixture.p2, .drafts = false } }, .wrapped, false);
    defer fixture.freeOut(both);
    try std.testing.expectEqualSlices(u32, one.tokens[0], both.tokens[0]); // undrafted-main parity under the wrapper
    try std.testing.expectEqualSlices(u32, two.tokens[0], both.tokens[1]);
    try std.testing.expectEqual(@as(u32, 0), both.head.opens); // the gate inert: no refusal, no drafter open
}

test "draft_round fuses absorb and hold" {
    const Mock = struct {
        rounds: u32 = 0,
        absorbs: u32 = 0,
        holds: u32 = 0,
        rows: [4]u32 = .{ 1, 2, 3, 4 },
        fn cast(ptr: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ptr));
        }
        fn taps(_: *anyopaque) []const u32 {
            return &.{0};
        }
        fn facts(_: *anyopaque) dr.Facts {
            return .{ .depth = 2, .step_ms = 0.5 };
        }
        fn open(_: *anyopaque, _: *Stream) anyerror!void {}
        fn absorb(ptr: *anyopaque, _: []const dr.Absorb) anyerror!void {
            cast(ptr).absorbs += 1;
        }
        fn hold(ptr: *anyopaque, _: []const dr.Hold) anyerror!void {
            cast(ptr).holds += 1;
        }
        fn draftRound(ptr: *anyopaque, absorbs: []const dr.Absorb, holds: []const dr.Hold) anyerror!void {
            const m = cast(ptr);
            m.rounds += 1;
            try std.testing.expectEqual(@as(usize, 1), absorbs.len);
            try std.testing.expectEqual(@as(usize, 1), holds.len);
        }
        fn held(_: *anyopaque, _: []const *Stream, _: []const []u32) anyerror!void {}
        fn release(_: *anyopaque, _: *Stream) void {}
        fn prefill(_: *anyopaque, _: *Stream) anyerror!void {}
        fn prefillFeatures(ptr: *anyopaque, s: *Stream, _: []const u32, sink: be.FeatureSink) anyerror!void {
            const m = cast(ptr);
            try sink.take(sink.ptr, s, .{ .buffer = @intFromPtr(&m.rows), .rows = 4, .row_bytes = 4, .space = .host, .dtype = .u32 }, 0);
        }
        fn features(ptr: *anyopaque, _: *Stream, _: []const u32, _: u64, n: u32) anyerror!be.Features {
            return .{ .buffer = @intFromPtr(&cast(ptr).rows), .rows = n, .row_bytes = 4, .space = .host, .dtype = .u32 };
        }
        fn first(_: *anyopaque, _: *Stream, _: u64) anyerror!u64 {
            return 0;
        }
        fn queue(_: *anyopaque, _: *Stream, _: be.Feed, _: u64) anyerror!u64 {
            return 0;
        }
        fn read(_: *anyopaque, _: u64) anyerror!u32 {
            return 7;
        }
        fn verify(_: *anyopaque, _: []const be.Window, _: []be.Verified) anyerror!void {}
        fn keep(_: *anyopaque, _: []const be.Window, _: []const []const u32) anyerror!void {}
        fn draftFn(_: *anyopaque, _: []const be.DraftRequest) anyerror!void {}
    };
    var mock: Mock = .{};
    const target: be.Backend = .{ .ptr = &mock, .vtable = &.{ .prefill = Mock.prefill, .prefill_features = Mock.prefillFeatures, .features = Mock.features, .first = Mock.first, .queue = Mock.queue, .read = Mock.read, .verify = Mock.verify, .keep = Mock.keep, .draft = Mock.draftFn, .release = Mock.release } };
    const drafter: dr.Drafter = .{ .ptr = &mock, .vtable = &.{ .taps = Mock.taps, .facts = Mock.facts, .open = Mock.open, .absorb = Mock.absorb, .hold = Mock.hold, .draft_round = Mock.draftRound, .held = Mock.held, .release = Mock.release } };
    var x = try Drafted.init(gpa, target, drafter);
    defer x.deinit();
    var s = try Stream.init(gpa, .{ .id = "dr", .prompt = &.{ 10, 20, 30, 40 }, .max_new = 4 });
    defer s.deinit(gpa);
    try x.backend().prefill(&s);
    defer x.backend().release(&s);
    try std.testing.expectEqual(@as(u32, 1), mock.absorbs);
    try x.backend().draft(&.{.{ .stream = &s, .follow = &.{}, .first = .{ .value = 50 }, .rows = null, .start = 4, .position = 5, .depth = 2 }});
    try std.testing.expectEqual(@as(u32, 1), mock.rounds);
    try std.testing.expectEqual(@as(u32, 1), mock.absorbs);
    try std.testing.expectEqual(@as(u32, 0), mock.holds);
}

test "an undrafted stream refused for lane memory frees the one-stream gate on both prompt paths" {
    const plain = try fixture.run(&.{.{ .prompt = &fixture.p2, .drafts = false }}, .plain, false);
    defer fixture.freeOut(plain);
    for ([_]bool{ false, true }) |stepped| {
        var target: fake.Fake = .{ .gpa = gpa };
        defer target.deinit();
        var head: fixture.FakeDrafter = .{ .facts_ = .{ .depth = 6, .step_ms = 0.5, .one_stream = true } };
        defer head.deinit();
        var wrapped = try Drafted.init(gpa, if (stepped) target.stepped() else target.backend(), head.drafter());
        defer wrapped.deinit();
        var cfg = try Config.init(gpa, wrapped.facts(fixture.base()), 16, 15);
        defer cfg.deinit(gpa);
        var clock: fake.FixedClock = .{};
        var engine = Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
        defer engine.deinit();

        // no lane memory yet: the undrafted pass refuses holding nothing, and the host requeues it without a release
        target.memory_lanes = 0;
        var a = try sm.Stream.init(gpa, .{ .id = "a", .prompt = &fixture.p1, .max_new = 8, .eos = &.{96}, .drafts = false });
        defer a.deinit(gpa);
        if (stepped) {
            try std.testing.expectError(error.LaneMemory, engine.fillStream(&a, true));
        } else try std.testing.expectError(error.LaneMemory, engine.addStream(&a));
        try std.testing.expectEqual(@as(usize, 0), target.lanes.count());
        try std.testing.expectEqual(@as(usize, 0), wrapped.others.count() + wrapped.lanes.count());

        // memory back: the next request is admitted, drafts, and still matches the one-token decode
        target.memory_lanes = null;
        var pb = try SuffixLookup.init(gpa, .{ .min_match = 4 });
        defer pb.deinit();
        var b = try sm.Stream.init(gpa, .{ .id = "b", .prompt = &fixture.p2, .max_new = 40, .eos = &.{96}, .proposer = pb.proposer() });
        defer b.deinit(gpa);
        if (stepped) {
            var first = true;
            while (!try engine.fillStream(&b, first)) first = false;
        } else try engine.addStream(&b);
        try std.testing.expectEqual(@as(u32, 1), head.opens);
        while (engine.activeCount() > 0) try engine.step();
        try std.testing.expect(b.finished);
        try std.testing.expectEqualSlices(u32, plain.tokens[0], b.emitted());
    }
}
