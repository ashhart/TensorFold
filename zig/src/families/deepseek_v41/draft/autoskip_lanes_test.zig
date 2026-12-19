//! Automatic skipping through the production lane backend, including speculation-free verification.
const std = @import("std");
const lanes = @import("lanes");
const twin = @import("twin.zig");
const ln = @import("lanes.zig");
const autoskip = @import("autoskip.zig");
const t = std.testing;
const a = t.allocator;
const prompt = @import("plain_streams_test.zig").a1;
const Options = struct { spec: bool = false, sampling: ?lanes.Sampling = null, siblings: u32 = 0, history: bool = true, mode: u8 = 1, multi: bool = false, max_new: u32 = 160 };

const TestClock = struct {
    ms: f64 = 10.0,

    fn start(_: *anyopaque) void {}

    fn elapsed(ptr: *anyopaque, _: lanes.backend.Mark) f64 {
        const c: *TestClock = @ptrCast(@alignCast(ptr));
        return c.ms;
    }

    fn clock(c: *TestClock) lanes.backend.Clock {
        return .{ .ptr = c, .vtable = &.{ .start = start, .elapsed_ms = elapsed } };
    }
};

fn run(o: Options) !void {
    const target = try twin.Twin.init(a, .{ .bigram = 8.0, .head = 0.08 }, 3);
    defer target.deinit();
    const drafter = try twin.Drafter.init(a, target, 3);
    defer drafter.deinit();
    drafter.check_ring = true;
    var verify: [64]f64 = @splat(1000.0);
    verify[0] = 10.0;
    const x = try ln.Lanes.init(a, if (o.history) target.target() else target.targetNoHistory(), drafter.pass(), .{ .verify = &verify, .draft = 0.0 }, .{
        .shape = drafter.shape,
        .slots = 2,
        .siblings = o.siblings,
        .depth = .{ .mode = .static, .cap = 4, .skip = false, .joint = 0 },
        .spec = .{ .on = o.spec },
    });
    defer x.deinit();
    x.autoskip = o.mode;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var cfg = try lanes.Config.init(a, try x.model(arena.allocator(), 64), 16, 15);
    defer cfg.deinit(a);
    var clock: TestClock = .{};
    var e = lanes.Engine.init(a, &cfg, x.backend(), clock.clock());
    defer e.deinit();
    x.attach(&e);
    var s = try lanes.Stream.init(a, .{ .id = "single", .prompt = &prompt, .max_new = o.max_new, .sampling = o.sampling });
    defer s.deinit(a);
    var second = try lanes.Stream.init(a, .{ .id = "second", .prompt = &prompt, .max_new = 10, .sampling = o.sampling });
    defer second.deinit(a);
    try e.addStream(&s);
    var triggered = false;
    var skipped: usize = 0;
    var resumed = false;
    var added = false;
    var steps: usize = 0;
    while (e.activeCount() > 0) : (steps += 1) {
        if (steps > 2000) return error.NoProgress;
        const before = x.state(&s);
        const rem = if (before) |st| st.autoskip.skip_rem else 0;
        const passes = drafter.passes;
        if (o.mode == 1) {
            clock.ms = 10.0;
            if (before) |st| {
                if (st.n > 0) clock.ms = if (st.autoskip.probe_pending) 1.0 else 1000.0;
            }
        }
        if (o.multi and triggered and !added) {
            try e.addStream(&second);
            added = true;
        }
        try e.step();
        if (x.state(&s)) |st| {
            if (!triggered and st.autoskip.skip_rem > 0) {
                triggered = true;
                skipped = autoskip.base_skip - st.autoskip.skip_rem;
            } else if (triggered and !resumed and !o.multi) {
                if (rem > 0) {
                    try t.expectEqual(passes, drafter.passes);
                    try t.expectEqual(rem - 1, st.autoskip.skip_rem);
                    skipped += 1;
                } else if (drafter.passes > passes) {
                    try t.expectEqual(@as(usize, autoskip.base_skip), skipped);
                    resumed = true;
                }
            }
        }
    }
    if (o.mode == 1) {
        try t.expect(triggered);
        if (!o.multi) {
            if (o.max_new >= autoskip.probe_min) {
                try t.expect(resumed);
            } else {
                try t.expect(!resumed);
                try t.expectEqual(@as(usize, autoskip.base_skip), skipped);
            }
        }
        if (o.multi) try t.expect(added and second.emitted().len == 10);
    } else {
        try t.expect(!triggered);
        if (o.mode == 2) try t.expectEqual(@as(u64, 0), drafter.passes);
    }
    const want = try target.serial(2, &prompt, o.max_new, o.sampling, null);
    defer a.free(want);
    try t.expectEqualSlices(u32, want, s.emitted());
}

test "autoskip lanes: spec off/on and host/priority history enter one measured skip exactly" {
    for ([_]bool{ false, true }) |spec| for ([_]bool{ false, true }) |history| try run(.{ .spec = spec, .history = history });
}

test "autoskip lanes: nucleus without speculative nucleus and explicit parent trees still learn" {
    const smp: lanes.Sampling = .{ .seed = 11, .temperature = 0.8, .top_k = 0, .top_p = 0.9 };
    try run(.{ .spec = true, .sampling = smp });
    try run(.{ .spec = false, .siblings = 1 });
    try run(.{ .spec = true, .siblings = 1 });
}

test "autoskip lanes: long replies probe after the short-reply gate opens" {
    try run(.{ .spec = false, .max_new = 400 });
    try run(.{ .spec = true, .max_new = 400 });
}

test "autoskip lanes: off and always-plain, plus transition to multiple streams, preserve serial tokens" {
    try run(.{ .mode = 0 });
    try run(.{ .mode = 2, .spec = true });
    try run(.{ .multi = true });
}
