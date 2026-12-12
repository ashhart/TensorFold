//! TENSORFOLD_PREFILL_BETWEEN visit by visit: whole chunks up to the bound and any set budget, the backend's own cuts.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const fill = @import("lane_host_fill.zig");
const between = @import("lane_host_between.zig");
const Rig = @import("lane_host_between_rig.zig").Rig;
const plan = @import("lane_host_between_rig.zig").plan;

const step_rows = 16; // Qwen4 CUDA's own prompt window (native_admission.zig serving_window)
const long_lead = 100; // the first long prompt's first token; the second's is 101

/// A host with live `decoders`, `longs` admitted in order and `queued` ones only submitted; the body runs visits.
const Setup = struct {
    bound: u32 = 0,
    budget: u64 = 0,
    p: f64 = 1,
    decoders: usize = 1,
    step: u32 = step_rows,
    stepped: bool = true,
    longs: []const u32 = &.{2048},
    queued: []const u32 = &.{},
    short: u32 = 0, // a short prompt of these rows admitted before the long ones (0: none)
    cuts: []const u32 = &.{},
    marks: []const u32 = &.{},
    restore: u32 = 0,
};

fn sink(_: *anyopaque, _: api.Id, _: *const api.Event) void {}

fn withHost(setup: Setup, comptime body: fn (*LaneHost, *Rig) anyerror!void) !void {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var rig: Rig = .init(gpa);
    defer rig.target.deinit();
    rig.marks = setup.marks;
    rig.restore = setup.restore;
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, rig.backend(setup.stepped), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 6, .prefill_step = setup.step });
    host.between_rows = setup.bound;
    host.share = .{ .p = setup.p, .rows = setup.budget };
    defer {
        @import("lane_host_end.zig").closeAll(&host);
        host.stop();
    }
    rig.engine = host.engine();
    const leads = [_][4]u32{ .{ 3, 1, 4, 1 }, .{ 2, 7, 1, 8 }, .{ 1, 6, 1, 8 } };
    var decoders: [3]api.Request = undefined;
    for (decoders[0..setup.decoders], leads[0..setup.decoders], 0..) |*d, *p, i| {
        d.* = .{ .prompt = p, .max_tokens = 64, .drafts = false };
        try host.engine().submit(@intCast(1 + i), d, .{ .ctx = &host, .event = sink });
        try std.testing.expect(host.admitOne());
        while (host.filling.items.len > 0) _ = fill.step(&host, 0);
    }
    try std.testing.expectEqual(setup.decoders, fill.runnable(&host));
    var prompts: [4][4096]u32 = undefined;
    var requests: [4]api.Request = undefined;
    const short_prompt: [512]u32 = @splat(9);
    const short_request: api.Request = .{ .prompt = short_prompt[0..setup.short], .max_tokens = 8, .drafts = false };
    if (setup.short > 0) {
        try host.engine().submit(20, &short_request, .{ .ctx = &host, .event = sink });
        try std.testing.expect(host.admitOne());
    }
    for (0..setup.longs.len + setup.queued.len) |i| {
        const len = if (i < setup.longs.len) setup.longs[i] else setup.queued[i - setup.longs.len];
        for (&prompts[i], 0..) |*t, k| t.* = @intCast(k % 7 + 2);
        prompts[i][0] = @intCast(long_lead + i);
        requests[i] = .{ .prompt = prompts[i][0..len], .max_tokens = 8, .drafts = false, .chunks = setup.cuts };
        try host.engine().submit(@intCast(10 + i), &requests[i], .{ .ctx = &host, .event = sink });
        if (i < setup.longs.len) try std.testing.expect(host.admitOne());
    }
    rig.n = 0; // the long prompts' calls only
    try body(&host, &rig);
}

/// Rows the first long prompt holds after one visit.
fn rowsAfterVisit(host: *LaneHost) u32 {
    for (host.filling.items) |j| if (j.stream.prompt()[0] == long_lead) return j.stream.fill_at.load(.monotonic);
    return 0;
}

fn oneVisit(setup: Setup) !u32 {
    const Body = struct {
        var rows: u32 = 0;
        fn body(host: *LaneHost, rig: *Rig) !void {
            fill.run(host);
            for (rig.calls[0..rig.n]) |c| try std.testing.expectEqual(@as(u32, 0), c.cap); // max_rows as passed
            rows = rowsAfterVisit(host);
        }
    };
    try withHost(setup, Body.body);
    return Body.rows;
}

test "prefill between: off is main's one chunk a visit; on runs whole chunks up to the bound" {
    try std.testing.expectEqual(@as(u32, 16), try oneVisit(.{}));
    try std.testing.expectEqual(@as(u32, 64), try oneVisit(.{ .bound = 64 }));
    try std.testing.expectEqual(@as(u32, 32), try oneVisit(.{ .bound = 40 })); // a third chunk would pass 40 rows
    try std.testing.expectEqual(@as(u32, 16), try oneVisit(.{ .bound = 8 })); // below a chunk: one, for progress
}

test "prefill between: nothing decoding keeps main's visit; a time share's debt still ends it" {
    try std.testing.expectEqual(@as(u32, 16), try oneVisit(.{ .bound = 64, .decoders = 0 }));
    try std.testing.expectEqual(@as(u32, 64), try oneVisit(.{ .bound = 64, .decoders = 2 }));
    try std.testing.expectEqual(@as(u32, 16), try oneVisit(.{ .bound = 64, .p = 0.5 })); // the first chunk owes the round
}

test "prefill between: TENSORFOLD_PREFILL_BUDGET still bounds the visit: whole chunks within it, the first always" {
    try std.testing.expectEqual(@as(u32, 16), try oneVisit(.{ .bound = 64, .budget = 16 }));
    try std.testing.expectEqual(@as(u32, 32), try oneVisit(.{ .bound = 64, .budget = 40 })); // 48 would pass 40
    try std.testing.expectEqual(@as(u32, 16), try oneVisit(.{ .bound = 64, .budget = 8 })); // below a chunk: main's first
    try std.testing.expectEqual(@as(u32, 64), try oneVisit(.{ .bound = 64, .budget = 0 })); // 0: no budget
    try std.testing.expectEqual(@as(u32, 64), try oneVisit(.{ .bound = 64, .budget = 4096 }));
    try std.testing.expectEqual(@as(u32, 16), try oneVisit(.{ .budget = 64 })); // off: main's one, budget or not
}

test "prefill between: short rows already spent in the visit count against the budget" {
    // 20 short rows, then 16 + 16 = 52 of 52; a third chunk would pass it. Uncounted shorts would give 48.
    try std.testing.expectEqual(@as(u32, 32), try oneVisit(.{ .bound = 64, .budget = 52, .short = 20 }));
    try std.testing.expectEqual(@as(u32, 64), try oneVisit(.{ .bound = 64, .short = 20 })); // no budget: the bound alone
    try std.testing.expectEqual(@as(u32, 0), try oneVisit(.{ .bound = 64, .budget = 16, .short = 20 })); // spent: none
}

test "prefill between: an aged long prompt under a budget takes main's one step first, and the visit ends there" {
    const Body = struct {
        fn body(host: *LaneHost, rig: *Rig) !void {
            host.filling.items[host.filling.items.len - 1].fill_wait = fill.preference_rounds;
            fill.run(host);
            try std.testing.expectEqual(@as(usize, 1), rig.n);
            try std.testing.expectEqual(@as(u32, 16), rowsAfterVisit(host));
        }
    };
    try withHost(.{ .bound = 64, .budget = 64 }, Body.body);
}

test "prefill between: a step size of 0, no progress, or a whole-prompt backend is one call" {
    try std.testing.expectEqual(@as(u32, 16), try oneVisit(.{ .bound = 64, .step = 0 }));
    const Stall = struct {
        fn body(host: *LaneHost, rig: *Rig) !void {
            rig.stall_call = 0;
            fill.run(host);
            try std.testing.expectEqual(@as(usize, 1), rig.n);
            try std.testing.expectEqual(@as(u32, 0), rowsAfterVisit(host));
        }
    };
    try withHost(.{ .bound = 64 }, Stall.body);
    const Whole = struct {
        fn body(host: *LaneHost, rig: *Rig) !void {
            fill.run(host);
            try std.testing.expectEqual(@as(usize, 0), rig.n);
            try std.testing.expectEqual(@as(usize, 0), host.filling.items.len); // one pass, the whole prompt
        }
    };
    try withHost(.{ .bound = 64, .stepped = false }, Whole.body);
}

test "prefill between: the visit stays on its prompt; a long arrival with less left waits for the next visit" {
    const Body = struct {
        fn body(host: *LaneHost, rig: *Rig) !void {
            fill.run(host); // the first between call admits the 1,024-row prompt
            try std.testing.expectEqual(@as(usize, 2), host.filling.items.len);
            for (rig.calls[0..rig.n]) |c| try std.testing.expectEqual(@as(u32, long_lead), c.lead);
            try std.testing.expectEqual(@as(u32, 64), rowsAfterVisit(host));
        }
    };
    try withHost(.{ .bound = 64, .queued = &.{1024} }, Body.body);
}

test "prefill between: two long prompts admitted: only the one picked fills this visit" {
    const Body = struct {
        fn body(host: *LaneHost, rig: *Rig) !void {
            fill.run(host);
            for (rig.calls[0..rig.n]) |c| try std.testing.expectEqual(@as(u32, long_lead + 1), c.lead); // fewer rows left
            try std.testing.expectEqual(@as(usize, 4), rig.n);
            try std.testing.expectEqual(@as(u32, 0), rowsAfterVisit(host));
        }
    };
    try withHost(.{ .bound = 64, .longs = &.{ 2048, 1024 } }, Body.body);
}

test "prefill between: a short arrival is admitted between chunks and waits for the next visit" {
    const Body = struct {
        fn body(host: *LaneHost, rig: *Rig) !void {
            const short_prompt: [20]u32 = @splat(9);
            const short: api.Request = .{ .prompt = &short_prompt, .max_tokens = 8, .drafts = false };
            try host.engine().submit(30, &short, .{ .ctx = host, .event = sink });
            fill.run(host);
            try std.testing.expectEqual(@as(usize, 4), rig.n);
            try std.testing.expectEqual(@as(usize, 2), host.filling.items.len);
            for (host.filling.items) |j| if (j.stream.prompt()[0] == 9) try std.testing.expect(!j.fill_began);
            fill.run(host); // the next visit: the short prompt first, whole
            try std.testing.expectEqual(@as(u32, 9), rig.calls[4].lead);
        }
    };
    try withHost(.{ .bound = 64 }, Body.body);
}

test "prefill between: a cancel between chunks ends the visit; a failure or requeue ends it and the pass restarts" {
    const Cancel = struct {
        fn body(host: *LaneHost, rig: *Rig) !void {
            rig.cancel_call = 2;
            rig.cancel_id = 10;
            fill.run(host);
            try std.testing.expectEqual(@as(usize, 0), host.filling.items.len);
            try std.testing.expect(rig.n <= 3);
        }
    };
    try withHost(.{ .bound = 64 }, Cancel.body);
    const Failed = struct {
        fn body(host: *LaneHost, rig: *Rig) !void {
            rig.fail_call = 1;
            fill.run(host);
            try std.testing.expectEqual(@as(usize, 2), rig.n);
            try std.testing.expectEqual(@as(usize, 0), host.filling.items.len); // dropped, failed
        }
    };
    try withHost(.{ .bound = 64 }, Failed.body);
    const Requeued = struct {
        fn body(host: *LaneHost, rig: *Rig) !void {
            rig.fail_call = 0; // a backend finds no memory as it takes the lane, before any row
            rig.fail_with = error.LaneMemory;
            fill.run(host);
            try std.testing.expectEqual(@as(usize, 1), rig.n);
            try std.testing.expectEqual(@as(usize, 0), host.filling.items.len);
            try std.testing.expectEqual(@as(usize, 1), host.queued.items.len); // back at the queue's front
            host.memory_lanes = null; // as when another job ends (lane_host.zig): memory is asked for again
            try std.testing.expect(host.admitOne());
            fill.run(host);
            try std.testing.expectEqual(@as(u32, 0), rig.calls[1].from); // its pass begins from row 0
            try std.testing.expectEqual(@as(u32, 64), rowsAfterVisit(host));
        }
    };
    try withHost(.{ .bound = 64 }, Requeued.body);
}

test "prefill between: the last decoder cancelled at the first chunk ends the visit before another" {
    const Body = struct {
        fn body(host: *LaneHost, rig: *Rig) !void {
            rig.cancel_call = 0; // during the long prompt's first call: request 1, the only decoder
            rig.cancel_id = 1;
            fill.run(host);
            try std.testing.expectEqual(@as(usize, 1), rig.n);
            try std.testing.expectEqual(@as(u32, 16), rowsAfterVisit(host));
            try std.testing.expectEqual(@as(usize, 0), fill.runnable(host));
            try std.testing.expectEqual(@as(usize, 1), host.filling.items.len); // the long prompt still fills
            try std.testing.expect(host.filling.items[0].fill_began);
        }
    };
    try withHost(.{ .bound = 64, .budget = 0, .decoders = 1 }, Body.body);
}

/// Every fill end of the first long prompt, visit after visit to its end, under `setup`.
fn allEnds(setup: Setup, out: []u32) ![]u32 {
    const Body = struct {
        var got: [600]u32 = undefined;
        var n: usize = 0;
        fn body(host: *LaneHost, rig: *Rig) !void {
            var visits: usize = 0;
            while (host.filling.items.len > 0) : (visits += 1) {
                if (visits == 600) return error.FillNeverEnded;
                host.share.debt_ns = 0;
                fill.run(host);
            }
            for (rig.calls[0..rig.n]) |c| try std.testing.expectEqual(@as(u32, 0), c.cap);
            n = rig.ends(long_lead, &got).len;
        }
    };
    try withHost(setup, Body.body);
    @memcpy(out[0..Body.n], Body.got[0..Body.n]);
    return out[0..Body.n];
}

test "prefill between: the same fill ends on and off: request cuts and marks off the 16 grid, a short tail, restores" {
    const cases = [_]Setup{
        .{ .longs = &.{2050}, .cuts = &.{ 1001, 1500 }, .marks = &.{37} }, // tail 2 rows
        .{ .longs = &.{2048}, .restore = 300 },
        .{ .longs = &.{1000}, .restore = 999 }, // the tail alone
    };
    for (cases) |base| {
        var want: [600]u32 = undefined;
        const n = plan(base.longs[0], base.restore, step_rows, base.cuts, base.marks, &want);
        for ([_]u32{ 0, 16, 64, 256, 1024 }) |bound| {
            var setup = base;
            setup.bound = bound;
            var got: [600]u32 = undefined;
            try std.testing.expectEqualSlices(u32, want[0..n], try allEnds(setup, &got));
        }
    }
}

test "prefill between: the env names the host's bound" {
    _ = @import("sys").env.setenv(between.env_name, "64", 1);
    defer _ = @import("sys").env.unsetenv(between.env_name);
    try std.testing.expectEqual(@as(u32, 64), between.fromEnv());
    _ = @import("sys").env.unsetenv(between.env_name);
    try std.testing.expectEqual(@as(u32, 0), between.fromEnv());
}

test {
    _ = between;
    _ = @import("lane_host_between_rig.zig");
    _ = @import("lane_host_between_served_test.zig");
    _ = @import("lane_host_between_oracle_test.zig");
}
