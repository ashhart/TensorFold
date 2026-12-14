//! PREFILL_BETWEEN unset or 0 makes main's calls and events (tools/zig/prefill_between_oracle.py); on: same replies.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const fill = @import("lane_host_fill.zig");
const ends = @import("lane_host_end.zig");
const rig_file = @import("lane_host_between_rig.zig");
const Rig = rig_file.Rig;

const env_name = "TENSORFOLD_PREFILL_BETWEEN";
const ids = 8; // requests 1..7
const long_lead = 100;
const failing_lead = 101;

/// The script's backend path: stepped chunks, whole prompts (no prefill_step), or a pass that finds 300 rows restored.
const Variant = struct { name: []const u8, stepped: bool = true, restore: u32 = 0, events: u64, digest: u64 };

/// Each variant's trace on main 609a9e93a2, unset and 0 alike, as tools/zig/prefill_between_oracle.py printed it.
const variants = [_]Variant{
    .{ .name = "stepped", .events = 1823, .digest = 0xe9548cdfca9a41b9 },
    .{ .name = "whole", .stepped = false, .events = 1520, .digest = 0x584645accd6ad590 },
    .{ .name = "restored", .restore = 300, .events = 1785, .digest = 0xe2069ca8c8257247 },
};

const Script = struct {
    rig: *Rig,
    tokens: [ids]std.ArrayList(u32) = @splat(.empty),
    reasons: [ids]?api.Reason = @splat(null),

    /// Every event and its payload but times: tokens, cached rows, progress, logprob rows, and a finish in full.
    fn event(ctx: *anyopaque, id: api.Id, e: *const api.Event) void {
        const o: *Script = @ptrCast(@alignCast(ctx));
        const r = o.rig;
        const k: u64 = @intCast(id);
        r.note(&.{ 20, k, @backingInt(std.meta.activeTag(e.*)) });
        switch (e.*) {
            .tokens => |t| {
                o.tokens[@intCast(id)].appendSlice(std.testing.allocator, t) catch @panic("oom");
                r.more(u32, t);
            },
            .prefilled => |cached| r.more(u64, &.{cached}),
            .progress => |p| r.more(u64, &.{ p.done, p.total, p.cached }),
            .logprobs, .prompt_logprobs => |rows| for (rows) |row| {
                r.more(u64, &.{ row.token, @as(u32, @bitCast(row.logprob)), row.count });
                r.more(u32, row.ids[0..row.count]);
                r.more(f32, row.logprobs[0..row.count]);
            },
            .audio => |n| r.more(u64, &.{n}),
            .finished => |f| { // elapsed-time fields are left out
                o.reasons[@intCast(id)] = f.reason;
                const code: u64 = if (f.failure_code) |c| 1 + @as(u64, @backingInt(c)) else 0;
                r.more(u64, &.{ @backingInt(f.reason), code, f.stats.rounds, f.stats.drafted, f.stats.accepted, f.stats.min_rows });
                r.more(u8, f.message);
                r.more(u32, f.stats.prefill_widths);
                r.more(bool, f.stats.prefill_raised);
                r.more(u8, f.stats.telemetry_json);
                r.more(u64, &.{ f.stats.remote_prefix, f.stats.pulled_prefix, f.stats.loop_period orelse 0, @intFromBool(f.stats.loop_period != null), f.stats.memory_version orelse 0, @intFromBool(f.stats.memory_version != null), @intFromBool(f.stats.prompt_cache != null) });
                if (f.stats.prompt_cache) |why| r.more(u64, &.{ @backingInt(why.reason), why.shared, why.resumed });
                r.more(u64, &.{@intFromBool(f.stats.grammar != null)});
                if (f.stats.grammar) |g| r.more(u64, &.{ g.windows, g.fills });
            },
        }
    }

    fn deinit(o: *Script) void {
        for (&o.tokens) |*t| t.deinit(std.testing.allocator);
    }
};

/// The host's loop by hand, `value` the variable's text (null: unset), with arrivals, a failure, a cancel and a stop.
fn scripted(value: ?[:0]const u8, v: Variant, out: *Script, ends_out: []u32) !usize {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    const rig = out.rig;
    rig.fail_lead = failing_lead;
    rig.fail_call = 2; // its third call fails: dropped, failed
    rig.restore = v.restore;
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, rig.backend(v.stepped), clock.clock());
    defer core.deinit();
    if (value) |text| _ = @import("sys").env.setenv(env_name, text, 1) else _ = @import("sys").env.unsetenv(env_name);
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 6, .prefill_step = 16 });
    _ = @import("sys").env.unsetenv(env_name);
    defer host.stop();
    const e = host.engine();
    const sink: api.Sink = .{ .ctx = out, .event = Script.event };
    const leads = [_][4]u32{ .{ 3, 1, 4, 1 }, .{ 2, 7, 1, 8 }, .{ 1, 6, 1, 8 } };
    const caps = [_]u32{ 40, 200, 300 };
    var decoders: [3]api.Request = undefined;
    for (&decoders, &leads, caps, 0..) |*d, *p, cap, i| d.* = .{ .prompt = p, .max_tokens = cap, .drafts = i == 1 }; // one drafts: verify windows
    var long: [4096]u32 = undefined;
    for (&long, 0..) |*t, k| t.* = @intCast(k % 7 + 2);
    var failing = long;
    var late = long;
    long[0] = long_lead;
    failing[0] = failing_lead;
    late[0] = long_lead + 2;
    const short: [20]u32 = @splat(9);
    const requests = [_]api.Request{
        .{ .prompt = long[0..2048], .max_tokens = 8, .drafts = false, .chunks = &.{1001} },
        .{ .prompt = failing[0..1024], .max_tokens = 8, .drafts = false },
        .{ .prompt = &short, .max_tokens = 8, .drafts = false },
        .{ .prompt = &late, .max_tokens = 8, .drafts = false },
    };
    for (&decoders, 1..) |*d, id| try e.submit(@intCast(id), d, sink);
    try e.submit(4, &requests[0], sink);
    try e.submit(5, &requests[1], sink);
    for (0..280) |visit| {
        if (visit == 5) try e.submit(6, &requests[2], sink);
        if (visit == 12) e.cancel(3);
        if (visit == 250) try e.submit(7, &requests[3], sink);
        rig.note(&.{ 30, visit, 0 }); // each phase's calls belong to it: a call moved across phases changes the digest
        ends.takeCancels(&host);
        while (host.admitOne()) {}
        rig.note(&.{ 30, visit, 1 });
        fill.run(&host);
        rig.note(&.{ 30, visit, 2 });
        try core.sweep();
        ends.deliverPending(&host);
        rig.note(&.{ 30, visit, 3 });
        if (core.activeCount() > 0) try core.step();
    }
    rig.note(&.{ 30, 280, 0 });
    ends.closeAll(&host); // the shutdown: request 7 is still filling
    return rig.ends(long_lead, ends_out).len;
}

fn run(value: ?[:0]const u8, v: Variant, script: *Script, rig: *Rig, got: []u32) !usize {
    rig.* = .init(std.testing.allocator);
    script.* = .{ .rig = rig };
    return scripted(value, v, script, got);
}

test "prefill between: oracle: unset and 0 make main's exact backend calls, arguments, returns and events" {
    var equal = true; // every line printed first: one run records them all (tools/zig/prefill_between_oracle.py)
    for (variants) |v| for ([_]?[:0]const u8{ null, "0" }) |value| {
        var rig: Rig = undefined;
        var script: Script = undefined;
        var got: [256]u32 = undefined;
        _ = try run(value, v, &script, &rig, &got);
        defer rig.target.deinit();
        defer script.deinit();
        const digest = rig.trace.final();
        std.debug.print("prefill between oracle: {s} {s}: events {d} digest 0x{x} ops {any}\n", .{ v.name, value orelse "unset", rig.events, digest, rig.ops });
        equal = equal and v.events == rig.events and v.digest == digest;
    };
    try std.testing.expect(equal);
}

test "prefill between: oracle: the script reaches every operation it covers, and each control changes the digest" {
    var rig: Rig = undefined;
    var script: Script = undefined;
    var got: [256]u32 = undefined;
    _ = try run(null, variants[0], &script, &rig, &got);
    const plain = rig.trace.final();
    rig.target.deinit();
    script.deinit();
    // draft, features and first_row are recorded but this script never reaches them (the Fake holds no drafts here)
    for ([_]rig_file.Op{ .prefill_step, .first, .queue, .verify, .release, .read, .keep, .own }) |op| {
        try std.testing.expect(rig.ops[@backingInt(op)] > 0);
    }
    try std.testing.expectEqual(plain, variants[0].digest);
    for ([_]rig_file.Control{ .omit_queue, .feed_value, .split_verify, .omit_release, .verify_position }) |c| {
        _ = try runControlled(c, &script, &rig, &got);
        defer rig.target.deinit();
        defer script.deinit();
        try std.testing.expect(rig.controlled);
        try std.testing.expect(rig.trace.final() != plain);
    }
}

fn runControlled(c: rig_file.Control, script: *Script, rig: *Rig, got: []u32) !usize {
    rig.* = .init(std.testing.allocator);
    rig.control = c;
    rig.control_at = 3;
    script.* = .{ .rig = rig };
    return scripted(null, variants[0], script, got);
}

test "prefill between: oracle: stepped error identity changes only the observation" {
    var plain_rig: Rig = undefined;
    var plain: Script = undefined;
    var plain_ends: [256]u32 = undefined;
    const n = try run(null, variants[0], &plain, &plain_rig, &plain_ends);
    defer plain_rig.target.deinit();
    defer plain.deinit();
    var rig: Rig = undefined;
    var changed: Script = undefined;
    var got: [256]u32 = undefined;
    const m = try runControlled(.step_error, &changed, &rig, &got);
    defer rig.target.deinit();
    defer changed.deinit();
    try std.testing.expect(rig.controlled);
    try std.testing.expect(rig.trace.final() != plain_rig.trace.final());
    try std.testing.expectEqual(plain_rig.events, rig.events);
    try std.testing.expectEqualSlices(u64, &plain_rig.ops, &rig.ops);
    try std.testing.expectEqualSlices(u32, plain_ends[0..n], got[0..m]);
    for (1..ids) |id| {
        try std.testing.expectEqual(plain.reasons[id], changed.reasons[id]);
        try std.testing.expectEqualSlices(u32, plain.tokens[id].items, changed.tokens[id].items);
    }
}

fn finishDigest(stats: api.Stats) u64 {
    var rig: Rig = .init(std.testing.allocator);
    defer rig.target.deinit();
    var script: Script = .{ .rig = &rig };
    defer script.deinit();
    const event: api.Event = .{ .finished = .{ .reason = .length, .stats = stats } };
    Script.event(&script, 1, &event);
    return rig.trace.final();
}

test "prefill between: oracle: finish telemetry bytes are observed" {
    try std.testing.expect(finishDigest(.{ .telemetry_json = "{}" }) != finishDigest(.{ .telemetry_json = "[]" }));
}

test "prefill between: oracle: finish remote prefix is observed" {
    try std.testing.expect(finishDigest(.{}) != finishDigest(.{ .remote_prefix = 1 }));
}

test "prefill between: oracle: finish pulled prefix is observed" {
    try std.testing.expect(finishDigest(.{}) != finishDigest(.{ .pulled_prefix = 1 }));
}

test "prefill between: oracle: finish memory version distinguishes null and present zero" {
    try std.testing.expect(finishDigest(.{}) != finishDigest(.{ .memory_version = 0 }));
}

test "prefill between: oracle: finish prompt cache reason is observed" {
    const a: api.Stats = .{ .prompt_cache = .{ .reason = .cold, .shared = 1, .resumed = 0 } };
    const b: api.Stats = .{ .prompt_cache = .{ .reason = .none, .shared = 1, .resumed = 0 } };
    try std.testing.expect(finishDigest(a) != finishDigest(b));
}

test "prefill between: oracle: finish prompt cache shared rows are observed" {
    const a: api.Stats = .{ .prompt_cache = .{ .reason = .cold, .shared = 1, .resumed = 0 } };
    const b: api.Stats = .{ .prompt_cache = .{ .reason = .cold, .shared = 2, .resumed = 0 } };
    try std.testing.expect(finishDigest(a) != finishDigest(b));
}

test "prefill between: oracle: finish prompt cache resumed rows are observed" {
    const a: api.Stats = .{ .prompt_cache = .{ .reason = .none, .shared = 1, .resumed = 0 } };
    const b: api.Stats = .{ .prompt_cache = .{ .reason = .none, .shared = 1, .resumed = 1 } };
    try std.testing.expect(finishDigest(a) != finishDigest(b));
}

test "prefill between: oracle: finish grammar windows are observed" {
    const a: api.Stats = .{ .grammar = .{ .windows = 1, .fills = 3 } };
    const b: api.Stats = .{ .grammar = .{ .windows = 2, .fills = 3 } };
    try std.testing.expect(finishDigest(a) != finishDigest(b));
}

test "prefill between: oracle: finish grammar fills are observed" {
    const a: api.Stats = .{ .grammar = .{ .windows = 1, .fills = 3 } };
    const b: api.Stats = .{ .grammar = .{ .windows = 1, .fills = 4 } };
    try std.testing.expect(finishDigest(a) != finishDigest(b));
}

test "prefill between: oracle: finish grammar distinguishes null and present zero" {
    try std.testing.expect(finishDigest(.{}) != finishDigest(.{ .grammar = .{} }));
}

test "prefill between: oracle: finish grammar times remain excluded" {
    const a: api.Stats = .{ .grammar = .{ .windows = 1, .fills = 3, .window_ns = 7, .fill_ns = 11 } };
    const b: api.Stats = .{ .grammar = .{ .windows = 1, .fills = 3, .window_ns = 13, .fill_ns = 17 } };
    try std.testing.expectEqual(finishDigest(a), finishDigest(b));
}

test "prefill between: on, the script's replies, reasons and the long prompt's fill ends equal off's" {
    for (variants) |v| {
        var off_rig: Rig = undefined;
        var off: Script = undefined;
        var off_ends: [256]u32 = undefined;
        const off_n = try run(null, v, &off, &off_rig, &off_ends);
        defer off_rig.target.deinit();
        defer off.deinit();
        var want: [256]u32 = undefined;
        const n = rig_file.plan(2048, v.restore, 16, &.{1001}, &.{}, &want);
        if (v.stepped) try std.testing.expectEqualSlices(u32, want[0..n], off_ends[0..off_n]);
        try std.testing.expectEqual(@as(?api.Reason, .length), off.reasons[4]);
        try std.testing.expectEqual(@as(?api.Reason, .failed), off.reasons[5]); // its third call, or its whole pass
        try std.testing.expectEqual(@as(?api.Reason, .cancelled), off.reasons[3]);
        for ([_][:0]const u8{ "64", "256", "1024" }) |value| {
            var rig: Rig = undefined;
            var on: Script = undefined;
            var on_ends: [256]u32 = undefined;
            const on_n = try run(value, v, &on, &rig, &on_ends);
            defer rig.target.deinit();
            defer on.deinit();
            try std.testing.expectEqualSlices(u32, off_ends[0..off_n], on_ends[0..on_n]);
            for (1..7) |id| { // request 7 may finish before the stop when on: its prompt opens sooner
                try std.testing.expectEqual(off.reasons[id], on.reasons[id]);
                try std.testing.expectEqualSlices(u32, off.tokens[id].items, on.tokens[id].items);
            }
            for (rig.calls[0..rig.n]) |c| try std.testing.expectEqual(@as(u32, 0), c.cap); // max_rows as passed
        }
        for ([_]usize{ 1, 2, 4, 6 }) |id| try std.testing.expect(off.tokens[id].items.len > 0);
    }
}
