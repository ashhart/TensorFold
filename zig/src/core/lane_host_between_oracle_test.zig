//! TENSORFOLD_PREFILL_BETWEEN unset or 0 makes main's backend calls and events; on gives the same replies.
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

/// The script's trace on main 81bdbb08f6, unset and 0 alike (this file compiles on main: it sets only the env).
const main_events: u64 = 725;
const main_digest: u64 = 0x37cce49dea198ac9;

const Script = struct {
    rig: *Rig,
    tokens: [ids]std.ArrayList(u32) = @splat(.empty),
    reasons: [ids]?api.Reason = @splat(null),

    fn event(ctx: *anyopaque, id: api.Id, e: *const api.Event) void {
        const o: *Script = @ptrCast(@alignCast(ctx));
        const k: u64 = @intCast(id);
        switch (e.*) {
            .tokens => |t| {
                o.tokens[@intCast(id)].appendSlice(std.testing.allocator, t) catch @panic("oom");
                for (t) |token| o.rig.note(&.{ 7, k, token });
            },
            .prefilled => |cached| o.rig.note(&.{ 8, k, cached }),
            .finished => |f| {
                o.reasons[@intCast(id)] = f.reason;
                o.rig.note(&.{ 9, k, @backingInt(f.reason) });
            },
            else => o.rig.note(&.{ 10, k, @backingInt(std.meta.activeTag(e.*)) }),
        }
    }

    fn deinit(o: *Script) void {
        for (&o.tokens) |*t| t.deinit(std.testing.allocator);
    }
};

/// The host's loop by hand, `value` the variable's text (null: unset), with arrivals, a failure, a cancel and a stop.
fn scripted(value: ?[:0]const u8, out: *Script, ends_out: []u32) !usize {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    const rig = out.rig;
    rig.fail_lead = failing_lead;
    rig.fail_call = 2; // its third call fails: dropped, failed
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, rig.backend(true), clock.clock());
    defer core.deinit();
    if (value) |v| _ = @import("sys").env.setenv(env_name, v, 1) else _ = @import("sys").env.unsetenv(env_name);
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 6, .prefill_step = 16 });
    _ = @import("sys").env.unsetenv(env_name);
    defer host.stop();
    const e = host.engine();
    const sink: api.Sink = .{ .ctx = out, .event = Script.event };
    const leads = [_][4]u32{ .{ 3, 1, 4, 1 }, .{ 2, 7, 1, 8 }, .{ 1, 6, 1, 8 } };
    const caps = [_]u32{ 40, 200, 300 };
    var decoders: [3]api.Request = undefined;
    for (&decoders, &leads, caps) |*d, *p, cap| d.* = .{ .prompt = p, .max_tokens = cap, .drafts = false };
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
        ends.takeCancels(&host);
        while (host.admitOne()) {}
        fill.run(&host);
        try core.sweep();
        ends.deliverPending(&host);
        if (core.activeCount() > 0) try core.step();
    }
    ends.closeAll(&host); // the shutdown: request 7 is still filling
    return rig.ends(long_lead, ends_out).len;
}

fn run(value: ?[:0]const u8, script: *Script, rig: *Rig, got: []u32) !usize {
    rig.* = .init(std.testing.allocator);
    script.* = .{ .rig = rig };
    return scripted(value, script, got);
}

test "prefill between: unset and 0 make main's exact backend calls, arguments and events" {
    for ([_]?[:0]const u8{ null, "0" }) |value| {
        var rig: Rig = undefined;
        var script: Script = undefined;
        var got: [256]u32 = undefined;
        _ = try run(value, &script, &rig, &got);
        defer rig.target.deinit();
        defer script.deinit();
        std.debug.print("prefill between oracle: {s}: events {d} digest 0x{x}\n", .{ value orelse "unset", rig.events, rig.trace.final() });
        try std.testing.expectEqual(main_events, rig.events);
        try std.testing.expectEqual(main_digest, rig.trace.final());
    }
}

test "prefill between: on, the script's replies, reasons and the long prompt's fill ends equal off's" {
    var off_rig: Rig = undefined;
    var off: Script = undefined;
    var off_ends: [256]u32 = undefined;
    const off_n = try run(null, &off, &off_rig, &off_ends);
    defer off_rig.target.deinit();
    defer off.deinit();
    var want: [256]u32 = undefined;
    const n = rig_file.plan(2048, 0, 16, &.{1001}, &.{}, &want);
    try std.testing.expectEqualSlices(u32, want[0..n], off_ends[0..off_n]);
    try std.testing.expectEqual(@as(?api.Reason, .length), off.reasons[4]);
    try std.testing.expectEqual(@as(?api.Reason, .failed), off.reasons[5]);
    try std.testing.expectEqual(@as(?api.Reason, .cancelled), off.reasons[3]);
    for ([_][:0]const u8{ "64", "256", "1024" }) |value| {
        var rig: Rig = undefined;
        var on: Script = undefined;
        var on_ends: [256]u32 = undefined;
        const on_n = try run(value, &on, &rig, &on_ends);
        defer rig.target.deinit();
        defer on.deinit();
        try std.testing.expectEqualSlices(u32, want[0..n], on_ends[0..on_n]);
        for (1..7) |id| { // request 7 may finish before the stop when on: its prompt opens sooner
            try std.testing.expectEqual(off.reasons[id], on.reasons[id]);
            try std.testing.expectEqualSlices(u32, off.tokens[id].items, on.tokens[id].items);
        }
        for (rig.calls[0..rig.n]) |c| try std.testing.expectEqual(@as(u32, 0), c.cap); // max_rows as passed
    }
    for ([_]usize{ 1, 2, 4, 6 }) |id| try std.testing.expect(off.tokens[id].items.len > 0);
}
