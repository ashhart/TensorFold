const std = @import("std");
const host = @import("lane_host.zig");
const fill = @import("lane_host_fill.zig");
const LaneHost = host.LaneHost;

pub const Controller = struct {
    window: @import("lane_host_continuity.zig").Window = .{},
    round_ns: u64 = 0,
    row_ns: u64 = 0,
    spf_enabled: bool = false,
    spf_cfg: @import("agent_loop/shortest_prefill.zig").Config = .{},

    /// Enables opt-in Shortest-Prefill-First admission and quantum bounding.
    pub fn enableSpf(self: *Controller, cfg: @import("agent_loop/shortest_prefill.zig").Config) !void {
        try cfg.validate();
        self.spf_cfg = cfg;
        self.spf_enabled = true;
    }

    fn smooth(old: u64, fresh: u64) u64 {
        if (old == 0) return fresh;
        return old - old / 4 + fresh / 4;
    }

    pub fn decoded(c: *Controller, ns: i64) void {
        if (ns > 0) c.round_ns = smooth(c.round_ns, @intCast(ns));
    }

    fn filled(c: *Controller, rows: u64, ns: i128) void {
        if (rows == 0 or rows == std.math.maxInt(u64) or ns <= 0 or ns > std.math.maxInt(i64)) return;
        c.row_ns = smooth(c.row_ns, @max(1, @as(u64, @intCast(ns)) / rows));
    }

    fn cap(c: Controller, ceiling: u32, decoders: usize) u32 {
        if (decoders == 0) return 0;
        const high = @min(ceiling, fill.Share.max_tokens);
        const low = @min(high, fill.Share.min_tokens);
        if (c.row_ns == 0 or c.round_ns == 0) return @min(256, high);
        const target = c.round_ns / @min(4, decoders);
        return @intCast(std.math.clamp(target / c.row_ns, low, high));
    }
};

/// Give one eligible request a turn, using the host's existing age and remaining-row order.
pub fn visit(h: *LaneHost, at: usize) void {
    const live = fill.runnable(h);
    var bound = if (h.share.rows == 0) h.share.tokens else @min(h.share.tokens, h.share.rows);
    if (h.share.balance.spf_enabled) bound = @min(bound, h.share.balance.spf_cfg.max_prefill_quantum);
    h.share.call_rows = h.share.balance.cap(@intCast(bound), live);
    defer h.share.call_rows = 0;
    if (live == 0 or !h.core.backend.chunk_invariant or !h.core.backend.vtable.reports_fill) {
        _ = fill.longStep(h, at);
        return;
    }
    const before = std.Io.Clock.awake.now(h.io);
    const rows = fill.longStep(h, at);
    const ns = before.durationTo(std.Io.Clock.awake.now(h.io)).toNanoseconds();
    if (rows <= h.share.call_rows) h.share.balance.filled(rows, ns);
}

pub fn exercise(comptime fixture: anytype, comptime Calls: type) !void {
    try @import("lane_host_continuity.zig").exercise(fixture, Calls);
    const t = std.testing;
    var c: Controller = .{};
    c.decoded(128000);
    c.filled(100, 50000);
    try t.expectEqual(256, c.cap(1024, 1));
    try t.expectEqual(64, c.cap(1024, 8));
    try t.expectEqual(0, c.cap(1024, 0));
    try t.expectEqual(19, c.cap(19, 2));
    const stable = c;
    c.decoded(-1);
    c.filled(std.math.maxInt(u64), 50);
    c.filled(0, 50);
    try t.expectEqualDeep(stable, c);
    try t.expectEqual(fill.Share.Policy.adaptive, fill.Share.policyOf(" adaptive "));
    try fixture(struct {
        fn body(h: *LaneHost, calls: *Calls) !void {
            const oldest = &h.filling.items[0].stream;
            const shorter = &h.filling.items[1].stream;
            fill.run(h);
            try t.expectEqual(1, calls.n);
            try t.expectEqual(shorter, calls.streams[0]);
            try t.expectEqual(256, calls.caps[0]);
            h.filling.items[0].fill_wait = fill.preference_rounds;
            h.share.balance = .{ .round_ns = 128000, .row_ns = 1000 };
            fill.run(h);
            try t.expectEqual(oldest, calls.streams[1]);
            try t.expectEqual(128, calls.caps[1]);
            try t.expectEqual(0, h.share.call_rows);
            h.share.debt_ns = 1;
            fill.run(h);
            try t.expectEqual(2, calls.n);
        }
    }.body, true, &.{ 4096, 2048 }, .{ .policy = .adaptive, .tokens = 1024 });
}
