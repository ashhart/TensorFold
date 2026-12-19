//! Opt-in TF_DSV41_DRAFT_AUTOSKIP state and policy helpers (default off).
const std = @import("std");
const env = @import("sys").environment;
const costs = @import("costs.zig");

pub const Mode = enum(u8) { off = 0, auto = 1, always_plain = 2 };
pub const base_skip: u32 = 16;
pub const max_skip: u32 = 128;
pub const probe_min: u32 = 256;
pub const plain_margin: f64 = 1.02;

pub fn parseMode(raw: ?[]const u8) !u8 {
    return @intCast(try env.value(u8, "TF_DSV41_DRAFT_AUTOSKIP", raw, 0));
}

pub fn readMode() !u8 {
    return @intCast(try env.read(u8, "TF_DSV41_DRAFT_AUTOSKIP", 0));
}

pub const State = struct {
    skip_rem: u32 = 0, // plain rounds still owed before the next probe
    next_skip: u32 = base_skip, // the next skip length, doubled by a losing probe
    bypass: bool = false, // a losing draft paused this stream's drafting
    probe_pending: bool = false, // the skip is over; the next drafted round probes
    plain_ms: ?f64 = null, // measured EWMA of plain rounds at this stream's context
    reply_left: u32 = std.math.maxInt(u32), // tokens the reply may still emit

    fn short(self: *const State) bool {
        return self.reply_left < probe_min;
    }

    fn plainRate(self: *const State, c: *const costs.Costs) f64 {
        if (self.plain_ms) |ms| return if (ms > 0.0) 1.0 / ms else 0.0;
        const base = c.windowMs(1);
        if (base <= 0.0) return 0.0;
        return @min(2.0 / base, 0.060);
    }

    pub fn blocks(self: *const State, mode: u8, n_requests: usize) bool {
        return mode == 2 or (mode == 1 and n_requests == 1 and (self.skip_rem > 0 or (self.probe_pending and self.short())));
    }

    pub fn takeSkip(self: *State, mode: u8, n_requests: usize) bool {
        if (mode == 2) return true;
        if (mode != 1 or n_requests != 1) return false;
        if (self.skip_rem > 0) {
            self.skip_rem -= 1;
            if (self.skip_rem == 0) self.probe_pending = true;
            return true;
        }
        return self.probe_pending and self.short();
    }

    /// A single window's completed round. `ms <= 0` falls back to the cost table (host tests without a clock).
    pub fn observe(self: *State, mode: u8, n_windows: usize, n_tokens: usize, acc: u32, c: *const costs.Costs, ms: f64, reply_left: u32) bool {
        self.reply_left = reply_left;
        if (mode == 2) return true;
        if (mode != 1 or n_windows != 1) return false;
        const drafted = n_tokens >= 2;
        var round_ms = ms;
        if (drafted) {
            round_ms = if (ms > 0.0) ms + c.draft else c.windowMs(@intCast(n_tokens)) + c.draft;
        } else {
            round_ms = if (ms > 0.0) ms else c.windowMs(1);
        }
        if (round_ms <= 0.0) return false;
        if (!drafted) {
            if (self.bypass) self.plain_ms = if (self.plain_ms) |p| 0.5 * p + 0.5 * round_ms else round_ms;
            return false;
        }
        const rate: f64 = @as(f64, @floatFromInt(acc + 1)) / round_ms;
        const plain = self.plainRate(c);
        const was_probe = self.probe_pending;
        self.probe_pending = false;
        if (plain > 0.0 and rate < plain * plain_margin) {
            if (was_probe) {
                self.next_skip = @min(2 * self.next_skip, max_skip);
            } else {
                self.next_skip = base_skip;
            }
            self.skip_rem = self.next_skip;
            self.bypass = true;
            return true;
        }
        if (was_probe) {
            self.next_skip = base_skip;
            self.bypass = false;
            self.skip_rem = 0;
        }
        return false;
    }
};

test "draft autoskip: env parser defaults off and validates explicit modes" {
    const t = std.testing;
    try t.expectEqual(@as(u8, 0), try parseMode(null));
    for ([_][]const u8{ "0", "false", "off" }) |s| try t.expectEqual(@as(u8, 0), try parseMode(s));
    for ([_][]const u8{ "1", "true", "on", "auto" }) |s| try t.expectEqual(@as(u8, 1), try parseMode(s));
    for ([_][]const u8{ "2", "always", "plain" }) |s| try t.expectEqual(@as(u8, 2), try parseMode(s));
    for ([_][]const u8{ "", " ", "3", "yes", "auto " }) |bad| {
        try t.expectError(error.InvalidEnvironment, parseMode(bad));
    }
}

test "draft autoskip: mode 0 is a no-op, mode 2 stays plain" {
    const t = std.testing;
    var v = [_]f64{ 10.0, 11.0, 12.0, 13.0, 14.0 };
    var c: costs.Costs = .{ .verify = &v, .draft = 10.0 };

    var s0: State = .{};
    for (0..8) |_| try t.expect(!s0.observe(0, 1, 5, 0, &c, 100.0, 10000));
    try t.expect(!s0.blocks(0, 1));
    try t.expect(!s0.takeSkip(0, 1));

    var s2: State = .{};
    try t.expect(s2.blocks(2, 1));
    try t.expect(s2.observe(2, 1, 5, 4, &c, 100.0, 10000));
    try t.expect(s2.takeSkip(2, 1));
}

test "draft autoskip: a losing measured draft skips at once and plain EWMA is measured" {
    const t = std.testing;
    var v = [_]f64{ 10.0, 11.0, 12.0, 13.0, 14.0 };
    var c: costs.Costs = .{ .verify = &v, .draft = 0.0 };
    var s: State = .{};
    // 1 token / 100 ms loses to the 60 tok/s prior; one round is enough to pause.
    try t.expect(s.observe(1, 1, 5, 0, &c, 100.0, 10000));
    try t.expectEqual(base_skip, s.skip_rem);
    try t.expect(s.bypass);
    try t.expect(!s.observe(1, 1, 1, 0, &c, 20.0, 9999));
    try t.expectApproxEqAbs(@as(f64, 20.0), s.plain_ms.?, 1e-9);
    try t.expect(!s.observe(1, 1, 1, 0, &c, 40.0, 9998));
    try t.expectApproxEqAbs(@as(f64, 30.0), s.plain_ms.?, 1e-9);
}

test "draft autoskip: zero measured ms falls back to the cost table" {
    const t = std.testing;
    var v = [_]f64{ 10.0, 11.0, 12.0, 13.0, 14.0 };
    var c: costs.Costs = .{ .verify = &v, .draft = 10.0 };
    var s: State = .{};
    // The table prices 1 token at 24 ms, below the 60 tok/s prior; a missing clock behaves the same.
    try t.expect(s.observe(1, 1, 5, 0, &c, 0.0, 10000));
    try t.expectEqual(base_skip, s.skip_rem);
}

test "draft autoskip: the measured plain baseline scales the break-even by context" {
    const t = std.testing;
    const Case = struct { plain_ms: f64, expect_loss: bool };
    for ([_]Case{
        .{ .plain_ms = 20.0, .expect_loss = true },
        .{ .plain_ms = 80.0, .expect_loss = false },
    }) |case| {
        var v = [_]f64{ 10.0, 11.0, 12.0, 13.0, 14.0 };
        var c: costs.Costs = .{ .verify = &v, .draft = 0.0 };
        var s: State = .{ .plain_ms = case.plain_ms };
        // 6 tokens / 120 ms is 50 tok/s; the same round wins at 12.5 tok/s plain.
        try t.expectEqual(case.expect_loss, s.observe(1, 1, 6, 5, &c, 120.0, 10000));
        try t.expectEqual(case.expect_loss, s.bypass);
        try t.expectEqual(@as(u32, if (case.expect_loss) base_skip else 0), s.skip_rem);
    }
}

test "draft autoskip: losing probes back off 16, 32, 64, 128 and cap" {
    const t = std.testing;
    var v = [_]f64{ 10.0, 11.0, 12.0, 13.0, 14.0 };
    var c: costs.Costs = .{ .verify = &v, .draft = 0.0 };
    var s: State = .{};
    try t.expect(s.observe(1, 1, 5, 0, &c, 100.0, 10000));
    const waits = [_]u32{ 32, 64, 128, 128 };
    for (waits) |want_next| {
        var remaining = s.skip_rem;
        while (remaining > 0) : (remaining -= 1) try t.expect(s.takeSkip(1, 1));
        try t.expect(s.probe_pending);
        try t.expect(s.observe(1, 1, 5, 0, &c, 100.0, 10000));
        try t.expectEqual(want_next, s.next_skip);
        try t.expectEqual(want_next, s.skip_rem);
        try t.expect(s.bypass);
    }
    // One more losing probe leaves the cap at 128.
    var remaining = s.skip_rem;
    while (remaining > 0) : (remaining -= 1) try t.expect(s.takeSkip(1, 1));
    try t.expect(s.observe(1, 1, 5, 0, &c, 100.0, 10000));
    try t.expectEqual(max_skip, s.skip_rem);
    try t.expectEqual(max_skip, s.next_skip);
}

test "draft autoskip: a winning probe clears bypass and resets the wait" {
    const t = std.testing;
    var v = [_]f64{ 10.0, 11.0, 12.0, 13.0, 14.0 };
    var c: costs.Costs = .{ .verify = &v, .draft = 0.0 };
    var s: State = .{};
    try t.expect(s.observe(1, 1, 5, 0, &c, 100.0, 10000));
    var remaining = s.skip_rem;
    while (remaining > 0) : (remaining -= 1) try t.expect(s.takeSkip(1, 1));
    try t.expect(s.probe_pending);
    try t.expect(!s.observe(1, 1, 6, 5, &c, 10.0, 10000));
    try t.expect(!s.bypass);
    try t.expect(!s.probe_pending);
    try t.expectEqual(@as(u32, 0), s.skip_rem);
    try t.expectEqual(base_skip, s.next_skip);
    // A later loss starts a fresh episode at the base wait.
    try t.expect(s.observe(1, 1, 5, 0, &c, 100.0, 10000));
    try t.expectEqual(base_skip, s.skip_rem);
}

test "draft autoskip: a short reply stays plain instead of spending probes" {
    const t = std.testing;
    var v = [_]f64{ 10.0, 11.0, 12.0, 13.0, 14.0 };
    var c: costs.Costs = .{ .verify = &v, .draft = 0.0 };
    var s: State = .{ .reply_left = 64 };
    try t.expect(s.observe(1, 1, 5, 0, &c, 100.0, 64));
    var remaining = s.skip_rem;
    while (remaining > 0) : (remaining -= 1) try t.expect(s.takeSkip(1, 1));
    try t.expect(s.probe_pending);
    try t.expect(s.blocks(1, 1));
    for (0..64) |_| {
        try t.expect(s.takeSkip(1, 1));
        try t.expectEqual(@as(u32, 0), s.skip_rem);
        try t.expectEqual(base_skip, s.next_skip);
    }
    try t.expect(s.blocks(1, 1));
    try t.expectEqual(base_skip, s.next_skip);
    s.reply_left = probe_min;
    try t.expect(!s.blocks(1, 1));
    try t.expect(!s.takeSkip(1, 1));
}
