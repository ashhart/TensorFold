//! Opt-in TF_DSV41_DRAFT_AUTOSKIP state and policy helpers (default off).
const std = @import("std");
const env = @import("sys").environment;
const costs = @import("costs.zig");

pub const Mode = enum(u8) { off = 0, auto = 1, always_plain = 2 };

pub fn parseMode(raw: ?[]const u8) !u8 {
    return @intCast(try env.value(u8, "TF_DSV41_DRAFT_AUTOSKIP", raw, 0));
}

pub fn readMode() !u8 {
    return @intCast(try env.read(u8, "TF_DSV41_DRAFT_AUTOSKIP", 0));
}

pub const State = struct {
    skip_rem: u32 = 0,
    draft_rounds: u32 = 0,
    ema_tok: f64 = 0.0,
    ema_ms: f64 = 0.0,

    pub fn blocks(self: *const State, mode: u8, n_requests: usize) bool {
        return mode == 2 or (mode == 1 and n_requests == 1 and self.skip_rem > 0);
    }

    pub fn observe(self: *State, mode: u8, n_windows: usize, n_tokens: usize, acc: u32, c: *const costs.Costs) bool {
        if (mode == 2) return true;
        if (mode == 1 and n_windows == 1 and n_tokens >= 2) {
            const v0 = c.windowMs(1);
            const vr = c.windowMs(@intCast(n_tokens));
            const dm = c.draft;
            const rtok: f64 = @floatFromInt(acc + 1);
            const rms: f64 = vr + dm;
            if (self.draft_rounds == 0) {
                self.ema_tok = rtok;
                self.ema_ms = rms;
            } else {
                self.ema_tok = 0.75 * self.ema_tok + 0.25 * rtok;
                self.ema_ms = 0.75 * self.ema_ms + 0.25 * rms;
            }
            self.draft_rounds +|= 1;
            if (self.draft_rounds >= 4 and v0 > 0.0 and self.ema_ms > 0.0 and (self.ema_tok / self.ema_ms) < (0.98 / v0)) {
                self.skip_rem = 32;
                self.draft_rounds = 2;
                return true;
            }
        }
        return false;
    }

    pub fn takeSkip(self: *State, mode: u8, n_requests: usize) bool {
        if (mode == 2) return true;
        if (mode == 1 and n_requests == 1 and self.skip_rem > 0) {
            self.skip_rem -= 1;
            return true;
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

test "draft autoskip: mode 0 is a no-op, mode 1 skips slow drafts for 32 rounds, mode 2 stays plain" {
    const t = std.testing;
    var v = [_]f64{ 10.0, 11.0, 12.0, 13.0, 14.0 };
    var c: costs.Costs = .{ .verify = &v, .draft = 10.0 };

    var s0: State = .{};
    for (0..8) |_| try t.expect(!s0.observe(0, 1, 5, 0, &c));
    try t.expect(!s0.blocks(0, 1));
    try t.expect(!s0.takeSkip(0, 1));

    var s2: State = .{};
    try t.expect(s2.blocks(2, 1));
    try t.expect(s2.observe(2, 1, 5, 4, &c));
    try t.expect(s2.takeSkip(2, 1));

    // Slow draft (1/24 < 0.98/10) triggers a 32-round plain skip on round 4.
    var s1: State = .{};
    for (0..3) |_| try t.expect(!s1.observe(1, 1, 5, 0, &c));
    try t.expect(s1.observe(1, 1, 5, 0, &c));
    try t.expectEqual(@as(u32, 32), s1.skip_rem);
    try t.expect(s1.blocks(1, 1));
    for (0..32) |_| try t.expect(s1.takeSkip(1, 1));
    try t.expect(!s1.blocks(1, 1));
    try t.expect(!s1.takeSkip(1, 1));
}
