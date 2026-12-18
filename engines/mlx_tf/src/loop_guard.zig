//! Opt-in cycle detector (MLX_TF_LOOP_GUARD=1 or TF_LOOP_GUARD_STRICT=1) for engines/mlx_tf.
const std = @import("std");

pub const Mode = enum { off, standard, strict };

pub const loop_max_period: usize = 8;
pub const loop_min_run: usize = 256;
pub const loop_warm_in: usize = 64;
pub const answer_short_min_run: usize = 512;
pub const answer_warm_in: usize = 64;

pub fn parseStrictEnv(sl: []const u8) bool {
    return sl.len > 0 and !std.mem.eql(u8, sl, "0") and !std.mem.eql(u8, sl, "false") and !std.mem.eql(u8, sl, "off");
}

pub fn modeFromEnv(guard_env: ?[]const u8, strict_env: ?[]const u8) Mode {
    if (strict_env) |v| {
        if (parseStrictEnv(v)) return .strict;
    }
    if (guard_env) |v| {
        if (parseStrictEnv(v)) return .standard;
    }
    return .off;
}

pub fn mode() Mode {
    const State = struct {
        var init_done: bool = false;
        var resolved: Mode = .off;
    };
    if (!State.init_done) {
        const guard_env: ?[]const u8 = if (std.c.getenv("MLX_TF_LOOP_GUARD")) |v| std.mem.span(v) else null;
        const strict_env: ?[]const u8 = if (std.c.getenv("TF_LOOP_GUARD_STRICT")) |v| std.mem.span(v) else null;
        State.resolved = modeFromEnv(guard_env, strict_env);
        State.init_done = true;
    }
    return State.resolved;
}

pub fn strictEnabled() bool {
    return mode() == .strict;
}

fn shortCycleWith(tokens: []const u32, min_run: usize, warm_in: usize) ?u32 {
    const n = tokens.len;
    if (n < min_run + 1) return null;
    for (1..loop_max_period + 1) |period| {
        if (n < min_run + period) break;
        if (n - min_run - period < warm_in) break;
        var matches = true;
        for (1..min_run + 1) |k| {
            if (tokens[n - k] != tokens[n - k - period]) {
                matches = false;
                break;
            }
        }
        if (matches) return @intCast(period);
    }
    return null;
}

pub fn strictThinkShortCycle(tokens: []const u32) ?u32 {
    const n = tokens.len;
    const min_warm: usize = 32;
    if (n < min_warm + 25) return null;
    for (1..33) |period| {
        const need: usize = if (period <= 12) @max(@as(usize, 24), 3 * period) else @max(@as(usize, 36), 2 * period);
        if (n < need + period) continue;
        if (n - need - period < min_warm) continue;
        var matches = true;
        for (1..need + 1) |k| {
            if (tokens[n - k] != tokens[n - k - period]) {
                matches = false;
                break;
            }
        }
        if (matches) return @intCast(period);
    }
    return null;
}

pub fn strictAnswerShortCycle(tokens: []const u32) ?u32 {
    const n = tokens.len;
    const min_warm: usize = 32;
    if (n < min_warm + 65) return null;
    for (1..17) |period| {
        const need: usize = @max(@as(usize, 64), 6 * period);
        if (n < need + period) continue;
        if (n - need - period < min_warm) continue;
        var matches = true;
        for (1..need + 1) |k| {
            if (tokens[n - k] != tokens[n - k - period]) {
                matches = false;
                break;
            }
        }
        if (matches) return @intCast(period);
    }
    return null;
}

pub const long_loop_min_period: usize = 9;
pub const long_loop_max_period: usize = 1024;
pub const long_loop_min_repeat: usize = 1024;
pub const strict_long_loop_min_repeat: usize = 36;

/// Detect a long cycle (period 9..1024) at the tail of `tokens` with `min_repeat` consecutive matching tokens.
pub fn longCycleWith(tokens: []const u32, min_repeat: usize) ?u32 {
    const n = tokens.len;
    if (n < min_repeat + long_loop_min_period) return null;
    const max_p = @min(long_loop_max_period, n - min_repeat);
    const tail = tokens[n - 1];
    const tail2 = tokens[n - 2];
    const tail3 = tokens[n - 3];
    for (long_loop_min_period..max_p + 1) |period| {
        if (tokens[n - 1 - period] != tail) continue;
        if (tokens[n - 2 - period] != tail2) continue;
        if (tokens[n - 3 - period] != tail3) continue;
        var ok = true;
        var k: usize = 4;
        while (k <= min_repeat) : (k += 1) {
            if (tokens[n - k] != tokens[n - k - period]) {
                ok = false;
                break;
            }
        }
        if (ok) return @intCast(period);
    }
    return null;
}

/// Detect a short or long cycle at the tail of `tokens` (`in_think` distinguishes thinking vs answer phase).
pub fn detectCycle(tokens: []const u32, in_think: bool, strict: bool) ?u32 {
    if (in_think) {
        if (if (strict) strictThinkShortCycle(tokens) else shortCycleWith(tokens, loop_min_run, loop_warm_in)) |p| return p;
    } else {
        if (if (strict) strictAnswerShortCycle(tokens) else shortCycleWith(tokens, answer_short_min_run, answer_warm_in)) |p| return p;
    }
    return longCycleWith(tokens, if (strict) strict_long_loop_min_repeat else long_loop_min_repeat);
}

/// Return true only when the caller opted into loop guard and a cycle matches that mode.
pub fn shouldStop(tokens: []const u32, in_think: bool, guard_mode: Mode) bool {
    return switch (guard_mode) {
        .off => false,
        .standard => detectCycle(tokens, in_think, false) != null,
        .strict => detectCycle(tokens, in_think, true) != null,
    };
}

test "loop_guard: default mode is off and never stops identical-token runs" {
    try std.testing.expectEqual(Mode.off, modeFromEnv(null, null));
    try std.testing.expectEqual(Mode.off, modeFromEnv("0", "0"));
    try std.testing.expectEqual(Mode.off, modeFromEnv("off", "false"));
    try std.testing.expectEqual(Mode.standard, modeFromEnv("1", null));
    try std.testing.expectEqual(Mode.strict, modeFromEnv(null, "1"));
    try std.testing.expectEqual(Mode.strict, modeFromEnv("1", "1"));

    var repeated: [1000]u32 = @splat(42);
    try std.testing.expect(!shouldStop(&repeated, true, .off));
    try std.testing.expect(!shouldStop(&repeated, false, .off));
    try std.testing.expect(shouldStop(&repeated, true, .standard));
    try std.testing.expect(shouldStop(&repeated, false, .standard));
    try std.testing.expect(shouldStop(&repeated, true, .strict));
    try std.testing.expect(shouldStop(&repeated, false, .strict));
}

test "loop_guard: TF_LOOP_GUARD_STRICT think (3x/36) and answer (64/6x) cycle detection" {
    try std.testing.expect(parseStrictEnv("1"));
    try std.testing.expect(!parseStrictEnv("0"));
    try std.testing.expect(!parseStrictEnv("off"));

    var buf: [160]u32 = undefined;
    for (0..32) |i| buf[i] = @intCast(5000 + i);
    for (32..80) |i| buf[i] = @intCast(100 + ((i - 32) % 10));
    try std.testing.expectEqual(@as(?u32, null), strictThinkShortCycle(buf[0..71]));
    try std.testing.expectEqual(@as(?u32, 10), strictThinkShortCycle(buf[0..72]));

    for (32..120) |i| buf[i] = @intCast(300 + ((i - 32) % 3));
    try std.testing.expectEqual(@as(?u32, null), strictAnswerShortCycle(buf[0..98]));
    try std.testing.expectEqual(@as(?u32, 3), strictAnswerShortCycle(buf[0..99]));

    // Strict long cycle (period=20, min_repeat=36)
    var lbuf: [120]u32 = undefined;
    for (0..32) |i| lbuf[i] = @intCast(7000 + i);
    for (32..96) |i| lbuf[i] = @intCast(900 + ((i - 32) % 20));
    try std.testing.expectEqual(@as(?u32, null), longCycleWith(lbuf[0..87], strict_long_loop_min_repeat));
    try std.testing.expectEqual(@as(?u32, 20), longCycleWith(lbuf[0..88], strict_long_loop_min_repeat));
    try std.testing.expectEqual(@as(?u32, 20), detectCycle(lbuf[0..88], true, true));
}
