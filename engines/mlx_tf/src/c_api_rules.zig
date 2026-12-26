//! The device-free rules of include/tensorfold.h. engines/mlx_tf and engines/vulkan_tf carry identical copies.
const std = @import("std");

pub const abi_version: u32 = 1;
pub const bad_option: i32 = -8;

pub const TokenCb = ?*const fn (
    user_data: ?*anyopaque,
    token_id: u32,
    utf8: [*]const u8,
    utf8_len: usize,
) callconv(.c) u8;

/// Hands tokens to the caller until it returns 0, then drops the rest: a drafted decoder may run on after a stop.
pub const Gate = struct {
    on_token: TokenCb,
    user_data: ?*anyopaque,
    delivered: u32 = 0,
    stopped: bool = false,

    pub fn onToken(raw: ?*anyopaque, token_id: u32, utf8: [*]const u8, utf8_len: usize) callconv(.c) u8 {
        const gate: *Gate = @ptrCast(@alignCast(raw.?));
        if (gate.stopped) return 0;
        gate.delivered += 1;
        const f = gate.on_token orelse return 1;
        if (f(gate.user_data, token_id, utf8, utf8_len) != 0) return 1;
        gate.stopped = true;
        return 0;
    }
};

/// Both samplers take top_p 0, a NaN min_p and repetition_penalty 0 as "off"; refuse such values instead.
pub fn optionsValid(o: anytype) bool {
    if (o._pad != 0 or o._reserved != 0) return false;
    if (!std.math.isFinite(o.temperature) or o.temperature < 0) return false;
    if (!(o.top_p > 0 and o.top_p <= 1)) return false;
    if (!(o.min_p >= 0 and o.min_p <= 1)) return false;
    if (!std.math.isFinite(o.repetition_penalty) or o.repetition_penalty <= 0) return false;
    return std.math.isFinite(o.frequency_penalty) and std.math.isFinite(o.presence_penalty);
}

/// Metal answers -11 for a bad image and -12 for its memory budget where Vulkan answers -7 and -2.
pub fn publicCode(rc: i32) i32 {
    return switch (rc) {
        -11 => -7,
        -12 => -2,
        else => rc,
    };
}

pub fn errorText(code: i32) [*:0]const u8 {
    return switch (code) {
        0 => "ok",
        -1 => "no engine",
        -2 => "out of memory",
        -3 => "the tokenizer failed",
        -4 => "the engine failed",
        -5 => "the prompt is empty",
        -6 => "the prompt and its images do not fit the context, or there are more than 64 images",
        -7 => "an image could not be read",
        -8 => "an option is out of range",
        -10 => "the model has no vision encoder",
        else => "unknown error",
    };
}

const Seen = struct {
    ids: [8]u32 = @splat(0),
    n: usize = 0,
    stop_at: usize,

    fn onToken(raw: ?*anyopaque, token_id: u32, _: [*]const u8, _: usize) callconv(.c) u8 {
        const seen: *Seen = @ptrCast(@alignCast(raw.?));
        seen.ids[seen.n] = token_id;
        seen.n += 1;
        return if (seen.n == seen.stop_at) 0 else 1;
    }
};

test "audit safety: tensorfold gate makes no call after a stop and counts what it delivered" {
    var seen = Seen{ .stop_at = 3 };
    var gate = Gate{ .on_token = Seen.onToken, .user_data = &seen };
    const answers = [_]u8{ 1, 1, 0, 0, 0 };
    for (answers, 0..) |want, i| {
        try std.testing.expectEqual(want, Gate.onToken(&gate, @intCast(10 + i), "x", 1));
    }
    try std.testing.expectEqualSlices(u32, &.{ 10, 11, 12 }, seen.ids[0..seen.n]);
    try std.testing.expectEqual(@as(u32, 3), gate.delivered);

    var silent = Gate{ .on_token = null, .user_data = null };
    for (0..4) |_| try std.testing.expectEqual(@as(u8, 1), Gate.onToken(&silent, 5, "", 0));
    try std.testing.expectEqual(@as(u32, 4), silent.delivered);
}

test "audit safety: tensorfold options refuse values a sampler would drop" {
    const Options = struct {
        temperature: f32 = 0,
        top_p: f32 = 1,
        min_p: f32 = 0,
        _pad: u8 = 0,
        repetition_penalty: f32 = 1,
        frequency_penalty: f32 = 0,
        presence_penalty: f32 = 0,
        _reserved: u32 = 0,
    };
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    const good = [_]Options{
        .{},
        .{ .temperature = 1.5, .top_p = 0.9, .min_p = 0.05 },
        .{ .repetition_penalty = 1.1, .frequency_penalty = -2 },
    };
    for (good) |o| try std.testing.expect(optionsValid(o));
    const bad = [_]Options{
        .{ .temperature = -0.1 },
        .{ .temperature = nan },
        .{ .top_p = 0 },
        .{ .top_p = 1.01 },
        .{ .top_p = nan },
        .{ .min_p = -0.1 },
        .{ .min_p = nan },
        .{ .repetition_penalty = 0 },
        .{ .repetition_penalty = inf },
        .{ .frequency_penalty = nan },
        .{ .presence_penalty = inf },
        .{ ._pad = 1 },
        .{ ._reserved = 1 },
    };
    for (bad) |o| try std.testing.expect(!optionsValid(o));
}

test "audit safety: tensorfold maps Metal's image codes and words every code" {
    try std.testing.expectEqual(@as(i32, -7), publicCode(-11));
    try std.testing.expectEqual(@as(i32, -2), publicCode(-12));
    const codes = [_]i32{ 0, -1, -2, -3, -4, -5, -6, -7, -8, -10 };
    for (codes) |code| {
        try std.testing.expectEqual(code, publicCode(code));
        try std.testing.expect(!std.mem.eql(u8, std.mem.span(errorText(code)), "unknown error"));
    }
    try std.testing.expectEqualStrings("unknown error", std.mem.span(errorText(-99)));
}
