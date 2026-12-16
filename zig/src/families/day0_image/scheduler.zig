//! The Day-0 flow-matching schedule contract: scheduler_config.json and caller step counts, sigmas and timesteps.
const std = @import("std");
const f = @import("fields.zig");

pub const class = "FlowMatchEulerDiscreteScheduler";
/// The most denoising steps a request may ask for.
pub const max_steps: u32 = 1000;

/// Dynamic-shift endpoints lie in (-shift_bound, shift_bound], which keeps mu's slope and line finite.
pub const shift_bound: f64 = 1e6;

pub const TimeShift = enum { exponential, linear };

pub const Config = struct {
    train_steps: u32 = 1000,
    shift: f64 = 1.0,
    dynamic: bool = false,
    base_shift: f64 = 0.5,
    max_shift: f64 = 1.15,
    base_seq: u32 = 256,
    max_seq: u32 = 4096,
    terminal: ?f64 = null,
    time_shift: TimeShift = .exponential,
};

/// Options that change the noise grid in ways the contract does not describe; any of them on is refused by name.
pub const refused = [_][]const u8{ "use_karras_sigmas", "use_exponential_sigmas", "use_beta_sigmas", "invert_sigmas", "stochastic_sampling" };

/// Reads scheduler/scheduler_config.json with diffusers' defaults for absent keys; bad values are named errors.
pub fn parse(gpa: std.mem.Allocator, text: []const u8) !Config {
    const doc = std.json.parseFromSlice(std.json.Value, gpa, text, .{}) catch |e| return if (e == error.OutOfMemory) e else error.BadConfig;
    defer doc.deinit();
    const o = try f.object(doc.value);
    try f.class(o, class, error.NotFlowMatch);
    inline for (refused) |key| if (try f.flagOr(o, key, false)) return error.UnsupportedScheduler;
    var c: Config = .{
        .train_steps = try f.intOr(o, "num_train_timesteps", 1000, 2, 1 << 20),
        .shift = try f.numberOr(o, "shift", 1.0, 0, 1e6),
        .dynamic = try f.flagOr(o, "use_dynamic_shifting", false),
        .base_shift = try f.numberOr(o, "base_shift", 0.5, -shift_bound, shift_bound),
        .max_shift = try f.numberOr(o, "max_shift", 1.15, -shift_bound, shift_bound),
        .base_seq = try f.intOr(o, "base_image_seq_len", 256, 1, 1 << 24),
        .max_seq = try f.intOr(o, "max_image_seq_len", 4096, 1, 1 << 24),
    };
    if (o.get("shift_terminal")) |v| if (v != .null) {
        c.terminal = try f.numberValue(v, 0, 1);
    };
    if (o.get("time_shift_type")) |v| {
        if (v != .string) return error.BadField;
        c.time_shift = std.meta.stringToEnum(TimeShift, v.string) orelse return error.UnsupportedScheduler;
    }
    try validate(&c);
    return c;
}

/// The rules a parsed or hand-built config must meet.
pub fn validate(c: *const Config) !void {
    if (c.train_steps < 2) return error.BadField;
    if (!std.math.isFinite(c.shift) or !(c.shift > 0)) return error.BadField;
    if (c.dynamic and c.base_seq >= c.max_seq) return error.BadShiftWindow;
    if (!endpoint(c.base_shift) or !endpoint(c.max_shift)) return error.BadField;
    if (c.terminal) |x| if (!std.math.isFinite(x) or !(x > 0) or !(x < 1)) return error.BadField;
}

/// A dynamic-shift endpoint the parser would admit: NaN, infinities and values past shift_bound are not.
fn endpoint(x: f64) bool {
    return x > -shift_bound and x <= shift_bound;
}

/// A request's step count: 1 to the smaller of max_steps and the trained timesteps.
pub fn steps(c: *const Config, n: u64) error{BadSteps}!u32 {
    if (n == 0 or n > @min(max_steps, c.train_steps)) return error.BadSteps;
    return @intCast(n);
}

/// Caller sigmas: 1 to max_steps finite values in (0, 1], strictly decreasing (the trailing 0 is the scheduler's).
pub fn sigmas(s: []const f64) error{BadSigmas}!void {
    if (s.len == 0 or s.len > max_steps) return error.BadSigmas;
    for (s, 0..) |x, i| {
        if (!std.math.isFinite(x) or !(x > 0) or x > 1) return error.BadSigmas;
        if (i > 0 and !(x < s[i - 1])) return error.BadSigmas;
    }
}

/// Caller timesteps: 1 to max_steps finite values in (0, train_steps], strictly decreasing.
pub fn timesteps(c: *const Config, ts: []const f64) error{BadTimesteps}!void {
    const top: f64 = @floatFromInt(c.train_steps);
    if (ts.len == 0 or ts.len > max_steps) return error.BadTimesteps;
    for (ts, 0..) |x, i| {
        if (!std.math.isFinite(x) or !(x > 0) or x > top) return error.BadTimesteps;
        if (i > 0 and !(x < ts[i - 1])) return error.BadTimesteps;
    }
}

/// The dynamic shift's mu for `seq` latent rows: linear from (base_seq, base_shift) to (max_seq, max_shift).
pub fn mu(c: *const Config, seq: u32) error{ NotDynamic, BadSequence }!f64 {
    if (!c.dynamic) return error.NotDynamic;
    if (seq == 0) return error.BadSequence;
    const slope = (c.max_shift - c.base_shift) / @as(f64, @floatFromInt(c.max_seq - c.base_seq));
    return c.base_shift + slope * (@as(f64, @floatFromInt(seq)) - @as(f64, @floatFromInt(c.base_seq)));
}
