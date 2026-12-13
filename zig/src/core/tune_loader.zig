//! Serve's zero-config recipe step: a sealed recipe for this exact fingerprint, or the defaults, never a partial mix.

const std = @import("std");
const recipe = @import("tune_recipe.zig");
const registry = @import("tune_registry.zig");
const fingerprint = @import("tune_fingerprint.zig");
const Allocator = std.mem.Allocator;

/// The process environment as the loader sees it: an explicit setting is never replaced.
pub const Setter = struct {
    ctx: *anyopaque,
    getFn: *const fn (ctx: *anyopaque, name: [:0]const u8) ?[]const u8,
    setFn: *const fn (ctx: *anyopaque, name: [:0]const u8, value: [:0]const u8) bool,
    unsetFn: *const fn (ctx: *anyopaque, name: [:0]const u8) void,
};

pub const Request = struct {
    /// `--no-recipe` or TF_TUNE_RECIPE=0.
    opt_out: bool = false,
    /// The recipe folder; null when none can be named (no HOME and no TF_TUNE_RECIPE_DIR).
    dir: ?[]const u8,
    /// This process's fingerprint; null when it cannot be made, which loads nothing.
    live: ?fingerprint.Fingerprint,
    target: registry.Target,
};

pub const Kind = enum {
    off,
    unidentified,
    none,
    rejected,
    applied,

    pub fn label(k: Kind) []const u8 {
        return @tagName(k);
    }
};

pub const Report = struct {
    kind: Kind,
    path: ?[]u8 = null,
    /// Why a recipe was refused: a `recipe.LoadError` name, or "SetFailed".
    why: []const u8 = "",
    applied: u32 = 0,
    /// Recipe settings the environment already named, left as the user set them.
    kept: u32 = 0,
    gain_pct: f64 = 0,
    prompts: u32 = 0,

    pub fn deinit(r: *Report, a: Allocator) void {
        if (r.path) |p| a.free(p);
        r.* = undefined;
    }
};

const max_name = 128;
const max_value = 256;

/// Decides and applies: off, no identity, no recipe or a refused one change nothing; otherwise every setting at once.
pub fn run(a: Allocator, io: std.Io, req: Request, env: Setter) !Report {
    if (req.opt_out) return .{ .kind = .off };
    const dir = req.dir orelse return .{ .kind = .unidentified };
    const live = req.live orelse return .{ .kind = .unidentified };
    fingerprint.validate(live) catch return .{ .kind = .unidentified };
    const path = try recipe.pathFor(a, dir, live);
    errdefer a.free(path);
    var loaded = recipe.load(a, io, path) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.NotFound => return .{ .kind = .none, .path = path },
        else => return .{ .kind = .rejected, .path = path, .why = @errorName(e) },
    };
    defer loaded.deinit();
    const body = loaded.body();
    recipe.verify(body, live, req.target) catch |e| return .{ .kind = .rejected, .path = path, .why = @errorName(e) };
    for (body.overrides) |ov| if (ov.name.len >= max_name or ov.value.len >= max_value) {
        return .{ .kind = .rejected, .path = path, .why = "Malformed" };
    };
    var report: Report = .{ .kind = .applied, .path = path, .gain_pct = body.receipt.gain_pct, .prompts = body.receipt.prompts };
    var set_names: [recipe.max_overrides][max_name:0]u8 = undefined;
    var set_count: usize = 0;
    for (body.overrides) |ov| {
        var name_buf: [max_name:0]u8 = undefined;
        var value_buf: [max_value:0]u8 = undefined;
        const name = zero(&name_buf, ov.name);
        if (env.getFn(env.ctx, name) != null) {
            report.kept += 1;
            continue;
        }
        if (!env.setFn(env.ctx, name, zero(&value_buf, ov.value))) {
            for (set_names[0..set_count]) |*done| env.unsetFn(env.ctx, std.mem.sliceTo(done, 0));
            return .{ .kind = .rejected, .path = path, .why = "SetFailed" };
        }
        _ = zero(&set_names[set_count], ov.name);
        set_count += 1;
        report.applied += 1;
    }
    return report;
}

fn zero(buf: anytype, text: []const u8) [:0]const u8 {
    @memcpy(buf[0..text.len], text);
    buf[text.len] = 0;
    return buf[0..text.len :0];
}

/// One log line for serve: what the recipe step did, never the recipe's values beyond knob counts.
pub fn describe(a: Allocator, r: Report) ![]u8 {
    const path = r.path orelse "";
    return switch (r.kind) {
        .off => a.dupe(u8, "recipe: off (--no-recipe or TF_TUNE_RECIPE=0); serving defaults"),
        .unidentified => a.dupe(u8, "recipe: this device or checkpoint could not be fingerprinted; serving defaults"),
        .none => a.dupe(u8, "recipe: none for this device and checkpoint; serving defaults"),
        .rejected => std.fmt.allocPrint(a, "recipe: ignored {s} ({s}); serving defaults", .{ path, r.why }),
        .applied => std.fmt.allocPrint(a, "recipe: applied {d} exact setting(s) from {s} (+{d:.1}% committed tok/s, bit-exact on {d} prompts; {d} kept from the environment)", .{ r.applied, path, r.gain_pct, r.prompts, r.kept }),
    };
}
