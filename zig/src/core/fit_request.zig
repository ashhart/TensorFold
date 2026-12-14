//! One fit request: each serving setting with where it came from, normalized once for `fit` and `serve --auto-fit`.
const std = @import("std");
const plan = @import("low_memory_plan.zig");
const parallel = @import("parallel.zig");

/// Omitted: the flag was absent. Auto: the flag asked for an automatic value. Fixed: the user named the value.
pub const Provenance = enum { omitted, auto, fixed };

/// `--context`: absent, a named token count, or 0 (the trained window, fixed; a family may refuse it by name).
pub const Context = union(enum) {
    omitted,
    fixed: u32,
    trained,

    pub fn provenance(c: Context) Provenance {
        return if (c == .omitted) .omitted else .fixed;
    }
};

pub const Kv = enum { bf16, fp8 };

/// `value`: the named count when fixed; an omitted or automatic request takes the family's ceiling for the plan.
pub const Lanes = struct { provenance: Provenance = .omitted, value: u32 = 0 };
pub const Cache = struct { provenance: Provenance = .omitted, bytes: u64 = 0 };
/// The weight placement: omitted lets the family's approved order decide; fixed keeps only the first placement.
pub const Residency = struct { provenance: Provenance = .omitted };
pub const Precision = struct { provenance: Provenance = .omitted, kv: Kv = .bf16 };

pub const FitRequest = struct {
    context: Context = .omitted,
    lanes: Lanes = .{},
    cache: Cache = .{},
    residency: Residency = .{},
    precision: Precision = .{},
};

/// The serve flags a request reads, as the serve parser stores them; null or unnamed means absent.
pub const Flags = struct {
    context: ?i64 = null,
    parallel: []const u8 = "auto",
    parallel_named: bool = false,
    prompt_cache_gib: ?f64 = null,
    kv_cache: ?[]const u8 = null,
    residency_named: bool = false,
};

pub const FlagError = error{ BadContext, BadParallel, BadCache, BadPrecision };

/// The request `flags` name; malformed, negative or non-finite values keep their named refusals.
pub fn fromFlags(flags: Flags) FlagError!FitRequest {
    var r: FitRequest = .{};
    if (flags.context) |n| r.context = if (n == 0) .trained else .{ .fixed = std.math.cast(u32, n) orelse return error.BadContext };
    if (flags.parallel_named) {
        r.lanes = switch (parallel.parse(flags.parallel) orelse return error.BadParallel) {
            .auto => .{ .provenance = .auto },
            .fixed => |n| .{ .provenance = .fixed, .value = n },
        };
    }
    if (flags.prompt_cache_gib) |g| {
        if (!std.math.isFinite(g) or g < 0 or g * (1 << 30) >= 0x1p64) return error.BadCache;
        r.cache = .{ .provenance = .fixed, .bytes = @intFromFloat(g * (1 << 30)) };
    }
    if (flags.kv_cache) |text| {
        r.precision = .{ .provenance = .fixed, .kv = std.meta.stringToEnum(Kv, text) orelse return error.BadPrecision };
    }
    if (flags.residency_named) r.residency.provenance = .fixed;
    return r;
}

/// What a family serves: its trained window, default and lattice, lane ceiling, cache policy and KV formats.
pub const Limits = struct {
    trained_context: u32,
    default_context: u32,
    context_step: u32 = 256,
    min_context: u32 = 256,
    max_streams: u32,
    cache_target: u64 = 0,
    cache_floor: u64 = 0,
    zero_context_refused: bool = false, // Qwen27 refuses --context 0 by name until a documented migration
    fp8_kv: bool = false,
};

pub const ResolveError = error{ ZeroContextRefused, PastTrainedContext, TooManyLanes, UnsupportedKv, BadLimits };

/// The planner request: fixed values stay exact, automatic ones may shrink; precision never changes here.
pub fn resolve(r: FitRequest, limits: Limits) ResolveError!plan.Request {
    if (limits.trained_context == 0 or limits.default_context == 0 or limits.max_streams == 0 or limits.context_step == 0 or
        limits.min_context == 0 or limits.cache_floor > limits.cache_target) return error.BadLimits;
    if (r.precision.kv == .fp8 and !limits.fp8_kv) return error.UnsupportedKv;
    var context: u32 = @min(limits.default_context, limits.trained_context);
    switch (r.context) {
        .omitted => {},
        .trained => context = if (limits.zero_context_refused) return error.ZeroContextRefused else limits.trained_context,
        .fixed => |n| context = if (n == 0 or n > limits.trained_context) return error.PastTrainedContext else n,
    }
    const fixed_lanes = r.lanes.provenance == .fixed;
    if (fixed_lanes and r.lanes.value > limits.max_streams) return error.TooManyLanes;
    const lanes = if (fixed_lanes) r.lanes.value else limits.max_streams; // the plan shrinks it to what memory holds
    const fixed_cache = r.cache.provenance == .fixed;
    return .{
        .context = context,
        .streams = lanes,
        .exact_context = r.context != .omitted,
        .fixed_streams = fixed_lanes,
        .context_step = limits.context_step,
        .min_context = @min(limits.min_context, context),
        .prompt_cache = if (fixed_cache) r.cache.bytes else limits.cache_target,
        .prompt_cache_floor = if (fixed_cache) null else limits.cache_floor,
    };
}

/// The request's settings by name and provenance, for the receipt.
pub fn describe(r: FitRequest) struct {
    context: Provenance,
    context_value: ?u32,
    context_trained: bool,
    lanes: Provenance,
    lanes_value: u32,
    cache: Provenance,
    cache_bytes: u64,
    residency: Provenance,
    kv: Provenance,
    kv_value: Kv,
} {
    return .{
        .context = r.context.provenance(),
        .context_value = if (r.context == .fixed) r.context.fixed else null,
        .context_trained = r.context == .trained,
        .lanes = r.lanes.provenance,
        .lanes_value = r.lanes.value,
        .cache = r.cache.provenance,
        .cache_bytes = r.cache.bytes,
        .residency = r.residency.provenance,
        .kv = r.precision.provenance,
        .kv_value = r.precision.kv,
    };
}

test {
    _ = @import("fit_unbounded_test.zig");
}
