//! Looped Qwen3.8-27B adapter settings: the sidecar JSON, the launch loop count and the refusals; no weights read.
const std = @import("std");

/// The only adapter layout this engine runs: the core 24..39 of Qwen3.8-27B's 64 layers.
pub const base_layers = 64;
pub const core_start = 24;
pub const core_end = 40;
/// Pass tables in the checkpoint have 7 rows; the published checkpoints train up to 4 passes.
pub const max_passes = 4;

pub const Adapter = struct {
    core_start: usize,
    core_end: usize,
    mixer_rank: usize,
    entry_rank: usize,
    lora_rank: usize,
    lora_alpha: f32,
    coda_lora_rank: usize,
    coda_lora_layers: usize,
    /// Highest loop count the checkpoint was trained for.
    t_max: usize,

    pub fn coreLen(a: Adapter) usize {
        return a.core_end - a.core_start;
    }

    /// Logical layers (one cache slot each) for `loops` runs of the core.
    pub fn logicalLayers(a: Adapter, loops: usize) usize {
        return a.core_start + loops * a.coreLen() + (base_layers - a.core_end);
    }

    /// `alpha / rank`, folded into each `lora_b` when a pass's LoRA is built.
    pub fn loraScale(a: Adapter) f32 {
        return a.lora_alpha / @as(f32, @floatFromInt(a.lora_rank));
    }
};

/// Which pass of the core a logical schedule step runs on, and its index inside its region.
/// For a core step `rem` is the offset inside the core range, matching a `rem_delta` row; for a
/// head or tail step it is the offset inside the head or tail region, matching a coda row.
/// With `loops` runs the step order is head, core x loops, tail; head and tail steps are pass 1.
pub const PassIndex = struct { pass: usize, rem: usize };

/// The engine loop config this adapter synthesizes on a plain checkpoint: the base has no
/// loop block, so admission installs {start, end, count=1, mhc=null}; `--loops` then reruns
/// `withLoops` for the requested T. mhc stays null: the adapter mixes passes low-rank, not Sinkhorn.
pub fn loopConfig(a: Adapter) @import("loop_config.zig").Config {
    return .{ .start = a.core_start, .end = a.core_end, .count = 1, .mhc = null };
}

/// The 1-based pass and within-region index of logical step `step` under `loops` runs of the core.
/// Adapter parts apply on passes 2 to `loops`; pass 1 head, core and tail steps run plain.
pub fn passIndex(a: Adapter, loops: usize, step: usize) PassIndex {
    if (step < a.core_start) return .{ .pass = 1, .rem = step };
    const rel = step - a.core_start;
    if (rel >= loops * a.coreLen()) return .{ .pass = 1, .rem = rel - loops * a.coreLen() };
    return .{ .pass = rel / a.coreLen() + 1, .rem = rel % a.coreLen() };
}

pub const Error = error{
    BadAdapterConfig,
    UnsupportedAdapterMode,
    UnsupportedAdapterLayout,
    BadLoopCount,
};

fn logError(msg: []const u8) void {
    std.log.err("{s}", .{msg});
}

/// Where a refusal's message goes; a test swaps it, since the test runner fails on a logged error.
pub var report: *const fn ([]const u8) void = logError;

fn refuse(err: Error, comptime fmt: []const u8, args: anytype) Error {
    var buf: [256]u8 = undefined;
    report(std.fmt.bufPrint(&buf, fmt, args) catch &buf);
    return err;
}

fn field(o: std.json.ObjectMap, scope: []const u8, key: []const u8) Error!std.json.Value {
    return o.get(key) orelse refuse(error.BadAdapterConfig, "{s}{s} is missing; the sidecar must carry it", .{ scope, key });
}

fn object(o: std.json.ObjectMap, scope: []const u8, key: []const u8) Error!std.json.ObjectMap {
    const x = try field(o, scope, key);
    if (x != .object) return refuse(error.BadAdapterConfig, "{s}{s} is not an object", .{ scope, key });
    return x.object;
}

fn uint(o: std.json.ObjectMap, scope: []const u8, key: []const u8) Error!usize {
    const x = try field(o, scope, key);
    if (x != .integer or x.integer < 0) return refuse(error.BadAdapterConfig, "{s}{s} is {f}; it must be a non-negative integer", .{ scope, key, std.json.fmt(x, .{}) });
    return std.math.cast(usize, x.integer) orelse refuse(error.BadAdapterConfig, "{s}{s} is {d}; too large", .{ scope, key, x.integer });
}

fn flag(o: std.json.ObjectMap, scope: []const u8, key: []const u8) Error!bool {
    const x = try field(o, scope, key);
    if (x != .bool) return refuse(error.BadAdapterConfig, "{s}{s} is {f}; it must be true or false", .{ scope, key, std.json.fmt(x, .{}) });
    return x.bool;
}

fn text(o: std.json.ObjectMap, scope: []const u8, key: []const u8) Error![]const u8 {
    const x = try field(o, scope, key);
    if (x != .string) return refuse(error.BadAdapterConfig, "{s}{s} is {f}; it must be a string", .{ scope, key, std.json.fmt(x, .{}) });
    return x.string;
}

fn number(o: std.json.ObjectMap, scope: []const u8, key: []const u8) Error!f32 {
    const x = try field(o, scope, key);
    const f: f64 = switch (x) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => return refuse(error.BadAdapterConfig, "{s}{s} is {f}; it must be a number", .{ scope, key, std.json.fmt(x, .{}) }),
    };
    if (!std.math.isFinite(f) or f <= 0) return refuse(error.BadAdapterConfig, "{s}{s} is {d}; it must be above 0", .{ scope, key, f });
    // checked as narrowed: 1e-100 is above 0 as an f64 but 0 as an f32, 1e39 infinite, a subnormal scale imprecise
    const g: f32 = @floatCast(f);
    if (!std.math.isNormal(g)) {
        const lo = std.math.floatMin(f32);
        const hi = std.math.floatMax(f32);
        return refuse(error.BadAdapterConfig, "{s}{s} is {e}; it must be a normal f32, {e} to {e}", .{ scope, key, f, lo, hi });
    }
    return g;
}

fn onlyText(scope: []const u8, key: []const u8, got: []const u8, want: []const u8) Error!void {
    if (!std.mem.eql(u8, got, want)) return refuse(error.UnsupportedAdapterMode, "{s}{s} is \"{s}\"; this engine runs \"{s}\"", .{ scope, key, got, want });
}

fn onlyFlag(scope: []const u8, key: []const u8, got: bool, want: bool) Error!void {
    if (got != want) return refuse(error.UnsupportedAdapterMode, "{s}{s} is {}; this engine runs {}", .{ scope, key, got, want });
}

/// Read the sidecar JSON (`version`, `loop_config`, `T_max`) and refuse every layout this slice does not run.
pub fn parseAdapter(root: std.json.Value) Error!Adapter {
    if (root != .object) return refuse(error.BadAdapterConfig, "the sidecar is not a JSON object", .{});
    const top = root.object;
    const version = try field(top, "", "version");
    if (version != .integer or version.integer != 2) return refuse(error.UnsupportedAdapterLayout, "version is {f}; this engine runs 2", .{std.json.fmt(version, .{})});
    const lc = try object(top, "", "loop_config");
    const s = "loop_config.";
    try onlyText(s, "mode", try text(lc, s, "mode"), "gated_workspace");
    try onlyText(s, "lora_targets", try text(lc, s, "lora_targets"), "routing_and_out");
    // The pass gates are per pass; an unconditioned or FP32-LoRA adapter has different tensors and maths.
    try onlyFlag(s, "per_pass_conditioning", try flag(lc, s, "per_pass_conditioning"), true);
    try onlyFlag(s, "fp32_lora_eval", try flag(lc, s, "fp32_lora_eval"), false);
    try onlyFlag(s, "enable_dflash_bridges", try flag(lc, s, "enable_dflash_bridges"), false);
    const a: Adapter = .{
        .core_start = try uint(lc, s, "core_start"),
        .core_end = try uint(lc, s, "core_end"),
        .mixer_rank = try uint(lc, s, "mixer_rank"),
        .entry_rank = try uint(lc, s, "entry_rank"),
        .lora_rank = try uint(lc, s, "lora_rank"),
        .lora_alpha = try number(lc, s, "lora_alpha"),
        .coda_lora_rank = try uint(lc, s, "coda_lora_rank"),
        .coda_lora_layers = try uint(lc, s, "coda_lora_layers"),
        .t_max = try uint(top, "", "T_max"),
    };
    if (a.core_start != core_start) return refuse(error.UnsupportedAdapterLayout, "loop_config.core_start is {d}; this engine runs {d}", .{ a.core_start, core_start });
    if (a.core_end != core_end) return refuse(error.UnsupportedAdapterLayout, "loop_config.core_end is {d}; this engine runs {d}", .{ a.core_end, core_end });
    inline for (.{ "mixer_rank", "entry_rank", "lora_rank", "coda_lora_rank" }) |k| {
        if (@field(a, k) == 0) return refuse(error.BadAdapterConfig, "loop_config." ++ k ++ " is 0; it must be at least 1", .{});
    }
    if (a.coda_lora_layers > base_layers - a.core_end) return refuse(error.UnsupportedAdapterLayout, "loop_config.coda_lora_layers is {d}; this engine runs at most {d}", .{ a.coda_lora_layers, base_layers - a.core_end });
    if (a.t_max < 1 or a.t_max > max_passes) return refuse(error.UnsupportedAdapterLayout, "T_max is {d}; this engine runs 1 to {d}", .{ a.t_max, max_passes });
    return a;
}

/// The launch loop count (`1` is plain Qwen); a count past what the checkpoint trained is refused, not clamped.
pub fn passes(a: Adapter, requested: usize) Error!usize {
    if (requested < 1 or requested > a.t_max) return refuse(error.BadLoopCount, "the loop count is {d}; this checkpoint runs 1 to {d}", .{ requested, a.t_max });
    return requested;
}
