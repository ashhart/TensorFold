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

pub const Error = error{
    BadAdapterConfig,
    UnsupportedAdapterMode,
    UnsupportedAdapterLayout,
    BadLoopCount,
};

fn object(v: ?std.json.Value) Error!std.json.ObjectMap {
    const x = v orelse return error.BadAdapterConfig;
    if (x != .object) return error.BadAdapterConfig;
    return x.object;
}

fn uint(o: std.json.ObjectMap, key: []const u8) Error!usize {
    const x = o.get(key) orelse return error.BadAdapterConfig;
    if (x != .integer or x.integer < 0) return error.BadAdapterConfig;
    return std.math.cast(usize, x.integer) orelse error.BadAdapterConfig;
}

fn flag(o: std.json.ObjectMap, key: []const u8, default: bool) Error!bool {
    const x = o.get(key) orelse return default;
    if (x != .bool) return error.BadAdapterConfig;
    return x.bool;
}

fn text(o: std.json.ObjectMap, key: []const u8, default: []const u8) Error![]const u8 {
    const x = o.get(key) orelse return default;
    if (x != .string) return error.BadAdapterConfig;
    return x.string;
}

fn number(o: std.json.ObjectMap, key: []const u8) Error!f32 {
    const x = o.get(key) orelse return error.BadAdapterConfig;
    const f: f64 = switch (x) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => return error.BadAdapterConfig,
    };
    if (!std.math.isFinite(f) or f <= 0) return error.BadAdapterConfig;
    return @floatCast(f);
}

/// Read the sidecar JSON (`version`, `loop_config`, `T_max`) and refuse every layout this slice does not run.
pub fn parseAdapter(root: std.json.Value) Error!Adapter {
    if (root != .object) return error.BadAdapterConfig;
    const top = root.object;
    const version = top.get("version") orelse return error.BadAdapterConfig;
    if (version != .integer or version.integer != 2) return error.UnsupportedAdapterLayout;
    const lc = try object(top.get("loop_config"));
    if (!std.mem.eql(u8, try text(lc, "mode", "gated_workspace"), "gated_workspace")) return error.UnsupportedAdapterMode;
    if (!std.mem.eql(u8, try text(lc, "lora_targets", "routing_and_out"), "routing_and_out")) return error.UnsupportedAdapterMode;
    // The pass gates are per pass; an unconditioned or FP32-LoRA adapter has different tensors and maths.
    if (!try flag(lc, "per_pass_conditioning", true)) return error.UnsupportedAdapterMode;
    if (try flag(lc, "fp32_lora_eval", false)) return error.UnsupportedAdapterMode;
    if (try flag(lc, "enable_dflash_bridges", false)) return error.UnsupportedAdapterMode;
    const a: Adapter = .{
        .core_start = try uint(lc, "core_start"),
        .core_end = try uint(lc, "core_end"),
        .mixer_rank = try uint(lc, "mixer_rank"),
        .entry_rank = try uint(lc, "entry_rank"),
        .lora_rank = try uint(lc, "lora_rank"),
        .lora_alpha = try number(lc, "lora_alpha"),
        .coda_lora_rank = try uint(lc, "coda_lora_rank"),
        .coda_lora_layers = try uint(lc, "coda_lora_layers"),
        .t_max = try uint(top, "T_max"),
    };
    if (a.core_start != core_start or a.core_end != core_end) return error.UnsupportedAdapterLayout;
    if (a.mixer_rank == 0 or a.entry_rank == 0 or a.lora_rank == 0 or a.coda_lora_rank == 0) return error.BadAdapterConfig;
    if (a.coda_lora_layers > base_layers - a.core_end) return error.UnsupportedAdapterLayout;
    if (a.t_max < 1 or a.t_max > max_passes) return error.UnsupportedAdapterLayout;
    return a;
}

/// The launch loop count (`1` is plain Qwen); a count past what the checkpoint trained is refused, not clamped.
pub fn passes(a: Adapter, requested: usize) Error!usize {
    if (requested < 1 or requested > a.t_max) return error.BadLoopCount;
    return requested;
}
