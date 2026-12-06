//! Loop4-HC v3.0 zero-LoRA Depth-AttnRes adapter settings, execution schedule and per-pass state fit for Qwen4-35B-A3B.
const std = @import("std");

pub const version_v30 = "loop4-hc-v3.0-zero-lora";
pub const base_model_id = "Qwen/Qwen4-35B-A3B";
pub const base_layers: usize = 40;
pub const base_hidden: usize = 2048;
pub const base_hc_count: usize = 4;
pub const base_experts: usize = 256;
pub const core_start: usize = 12;
pub const core_end: usize = 28;
pub const mixer_count: usize = 4;
pub const default_mixers = [mixer_count]usize{ 15, 19, 23, 27 };
pub const max_trained_passes_limit: usize = 4;
pub const max_steps: usize = 128;

pub const Adapter = struct {
    num_hidden_layers: usize = base_layers,
    hidden_size: usize = base_hidden,
    hc_count: usize = base_hc_count,
    num_experts: usize = base_experts,
    core_start: usize = core_start,
    core_end: usize = core_end,
    mixer_layers: [mixer_count]usize = default_mixers,
    entry_rank: usize = 128,
    mixer_rank: usize = 128,
    query_dim: usize = 64,
    max_trained_passes: usize = max_trained_passes_limit,
    default_passes: usize = 3,
    prompt_split: bool = false,
    loop_cd_omega: f32 = 0.0,
    rms_eps: f32 = 1e-6,

    pub fn streamDim(a: Adapter) usize {
        return a.hc_count * a.hidden_size;
    }

    pub fn coreLen(a: Adapter) usize {
        return a.core_end - a.core_start;
    }

    pub fn maxExtraPasses(a: Adapter) usize {
        return a.max_trained_passes - 1;
    }

    /// Logical layers (one recurrent or KV state slot each) for `num_passes` runs of the middle core.
    pub fn logicalLayers(a: Adapter, num_passes: usize) usize {
        return a.core_start + num_passes * a.coreLen() + (a.num_hidden_layers - a.core_end);
    }

    pub fn mixerIndex(a: Adapter, layer: usize) ?usize {
        for (a.mixer_layers, 0..) |m, idx| if (m == layer) return idx;
        return null;
    }
};

pub const Error = error{
    BadAdapterConfig,
    UnsupportedAdapterMode,
    UnsupportedAdapterLayout,
    BadLoopCount,
    ScheduleTooLarge,
    BadLoopSlots,
    Overflow,
};

fn logError(msg: []const u8) void {
    std.log.err("{s}", .{msg});
}

/// Where refusal messages go; unit tests swap this sink because the test runner fails on logged errors.
pub var report: *const fn ([]const u8) void = logError;

fn refuse(err: Error, comptime fmt: []const u8, args: anytype) Error {
    var buf: [256]u8 = undefined;
    report(std.fmt.bufPrint(&buf, fmt, args) catch &buf);
    return err;
}

fn field(o: std.json.ObjectMap, scope: []const u8, key: []const u8) Error!std.json.Value {
    return o.get(key) orelse refuse(error.BadAdapterConfig, "{s}{s} is missing; the sidecar must carry it", .{ scope, key });
}

fn uint(o: std.json.ObjectMap, scope: []const u8, key: []const u8) Error!usize {
    const x = try field(o, scope, key);
    if (x != .integer or x.integer < 0) {
        return refuse(error.BadAdapterConfig, "{s}{s} is {f}; it must be a non-negative integer", .{ scope, key, std.json.fmt(x, .{}) });
    }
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

fn positiveNormalF32(o: std.json.ObjectMap, scope: []const u8, key: []const u8) Error!f32 {
    const x = try field(o, scope, key);
    const v: f64 = switch (x) {
        .integer => |i| @floatFromInt(i),
        .float => |fl| fl,
        else => return refuse(error.BadAdapterConfig, "{s}{s} is {f}; it must be a number", .{ scope, key, std.json.fmt(x, .{}) }),
    };
    if (!std.math.isFinite(v) or v <= 0) return refuse(error.BadAdapterConfig, "{s}{s} is {d}; it must be above 0", .{ scope, key, v });
    const g: f32 = @floatCast(v);
    if (!std.math.isNormal(g)) {
        const lo = std.math.floatMin(f32);
        const hi = std.math.floatMax(f32);
        return refuse(error.BadAdapterConfig, "{s}{s} is {e}; it must be a normal f32, {e} to {e}", .{ scope, key, v, lo, hi });
    }
    return g;
}

fn nonNegativeFiniteF32(o: std.json.ObjectMap, scope: []const u8, key: []const u8) Error!f32 {
    const x = try field(o, scope, key);
    const v: f64 = switch (x) {
        .integer => |i| @floatFromInt(i),
        .float => |fl| fl,
        else => return refuse(error.BadAdapterConfig, "{s}{s} is {f}; it must be a number", .{ scope, key, std.json.fmt(x, .{}) }),
    };
    if (!std.math.isFinite(v) or v < 0) return refuse(error.BadAdapterConfig, "{s}{s} is {d}; it must be non-negative", .{ scope, key, v });
    const g: f32 = @floatCast(v);
    if (!std.math.isFinite(g) or (v > 0 and !std.math.isNormal(g))) {
        return refuse(error.BadAdapterConfig, "{s}{s} is {e}; out of normal f32 range", .{ scope, key, v });
    }
    return g;
}

fn onlyText(scope: []const u8, key: []const u8, got: []const u8, want: []const u8) Error!void {
    if (!std.mem.eql(u8, got, want)) {
        return refuse(error.UnsupportedAdapterMode, "{s}{s} is \"{s}\"; this slice runs \"{s}\"", .{ scope, key, got, want });
    }
}

fn onlyUint(err: Error, scope: []const u8, key: []const u8, got: usize, want: usize) Error!void {
    if (got != want) return refuse(err, "{s}{s} is {d}; this slice runs {d}", .{ scope, key, got, want });
}

fn parseMixers(o: std.json.ObjectMap, scope: []const u8) Error![mixer_count]usize {
    const x = try field(o, scope, "mixer_layers");
    if (x != .array) return refuse(error.BadAdapterConfig, "{s}mixer_layers is not an array", .{scope});
    if (x.array.items.len != mixer_count) {
        return refuse(error.UnsupportedAdapterLayout, "{s}mixer_layers has {d} entries; this slice runs {d}", .{ scope, x.array.items.len, mixer_count });
    }
    var out: [mixer_count]usize = undefined;
    for (x.array.items, 0..) |item, i| {
        if (item != .integer or item.integer < 0) {
            return refuse(error.BadAdapterConfig, "{s}mixer_layers[{d}] must be a non-negative integer", .{ scope, i });
        }
        const layer = std.math.cast(usize, item.integer) orelse {
            return refuse(error.BadAdapterConfig, "{s}mixer_layers[{d}] is too large", .{ scope, i });
        };
        if (layer != default_mixers[i]) {
            return refuse(error.UnsupportedAdapterLayout, "{s}mixer_layers[{d}] is {d}; this slice runs {d}", .{ scope, i, layer, default_mixers[i] });
        }
        out[i] = layer;
    }
    return out;
}

fn checkPositiveRanks(a: Adapter, scope: []const u8) Error!void {
    inline for (.{ "entry_rank", "mixer_rank", "query_dim" }) |k| {
        if (@field(a, k) == 0) return refuse(error.BadAdapterConfig, "{s}" ++ k ++ " is 0; it must be at least 1", .{scope});
    }
    if (a.entry_rank > a.streamDim()) return refuse(error.UnsupportedAdapterLayout, "{s}entry_rank exceeds stream width", .{scope});
    if (a.mixer_rank > a.streamDim()) return refuse(error.UnsupportedAdapterLayout, "{s}mixer_rank exceeds stream width", .{scope});
}

/// Parse the standalone Loop4-HC v3.0 sidecar JSON (`loop4hc_v30_qwen4_35b_zero_lora_*.json`).
pub fn parseSidecar(root: std.json.Value) Error!Adapter {
    if (root != .object) return refuse(error.BadAdapterConfig, "the sidecar is not a JSON object", .{});
    const o = root.object;
    try onlyText("", "version", try text(o, "", "version"), version_v30);
    try onlyText("", "base_model_id", try text(o, "", "base_model_id"), base_model_id);
    const num_layers = try uint(o, "", "num_hidden_layers");
    const hidden = try uint(o, "", "hidden_size");
    const hc = try uint(o, "", "hc_count");
    const experts = try uint(o, "", "num_experts");
    const c_start = try uint(o, "", "core_start");
    const c_end = try uint(o, "", "core_end");
    try onlyUint(error.UnsupportedAdapterLayout, "", "num_hidden_layers", num_layers, base_layers);
    try onlyUint(error.UnsupportedAdapterLayout, "", "hidden_size", hidden, base_hidden);
    try onlyUint(error.UnsupportedAdapterLayout, "", "hc_count", hc, base_hc_count);
    try onlyUint(error.UnsupportedAdapterLayout, "", "num_experts", experts, base_experts);
    try onlyUint(error.UnsupportedAdapterLayout, "", "core_start", c_start, core_start);
    try onlyUint(error.UnsupportedAdapterLayout, "", "core_end", c_end, core_end);
    const mixers = try parseMixers(o, "");
    try onlyUint(error.UnsupportedAdapterMode, "", "lora_rank", try uint(o, "", "lora_rank"), 0);
    try onlyUint(error.UnsupportedAdapterMode, "", "coda_lora_rank", try uint(o, "", "coda_lora_rank"), 0);
    try onlyUint(error.UnsupportedAdapterMode, "", "router_lora_rank", try uint(o, "", "router_lora_rank"), 0);
    if (!try flag(o, "", "per_pass_conditioning")) {
        return refuse(error.UnsupportedAdapterMode, "per_pass_conditioning is false; this slice runs true", .{});
    }
    const max_p = try uint(o, "", "max_trained_passes");
    if (max_p < 2 or max_p > max_trained_passes_limit) {
        return refuse(error.UnsupportedAdapterLayout, "max_trained_passes is {d}; this slice runs 2 to {d}", .{ max_p, max_trained_passes_limit });
    }
    const a: Adapter = .{
        .num_hidden_layers = num_layers,
        .hidden_size = hidden,
        .hc_count = hc,
        .num_experts = experts,
        .core_start = c_start,
        .core_end = c_end,
        .mixer_layers = mixers,
        .entry_rank = try uint(o, "", "entry_rank"),
        .mixer_rank = try uint(o, "", "mixer_rank"),
        .query_dim = try uint(o, "", "query_dim"),
        .max_trained_passes = max_p,
        .default_passes = @min(@as(usize, 3), max_p),
        .rms_eps = try positiveNormalF32(o, "", "rms_eps"),
    };
    try checkPositiveRanks(a, "");
    return a;
}

/// Parse the `loop4hc` metadata block embedded in a Loop4-HC bundle's `config.json`.
pub fn parseBundleBlock(root: std.json.Value) Error!Adapter {
    if (root != .object) return refuse(error.BadAdapterConfig, "loop4hc is not a JSON object", .{});
    const o = root.object;
    const s = "loop4hc.";
    try onlyText(s, "version", try text(o, s, "version"), version_v30);
    try onlyText(s, "base_model_id", try text(o, s, "base_model_id"), base_model_id);
    try onlyUint(error.UnsupportedAdapterLayout, s, "core_start", try uint(o, s, "core_start"), core_start);
    try onlyUint(error.UnsupportedAdapterLayout, s, "core_end", try uint(o, s, "core_end"), core_end);
    const mixers = try parseMixers(o, s);
    try onlyUint(error.UnsupportedAdapterMode, s, "lora_rank", try uint(o, s, "lora_rank"), 0);
    const default_p = try uint(o, s, "num_passes");
    if (default_p < 1 or default_p > max_trained_passes_limit) {
        return refuse(error.BadLoopCount, "loop4hc.num_passes is {d}; this checkpoint runs 1 to {d}", .{ default_p, max_trained_passes_limit });
    }
    const a: Adapter = .{
        .mixer_layers = mixers,
        .entry_rank = try uint(o, s, "entry_rank"),
        .mixer_rank = try uint(o, s, "mixer_rank"),
        .query_dim = try uint(o, s, "query_dim"),
        .max_trained_passes = max_trained_passes_limit,
        .default_passes = default_p,
        .prompt_split = try flag(o, s, "prompt_split"),
        .loop_cd_omega = try nonNegativeFiniteF32(o, s, "loop_cd_omega"),
    };
    try checkPositiveRanks(a, s);
    return a;
}

/// Validate a launch pass count (`1` is exact base parity); counts past `max_trained_passes` refuse rather than clamp.
pub fn passes(a: Adapter, requested: usize) Error!usize {
    if (requested < 1 or requested > a.max_trained_passes) {
        return refuse(error.BadLoopCount, "the loop count is {d}; this checkpoint runs 1 to {d}", .{ requested, a.max_trained_passes });
    }
    return requested;
}

pub const Step = struct {
    physical_layer: usize,
    state_slot: usize,
    pass_index: usize,
    rem_passes: usize,
    is_core: bool,
    is_qsa: bool,
    core_entry: bool,
    mixer_index: ?usize,
};

pub const Schedule = struct {
    steps: [max_steps]Step = undefined,
    len: usize = 0,
    num_passes: usize = 1,
    gdn_slots: usize = 0,
    qsa_slots: usize = 0,

    pub fn slice(s: *const Schedule) []const Step {
        return s.steps[0..s.len];
    }

    pub fn slotOf(s: *const Schedule, pass_index: usize, physical_layer: usize) ?usize {
        for (s.slice()) |st| {
            if (st.is_core and st.pass_index == pass_index and st.physical_layer == physical_layer) return st.state_slot;
        }
        return null;
    }

    fn push(s: *Schedule, step: Step) Error!void {
        if (s.len == max_steps) return error.ScheduleTooLarge;
        s.steps[s.len] = step;
        s.len += 1;
        if (step.is_qsa) s.qsa_slots += 1 else s.gdn_slots += 1;
    }
};

/// Build the virtual execution order and isolated per-pass state slots for `num_passes` runs of L12..27.
pub fn buildSchedule(a: Adapter, num_passes: usize) Error!Schedule {
    const t_passes = try passes(a, num_passes);
    var s: Schedule = .{ .num_passes = t_passes };
    var slot: usize = 0;
    for (0..a.core_start) |layer| {
        try s.push(.{
            .physical_layer = layer,
            .state_slot = slot,
            .pass_index = 0,
            .rem_passes = 0,
            .is_core = false,
            .is_qsa = (layer + 1) % 4 == 0,
            .core_entry = false,
            .mixer_index = null,
        });
        slot += 1;
    }
    for (0..t_passes) |p| {
        const rem = (t_passes - 1) - p;
        for (a.core_start..a.core_end) |layer| {
            try s.push(.{
                .physical_layer = layer,
                .state_slot = slot,
                .pass_index = p,
                .rem_passes = rem,
                .is_core = true,
                .is_qsa = (layer + 1) % 4 == 0,
                .core_entry = p > 0 and layer == a.core_start,
                .mixer_index = if (p > 0) a.mixerIndex(layer) else null,
            });
            slot += 1;
        }
    }
    for (a.core_end..a.num_hidden_layers) |layer| {
        try s.push(.{
            .physical_layer = layer,
            .state_slot = slot,
            .pass_index = 0,
            .rem_passes = 0,
            .is_core = false,
            .is_qsa = (layer + 1) % 4 == 0,
            .core_entry = false,
            .mixer_index = null,
        });
        slot += 1;
    }
    return s;
}

pub const Fit = struct {
    weights: u64,
    extra_state_per_stream: u64,
    extra_kv_per_stream: u64,

    /// Total additional bytes across `streams` concurrent lanes; zero when `num_passes == 1`.
    pub fn required(f: Fit, base_bytes: u64, streams: u32) Error!u64 {
        if (streams == 0) return error.BadLoopSlots;
        const per_stream = try std.math.add(u64, f.extra_state_per_stream, f.extra_kv_per_stream);
        const lanes_bytes = try std.math.mul(u64, per_stream, streams);
        return std.math.add(u64, try std.math.add(u64, base_bytes, f.weights), lanes_bytes);
    }
};

/// Compute persistent extra sidecar weights, GDN recurrent state and QSA KV bytes for `num_passes`.
pub fn fit(a: Adapter, num_passes: usize, weight_bytes: u64, gdn_layer_bytes: u64, qsa_layer_bytes: u64) Error!Fit {
    const t_passes = try passes(a, num_passes);
    if (t_passes == 1) return .{ .weights = 0, .extra_state_per_stream = 0, .extra_kv_per_stream = 0 };
    const extra_passes: u64 = @intCast(t_passes - 1);
    const core_qsa: u64 = mixer_count;
    const core_gdn: u64 = @intCast(a.coreLen() - mixer_count);
    return .{
        .weights = weight_bytes,
        .extra_state_per_stream = try std.math.mul(u64, try std.math.mul(u64, extra_passes, core_gdn), gdn_layer_bytes),
        .extra_kv_per_stream = try std.math.mul(u64, try std.math.mul(u64, extra_passes, core_qsa), qsa_layer_bytes),
    };
}
