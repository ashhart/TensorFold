//! Looped Flash Next v3 adapter settings: sidecar metadata, pass selection and layout refusals; no weights read.
const std = @import("std");

pub const base_layers = 48;
pub const core_start = 16;
pub const core_end = 32;
pub const core_len = core_end - core_start;
pub const linear_layers = 36;
pub const attention_layers = 12;
pub const pass_rows = 7;

pub const Adapter = struct {
    num_passes: usize,
    max_passes: usize,
    max_trained_passes: usize,
    t_max: usize,
    mixer_rank: usize,
    entry_rank: usize,
    lora_rank: usize,
    lora_alpha: f32,
    coda_lora_rank: usize,
    coda_lora_layers: usize,
    router_lora_rank: usize,
    coda_router_lora_rank: usize,
    num_tensors: usize,
    num_parameters: usize,
    sha256: []const u8,

    pub fn logicalLayers(_: Adapter, loops: usize) usize {
        return base_layers + (loops - 1) * core_len;
    }

    pub fn logicalLinear(_: Adapter, loops: usize) usize {
        return linear_layers + (loops - 1) * 12;
    }

    pub fn logicalAttention(_: Adapter, loops: usize) usize {
        return attention_layers + (loops - 1) * 4;
    }

    pub fn loraScale(a: Adapter) f32 {
        return a.lora_alpha / @as(f32, @floatFromInt(a.lora_rank));
    }

    pub fn maxTrainedSlot(a: Adapter) usize {
        return a.max_trained_passes - 2;
    }

    /// v3 stores seven slots. The metadata's larger training bound must not index past them.
    pub fn slot(a: Adapter, index: usize) usize {
        return @min(index, pass_rows - 1, a.maxTrainedSlot());
    }
};

pub const Error = error{ BadAdapterConfig, UnsupportedAdapterMode, UnsupportedAdapterLayout, BadLoopCount };

fn logError(msg: []const u8) void {
    std.log.err("{s}", .{msg});
}

/// A test replaces this sink because the test runner refuses logged errors.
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

fn number(o: std.json.ObjectMap, scope: []const u8, key: []const u8, positive: bool) Error!f32 {
    const x = try field(o, scope, key);
    const f: f64 = switch (x) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => return refuse(error.BadAdapterConfig, "{s}{s} is {f}; it must be a number", .{ scope, key, std.json.fmt(x, .{}) }),
    };
    if (!std.math.isFinite(f) or (if (positive) f <= 0 else f < 0)) return refuse(error.BadAdapterConfig, "{s}{s} is {d}; it has the wrong sign", .{ scope, key, f });
    const g: f32 = @floatCast(f);
    if (positive and !std.math.isNormal(g)) return refuse(error.BadAdapterConfig, "{s}{s} is {e}; it must be a normal f32", .{ scope, key, f });
    return g;
}

fn onlyText(scope: []const u8, key: []const u8, got: []const u8, want: []const u8) Error!void {
    if (!std.mem.eql(u8, got, want)) return refuse(error.UnsupportedAdapterMode, "{s}{s} is \"{s}\"; this engine runs \"{s}\"", .{ scope, key, got, want });
}

fn onlyFlag(scope: []const u8, key: []const u8, got: bool, want: bool) Error!void {
    if (got != want) return refuse(error.UnsupportedAdapterMode, "{s}{s} is {}; this engine runs {}", .{ scope, key, got, want });
}

fn digest(value: []const u8) Error![]const u8 {
    if (value.len != 64) return refuse(error.BadAdapterConfig, "sha256 must contain 64 lowercase hexadecimal characters", .{});
    for (value) |c| if (!std.ascii.isDigit(c) and !(c >= 'a' and c <= 'f')) return refuse(error.BadAdapterConfig, "sha256 must contain 64 lowercase hexadecimal characters", .{});
    return value;
}

/// Parse the v3 sidecar. Its implied arithmetic is core_exit mixers, mul_ref_rms and BF16 LoRA evaluation.
pub fn parseAdapter(root: std.json.Value) Error!Adapter {
    if (root != .object) return refuse(error.BadAdapterConfig, "the sidecar is not a JSON object", .{});
    const top = root.object;
    const version = try field(top, "", "version");
    if (version != .integer or version.integer != 3) return refuse(error.UnsupportedAdapterLayout, "version is {f}; this engine runs 3", .{std.json.fmt(version, .{})});
    const lc = try object(top, "", "loop_config");
    const s = "loop_config.";
    try onlyText(s, "mode", try text(lc, s, "mode"), "gated_workspace");
    try onlyFlag(s, "per_pass_conditioning", try flag(lc, s, "per_pass_conditioning"), true);
    try onlyFlag(s, "lora_moe_router", try flag(lc, s, "lora_moe_router"), true);
    if (try uint(lc, s, "core_start") != core_start) return refuse(error.UnsupportedAdapterLayout, "loop_config.core_start must be {d}", .{core_start});
    if (try uint(lc, s, "core_end") != core_end) return refuse(error.UnsupportedAdapterLayout, "loop_config.core_end must be {d}", .{core_end});
    if (try uint(lc, s, "hc_count") != 4) return refuse(error.UnsupportedAdapterLayout, "loop_config.hc_count must be 4", .{});
    if (try uint(lc, s, "hidden_size") != 2560) return refuse(error.UnsupportedAdapterLayout, "loop_config.hidden_size must be 2560", .{});
    if (try number(lc, s, "loop_cd_omega", false) != 0) return refuse(error.UnsupportedAdapterMode, "loop_config.loop_cd_omega must be 0 in the first slice", .{});
    try onlyText(s, "loop_cd_ref", try text(lc, s, "loop_cd_ref"), "prev");
    const a: Adapter = .{
        .num_passes = try uint(lc, s, "num_passes"),
        .max_passes = try uint(lc, s, "max_passes"),
        .max_trained_passes = try uint(lc, s, "max_trained_passes"),
        .t_max = try uint(top, "", "T_max"),
        .mixer_rank = try uint(lc, s, "mixer_rank"),
        .entry_rank = try uint(lc, s, "entry_rank"),
        .lora_rank = try uint(lc, s, "lora_rank"),
        .lora_alpha = try number(lc, s, "lora_alpha", true),
        .coda_lora_rank = try uint(lc, s, "coda_lora_rank"),
        .coda_lora_layers = try uint(lc, s, "coda_lora_layers"),
        .router_lora_rank = try uint(lc, s, "router_lora_rank"),
        .coda_router_lora_rank = try uint(lc, s, "coda_router_lora_rank"),
        .num_tensors = try uint(top, "", "num_tensors"),
        .num_parameters = try uint(top, "", "num_parameters"),
        .sha256 = try digest(try text(top, "", "sha256")),
    };
    inline for (.{ "mixer_rank", "entry_rank", "lora_rank", "coda_lora_rank", "router_lora_rank", "coda_router_lora_rank" }) |k| {
        if (@field(a, k) == 0) return refuse(error.BadAdapterConfig, "loop_config." ++ k ++ " is 0; it must be at least 1", .{});
    }
    if (a.coda_lora_layers > base_layers - core_end) return refuse(error.UnsupportedAdapterLayout, "loop_config.coda_lora_layers is {d}; at most {d} is supported", .{ a.coda_lora_layers, base_layers - core_end });
    if (a.num_passes < 1 or a.num_passes > a.max_passes) return refuse(error.UnsupportedAdapterLayout, "loop_config.num_passes is {d}; it must be 1 to {d}", .{ a.num_passes, a.max_passes });
    if (a.max_passes < 1 or a.max_passes > 8) return refuse(error.UnsupportedAdapterLayout, "loop_config.max_passes is {d}; this engine allows at most 8", .{a.max_passes});
    if (a.max_trained_passes < 2 or a.t_max != a.max_trained_passes) return refuse(error.UnsupportedAdapterLayout, "T_max must equal max_trained_passes and be at least 2", .{});
    if (a.num_tensors == 0 or a.num_parameters == 0) return refuse(error.BadAdapterConfig, "num_tensors and num_parameters must be above 0", .{});
    return a;
}

/// Zero selects the checkpoint default; an explicit count is bounded by the runtime layout, not T_max alone.
pub fn passes(a: Adapter, requested: usize) Error!usize {
    if (requested == 0) return a.num_passes;
    if (requested > a.max_passes) return refuse(error.BadLoopCount, "the loop count is {d}; this checkpoint runs 1 to {d}", .{ requested, a.max_passes });
    return requested;
}
