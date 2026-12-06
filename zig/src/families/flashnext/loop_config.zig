//! Loop adapter sidecar parsing and validation.
const std = @import("std");
pub const Error = error{ BadLoopConfig, UnsupportedLoopMode, BadLoopCdOmega, BadLoopCdRef, BadLoopCdRmsMatch, BadLoopCdThinking };

/// The base model's widths the overlay is checked against (Flash Next: 48 layers, 2,560 wide, 4 streams).
pub const Geometry = struct {
    layers: usize = 48,
    hidden: usize = 2560,
    streams: usize = 4,
    /// Every `attn_interval`-th layer (1-based) is full attention (QSA); the rest are Gated DeltaNet.
    attn_interval: usize = 4,

    pub fn wide(g: Geometry) usize {
        return g.hidden * g.streams;
    }
    pub fn isAttn(g: Geometry, layer: usize) bool {
        return layer % g.attn_interval == g.attn_interval - 1;
    }
};

pub const Config = struct {
    core_start: usize = 16,
    core_end: usize = 32,
    coda_lora_layers: usize = 8,
    lora_alpha: f32 = 32.0,
    /// The checkpoint's trained pass count for clamping the pass/remaining slots; null: no cap (the slot tables' size).
    t_max: ?usize = null,
    per_pass: bool = true,
    /// The trained depth (`num_passes`); null: unstated. Deeper runs warn and use the existing conditioning slots.
    num_passes: ?usize = null,
    /// LoopCD-Hidden's weight (`loop_cd_omega`; --loop-cd-omega overrides): coda input m + omega (m - ref); 0: off.
    cd_omega: f32 = 0.0,
    /// `loop_cd_ref` (--loop-cd-ref overrides): false "prev" (ref m_{T-2}, vLLM's default); true "first" (ref m_0).
    cd_ref_first: bool = false,
    /// `loop_cd_rms_match`: rescale the extrapolated rows to the last pass's per-token RMS (over all four streams).
    cd_rms_match: bool = true,
    /// `loop_cd_thinking`: vLLM's engine-wide toggle; false leaves every token's streams as the last pass wrote them.
    cd_thinking: bool = true,

    pub fn coreLen(c: Config) usize {
        return c.core_end - c.core_start;
    }

    /// The highest pass/remaining slot read, or null: every slot the table holds.
    pub fn maxSlot(c: Config) ?usize {
        const t = c.t_max orelse return null;
        return if (t >= 2) t - 2 else null;
    }

    /// Whether `passes` is deeper than the checkpoint says it was trained for.
    pub fn deeperThanTrained(c: Config, passes: usize) bool {
        const n = c.num_passes orelse return false;
        return passes > n;
    }

    /// Whether LoopCD-Hidden runs at `passes`: two or more (a reference to extrapolate from), a weight, thinking on.
    pub fn cdOn(c: Config, passes: usize) bool {
        return passes >= 2 and c.cd_omega != 0 and c.cd_thinking;
    }

    pub fn check(c: Config, g: Geometry) Error!void {
        if (c.core_start >= c.core_end or c.core_end > g.layers) return error.BadLoopConfig;
        if (!(c.lora_alpha >= 0) or !std.math.isFinite(c.lora_alpha)) return error.BadLoopConfig;
        if (!std.math.isFinite(c.cd_omega)) return error.BadLoopCdOmega;
    }
};

pub fn uintOf(v: std.json.Value) ?usize {
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else null,
        .float => |f| if (f >= 0 and f == @floor(f) and f < 1e9) @intFromFloat(f) else null,
        else => null,
    };
}

fn floatOf(v: std.json.Value) ?f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

fn readInto(o: std.json.ObjectMap, c: *Config) Error!void {
    if (o.get("core_start")) |v| c.core_start = uintOf(v) orelse return error.BadLoopConfig;
    if (o.get("core_end")) |v| c.core_end = uintOf(v) orelse return error.BadLoopConfig;
    if (o.get("coda_lora_layers")) |v| c.coda_lora_layers = uintOf(v) orelse return error.BadLoopConfig;
    if (o.get("lora_alpha")) |v| c.lora_alpha = @floatCast(floatOf(v) orelse return error.BadLoopConfig);
    if (o.get("t_max")) |v| c.t_max = if (v == .null) null else uintOf(v) orelse return error.BadLoopConfig;
    if (o.get("num_passes")) |v| c.num_passes = if (v == .null) null else uintOf(v) orelse return error.BadLoopConfig;
    if (o.get("per_pass_conditioning")) |v| c.per_pass = switch (v) {
        .bool => |b| b,
        else => return error.BadLoopConfig,
    };
    if (o.get("mode")) |v| {
        if (v != .string or !std.mem.eql(u8, v.string, "gated_workspace")) return error.UnsupportedLoopMode;
    }
    if (o.get("loop_cd_omega")) |v| {
        c.cd_omega = @floatCast(floatOf(v) orelse return error.BadLoopCdOmega);
        if (!std.math.isFinite(c.cd_omega)) return error.BadLoopCdOmega;
    }
    if (o.get("loop_cd_ref")) |v| {
        if (v != .string) return error.BadLoopCdRef;
        c.cd_ref_first = if (std.mem.eql(u8, v.string, "first")) true else if (std.mem.eql(u8, v.string, "prev")) false else return error.BadLoopCdRef;
    }
    if (o.get("loop_cd_rms_match")) |v| c.cd_rms_match = switch (v) {
        .bool => |b| b,
        else => return error.BadLoopCdRmsMatch,
    };
    if (o.get("loop_cd_thinking")) |v| c.cd_thinking = switch (v) {
        .bool => |b| b,
        else => return error.BadLoopCdThinking,
    };
}

/// The sidecar `<ckpt>.json`, keys top-level (Strata) or under `loop_config` (published; nested wins).
pub fn parseConfig(root: std.json.Value) Error!Config {
    var c: Config = .{};
    if (root != .object) return error.BadLoopConfig;
    try readInto(root.object, &c);
    if (root.object.get("loop_config")) |lc| {
        if (lc != .object) return error.BadLoopConfig;
        try readInto(lc.object, &c);
    }
    if (root.object.get("arch")) |a| if (a != .string or !std.mem.eql(u8, a.string, "qwen4_exp")) return error.BadLoopConfig;
    return c;
}

pub fn diagnostic(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.BadLoopCdOmega => "loop_cd_omega must be finite and fit f32",
        error.BadLoopCdRef => "loop_cd_ref must be prev or first",
        error.BadLoopCdRmsMatch => "loop_cd_rms_match must be a boolean",
        error.BadLoopCdThinking => "loop_cd_thinking must be a boolean",
        else => null,
    };
}
