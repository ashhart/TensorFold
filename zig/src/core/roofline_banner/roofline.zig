//! Deterministic integer/fixed-point silicon-ceiling bandwidth database and decode roofline calculator.
const std = @import("std");
const compute = @import("compute.zig");

pub const bytes_per_gb: u64 = 1_000_000_000;
pub const milli_scale: u64 = 1_000;
pub const bits_per_byte_milli: u128 = 8_000;
pub const max_efficiency_bps: u32 = 10_000;

pub const RooflineError = compute.ComputeError || error{
    InvalidBandwidth,
    InvalidBpw,
    InvalidModelGeometry,
    ZeroActiveBytes,
    ZeroDuration,
    Overflow,
};

pub const Vendor = enum {
    apple,
    nvidia,
    amd,
    custom,

    pub fn label(self: Vendor) []const u8 {
        return switch (self) {
            .apple => "apple",
            .nvidia => "nvidia",
            .amd => "amd",
            .custom => "custom",
        };
    }
};

pub const SiliconPreset = enum {
    m1,
    m1_pro,
    m1_max,
    m1_ultra,
    m2,
    m2_pro,
    m2_max,
    m2_ultra,
    m3,
    m3_pro,
    m3_max,
    m3_ultra,
    m4,
    m4_pro,
    m4_max,
    m4_ultra,
    m5,
    m5_pro,
    m5_max,
    m5_ultra,
    rtx_4090,
    rtx_5090,
    gb10,
    gb300,
    rtx_pro_6000,
    h100,
    h200,
    b200,
    mi300x,
    r9700,
    strix_halo,

    pub fn spec(self: SiliconPreset) HardwareSpec {
        return preset_specs[@backingInt(self)];
    }

    pub fn slug(self: SiliconPreset) []const u8 {
        return @tagName(self);
    }
};

pub const HardwareSpec = struct {
    preset: ?SiliconPreset,
    vendor: Vendor,
    label: []const u8,
    mem_bw_bytes_per_sec: u64,
    custom_bw_override: bool = false,
    peak_flops_per_sec: ?u64 = null,

    pub fn fromPreset(preset: SiliconPreset) HardwareSpec {
        return preset.spec();
    }

    pub fn fromPresetWithOverride(preset: SiliconPreset, mem_bw_gbps: u64) RooflineError!HardwareSpec {
        const bw_bps = try gbpsToBytesPerSec(mem_bw_gbps);
        var base = preset.spec();
        base.mem_bw_bytes_per_sec = bw_bps;
        base.custom_bw_override = true;
        return base;
    }

    pub fn custom(label: []const u8, mem_bw_gbps: u64) RooflineError!HardwareSpec {
        const bw_bps = try gbpsToBytesPerSec(mem_bw_gbps);
        return .{
            .preset = null,
            .vendor = .custom,
            .label = if (label.len > 0) label else "Custom",
            .mem_bw_bytes_per_sec = bw_bps,
            .custom_bw_override = true,
        };
    }

    pub fn customBytesPerSec(label: []const u8, mem_bw_bytes_per_sec: u64) RooflineError!HardwareSpec {
        if (mem_bw_bytes_per_sec == 0) return error.InvalidBandwidth;
        return .{
            .preset = null,
            .vendor = .custom,
            .label = if (label.len > 0) label else "Custom",
            .mem_bw_bytes_per_sec = mem_bw_bytes_per_sec,
            .custom_bw_override = true,
        };
    }

    pub fn withBandwidthBytesPerSec(self: HardwareSpec, mem_bw_bytes_per_sec: u64) RooflineError!HardwareSpec {
        if (mem_bw_bytes_per_sec == 0) return error.InvalidBandwidth;
        var out = self;
        out.mem_bw_bytes_per_sec = mem_bw_bytes_per_sec;
        out.custom_bw_override = true;
        return out;
    }

    pub fn withPeakTflops(self: HardwareSpec, peak_tflops: f64) RooflineError!HardwareSpec {
        var out = self;
        out.peak_flops_per_sec = try compute.tflopsToFlops(peak_tflops);
        return out;
    }

    pub fn validate(self: HardwareSpec) RooflineError!void {
        if (self.mem_bw_bytes_per_sec == 0) return error.InvalidBandwidth;
        if (self.peak_flops_per_sec) |peak| {
            if (peak == 0) return error.InvalidCompute;
        }
    }
};

const preset_specs = [_]HardwareSpec{
    .{ .preset = .m1, .vendor = .apple, .label = "M1", .mem_bw_bytes_per_sec = 68_250_000_000 },
    .{ .preset = .m1_pro, .vendor = .apple, .label = "M1 Pro", .mem_bw_bytes_per_sec = 200_000_000_000 },
    .{ .preset = .m1_max, .vendor = .apple, .label = "M1 Max", .mem_bw_bytes_per_sec = 400_000_000_000 },
    .{ .preset = .m1_ultra, .vendor = .apple, .label = "M1 Ultra", .mem_bw_bytes_per_sec = 800_000_000_000 },
    .{ .preset = .m2, .vendor = .apple, .label = "M2", .mem_bw_bytes_per_sec = 100_000_000_000 },
    .{ .preset = .m2_pro, .vendor = .apple, .label = "M2 Pro", .mem_bw_bytes_per_sec = 200_000_000_000 },
    .{ .preset = .m2_max, .vendor = .apple, .label = "M2 Max", .mem_bw_bytes_per_sec = 400_000_000_000 },
    .{ .preset = .m2_ultra, .vendor = .apple, .label = "M2 Ultra", .mem_bw_bytes_per_sec = 800_000_000_000 },
    .{ .preset = .m3, .vendor = .apple, .label = "M3", .mem_bw_bytes_per_sec = 100_000_000_000 },
    .{ .preset = .m3_pro, .vendor = .apple, .label = "M3 Pro", .mem_bw_bytes_per_sec = 150_000_000_000 },
    .{ .preset = .m3_max, .vendor = .apple, .label = "M3 Max", .mem_bw_bytes_per_sec = 400_000_000_000 },
    .{ .preset = .m3_ultra, .vendor = .apple, .label = "M3 Ultra", .mem_bw_bytes_per_sec = 819_000_000_000 },
    .{ .preset = .m4, .vendor = .apple, .label = "M4", .mem_bw_bytes_per_sec = 120_000_000_000 },
    .{ .preset = .m4_pro, .vendor = .apple, .label = "M4 Pro", .mem_bw_bytes_per_sec = 273_000_000_000 },
    .{ .preset = .m4_max, .vendor = .apple, .label = "M4 Max", .mem_bw_bytes_per_sec = 546_000_000_000 },
    .{ .preset = .m4_ultra, .vendor = .apple, .label = "M4 Ultra", .mem_bw_bytes_per_sec = 1_092_000_000_000 },
    .{ .preset = .m5, .vendor = .apple, .label = "M5", .mem_bw_bytes_per_sec = 153_000_000_000 },
    .{ .preset = .m5_pro, .vendor = .apple, .label = "M5 Pro", .mem_bw_bytes_per_sec = 307_000_000_000 },
    .{ .preset = .m5_max, .vendor = .apple, .label = "M5 Max", .mem_bw_bytes_per_sec = 546_000_000_000 },
    .{ .preset = .m5_ultra, .vendor = .apple, .label = "M5 Ultra", .mem_bw_bytes_per_sec = 1_092_000_000_000 },
    .{ .preset = .rtx_4090, .vendor = .nvidia, .label = "RTX 4090", .mem_bw_bytes_per_sec = 1_008_000_000_000 },
    .{ .preset = .rtx_5090, .vendor = .nvidia, .label = "RTX 5090", .mem_bw_bytes_per_sec = 1_792_000_000_000 },
    .{ .preset = .gb10, .vendor = .nvidia, .label = "GB10", .mem_bw_bytes_per_sec = 273_000_000_000 },
    .{ .preset = .gb300, .vendor = .nvidia, .label = "GB300", .mem_bw_bytes_per_sec = 8_000_000_000_000 },
    .{ .preset = .rtx_pro_6000, .vendor = .nvidia, .label = "RTX PRO 6000", .mem_bw_bytes_per_sec = 1_792_000_000_000 },
    .{ .preset = .h100, .vendor = .nvidia, .label = "H100", .mem_bw_bytes_per_sec = 3_350_000_000_000 },
    .{ .preset = .h200, .vendor = .nvidia, .label = "H200", .mem_bw_bytes_per_sec = 4_800_000_000_000 },
    .{ .preset = .b200, .vendor = .nvidia, .label = "B200", .mem_bw_bytes_per_sec = 8_000_000_000_000 },
    .{ .preset = .mi300x, .vendor = .amd, .label = "MI300X", .mem_bw_bytes_per_sec = 5_300_000_000_000 },
    .{ .preset = .r9700, .vendor = .amd, .label = "R9700", .mem_bw_bytes_per_sec = 640_000_000_000 },
    .{ .preset = .strix_halo, .vendor = .amd, .label = "Strix Halo", .mem_bw_bytes_per_sec = 256_000_000_000 },
};

comptime {
    const field_names = @typeInfo(SiliconPreset).@"enum".field_names;
    if (preset_specs.len != field_names.len) @compileError("preset_specs length mismatch");
    for (preset_specs, 0..) |entry, idx| {
        if (entry.preset == null or @backingInt(entry.preset.?) != idx) {
            @compileError("preset_specs index ordering mismatch");
        }
        if (entry.mem_bw_bytes_per_sec == 0) @compileError("preset bandwidth must be positive");
    }
}

pub fn allPresets() []const HardwareSpec {
    return &preset_specs;
}

pub fn gbpsToBytesPerSec(mem_bw_gbps: u64) RooflineError!u64 {
    if (mem_bw_gbps == 0) return error.InvalidBandwidth;
    return std.math.mul(u64, mem_bw_gbps, bytes_per_gb) catch return error.Overflow;
}

/// Case-insensitive preset lookup accepting canonical labels, enum slugs, and common aliases.
pub fn presetFromName(name: []const u8) ?SiliconPreset {
    const trimmed = std.mem.trim(u8, name, " \t\r\n");
    if (trimmed.len == 0) return null;
    if (matchesNormalized(trimmed, "dgx spark") or matchesNormalized(trimmed, "gb10 dgx spark")) {
        return .gb10;
    }
    for (preset_specs) |entry| {
        const preset = entry.preset.?;
        if (matchesNormalized(trimmed, entry.label) or matchesNormalized(trimmed, preset.slug())) {
            return preset;
        }
    }
    return null;
}

fn matchesNormalized(a: []const u8, b: []const u8) bool {
    var ia: usize = 0;
    var ib: usize = 0;
    while (true) {
        while (ia < a.len and isSeparator(a[ia])) : (ia += 1) {}
        while (ib < b.len and isSeparator(b[ib])) : (ib += 1) {}
        if (ia == a.len and ib == b.len) return true;
        if (ia == a.len or ib == b.len) return false;
        if (std.ascii.toLower(a[ia]) != std.ascii.toLower(b[ib])) return false;
        ia += 1;
        ib += 1;
    }
}

fn isSeparator(ch: u8) bool {
    return ch == ' ' or ch == '_' or ch == '-' or ch == '\t';
}

pub const ModelKind = enum {
    dense,
    moe,

    pub fn label(self: ModelKind) []const u8 {
        return switch (self) {
            .dense => "dense",
            .moe => "moe",
        };
    }
};

pub const MoeConfig = struct {
    num_moe_layers: u32,
    total_routed_experts: u32,
    active_routed_experts: u32,
    params_per_routed_expert: u64,
    shared_expert_params: u64 = 0,
    expert_bpw_milli: ?u32 = null,
};

pub const KvCacheSpec = struct {
    num_kv_layers: u32,
    num_kv_heads: u32,
    head_dim: u32,
    kv_bits_per_elem: u16 = 16,
    tensors_per_token: u8 = 2,
    extra_bytes_per_token: u32 = 0,

    pub fn bytesPerToken(self: KvCacheSpec) RooflineError!u64 {
        const layers_x_heads = std.math.mul(u128, self.num_kv_layers, self.num_kv_heads) catch return error.Overflow;
        const elems = std.math.mul(u128, layers_x_heads, self.head_dim) catch return error.Overflow;
        const tensors = std.math.mul(u128, elems, self.tensors_per_token) catch return error.Overflow;
        const bits = std.math.mul(u128, tensors, self.kv_bits_per_elem) catch return error.Overflow;
        const base_bytes = ceilDivU128(bits, 8) catch return error.Overflow;
        const total = std.math.add(u128, base_bytes, self.extra_bytes_per_token) catch return error.Overflow;
        return std.math.cast(u64, total) orelse return error.Overflow;
    }
};

pub const ModelSpec = struct {
    dense_projection_params: u64,
    avg_bpw_milli: u32,
    moe: ?MoeConfig = null,
    kv_cache: ?KvCacheSpec = null,
    overhead_bytes: u64 = 0,
    flops_per_token: ?u64 = null,

    pub fn withFlopsPerToken(self: ModelSpec, flops_per_token: f64) RooflineError!ModelSpec {
        var out = self;
        out.flops_per_token = try compute.exactCount(flops_per_token, 1);
        return out;
    }

    pub fn kind(self: ModelSpec) ModelKind {
        return if (self.moe != null) .moe else .dense;
    }
};

pub const ActiveBytesBreakdown = struct {
    model_kind: ModelKind,
    context_len: u64,
    avg_bpw_milli: u32,
    dense_bytes: u64,
    routed_expert_bytes: u64,
    shared_expert_bytes: u64,
    kv_read_bytes: u64,
    overhead_bytes: u64,
    total_active_bytes: u64,
};

pub const RooflineResult = struct {
    hardware: HardwareSpec,
    breakdown: ActiveBytesBreakdown,
    roofline_tok_s_milli: u64,
    bandwidth_tok_s_milli: u64,
    compute: ?compute.ComputeMetrics,
    observed_tok_s_milli: u64,
    efficiency_bps: u32,
    efficiency_capped: bool,
};

fn paramsToBytes(param_count: u128, bpw_milli: u32) RooflineError!u64 {
    if (bpw_milli == 0) return error.InvalidBpw;
    if (param_count == 0) return 0;
    const milli_bits = std.math.mul(u128, param_count, bpw_milli) catch return error.Overflow;
    const bytes = ceilDivU128(milli_bits, bits_per_byte_milli) catch return error.Overflow;
    return std.math.cast(u64, bytes) orelse return error.Overflow;
}

fn ceilDivU128(num: u128, den: u128) RooflineError!u128 {
    if (den == 0) return error.Overflow;
    if (num == 0) return 0;
    const adjusted = std.math.add(u128, num, den - 1) catch return error.Overflow;
    return adjusted / den;
}

fn divRoundHalfUpU128(num: u128, den: u128) RooflineError!u128 {
    if (den == 0) return error.Overflow;
    const half = den / 2;
    const adjusted = std.math.add(u128, num, half) catch return error.Overflow;
    return adjusted / den;
}

/// Computes exact active decode bytes per token for Dense or MoE geometry at context length L.
pub fn computeActiveBytes(model: ModelSpec, context_len: u64) RooflineError!ActiveBytesBreakdown {
    if (model.avg_bpw_milli == 0) return error.InvalidBpw;

    const dense_bytes = try paramsToBytes(model.dense_projection_params, model.avg_bpw_milli);

    var routed_expert_bytes: u64 = 0;
    var shared_expert_bytes: u64 = 0;
    if (model.moe) |moe| {
        if (moe.active_routed_experts > moe.total_routed_experts) return error.InvalidModelGeometry;
        if (moe.num_moe_layers > 0 and (moe.total_routed_experts == 0 or moe.active_routed_experts == 0)) {
            return error.InvalidModelGeometry;
        }
        const expert_bpw = moe.expert_bpw_milli orelse model.avg_bpw_milli;
        if (expert_bpw == 0) return error.InvalidBpw;

        const active_experts_total = std.math.mul(u128, moe.num_moe_layers, moe.active_routed_experts) catch
            return error.Overflow;
        const active_routed_params = std.math.mul(u128, active_experts_total, moe.params_per_routed_expert) catch
            return error.Overflow;
        routed_expert_bytes = try paramsToBytes(active_routed_params, expert_bpw);
        shared_expert_bytes = try paramsToBytes(moe.shared_expert_params, model.avg_bpw_milli);
    }

    var kv_read_bytes: u64 = 0;
    if (model.kv_cache) |kv| {
        const kv_per_tok = try kv.bytesPerToken();
        const kv_total = std.math.mul(u128, kv_per_tok, context_len) catch return error.Overflow;
        kv_read_bytes = std.math.cast(u64, kv_total) orelse return error.Overflow;
    }

    var total_u128: u128 = dense_bytes;
    total_u128 = std.math.add(u128, total_u128, routed_expert_bytes) catch return error.Overflow;
    total_u128 = std.math.add(u128, total_u128, shared_expert_bytes) catch return error.Overflow;
    total_u128 = std.math.add(u128, total_u128, kv_read_bytes) catch return error.Overflow;
    total_u128 = std.math.add(u128, total_u128, model.overhead_bytes) catch return error.Overflow;

    const total_active_bytes = std.math.cast(u64, total_u128) orelse return error.Overflow;
    if (total_active_bytes == 0) return error.ZeroActiveBytes;

    return .{
        .model_kind = model.kind(),
        .context_len = context_len,
        .avg_bpw_milli = model.avg_bpw_milli,
        .dense_bytes = dense_bytes,
        .routed_expert_bytes = routed_expert_bytes,
        .shared_expert_bytes = shared_expert_bytes,
        .kv_read_bytes = kv_read_bytes,
        .overhead_bytes = model.overhead_bytes,
        .total_active_bytes = total_active_bytes,
    };
}

/// Converts observed decode token count and nanosecond duration into milli-tokens per second.
pub fn observedTokSMilliFromTiming(tokens: u64, elapsed_ns: u64) RooflineError!u64 {
    if (elapsed_ns == 0) return error.ZeroDuration;
    const scaled = std.math.mul(u128, tokens, 1_000_000_000_000) catch return error.Overflow;
    const rate = try divRoundHalfUpU128(scaled, elapsed_ns);
    return std.math.cast(u64, rate) orelse return error.Overflow;
}

/// Computes theoretical decode roofline and capped efficiency_bps using overflow-safe u128 math.
pub fn computeRoofline(
    hardware: HardwareSpec,
    model: ModelSpec,
    context_len: u64,
    observed_tok_s_milli: u64,
) RooflineError!RooflineResult {
    try hardware.validate();
    const breakdown = try computeActiveBytes(model, context_len);
    const active = breakdown.total_active_bytes;
    const bw = hardware.mem_bw_bytes_per_sec;

    const bw_milli = std.math.mul(u128, bw, milli_scale) catch return error.Overflow;
    const roofline_u128 = try divRoundHalfUpU128(bw_milli, active);
    const roofline_tok_s_milli = std.math.cast(u64, roofline_u128) orelse return error.Overflow;

    var metrics: ?compute.ComputeMetrics = null;
    if (hardware.peak_flops_per_sec != null or model.flops_per_token != null) {
        metrics = try compute.calculate(
            hardware.peak_flops_per_sec orelse return error.MissingComputeInput,
            model.flops_per_token orelse return error.MissingComputeInput,
            active,
            bw,
        );
    }
    const compute_limited = if (metrics) |m| m.regime == .compute_bound else false;
    const eff = if (compute_limited)
        computeEfficiencyBps(observed_tok_s_milli, metrics.?.flops_per_token, metrics.?.peak_flops_per_sec)
    else
        computeEfficiencyBps(observed_tok_s_milli, active, bw);
    return .{
        .hardware = hardware,
        .breakdown = breakdown,
        .roofline_tok_s_milli = if (metrics) |m| @min(roofline_tok_s_milli, m.compute_tok_s_milli) else roofline_tok_s_milli,
        .bandwidth_tok_s_milli = roofline_tok_s_milli,
        .compute = metrics,
        .observed_tok_s_milli = observed_tok_s_milli,
        .efficiency_bps = eff.bps,
        .efficiency_capped = eff.capped,
    };
}

fn computeEfficiencyBps(
    observed_tok_s_milli: u64,
    active_bytes: u64,
    bw_bytes_per_sec: u64,
) struct { bps: u32, capped: bool } {
    if (observed_tok_s_milli == 0) return .{ .bps = 0, .capped = false };

    const obs_x_active = std.math.mul(u128, observed_tok_s_milli, active_bytes) catch {
        return .{ .bps = max_efficiency_bps, .capped = true };
    };
    const scaled = std.math.mul(u128, obs_x_active, 10) catch {
        return .{ .bps = max_efficiency_bps, .capped = true };
    };
    const raw_bps = divRoundHalfUpU128(scaled, bw_bytes_per_sec) catch {
        return .{ .bps = max_efficiency_bps, .capped = true };
    };
    if (raw_bps > max_efficiency_bps) {
        return .{ .bps = max_efficiency_bps, .capped = true };
    }
    return .{ .bps = @intCast(raw_bps), .capped = false };
}
