const std = @import("std");
const Allocator = std.mem.Allocator;

pub const SealStatus = enum { unverified, verified, mismatch };
pub const Phase = struct { tokens: u64 = 0, milliseconds: f64 = 0 };
pub const Residency = struct { vram_bytes: u64 = 0, ram_bytes: u64 = 0, nvme_bytes: u64 = 0 };

pub const Input = struct {
    seal_status: SealStatus = .unverified,
    decode: Phase = .{},
    cold_prefill: Phase = .{},
    cache_restore: Phase = .{},
    bandwidth_bytes_per_second: f64 = 0,
    silicon_ceiling_bytes_per_second: f64 = 0,
    speculative_accepted: u64 = 0,
    speculative_proposed: u64 = 0,
    residency: Residency = .{},
};

pub const PhaseSnapshot = struct { tokens: u64, ms: f64, tokens_per_second: f64 };

pub const Snapshot = struct {
    format: []const u8 = "TFQ",
    seal_status: SealStatus,
    decode: PhaseSnapshot,
    cold_prefill: PhaseSnapshot,
    cache_restore: PhaseSnapshot,
    bandwidth_percent: f64,
    speculative_acceptance_percent: f64,
    residency: Residency,
};

// A finite display bound keeps tiny elapsed times and extreme telemetry representable.
pub const display_limit: f64 = 1e15;

fn bounded(value: f64) f64 {
    if (!std.math.isFinite(value) or value <= 0) return 0;
    return @min(value, display_limit);
}

fn phaseSnapshot(phase: Phase) PhaseSnapshot {
    const ms = bounded(phase.milliseconds);
    const rate = if (ms == 0) 0 else @as(f64, @floatFromInt(phase.tokens)) / phase.milliseconds * 1000;
    return .{
        .tokens = phase.tokens,
        .ms = ms,
        .tokens_per_second = if (std.math.isPositiveInf(rate)) display_limit else bounded(rate),
    };
}

fn percent(numerator: f64, denominator: f64) f64 {
    if (!std.math.isFinite(numerator) or !std.math.isFinite(denominator)) return 0;
    if (numerator <= 0 or denominator <= 0) return 0;
    if (numerator >= denominator) return 100;
    return numerator / denominator * 100;
}

pub fn snapshot(input: Input) Snapshot {
    return .{
        .seal_status = input.seal_status,
        .decode = phaseSnapshot(input.decode),
        .cold_prefill = phaseSnapshot(input.cold_prefill),
        .cache_restore = phaseSnapshot(input.cache_restore),
        .bandwidth_percent = percent(input.bandwidth_bytes_per_second, input.silicon_ceiling_bytes_per_second),
        .speculative_acceptance_percent = percent(@floatFromInt(input.speculative_accepted), @floatFromInt(input.speculative_proposed)),
        .residency = input.residency,
    };
}

pub fn toJson(allocator: Allocator, input: Input) ![]u8 {
    return std.json.Stringify.valueAlloc(allocator, snapshot(input), .{});
}

pub fn terminal(allocator: Allocator, input: Input) ![]u8 {
    const s = snapshot(input);
    return std.fmt.allocPrint(allocator, "TFQ seal={s} decode={d:.2}tok/s cold={d:.2}ms/{d:.2}tok/s restore={d:.2}ms/{d:.2}tok/s bw={d:.2}% spec={d:.2}% VRAM={d}B RAM={d}B NVMe={d}B", .{
        @tagName(s.seal_status), s.decode.tokens_per_second,
        s.cold_prefill.ms,       s.cold_prefill.tokens_per_second,
        s.cache_restore.ms,      s.cache_restore.tokens_per_second,
        s.bandwidth_percent,     s.speculative_acceptance_percent,
        s.residency.vram_bytes,  s.residency.ram_bytes,
        s.residency.nvme_bytes,
    });
}
