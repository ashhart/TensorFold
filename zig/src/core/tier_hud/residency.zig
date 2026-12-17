//! 3-tier VRAM/RAM/NVMe residency snapshot, exactness seal status, and zero-allocation telemetry aggregator.
const std = @import("std");
const ttft = @import("ttft.zig");
const utf8 = @import("utf8.zig");

pub const bytes_per_gib: f64 = 1024.0 * 1024.0 * 1024.0;
pub const max_model_bytes: usize = 128;
pub const max_quant_format_bytes: usize = 16;

pub const ProfilePrefix = [8]u8;

pub const ValidationError = error{
    InvalidProfilePrefix,
};

/// Exactness seal advertised by the live runtime status and terminal HUD.
pub const ExactnessStatus = union(enum) {
    bit_exact_default,
    opt_in_guarded: ?ProfilePrefix,

    pub fn optInGuarded(raw_prefix: ?[]const u8) ValidationError!ExactnessStatus {
        const prefix = raw_prefix orelse return .{ .opt_in_guarded = null };
        return .{ .opt_in_guarded = try parseProfilePrefix(prefix) };
    }

    pub fn statusLabel(self: ExactnessStatus) []const u8 {
        return switch (self) {
            .bit_exact_default => "bit_exact_default",
            .opt_in_guarded => "opt_in_guarded",
        };
    }

    pub fn profilePrefixSlice(self: *const ExactnessStatus) ?[]const u8 {
        return switch (self.*) {
            .bit_exact_default => null,
            .opt_in_guarded => |*maybe_prefix| if (maybe_prefix.*) |*arr| arr[0..] else null,
        };
    }

    pub fn isBitExactDefault(self: ExactnessStatus) bool {
        return self == .bit_exact_default;
    }

    pub fn hasValidProfilePrefix(self: ExactnessStatus) bool {
        return switch (self) {
            .bit_exact_default => true,
            .opt_in_guarded => |maybe_prefix| if (maybe_prefix) |prefix| isHexPrefix(&prefix) else true,
        };
    }
};

/// Validates an 8-character ASCII hex profile prefix and normalizes it to lowercase.
pub fn parseProfilePrefix(raw: []const u8) ValidationError!ProfilePrefix {
    if (raw.len != 8) return error.InvalidProfilePrefix;
    var out: ProfilePrefix = undefined;
    for (raw, 0..) |ch, i| {
        if (ch >= '0' and ch <= '9') {
            out[i] = ch;
        } else if (ch >= 'a' and ch <= 'f') {
            out[i] = ch;
        } else if (ch >= 'A' and ch <= 'F') {
            out[i] = ch + ('a' - 'A');
        } else {
            return error.InvalidProfilePrefix;
        }
    }
    return out;
}

/// Checks whether an 8-byte array consists exclusively of lowercase ASCII hexadecimal characters.
pub fn isHexPrefix(prefix: *const ProfilePrefix) bool {
    for (prefix.*) |ch| {
        const is_digit = ch >= '0' and ch <= '9';
        const is_lower = ch >= 'a' and ch <= 'f';
        if (!is_digit and !is_lower) return false;
    }
    return true;
}

/// Converts a byte count to finite non-negative binary GiB (1024^3 bytes).
pub fn bytesToGiB(bytes: u64) f64 {
    return ttft.sanitizeFiniteNonNeg(@as(f64, @floatFromInt(bytes)) / bytes_per_gib);
}

/// Clamps a ratio into [0.0, 1.0], mapping NaN, Inf, and negative values to 0.0.
pub fn sanitizeUnitRatio(value: f64) f64 {
    if (!std.math.isFinite(value) or value <= 0.0) return 0.0;
    if (value >= 1.0) return 1.0;
    return value;
}

/// Computes speculative acceptance ratio from accepted and proposed token counts without 0/0 NaN.
pub fn specAcceptRatioFromCounts(accepted: u64, proposed: u64) f64 {
    if (proposed == 0 or accepted == 0) return 0.0;
    if (accepted >= proposed) return 1.0;
    return sanitizeUnitRatio(@as(f64, @floatFromInt(accepted)) / @as(f64, @floatFromInt(proposed)));
}

/// Live 3-tier memory residency, tier hit counters, decode throughput, and exactness status.
pub const ResidencySnapshot = struct {
    vram_used_bytes: u64 = 0,
    vram_cap_bytes: u64 = 0,
    ram_used_bytes: u64 = 0,
    ram_cap_bytes: u64 = 0,
    nvme_used_bytes: u64 = 0,
    nvme_cap_bytes: u64 = 0,
    vram_hits: u64 = 0,
    ram_hits: u64 = 0,
    nvme_hits: u64 = 0,
    decode_tok_s: f64 = 0.0,
    spec_accept_ratio: f64 = 0.0,
    exactness: ExactnessStatus = .bit_exact_default,

    pub fn sanitized(self: ResidencySnapshot) ResidencySnapshot {
        var copy = self;
        copy.decode_tok_s = ttft.sanitizeFiniteNonNeg(self.decode_tok_s);
        copy.spec_accept_ratio = sanitizeUnitRatio(self.spec_accept_ratio);
        if (copy.exactness == .opt_in_guarded) {
            if (copy.exactness.opt_in_guarded) |prefix| {
                if (parseProfilePrefix(&prefix)) |normalized| {
                    copy.exactness = .{ .opt_in_guarded = normalized };
                } else |_| {
                    copy.exactness = .{ .opt_in_guarded = null };
                }
            }
        }
        return copy;
    }

    pub fn vramUsedGiB(self: ResidencySnapshot) f64 {
        return bytesToGiB(self.vram_used_bytes);
    }

    pub fn vramCapGiB(self: ResidencySnapshot) f64 {
        return bytesToGiB(self.vram_cap_bytes);
    }

    pub fn ramUsedGiB(self: ResidencySnapshot) f64 {
        return bytesToGiB(self.ram_used_bytes);
    }

    pub fn ramCapGiB(self: ResidencySnapshot) f64 {
        return bytesToGiB(self.ram_cap_bytes);
    }

    pub fn nvmeUsedGiB(self: ResidencySnapshot) f64 {
        return bytesToGiB(self.nvme_used_bytes);
    }

    pub fn nvmeCapGiB(self: ResidencySnapshot) f64 {
        return bytesToGiB(self.nvme_cap_bytes);
    }

    pub fn vramUsagePct(self: ResidencySnapshot) f64 {
        return ttft.ratioPctU128(self.vram_used_bytes, self.vram_cap_bytes);
    }

    pub fn ramUsagePct(self: ResidencySnapshot) f64 {
        return ttft.ratioPctU128(self.ram_used_bytes, self.ram_cap_bytes);
    }

    pub fn nvmeUsagePct(self: ResidencySnapshot) f64 {
        return ttft.ratioPctU128(self.nvme_used_bytes, self.nvme_cap_bytes);
    }

    pub fn totalTierHits(self: ResidencySnapshot) u128 {
        return @as(u128, self.vram_hits) + @as(u128, self.ram_hits) + @as(u128, self.nvme_hits);
    }

    pub fn vramHitPct(self: ResidencySnapshot) f64 {
        return ttft.ratioPctU128(self.vram_hits, self.totalTierHits());
    }

    pub fn ramHitPct(self: ResidencySnapshot) f64 {
        return ttft.ratioPctU128(self.ram_hits, self.totalTierHits());
    }

    pub fn nvmeHitPct(self: ResidencySnapshot) f64 {
        return ttft.ratioPctU128(self.nvme_hits, self.totalTierHits());
    }
};

/// Combined immutable HUD telemetry snapshot rendered to /v1/status JSON and terminal status strips.
pub const HudSnapshot = struct {
    tick: u64 = 0,
    model: []const u8 = "",
    quant_format: []const u8 = "TFQ",
    ttft: ttft.TtftBreakdown = .{},
    residency: ResidencySnapshot = .{},
};

/// Fixed-storage zero-allocation telemetry aggregator updated per tick without heap allocations.
pub const HudAggregator = struct {
    ticks: u64 = 0,
    ttft_acc: ttft.TtftAccumulator = .{},
    residency: ResidencySnapshot = .{},
    model_buf: [max_model_bytes]u8 = @splat(0),
    model_len: u8 = 0,
    quant_buf: [max_quant_format_bytes]u8 = defaultQuantBuf(),
    quant_len: u8 = 3,

    fn defaultQuantBuf() [max_quant_format_bytes]u8 {
        var buf: [max_quant_format_bytes]u8 = @splat(0);
        buf[0] = 'T';
        buf[1] = 'F';
        buf[2] = 'Q';
        return buf;
    }

    pub fn init(exactness: ExactnessStatus) HudAggregator {
        return .{
            .residency = .{ .exactness = exactness },
        };
    }

    pub fn setModel(self: *HudAggregator, name: []const u8) void {
        const n = utf8.copyBounded(&self.model_buf, name);
        self.model_len = @intCast(n);
    }

    pub fn setQuantFormat(self: *HudAggregator, format_name: []const u8) void {
        const n = utf8.copyBounded(&self.quant_buf, format_name);
        self.quant_len = @intCast(n);
    }

    pub fn setExactness(self: *HudAggregator, exactness: ExactnessStatus) void {
        self.residency.exactness = exactness;
    }

    pub fn recordTtft(self: *HudAggregator, sample: ttft.TtftSample) ttft.TtftBreakdown {
        return self.ttft_acc.record(sample);
    }

    pub fn recordResidencyTick(self: *HudAggregator, snap: ResidencySnapshot) void {
        self.residency = snap.sanitized();
        self.ticks +|= 1;
    }

    pub fn recordTierHits(self: *HudAggregator, vram_delta: u64, ram_delta: u64, nvme_delta: u64) void {
        self.residency.vram_hits +|= vram_delta;
        self.residency.ram_hits +|= ram_delta;
        self.residency.nvme_hits +|= nvme_delta;
    }

    pub fn recordDecodeMetrics(self: *HudAggregator, decode_tok_s: f64, accepted: u64, proposed: u64) void {
        self.residency.decode_tok_s = ttft.sanitizeFiniteNonNeg(decode_tok_s);
        self.residency.spec_accept_ratio = specAcceptRatioFromCounts(accepted, proposed);
        self.ticks +|= 1;
    }

    pub fn modelSlice(self: *const HudAggregator) []const u8 {
        return self.model_buf[0..self.model_len];
    }

    pub fn quantFormatSlice(self: *const HudAggregator) []const u8 {
        return self.quant_buf[0..self.quant_len];
    }

    pub fn snapshot(self: *const HudAggregator) HudSnapshot {
        return .{
            .tick = self.ticks,
            .model = self.modelSlice(),
            .quant_format = self.quantFormatSlice(),
            .ttft = self.ttft_acc.latest,
            .residency = self.residency.sanitized(),
        };
    }
};
