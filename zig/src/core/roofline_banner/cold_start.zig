const std = @import("std");
const roofline = @import("roofline.zig");

pub const ColdStartError = roofline.RooflineError || error{ InvalidProgress, InvalidThresholds };
pub const DiskTier = enum { nvme_ok, sata_slow, hdd_critical };
pub const LoadState = enum { cold, warm, complete };

pub const StorageThresholds = struct {
    nvme_min_bytes_per_sec: u64 = 1_000_000_000,
    sata_min_bytes_per_sec: u64 = 300_000_000,
};

pub const ColdStartInput = struct {
    checkpoint_bytes: u64,
    loaded_bytes: u64 = 0,
    storage_bw_bytes_per_sec: ?u64 = null,
    warm: bool = false,
    thresholds: StorageThresholds = .{},
};

pub const ColdStartResult = struct {
    state: LoadState,
    checkpoint_bytes: u64,
    loaded_bytes: u64,
    remaining_bytes: u64,
    storage_bw_bytes_per_sec: ?u64,
    eta_ms: ?u64,
    warning_tier: ?DiskTier,
};

/// Counts every stored MoE expert; runtime KV reads and decode overhead are not checkpoint bytes.
pub fn checkpointBytes(model: roofline.ModelSpec) roofline.RooflineError!u64 {
    _ = try roofline.computeActiveBytes(model, 0);
    var stored = model;
    stored.kv_cache = null;
    stored.overhead_bytes = 0;
    if (stored.moe) |*moe| moe.active_routed_experts = moe.total_routed_experts;
    return (try roofline.computeActiveBytes(stored, 0)).total_active_bytes;
}

/// Zero elapsed time or no measured progress leaves bandwidth unavailable.
pub fn storageBandwidthFromTiming(bytes: u64, elapsed_ns: u64) ColdStartError!?u64 {
    if (elapsed_ns == 0 or bytes == 0) return null;
    const rate = @as(u128, bytes) * 1_000_000_000 / elapsed_ns;
    if (rate == 0) return null;
    return std.math.cast(u64, rate) orelse return error.Overflow;
}

/// ETA is rounded upward to milliseconds; unknown or zero bandwidth has no ETA or warning tier.
pub fn estimateColdStart(input: ColdStartInput) ColdStartError!ColdStartResult {
    if (input.loaded_bytes > input.checkpoint_bytes) return error.InvalidProgress;
    const thresholds = input.thresholds;
    if (thresholds.sata_min_bytes_per_sec == 0 or
        thresholds.nvme_min_bytes_per_sec <= thresholds.sata_min_bytes_per_sec) return error.InvalidThresholds;
    const state: LoadState = if (input.warm) .warm else if (input.loaded_bytes == input.checkpoint_bytes)
        .complete
    else
        .cold;
    const remaining = if (state == .cold) input.checkpoint_bytes - input.loaded_bytes else 0;
    const bw = if ((input.storage_bw_bytes_per_sec orelse 0) > 0) input.storage_bw_bytes_per_sec else null;
    var eta: ?u64 = if (remaining == 0) 0 else null;
    var tier: ?DiskTier = null;
    if (remaining > 0) {
        if (bw) |rate| {
            const millis = (@as(u128, remaining) * 1000 + rate - 1) / rate;
            eta = std.math.cast(u64, millis) orelse return error.Overflow;
            tier = if (rate >= thresholds.nvme_min_bytes_per_sec) .nvme_ok else if (rate >=
                thresholds.sata_min_bytes_per_sec) .sata_slow else .hdd_critical;
        }
    }
    return .{
        .state = state,
        .checkpoint_bytes = input.checkpoint_bytes,
        .loaded_bytes = input.loaded_bytes,
        .remaining_bytes = remaining,
        .storage_bw_bytes_per_sec = bw,
        .eta_ms = eta,
        .warning_tier = tier,
    };
}
