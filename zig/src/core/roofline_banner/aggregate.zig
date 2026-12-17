const std = @import("std");
const roofline = @import("roofline.zig");

pub const AggregateError = roofline.RooflineError || error{ NoDevices, InvalidScaling };

pub const AggregateOptions = struct {
    interconnect_overhead_bps: u16 = 0,
    scaling_efficiency_floor_bps: u16 = 1000,
};

pub const AggregateResult = struct {
    hardware: roofline.HardwareSpec,
    device_count: usize,
    summed_bandwidth_bytes_per_sec: u64,
    summed_peak_flops_per_sec: u64,
    scaling_efficiency_bps: u16,
};

/// Assumes a single model's bytes and FLOPs are sharded once across devices, without replicated traffic.
pub fn aggregateDevices(devices: []const roofline.HardwareSpec, options: AggregateOptions) AggregateError!AggregateResult {
    if (devices.len == 0) return error.NoDevices;
    if (options.interconnect_overhead_bps > 10000 or options.scaling_efficiency_floor_bps == 0 or
        options.scaling_efficiency_floor_bps > 10000) return error.InvalidScaling;
    var bw: u64 = 0;
    var peak: u64 = 0;
    for (devices) |device| {
        try device.validate();
        const capacity = device.peak_flops_per_sec orelse return error.MissingComputeInput;
        bw = std.math.add(u64, bw, device.mem_bw_bytes_per_sec) catch return error.Overflow;
        peak = std.math.add(u64, peak, capacity) catch return error.Overflow;
    }
    const efficiency: u16 = if (devices.len == 1) 10000 else @max(options.scaling_efficiency_floor_bps, 10000 - options.interconnect_overhead_bps);
    const effective_bw: u64 = @intCast(@as(u128, bw) * efficiency / 10000);
    const effective_peak: u64 = @intCast(@as(u128, peak) * efficiency / 10000);
    if (effective_bw == 0 or effective_peak == 0) return error.InvalidScaling;
    return .{
        .hardware = if (devices.len == 1) devices[0] else .{
            .preset = null,
            .vendor = .custom,
            .label = "Aggregate",
            .mem_bw_bytes_per_sec = effective_bw,
            .peak_flops_per_sec = effective_peak,
            .custom_bw_override = true,
        },
        .device_count = devices.len,
        .summed_bandwidth_bytes_per_sec = bw,
        .summed_peak_flops_per_sec = peak,
        .scaling_efficiency_bps = efficiency,
    };
}
