const std = @import("std");
const rb = @import("root.zig");
const expect = std.testing.expect;
const eq = std.testing.expectEqual;
const fails = std.testing.expectError;
const max = std.math.maxInt(u64);

fn device(bw: u64, peak: u64) rb.HardwareSpec {
    return .{ .preset = null, .vendor = .custom, .label = "Device", .mem_bw_bytes_per_sec = bw, .peak_flops_per_sec = peak };
}

fn workload(flops: u64) rb.ModelSpec {
    return .{ .dense_projection_params = 1_000_000_000, .avg_bpw_milli = 8000, .flops_per_token = flops };
}

test "compute ceiling limits efficiency and crosses the exact arithmetic intensity ridge" {
    const hw = try (try rb.HardwareSpec.custom("Compute", 100)).withPeakTflops(1);
    const memory = try rb.computeRoofline(hw, workload(1_000_000_000), 0, 5000);
    const balanced = try rb.computeRoofline(hw, workload(10_000_000_000), 0, 5000);
    const compute = try rb.computeRoofline(hw, workload(100_000_000_000), 0, 5000);
    try eq(rb.Regime.memory_bound, memory.compute.?.regime);
    try eq(rb.Regime.balanced, balanced.compute.?.regime);
    try eq(rb.Regime.compute_bound, compute.compute.?.regime);
    try eq(@as(u64, 100_000), memory.roofline_tok_s_milli);
    try eq(@as(u64, 1_000_000), memory.compute.?.compute_tok_s_milli);
    try eq(@as(u64, 100_000), balanced.roofline_tok_s_milli);
    try eq(@as(u64, 10_000), compute.roofline_tok_s_milli);
    try eq(@as(u64, 100_000), compute.bandwidth_tok_s_milli);
    try eq(@as(u32, 500), memory.efficiency_bps);
    try eq(@as(u32, 5000), compute.efficiency_bps);
    try eq(@as(f64, 100), compute.compute.?.arithmetic_intensity.fp64());
    try eq(@as(f64, 10), compute.compute.?.ridge_point.fp64());
    try eq(@as(f64, 10), compute.compute.?.ceilingFp64());
    try eq(@as(f64, 1), compute.compute.?.peakTflops());
    const below = try rb.computeRoofline(hw, workload(9_999_999_999), 0, 0);
    const above = try rb.computeRoofline(hw, workload(10_000_000_001), 0, 0);
    try eq(rb.Regime.memory_bound, below.compute.?.regime);
    try eq(rb.Regime.compute_bound, above.compute.?.regime);
    const capped = try rb.computeRoofline(hw, workload(100_000_000_000), 0, 10_001);
    try eq(@as(u32, 10000), capped.efficiency_bps);
    try expect(capped.efficiency_capped);
    const no_compute = try rb.computeRoofline(try rb.HardwareSpec.custom("Memory", 100), .{
        .dense_projection_params = 1_000_000_000,
        .avg_bpw_milli = 8000,
    }, 0, 5000);
    try expect(no_compute.compute == null);
    try eq(memory.roofline_tok_s_milli, no_compute.roofline_tok_s_milli);
}

test "FP64 inputs reject nonfinite zero fractional and overflowing compute values" {
    const hw = try rb.HardwareSpec.custom("Finite", 100);
    const model = workload(1);
    for ([_]f64{ 0, -0.0, -1, std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) }) |bad| {
        try fails(error.InvalidCompute, hw.withPeakTflops(bad));
        try fails(error.InvalidCompute, model.withFlopsPerToken(bad));
    }
    try eq(@as(?u64, 1_250_000_000_000), (try hw.withPeakTflops(1.25)).peak_flops_per_sec);
    try eq(@as(?u64, 1234), (try model.withFlopsPerToken(1234)).flops_per_token);
    try fails(error.InvalidCompute, model.withFlopsPerToken(1.5));
    try fails(error.InvalidCompute, hw.withPeakTflops(1e-20));
    try fails(error.Overflow, hw.withPeakTflops(1e300));
    try fails(error.Overflow, model.withFlopsPerToken(18446744073709551616.0));
    try fails(error.MissingComputeInput, rb.computeRoofline(hw, model, 0, 0));
    var missing = model;
    missing.flops_per_token = null;
    try fails(error.MissingComputeInput, rb.computeRoofline(device(100, 100), missing, 0, 0));
    try fails(error.InvalidCompute, rb.computeRoofline(device(100, 0), model, 0, 0));
    try fails(error.InvalidCompute, rb.computeRoofline(device(100, 100), workload(0), 0, 0));
    try fails(error.Overflow, rb.compute.calculate(max, 1, 1, 1));
    const extreme = try rb.compute.calculate(max, max, max, max);
    try eq(rb.Regime.balanced, extreme.regime);
    try eq(@as(u64, 1000), extreme.compute_tok_s_milli);
    const tiny = try rb.computeRoofline(device(1, 1), workload(max), 0, max);
    try eq(@as(u64, 0), tiny.roofline_tok_s_milli);
    try eq(@as(u32, 10000), tiny.efficiency_bps);
    try expect(tiny.efficiency_capped);
}

test "aggregate capacities are permutation invariant with overhead floor and one-device identity" {
    const a = device(100_000_000_000, 1_000_000_000_000);
    const b = device(200_000_000_000, 2_000_000_000_000);
    const c = device(300_000_000_000, 3_000_000_000_000);
    const orders = [_][3]rb.HardwareSpec{ .{ a, b, c }, .{ a, c, b }, .{ b, a, c }, .{ b, c, a }, .{ c, a, b }, .{ c, b, a } };
    const opts = rb.AggregateOptions{ .interconnect_overhead_bps = 9000, .scaling_efficiency_floor_bps = 2000 };
    const first = try rb.aggregateDevices(&orders[0], opts);
    try eq(@as(u64, 600_000_000_000), first.summed_bandwidth_bytes_per_sec);
    try eq(@as(u64, 6_000_000_000_000), first.summed_peak_flops_per_sec);
    try eq(@as(u64, 120_000_000_000), first.hardware.mem_bw_bytes_per_sec);
    try eq(@as(?u64, 1_200_000_000_000), first.hardware.peak_flops_per_sec);
    try eq(@as(u16, 2000), first.scaling_efficiency_bps);
    for (orders) |order| try std.testing.expectEqualDeep(first, try rb.aggregateDevices(&order, opts));
    const single = try rb.aggregateDevices(&.{a}, opts);
    try std.testing.expectEqualDeep(a, single.hardware);
    try eq(@as(u16, 10000), single.scaling_efficiency_bps);
    const two = try rb.aggregateDevices(&.{ a, a }, .{});
    const one_mem = try rb.computeRoofline(a, workload(1_000_000_000), 0, 10_000);
    const two_mem = try rb.computeRoofline(two.hardware, workload(1_000_000_000), 0, 10_000);
    try eq(@as(u64, 200_000), two_mem.roofline_tok_s_milli);
    try eq(one_mem.roofline_tok_s_milli * 2, two_mem.roofline_tok_s_milli);
    try eq(@as(u32, 500), two_mem.efficiency_bps);
    const two_compute = try rb.computeRoofline(two.hardware, workload(100_000_000_000), 0, 10_000);
    try eq(@as(u64, 20_000), two_compute.roofline_tok_s_milli);
    try eq(@as(u32, 5000), two_compute.efficiency_bps);
    const hetero = try rb.aggregateDevices(&.{ a, b }, .{ .interconnect_overhead_bps = 1000 });
    try eq(@as(u64, 270_000_000_000), hetero.hardware.mem_bw_bytes_per_sec);
    try eq(@as(?u64, 2_700_000_000_000), hetero.hardware.peak_flops_per_sec);
}

test "aggregate empty zero overflow and invalid scaling refusals" {
    const good = device(1, 1);
    try fails(error.NoDevices, rb.aggregateDevices(&.{}, .{}));
    try fails(error.InvalidBandwidth, rb.aggregateDevices(&.{device(0, 1)}, .{}));
    try fails(error.InvalidCompute, rb.aggregateDevices(&.{device(1, 0)}, .{}));
    try fails(error.MissingComputeInput, rb.aggregateDevices(&.{try rb.HardwareSpec.custom("Unknown", 1)}, .{}));
    for ([_][2]rb.HardwareSpec{ .{ device(max, 1), good }, .{ good, device(max, 1) }, .{ device(1, max), good }, .{ good, device(1, max) } }) |order| {
        try fails(error.Overflow, rb.aggregateDevices(&order, .{}));
    }
    try fails(error.InvalidScaling, rb.aggregateDevices(&.{good}, .{ .interconnect_overhead_bps = 10001 }));
    try fails(error.InvalidScaling, rb.aggregateDevices(&.{good}, .{ .scaling_efficiency_floor_bps = 0 }));
    try fails(error.InvalidScaling, rb.aggregateDevices(&.{good}, .{ .scaling_efficiency_floor_bps = 10001 }));
    try fails(error.InvalidScaling, rb.aggregateDevices(&.{ good, good }, .{ .interconnect_overhead_bps = 10000 }));
    const floor = try rb.aggregateDevices(&.{ device(10000, 10000), good }, .{
        .interconnect_overhead_bps = 10000,
        .scaling_efficiency_floor_bps = 1,
    });
    try eq(@as(u64, 1), floor.hardware.mem_bw_bytes_per_sec);
}

test "cold-start NVMe SATA HDD ETA progress and warning boundaries" {
    const tiers = [_]rb.cold_start.DiskTier{ .nvme_ok, .sata_slow, .hdd_critical };
    const rates = [_]u64{ 5_000_000_000, 500_000_000, 100_000_000 };
    const etas = [_]u64{ 20_000, 200_000, 1_000_000 };
    for (rates, tiers, etas) |rate, tier, eta| {
        const status = try rb.estimateColdStart(.{ .checkpoint_bytes = 100_000_000_000, .storage_bw_bytes_per_sec = rate });
        try eq(@as(?u64, eta), status.eta_ms);
        try eq(@as(?rb.cold_start.DiskTier, tier), status.warning_tier);
        try eq(rb.cold_start.LoadState.cold, status.state);
    }
    const progress = try rb.estimateColdStart(.{ .checkpoint_bytes = 100_000_000_000, .loaded_bytes = 25_000_000_000, .storage_bw_bytes_per_sec = rates[0] });
    try eq(@as(u64, 75_000_000_000), progress.remaining_bytes);
    try eq(@as(?u64, 15000), progress.eta_ms);
    for ([_]u64{ 1_000_000_000, 300_000_000, 299_999_999 }, tiers) |rate, tier| {
        const status = try rb.estimateColdStart(.{ .checkpoint_bytes = 1, .storage_bw_bytes_per_sec = rate });
        try eq(@as(?rb.cold_start.DiskTier, tier), status.warning_tier);
        try eq(@as(?u64, 1), status.eta_ms);
    }
    const custom = try rb.estimateColdStart(.{ .checkpoint_bytes = 1, .storage_bw_bytes_per_sec = 100, .thresholds = .{ .nvme_min_bytes_per_sec = 100, .sata_min_bytes_per_sec = 10 } });
    try eq(@as(?rb.cold_start.DiskTier, .nvme_ok), custom.warning_tier);
}

test "cold-start unknown warm complete zero and extreme inputs" {
    for ([_]?u64{ null, 0 }) |bw| {
        const unknown = try rb.estimateColdStart(.{ .checkpoint_bytes = 100, .storage_bw_bytes_per_sec = bw });
        try expect(unknown.eta_ms == null and unknown.warning_tier == null);
    }
    const warm = try rb.estimateColdStart(.{ .checkpoint_bytes = 100, .warm = true, .storage_bw_bytes_per_sec = 1 });
    const complete = try rb.estimateColdStart(.{ .checkpoint_bytes = 100, .loaded_bytes = 100 });
    const empty = try rb.estimateColdStart(.{ .checkpoint_bytes = 0 });
    try eq(rb.cold_start.LoadState.warm, warm.state);
    try eq(rb.cold_start.LoadState.complete, complete.state);
    for ([_]rb.cold_start.ColdStartResult{ warm, complete, empty }) |s| {
        try eq(@as(?u64, 0), s.eta_ms);
        try eq(@as(u64, 0), s.remaining_bytes);
        try expect(s.warning_tier == null);
    }
    try fails(error.InvalidProgress, rb.estimateColdStart(.{ .checkpoint_bytes = 1, .loaded_bytes = 2 }));
    try fails(error.InvalidThresholds, rb.estimateColdStart(.{ .checkpoint_bytes = 1, .thresholds = .{ .sata_min_bytes_per_sec = 0 } }));
    try fails(error.InvalidThresholds, rb.estimateColdStart(.{ .checkpoint_bytes = 1, .thresholds = .{ .sata_min_bytes_per_sec = 1_000_000_000 } }));
    try fails(error.Overflow, rb.estimateColdStart(.{ .checkpoint_bytes = max, .storage_bw_bytes_per_sec = 1 }));
    try eq(@as(?u64, 1000), (try rb.estimateColdStart(.{
        .checkpoint_bytes = max,
        .storage_bw_bytes_per_sec = max,
    })).eta_ms);
    try eq(@as(?u64, null), try rb.cold_start.storageBandwidthFromTiming(100, 0));
    try eq(@as(?u64, null), try rb.cold_start.storageBandwidthFromTiming(0, 100));
    try eq(@as(?u64, null), try rb.cold_start.storageBandwidthFromTiming(1, max));
    try eq(@as(?u64, 500_000_000), try rb.cold_start.storageBandwidthFromTiming(1_000_000_000, 2_000_000_000));
    try fails(error.Overflow, rb.cold_start.storageBandwidthFromTiming(max, 1));
}

test "checkpoint byte count includes inactive experts and excludes runtime KV traffic" {
    const model = rb.ModelSpec{ .dense_projection_params = 100, .avg_bpw_milli = 8000, .moe = .{ .num_moe_layers = 2, .total_routed_experts = 8, .active_routed_experts = 1, .params_per_routed_expert = 100, .shared_expert_params = 50 }, .kv_cache = .{ .num_kv_layers = 1, .num_kv_heads = 1, .head_dim = 1 }, .overhead_bytes = 10 };
    try eq(@as(u64, 360), (try rb.computeActiveBytes(model, 0)).total_active_bytes);
    try eq(@as(u64, 1750), try rb.checkpointBytes(model));
    const eta = try rb.estimateColdStart(.{ .checkpoint_bytes = try rb.checkpointBytes(model), .storage_bw_bytes_per_sec = 1000 });
    try eq(@as(?u64, 1750), eta.eta_ms);
    var huge = model;
    huge.moe.?.params_per_routed_expert = max / 4;
    try fails(error.Overflow, rb.checkpointBytes(huge));
}
