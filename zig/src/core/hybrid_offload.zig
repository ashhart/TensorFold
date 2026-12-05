//! Unwired helper: layer-budget calculator partitioning model memory across GPU, host RAM, and optional SSD budgets.
const std = @import("std");

pub const OffloadMode = enum { full_gpu, hybrid_gpu_cpu, hybrid_gpu_cpu_ssd, cpu_only };

pub const ModelMemorySpec = struct {
    num_layers: u32,
    bytes_per_layer: u64,
    embedding_and_head_bytes: u64,
    kv_cache_bytes: u64,
    activation_scratch_bytes: u64 = 512 * 1024 * 1024,
    cold_moe_expert_bytes: u64 = 0,
};

pub const MachineMemorySpec = struct {
    vram_bytes: u64,
    host_ram_bytes: u64,
    ssd_cache_bytes: u64 = 0,
    unified_memory: bool = false,
    vram_reserve_pct: u8 = 12,
    ram_reserve_pct: u8 = 20,
    gpu_layers_override: ?u32 = null,
};

pub const OffloadPlan = struct {
    mode: OffloadMode,
    gpu_layers: u32,
    cpu_ram_layers: u32,
    ssd_streamed_layers: u32,
    gpu_bytes_used: u64,
    ram_bytes_used: u64,
    ssd_bytes_used: u64,
    fits: bool,
};

/// Computes a layer placement budget across VRAM, host RAM, and optional SSD without overcommitting overhead.
pub fn plan(model: ModelMemorySpec, hw: MachineMemorySpec) OffloadPlan {
    const usable_vram = usableBytes(hw.vram_bytes, hw.vram_reserve_pct);
    const usable_ram = usableBytes(hw.host_ram_bytes, hw.ram_reserve_pct);
    const shared_overhead = model.embedding_and_head_bytes + model.kv_cache_bytes + model.activation_scratch_bytes;

    if (hw.vram_bytes == 0 or (hw.gpu_layers_override != null and hw.gpu_layers_override.? == 0)) {
        return planCpuOnly(model, usable_ram, hw.ssd_cache_bytes);
    }

    var max_gpu_layers: u32 = 0;
    var gpu_base: u64 = 0;
    var overhead_on_gpu = false;
    if (usable_vram >= shared_overhead) {
        overhead_on_gpu = true;
        gpu_base = shared_overhead;
        const avail_for_layers = usable_vram - shared_overhead;
        max_gpu_layers = if (model.bytes_per_layer > 0) @intCast(@min(@as(u64, model.num_layers), avail_for_layers / model.bytes_per_layer)) else model.num_layers;
    } else if (usable_vram >= model.activation_scratch_bytes) {
        gpu_base = model.activation_scratch_bytes;
        const avail = usable_vram - model.activation_scratch_bytes;
        max_gpu_layers = if (model.bytes_per_layer > 0) @intCast(@min(@as(u64, model.num_layers), avail / model.bytes_per_layer)) else model.num_layers;
    }

    const gpu_layers = if (hw.gpu_layers_override) |ov| @min(ov, max_gpu_layers) else max_gpu_layers;
    const gpu_used = gpu_base + @as(u64, gpu_layers) * model.bytes_per_layer;
    const remaining = model.num_layers - gpu_layers;

    if (overhead_on_gpu and remaining == 0 and model.cold_moe_expert_bytes == 0 and gpu_used <= usable_vram) {
        return .{
            .mode = .full_gpu,
            .gpu_layers = gpu_layers,
            .cpu_ram_layers = 0,
            .ssd_streamed_layers = 0,
            .gpu_bytes_used = gpu_used,
            .ram_bytes_used = 0,
            .ssd_bytes_used = 0,
            .fits = true,
        };
    }

    const ram_overhead = shared_overhead - gpu_base;
    const effective_ram = if (hw.unified_memory) (if (usable_ram > gpu_used) usable_ram - gpu_used else 0) else usable_ram;
    var cpu_layers: u32 = 0;
    var ram_used: u64 = ram_overhead;
    if (effective_ram >= ram_overhead) {
        const avail_ram = effective_ram - ram_overhead;
        cpu_layers = if (model.bytes_per_layer > 0) @intCast(@min(@as(u64, remaining), avail_ram / model.bytes_per_layer)) else remaining;
        ram_used += @as(u64, cpu_layers) * model.bytes_per_layer;
    }

    const ssd_layers = remaining - cpu_layers;
    const ssd_needed = @as(u64, ssd_layers) * model.bytes_per_layer + model.cold_moe_expert_bytes;
    const fits = (gpu_used <= usable_vram) and (ram_overhead <= effective_ram) and (ram_used <= effective_ram) and (ssd_needed <= hw.ssd_cache_bytes);
    const mode: OffloadMode = if (gpu_layers == 0)
        .cpu_only
    else if (ssd_needed > 0)
        .hybrid_gpu_cpu_ssd
    else
        .hybrid_gpu_cpu;

    return .{
        .mode = mode,
        .gpu_layers = gpu_layers,
        .cpu_ram_layers = cpu_layers,
        .ssd_streamed_layers = ssd_layers,
        .gpu_bytes_used = gpu_used,
        .ram_bytes_used = ram_used,
        .ssd_bytes_used = ssd_needed,
        .fits = fits,
    };
}

fn planCpuOnly(model: ModelMemorySpec, usable_ram: u64, ssd_cache: u64) OffloadPlan {
    const overhead = model.embedding_and_head_bytes + model.kv_cache_bytes + model.activation_scratch_bytes;
    var ram_layers: u32 = 0;
    var ram_used: u64 = overhead;
    if (usable_ram >= overhead) {
        const avail = usable_ram - overhead;
        ram_layers = if (model.bytes_per_layer > 0) @intCast(@min(@as(u64, model.num_layers), avail / model.bytes_per_layer)) else model.num_layers;
        ram_used += @as(u64, ram_layers) * model.bytes_per_layer;
    }
    const ssd_layers = model.num_layers - ram_layers;
    const ssd_used = @as(u64, ssd_layers) * model.bytes_per_layer + model.cold_moe_expert_bytes;
    return .{
        .mode = .cpu_only,
        .gpu_layers = 0,
        .cpu_ram_layers = ram_layers,
        .ssd_streamed_layers = ssd_layers,
        .gpu_bytes_used = 0,
        .ram_bytes_used = ram_used,
        .ssd_bytes_used = ssd_used,
        .fits = ram_used <= usable_ram and ssd_used <= ssd_cache,
    };
}

fn usableBytes(total: u64, reserve_pct: u8) u64 {
    const keep: u64 = 100 - @min(reserve_pct, 90);
    return (total / 100) * keep;
}

/// Formats an OffloadPlan as compact JSON for diagnostic reporting.
pub fn formatJson(p: OffloadPlan, buf: []u8) ![]const u8 {
    return std.fmt.bufPrint(
        buf,
        "{{\"mode\":\"{s}\",\"gpu_layers\":{d},\"cpu_ram_layers\":{d},\"ssd_streamed_layers\":{d},\"gpu_bytes_used\":{d},\"ram_bytes_used\":{d},\"ssd_bytes_used\":{d},\"fits\":{}}}",
        .{ @tagName(p.mode), p.gpu_layers, p.cpu_ram_layers, p.ssd_streamed_layers, p.gpu_bytes_used, p.ram_bytes_used, p.ssd_bytes_used, p.fits },
    );
}

test "hybrid_offload rejects fallback overcommit when embeddings and KV fit neither GPU nor host RAM" {
    const gib: u64 = 1024 * 1024 * 1024;
    const mib: u64 = 1024 * 1024;

    const heavy_overhead: ModelMemorySpec = .{
        .num_layers = 4,
        .bytes_per_layer = 256 * mib,
        .embedding_and_head_bytes = 6 * gib,
        .kv_cache_bytes = 6 * gib,
        .activation_scratch_bytes = 512 * mib,
    };
    const too_small = plan(heavy_overhead, .{ .vram_bytes = 4 * gib, .host_ram_bytes = 8 * gib });
    try std.testing.expect(!too_small.fits);
    try std.testing.expect(too_small.mode != .full_gpu);

    const ample_ram = plan(heavy_overhead, .{ .vram_bytes = 4 * gib, .host_ram_bytes = 32 * gib });
    try std.testing.expect(ample_ram.fits);
    try std.testing.expectEqual(OffloadMode.hybrid_gpu_cpu, ample_ram.mode);
    try std.testing.expectEqual(@as(u32, 4), ample_ram.gpu_layers);
    try std.testing.expect(ample_ram.ram_bytes_used >= 12 * gib);
}

test "hybrid_offload partitions synthetic layer budgets across GPU, CPU RAM, and unified memory" {
    const gib: u64 = 1024 * 1024 * 1024;
    const mib: u64 = 1024 * 1024;

    const synthetic: ModelMemorySpec = .{
        .num_layers = 32,
        .bytes_per_layer = 256 * mib,
        .embedding_and_head_bytes = 1 * gib,
        .kv_cache_bytes = 1 * gib,
        .activation_scratch_bytes = 512 * mib,
    };
    const split = plan(synthetic, .{ .vram_bytes = 8 * gib, .host_ram_bytes = 32 * gib });
    try std.testing.expectEqual(OffloadMode.hybrid_gpu_cpu, split.mode);
    try std.testing.expect(split.gpu_layers > 0 and split.cpu_ram_layers > 0);
    try std.testing.expectEqual(@as(u32, 32), split.gpu_layers + split.cpu_ram_layers);
    try std.testing.expect(split.fits);

    const cpu_only = plan(synthetic, .{ .vram_bytes = 0, .host_ram_bytes = 32 * gib });
    try std.testing.expectEqual(OffloadMode.cpu_only, cpu_only.mode);
    try std.testing.expectEqual(@as(u32, 0), cpu_only.gpu_layers);
    try std.testing.expectEqual(@as(u32, 32), cpu_only.cpu_ram_layers);
    try std.testing.expect(cpu_only.fits);

    const full = plan(synthetic, .{ .vram_bytes = 32 * gib, .host_ram_bytes = 32 * gib, .unified_memory = true });
    try std.testing.expectEqual(OffloadMode.full_gpu, full.mode);
    try std.testing.expectEqual(@as(u32, 32), full.gpu_layers);
    try std.testing.expect(full.fits);
}
