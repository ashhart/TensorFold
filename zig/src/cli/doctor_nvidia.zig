//! Linux CUDA Driver API GPU probe for `tensorfold doctor`.
const std = @import("std");
const checks = @import("doctor_checks.zig");
const parsers = @import("doctor_parsers.zig");
const Allocator = std.mem.Allocator;

pub const ProbeOutcome = enum { found, empty, fallback };

/// Probes Linux NVIDIA GPUs via libcuda/NVML when `env` matches process CUDA visibility.
pub fn probe(a: Allocator, g: *checks.GpuInfo, cuda_vis: ?[]const u8, has_env: bool, cuda_sel: parsers.CudaDeviceSelection) ProbeOutcome {
    const nvidia = @import("sys").nvidia;
    if (has_env and !nvidia.matchesProcessVisibility(cuda_vis)) return .fallback;
    const inv = nvidia.discover(a) orelse return .fallback;
    defer a.free(inv.devices);
    g.cuda_init_error = inv.init_error;
    if (inv.devices.len == 0) return .empty;
    g.cuda_driver_api = inv.api;
    g.nvidia_gpu_count = @intCast(inv.devices.len);
    g.nvidia_driver_version = a.dupe(u8, inv.driver()) catch "";
    const ordinal: u32 = switch (cuda_sel) {
        .default => 0,
        .index => |idx| idx,
        .invalid => {
            g.nvidia_selection_error = .invalid_value;
            return .found;
        },
    };
    if (ordinal >= inv.devices.len) {
        g.nvidia_selection_error = .out_of_range;
        g.nvidia_requested_device = ordinal;
        return .found;
    }
    const gpu = &inv.devices[ordinal];
    g.nvidia_gpu_name = a.dupe(u8, gpu.name()) catch "";
    g.nvidia_unified_memory = gpu.unified;
    g.nvidia_vram_mib = (gpu.total orelse 0) >> 20;
    if (gpu.free) |free| g.nvidia_vram_free_mib = free >> 20;
    return .found;
}
