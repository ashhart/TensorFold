//! Unit tests for Linux CUDA Driver API discovery in `tensorfold doctor`.
const std = @import("std");
const checks = @import("doctor_checks.zig");
const probes = @import("doctor_probes.zig");
const nvidia_probe = @import("doctor_nvidia.zig");
const t = std.testing;

test "doctor distinguishes CUDA API compatibility from the NVIDIA release" {
    const a = t.allocator;
    var gpu: checks.GpuInfo = .{ .os = .linux, .cuda_driver_api = 13000, .nvidia_gpu_count = 1, .nvidia_gpu_name = "NVIDIA GB10", .nvidia_unified_memory = true };
    try t.expectEqual(checks.BackendKind.cuda, probes.resolveBackend(.linux, gpu));
    var unknown = try checks.evaluateGpu(a, gpu);
    defer unknown.deinit(a);
    try t.expectEqual(checks.Status.warn, unknown.status);
    gpu.nvidia_driver_version = "580.196.07";
    var ready = try checks.evaluateGpu(a, gpu);
    defer ready.deinit(a);
    try t.expectEqual(checks.Status.ok, ready.status);
    gpu.cuda_driver_api = 12090;
    var old = try checks.evaluateGpu(a, gpu);
    defer old.deinit(a);
    try t.expectEqual(checks.Status.fail, old.status);
}

test "doctor fails and resolves cuda when the CUDA driver rejects initialization" {
    const a = t.allocator;
    const failed_gpu: checks.GpuInfo = .{ .os = .linux, .cuda_init_error = 803, .vulkan_available = true };
    try t.expectEqual(checks.BackendKind.cuda, probes.resolveBackend(.linux, failed_gpu));
    var result = try checks.evaluateGpu(a, failed_gpu);
    defer result.deinit(a);
    try t.expectEqual(checks.Status.fail, result.status);
    try t.expectEqual(checks.BackendKind.rocm, probes.resolveBackend(.linux, .{ .os = .linux, .cuda_init_error = 803, .rocm_hip_found = true }));
}

test "doctor nvidia probe falls back when explicit env visibility differs from process" {
    var g: checks.GpuInfo = .{ .os = .linux };
    try t.expectEqual(nvidia_probe.ProbeOutcome.fallback, nvidia_probe.probe(t.allocator, &g, "__tensorfold_mismatch_sentinel__", true, .default));
}
