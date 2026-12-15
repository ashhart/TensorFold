const std = @import("std");
pub fn steps(b: *std.Build) void {
    const root = b.createModule(.{ .root_source_file = b.path("zig/peer_fabric_host.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    run.has_side_effects = true;
    const obj = b.addObject(.{ .name = "peer-fabric-compile", .root_module = b.createModule(.{ .root_source_file = b.path("zig/peer_fabric_compile.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true }) });
    const cuda = @import("cuda_runtime.zig").runtime(b, b.graph.host, .Debug, &.{});
    obj.root_module.addImport("cuda", cuda);
    obj.root_module.addImport("tp", @import("tp.zig").module(b, b.graph.host, .Debug, cuda));
    run.step.dependOn(&obj.step);
    const windows = b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = .windows, .abi = .gnu });
    const win_cuda = @import("cuda_runtime.zig").runtime(b, windows, .Debug, &.{});
    const win_obj = b.addObject(.{ .name = "peer-fabric-compile-windows", .root_module = b.createModule(.{ .root_source_file = b.path("zig/peer_fabric_compile.zig"), .target = windows, .optimize = .Debug, .link_libc = true }) });
    win_obj.root_module.addImport("cuda", win_cuda);
    win_obj.root_module.addImport("tp", @import("tp.zig").module(b, windows, .Debug, win_cuda));
    const device_root = @import("cuda_runtime.zig").runtime(b, b.graph.host, .Debug, &.{});
    device_root.root_source_file = b.path("zig/src/cuda/peer_fabric_device_host.zig");
    const device = b.addRunArtifact(b.addTest(.{ .root_module = device_root, .filters = &.{"peer fabric device:"} }));
    device.has_side_effects = true;
    device.stdio = .inherit;
    b.step("test-cuda-peer-fabric-device-host", "CPU-backed production copy callbacks and verified-host policy").dependOn(&device.step);
    run.step.dependOn(&device.step);
    const step = b.step("test-cuda-peer-fabric-host", "Fail-closed ordered-pair roundtrip integrity and injected transport faults");
    step.dependOn(&run.step);
    if (b.graph.host.result.os.tag != .windows) step.dependOn(&win_obj.step); // the Windows host's compile, never run
    if (b.top_level_steps.get("test-cuda-host")) |all| all.step.dependOn(step);
}
