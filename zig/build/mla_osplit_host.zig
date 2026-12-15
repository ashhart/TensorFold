//! `test-cuda-prefill-d512-osplit-host`: switch, planner, opener refusals, 32-head tiles == r16 on a host simulator.
const std = @import("std");
const source = @import("../src/cuda/mla_osplit_source.zig");

pub const name = "test-cuda-prefill-d512-osplit-host";

/// The step, made on first use, so each backend's build file can add its opener's refusal run to it.
pub fn step(b: *std.Build) *std.Build.Step {
    if (b.top_level_steps.get(name)) |s| return &s.step;
    return b.step(name, "TF_CUDA_PREFILL_D512_OSPLIT: switch, planner, opener refusals, and the 32-head MLA tiles against r16 bit for bit");
}

pub fn steps(b: *std.Build) void {
    const host = b.graph.host;
    for ([_][]const u8{ "zig/src/cuda/mla_osplit.zig", "zig/src/platform/environment_d512_osplit.zig" }) |root|
        step(b).dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path(root), .target = host, .optimize = .debug, .link_libc = true }), .filters = &.{"d512 osplit"} })).step);
    const text = source.generate(b.allocator, @embedFile("../kernels/cuda/common/mla.cuh"), @embedFile("../kernels/cuda/common/mla_osplit.cuh"), @embedFile("../kernels/cuda/mla.cu")) catch @panic("the MLA chunk tiles' source boundaries changed");
    const m = b.createModule(.{ .root_source_file = b.path("zig/mla_osplit_host_test.zig"), .target = host, .optimize = .safe, .link_libc = true, .link_libcpp = true });
    m.addIncludePath(b.addWriteFiles().add("mla_osplit_gen.inc", text).dirname());
    m.addIncludePath(b.path("zig/tests/mla_osplit"));
    m.addCSourceFile(.{ .file = b.path("zig/tests/mla_osplit/harness.cpp"), .flags = &.{ "-std=c++20", "-O2", "-fno-exceptions", "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing" } });
    // the simulator switches fibers with x86-64 assembly; on other hosts the step keeps the switch and opener tests
    if (host.result.cpu.arch == .x86_64 and host.result.os.tag == .linux) step(b).dependOn(&b.addRunArtifact(b.addTest(.{ .name = "mla-osplit-sim", .root_module = m })).step);
}
