const std = @import("std");

/// The part of `text` from `from` up to `to`, each there once.
fn cut(text: []const u8, from: []const u8, to: []const u8) []const u8 {
    std.debug.assert(std.mem.count(u8, text, from) == 1 and std.mem.count(u8, text, to) == 1);
    return text[std.mem.indexOf(u8, text, from).?..std.mem.indexOf(u8, text, to).?];
}

pub fn host(b: *std.Build, all: *std.Build.Step) void {
    const machine = b.graph.host.result; // the switch between a block's threads is ELF code of these two
    if (machine.os.tag != .linux or (machine.cpu.arch != .x86_64 and machine.cpu.arch != .aarch64)) return;
    const m = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/fast_sampling_host.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libcpp = true });
    @setEvalBranchQuota(1_000_000);
    const glue = @embedFile("../kernels/cuda/deepseek_v41/glue.cu");
    const files = b.addWriteFiles();
    _ = files.add("glue_choose_old.cuh", cut(glue, "__device__ __forceinline__ unsigned long long vs_mix(", "}  // namespace dsv41_glue"));
    m.addIncludePath(files.getDirectory());
    m.addIncludePath(b.path("zig/kernels/cuda"));
    m.addCSourceFile(.{ .file = b.path("zig/tests/cuda/fast_sampling_host.cpp"), .flags = &.{ "-std=c++17", "-O2", "-ffp-contract=off", "-fno-strict-aliasing", "-fno-sanitize=all", "-Wno-everything", "-x", "c++" } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    b.step("test-dsv41-fast-sampling-host", "Compare parallel and serial GPU token choice on the host").dependOn(&run.step);
    all.dependOn(&run.step);
}
