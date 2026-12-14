//! Host test step for TF_TP_RECURRENT_PLE_DIGEST (TP=2/4 recurrent+PLE digest parity, rollback, faults, refusals).
const std = @import("std");

pub fn wire(b: *std.Build, all: *std.Build.Step) void {
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/tp_recurrent_ple_digest_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    });
    const wf = b.addWriteFiles();
    const boundaries = [_][2][]const u8{
        .{ "boundary_serve", "zig/src/server/serve.zig" },
        .{ "boundary_cuda_refusal", "zig/src/native/cuda_refusal.zig" },
        .{ "boundary_cuda_main", "zig/src/cli/cuda_main.zig" },
        .{ "boundary_fsr_options", "zig/src/native/fsr_options.zig" },
        .{ "boundary_metal", "zig/src/native/metal.zig" },
        .{ "boundary_xpu", "zig/src/native/xpu.zig" },
        .{ "boundary_hip", "zig/src/native/hip.zig" },
        .{ "boundary_vulkan", "zig/src/native/vulkan.zig" },
        .{ "boundary_cpu", "zig/src/native/cpu.zig" },
    };
    for (boundaries) |entry| {
        const copy = wf.addCopyFile(b.path(entry[1]), b.fmt("{s}.txt", .{entry[0]}));
        mod.addAnonymousImport(entry[0], .{ .root_source_file = copy });
    }
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    run.has_side_effects = true; // tests process-env setenv/unsetenv round-trip
    b.step("test-tp-recurrent-ple-digest-host", "TP=2/4 recurrent-state and PLE digest parity, speculative rollback, faults and live refusals").dependOn(&run.step);
    all.dependOn(&run.step);
}
