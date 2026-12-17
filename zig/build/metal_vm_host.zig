//! Host tests and aarch64-macos Darwin compile check for core/metal_vm and metal/latency_guard.
const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step, optimize: std.builtin.OptimizeMode) void {
    const host = b.graph.host;
    const core_root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/metal_vm/root.zig"),
        .target = host,
        .optimize = optimize,
        .link_libc = true,
    });
    const core_tests = b.addRunArtifact(b.addTest(.{ .root_module = core_root }));

    const guard_root = b.createModule(.{
        .root_source_file = b.path("zig/src/metal/latency_guard.zig"),
        .target = host,
        .optimize = optimize,
        .link_libc = true,
    });
    if (host.result.os.tag == .macos) {
        guard_root.linkFramework("Foundation", .{});
        guard_root.linkSystemLibrary("objc", .{});
    }
    const guard_tests = b.addRunArtifact(b.addTest(.{
        .root_module = guard_root,
        .filters = &.{"metal latency guard:"},
    }));

    const arm = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos });
    const darwin_guard = b.createModule(.{
        .root_source_file = b.path("zig/src/metal/latency_guard.zig"),
        .target = arm,
        .optimize = optimize,
        .link_libc = true,
    });
    const darwin_vm = b.createModule(.{
        .root_source_file = b.path("zig/src/core/metal_vm/root.zig"),
        .target = arm,
        .optimize = optimize,
        .link_libc = true,
    });
    const darwin_probe = b.createModule(.{
        .root_source_file = b.addWriteFiles().add(
            "darwin-metal-vm-check.zig",
            "const g = @import(\"guard\");\nconst vm = @import(\"vm\");\nexport fn checkBegin() ?*anyopaque { return g.DarwinOps.begin(g.default_serve_options, g.default_reason); }\nexport fn checkEnd(tok: *anyopaque) void { g.DarwinOps.end(tok); }\nexport fn checkEvict(addr: usize, len: usize) usize { const r = vm.HostEvictor.releaseTail(.{ .base = addr, .total_len = len, .hot_len = 0, .tail_offset = 0, .tail_len = len, .page_size = 16384 }) catch return 0; return r.pages_released; }\nexport fn checkReuse(addr: usize, len: usize) void { vm.PosixOps.adviseReuse(addr, len) catch {}; }\n",
        ),
        .target = arm,
        .optimize = optimize,
        .imports = &.{ .{ .name = "guard", .module = darwin_guard }, .{ .name = "vm", .module = darwin_vm } },
    });
    const darwin_obj = b.addObject(.{ .name = "metal-vm-darwin-aarch64", .root_module = darwin_probe });

    const step = b.step("test-metal-vm-host", "NSProcessInfo latency guard and page-aligned tail munlock/madvise eviction");
    step.dependOn(&core_tests.step);
    step.dependOn(&guard_tests.step);
    step.dependOn(&darwin_obj.step);
    all.dependOn(step);
}
