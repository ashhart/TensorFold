//! Build targets for clean-room native Metal `utq.v1` projection shaders, host ABI/store tests, and GPU store tests.

const std = @import("std");

pub fn wire(b: *std.Build, parent: *std.Build.Step, utq_mod: *std.Build.Module) void {
    const host = b.graph.host;
    const host_step = b.step("test-utq-metal-host", "UTQ Metal projection ABI, aligned shard store, and Gate 5 limit records (CPU-only)");
    parent.dependOn(host_step);

    const core_shim = b.createModule(.{
        .root_source_file = b.addWriteFiles().add("utq_metal_core_shim.zig", "pub const utq = @import(\"utq_format\");\n"),
        .target = host,
        .optimize = .Debug,
        .imports = &.{.{ .name = "utq_format", .module = utq_mod }},
    });
    const sources_mod = b.createModule(.{
        .root_source_file = b.path("zig/kernels/metal/sources.zig"),
        .target = host,
        .optimize = .Debug,
    });
    const proj_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/metal/utq/proj.zig"),
        .target = host,
        .optimize = .Debug,
        .imports = &.{
            .{ .name = "core", .module = core_shim },
            .{ .name = "kernel_sources", .module = sources_mod },
        },
    });
    host_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = proj_mod })).step);

    const store_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/metal/utq/store.zig"),
        .target = host,
        .optimize = .Debug,
        .imports = &.{.{ .name = "core", .module = core_shim }},
    });
    host_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = store_mod })).step);

    const rec_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/contract/utq_metal_records.zig"),
        .target = host,
        .optimize = .Debug,
    });
    host_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = rec_mod })).step);

    if (host.result.os.tag != .macos) return;

    const shader_step = b.step("check-utq-metal-shaders", "Compile clean-room UTQ Metal shaders for Metal 3.2 and 4.0 with -Werror");
    for ([_][]const u8{ "metal3.2", "metal4.0" }) |std_ver| {
        const air_cmd = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metal", "-c", b.fmt("-std={s}", .{std_ver}), "-Wall", "-Wextra", "-Werror", "-x", "metal" });
        air_cmd.addFileArg(b.path("zig/kernels/metal/utq/utq_proj.metal"));
        air_cmd.addArg("-o");
        const air = air_cmd.addOutputFileArg(b.fmt("utq_proj_{s}.air", .{std_ver}));
        const lib_cmd = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metallib" });
        lib_cmd.addFileArg(air);
        lib_cmd.addArg("-o");
        _ = lib_cmd.addOutputFileArg(b.fmt("utq_proj_{s}.metallib", .{std_ver}));
        shader_step.dependOn(&lib_cmd.step);
    }
    parent.dependOn(shader_step);

    const sys_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/platform/sys.zig"),
        .target = host,
        .optimize = .ReleaseFast,
        .link_libc = true,
    });
    const metal_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/metal/metal.zig"),
        .target = host,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .imports = &.{.{ .name = "sys", .module = sys_mod }},
    });
    metal_mod.linkFramework("Metal", .{});
    metal_mod.linkFramework("Foundation", .{});
    metal_mod.linkSystemLibrary("objc", .{});

    const utq_fast = b.createModule(.{
        .root_source_file = b.path("zig/src/core/utq/utq.zig"),
        .target = host,
        .optimize = .ReleaseFast,
    });
    const core_fast = b.createModule(.{
        .root_source_file = b.addWriteFiles().add("utq_metal_core_fast_shim.zig", "pub const utq = @import(\"utq_format\");\n"),
        .target = host,
        .optimize = .ReleaseFast,
        .imports = &.{.{ .name = "utq_format", .module = utq_fast }},
    });
    const sources_fast = b.createModule(.{
        .root_source_file = b.path("zig/kernels/metal/sources.zig"),
        .target = host,
        .optimize = .ReleaseFast,
    });
    const utq_metal_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/metal/utq/utq.zig"),
        .target = host,
        .optimize = .ReleaseFast,
        .imports = &.{
            .{ .name = "core", .module = core_fast },
            .{ .name = "kernel_sources", .module = sources_fast },
        },
    });
    const gpu_store_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/metal_utq_store_gpu.zig"),
        .target = host,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal_mod },
            .{ .name = "core", .module = core_fast },
            .{ .name = "utq_metal", .module = utq_metal_mod },
        },
    });
    const gpu_store_run = b.addRunArtifact(b.addTest(.{ .root_module = gpu_store_mod }));
    gpu_store_run.setCwd(b.path("."));
    gpu_store_run.has_side_effects = true;
    b.step("test-utq-metal-store-gpu", "Run live Apple Silicon GPU tests for aligned UTQ Metal shard store").dependOn(&gpu_store_run.step);
}
