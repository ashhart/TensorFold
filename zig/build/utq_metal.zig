//! Build targets for clean-room Metal `utq.v1` shaders, host ABI/store tests, and GPU store tests.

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
    for ([_][]const u8{ "zig/src/metal/utq/dense.zig", "zig/src/metal/utq/fused.zig", "zig/src/metal/utq/moe.zig" }) |path| {
        const mod = b.createModule(.{
            .root_source_file = b.path(path),
            .target = host,
            .optimize = .Debug,
            .imports = &.{
                .{ .name = "core", .module = core_shim },
                .{ .name = "kernel_sources", .module = sources_mod },
            },
        });
        host_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mod })).step);
    }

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

    const shader_step = b.step("check-utq-metal-shaders", "Compile clean-room UTQ Metal shaders for Metal 3.1, 3.2 and 4.0 with -Werror");
    const metal_std = @import("metal_std.zig");
    for ([_][]const u8{ "metal3.1", "metal3.2", "metal4.0" }) |std_ver| for ([_][]const u8{ "utq_proj", "utq_moe", "utq_aux", "utq_fused" }) |name| {
        const air_cmd = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metal", "-c", b.fmt("-std={s}", .{std_ver}), "-fmetal-math-mode=safe", "-Wall", "-Wextra", "-Werror" });
        if (metal_std.minOsFor(std_ver)) |min_os| air_cmd.addArg(b.fmt("-mmacosx-version-min={s}", .{min_os}));
        // Runtime libraries prepend the shared tile and fold helpers to every kernel file.
        const seams = [_][]const u8{ "utq/utq_tile.h", "utq/utq_seam.h", "core/weight_only.h", "core/hc_activation.h" };
        for (seams[0..if (std.mem.eql(u8, name, "utq_fused")) seams.len else 1]) |header| {
            air_cmd.addArg("-include");
            air_cmd.addFileArg(b.path(b.fmt("zig/kernels/metal/{s}", .{header})));
        }
        air_cmd.addArgs(&.{ "-x", "metal" });
        air_cmd.addFileArg(b.path(b.fmt("zig/kernels/metal/utq/{s}.metal", .{name})));
        air_cmd.addArg("-o");
        const air = air_cmd.addOutputFileArg(b.fmt("{s}_{s}.air", .{ name, std_ver }));
        const lib_cmd = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metallib" });
        lib_cmd.addFileArg(air);
        lib_cmd.addArg("-o");
        _ = lib_cmd.addOutputFileArg(b.fmt("{s}_{s}.metallib", .{ name, std_ver }));
        shader_step.dependOn(&lib_cmd.step);
    };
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
    const store_step = b.step("test-utq-metal-store-gpu", "Run live Apple Silicon GPU tests for the UTQ Metal shard store and kernels");
    for ([_][]const u8{
        "zig/tests/contract/metal_utq_store_gpu.zig",
        "zig/tests/contract/metal_utq_kernels_gpu.zig",
        "zig/tests/contract/metal_utq_pe_perf_gpu.zig",
    }) |path| {
        const mod = b.createModule(.{
            .root_source_file = b.path(path),
            .target = host,
            .optimize = .ReleaseFast,
            .link_libc = true,
            .imports = &.{
                .{ .name = "metal", .module = metal_mod },
                .{ .name = "core", .module = core_fast },
                .{ .name = "utq_metal", .module = utq_metal_mod },
            },
        });
        const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
        run.setCwd(b.path("."));
        run.has_side_effects = true;
        store_step.dependOn(&run.step);
    }
}
