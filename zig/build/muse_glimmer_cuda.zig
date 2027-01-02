//! Muse-Glimmer-1.5-30B CUDA fatbin wiring, native module, and host parity suite (no GPU).
const std = @import("std");
pub const units = @import("muse_glimmer_units.zig").units;

var built_images: ?[units.len]?std.Build.LazyPath = null;

/// Build or locate prebuilt Muse-Glimmer fatbins for the current CUDA build graph.
pub fn configureWithBench(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    nvcc: ?[]const u8,
    version: ?std.Build.LazyPath,
    prebuilt: ?[]const u8,
    sms: []const u8,
    compiler_check: ?*std.Build.Step,
    fatbin_step: ?*std.Build.Step,
) void {
    configure(b, nvcc, version, prebuilt, sms, compiler_check, fatbin_step);
    bench(b, target, optimize);
}

pub fn configure(
    b: *std.Build,
    nvcc: ?[]const u8,
    version: ?std.Build.LazyPath,
    prebuilt: ?[]const u8,
    sms: []const u8,
    compiler_check: ?*std.Build.Step,
    fatbin_step: ?*std.Build.Step,
) void {
    built_images = null;
    if (prebuilt == null and nvcc == null) return;
    var imgs: [units.len]?std.Build.LazyPath = @splat(null);
    var all_present = true;
    for (units, &imgs) |u, *slot| {
        if (prebuilt) |dir| {
            const file = b.pathJoin(&.{ dir, b.fmt("{s}.fatbin", .{u.name}) });
            if (std.Io.Dir.cwd().access(b.graph.io, file, .{})) |_| {
                slot.* = b.graph.cwdRelativePath(file);
            } else |_| {
                all_present = false;
            }
        } else if (nvcc) |tool| {
            const ver = version orelse blk: {
                const run = b.addSystemCommand(&.{ tool, "--version" });
                run.has_side_effects = true;
                break :blk run.captureStdOut(.{});
            };
            slot.* = @import("cuda_fatbin.zig").fatbinGuarded(b, tool, ver, u, sms, compiler_check);
        }
        if (slot.*) |file| if (fatbin_step) |step| {
            step.dependOn(&b.addInstallFile(file, b.fmt("fatbin/{s}.fatbin", .{u.name})).step);
        };
    }
    if (all_present) built_images = imgs;
}

pub fn moduleWithImages(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    cuda: *std.Build.Module,
    core: *std.Build.Module,
    lanes: *std.Build.Module,
    images: []const ?std.Build.LazyPath,
) *std.Build.Module {
    var with = images.len == units.len;
    for (images) |img| with = with and img != null;
    const opts = b.addOptions();
    opts.addOption(bool, "with_kernels", with);
    const m = b.createModule(.{
        .root_source_file = b.path("zig/src/families/muse_glimmer/cuda.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
            .{ .name = "core_bridge", .module = core },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "mega_dispatch", .module = @import("mega_dispatch_host.zig").shared(b, target, optimize, cuda) },
        },
    });
    m.addOptions("mg_kernel_options", opts);
    if (with) for (units, images) |u, img| {
        m.addAnonymousImport(b.fmt("mg_fatbin_{s}", .{u.name}), .{ .root_source_file = img.? });
    };
    return m;
}

pub fn module(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    cuda: *std.Build.Module,
    core: *std.Build.Module,
    lanes: *std.Build.Module,
) *std.Build.Module {
    return moduleWithImages(b, target, optimize, cuda, core, lanes, &.{});
}

/// Family module for `native/cuda.zig`, embedding configured Muse-Glimmer fatbins when present.
pub fn nativeModule(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    cuda: *std.Build.Module,
    core: *std.Build.Module,
    lanes: *std.Build.Module,
) *std.Build.Module {
    const imgs: []const ?std.Build.LazyPath = if (built_images) |*arr| arr else &.{};
    return moduleWithImages(b, target, optimize, cuda, core, lanes, imgs);
}

/// Attach Muse-Glimmer attention, vision and DFlash-2 fatbins to the CUDA kernel-contract runner.
pub fn addFatbinImports(b: *std.Build, m: *std.Build.Module) void {
    const empty = b.addWriteFiles();
    for ([_][]const u8{ "muse_glimmer_vision", "muse_glimmer_dflash2", "muse_glimmer_attn" }) |want| {
        var found: ?std.Build.LazyPath = null;
        if (built_images) |imgs| {
            for (units, imgs) |u, img| if (std.mem.eql(u8, u.name, want)) {
                found = img;
                break;
            };
        }
        m.addAnonymousImport(b.fmt("fatbin_{s}", .{want}), .{ .root_source_file = found orelse empty.add(b.fmt("{s}.fatbin", .{want}), "") });
    }
}

pub fn host(
    b: *std.Build,
    host_target: std.Build.ResolvedTarget,
    cuda: *std.Build.Module,
    core: *std.Build.Module,
    lanes: *std.Build.Module,
    all: *std.Build.Step,
) void {
    if (b.top_level_steps.contains("test-muse-glimmer-cuda-host")) return;
    const step = b.step(
        "test-muse-glimmer-cuda-host",
        "Muse-Glimmer-1.5-30B CUDA loader, KV, forward engine, and BF16/FP16 parity (Debug + ReleaseSafe)",
    );
    for ([_]std.builtin.OptimizeMode{ .debug, .ReleaseSafe }) |mode| {
        const run = b.addRunArtifact(b.addTest(.{ .root_module = module(b, host_target, mode, cuda, core, lanes) }));
        step.dependOn(&run.step);
    }
    const media_step = b.step("test-muse-glimmer-media-host", "Glimmer image geometry and preprocessing bounds without devices");
    for ([_]std.builtin.OptimizeMode{ .debug, .ReleaseSafe }) |mode| {
        const bridge = b.createModule(.{ .root_source_file = b.path("zig/src/families/muse_glimmer/core_bridge.zig"), .target = host_target, .optimize = mode, .imports = &.{.{ .name = "core", .module = core }} });
        const media = b.createModule(.{ .root_source_file = b.path("zig/src/families/muse_glimmer/media.zig"), .target = host_target, .optimize = mode, .link_libc = true, .imports = &.{.{ .name = "core_bridge", .module = bridge }} });
        media_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = media })).step);
        const surface = b.createModule(.{ .root_source_file = b.path("zig/src/families/muse_glimmer/media_host.zig"), .target = host_target, .optimize = mode, .link_libc = true, .imports = &.{.{ .name = "core_bridge", .module = bridge }} });
        const fixtures = b.createModule(.{ .root_source_file = b.path("zig/tests/muse_glimmer/fixtures_test.zig"), .target = host_target, .optimize = mode, .link_libc = true, .imports = &.{.{ .name = "muse_glimmer", .module = surface }} });
        media_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = fixtures })).step);
    }
    all.dependOn(media_step);
    const unit_mod = b.createModule(.{
        .root_source_file = b.path("zig/build/muse_glimmer_units.zig"),
        .target = host_target,
        .optimize = .debug,
    });
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = unit_mod })).step);
    const synth_wf = b.addWriteFiles();
    var synth: [units.len]?std.Build.LazyPath = undefined;
    for (units, &synth) |u, *slot| {
        slot.* = synth_wf.add(b.fmt("synth-{s}.fatbin", .{u.name}), "SYNTHETIC-COMPILE-ONLY");
    }
    const linux_target = b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = .linux, .abi = .gnu });
    const l_cuda = @import("cuda_runtime.zig").runtime(b, linux_target, .debug, &.{});
    const l_tok = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = linux_target, .optimize = .debug, .link_libc = true });
    const l_core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = linux_target, .optimize = .debug, .link_libc = true });
    l_core.addImport("core", l_core);
    l_core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, linux_target));
    l_core.addImport("tokenizer", l_tok);
    const l_lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = linux_target, .optimize = .debug, .link_libc = true });
    l_core.addImport("lanes", l_lanes);
    const cross_mod = moduleWithImages(b, linux_target, .debug, l_cuda, l_core, l_lanes, &synth);
    const cross_obj = b.addObject(.{ .name = "muse-glimmer-cuda-compile", .root_module = cross_mod });
    _ = cross_obj.getEmittedBin();
    const compile_step = b.step("compile-muse-glimmer-cuda", "Cross-compile Muse-Glimmer CUDA family with embedded images for Linux");
    compile_step.dependOn(&cross_obj.step);
    const vision_check = b.addExecutable(.{
        .name = "tf-muse-glimmer-vision-cuda",
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/muse_glimmer_vision_cuda.zig"),
            .target = linux_target,
            .optimize = .debug,
            .link_libc = true,
            .imports = &.{
                .{ .name = "cuda", .module = l_cuda },
                .{ .name = "muse_glimmer_cuda", .module = cross_mod },
            },
        }),
    });
    compile_step.dependOn(&vision_check.step);
    step.dependOn(compile_step);
    all.dependOn(step);
}

/// Standalone Muse-Glimmer CUDA oracle verifier and benchmark (builds only Muse-Glimmer fatbins).
pub fn bench(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) void {
    if (b.top_level_steps.contains("tf-muse-glimmer-cuda-bench")) return;
    const thin_cuda = @import("cuda_runtime.zig").runtime(b, target, optimize, &.{});
    const tok = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    core.addImport("core", core);
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    core.addImport("tokenizer", tok);
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = optimize, .link_libc = true });
    core.addImport("lanes", lanes);
    const mg = nativeModule(b, target, optimize, thin_cuda, core, lanes);
    const root = b.createModule(.{
        .root_source_file = b.path("zig/tests/muse_glimmer/cuda_bench.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = thin_cuda },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "muse_glimmer_cuda", .module = mg },
        },
    });
    const exe = b.addExecutable(.{ .name = "tf-muse-glimmer-cuda-bench", .root_module = root });
    const inst = b.addInstallArtifact(exe, .{});
    const step = b.step("tf-muse-glimmer-cuda-bench", "Build Muse-Glimmer-1.5 CUDA INT4 + DFlash-2 oracle verifier and benchmark");
    step.dependOn(&inst.step);
    const vis_exe = b.addExecutable(.{
        .name = "tf-muse-glimmer-vision-cuda",
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/muse_glimmer_vision_cuda.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "cuda", .module = thin_cuda },
                .{ .name = "muse_glimmer_cuda", .module = mg },
            },
        }),
    });
    const vis_inst = b.addInstallArtifact(vis_exe, .{});
    b.step("muse-glimmer-vision-cuda", "tf-muse-glimmer-vision-cuda: live CUDA cuBLASLt vision tower reference capture").dependOn(&vis_inst.step);
}
