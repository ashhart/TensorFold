//! H3's portable host checks: Metal geometry and schedule, CUDA library fixtures and compile-only libraries, no GPU.
const std = @import("std");

pub fn tests(b: *std.Build, target: std.Build.ResolvedTarget, test_step: *std.Build.Step) void {
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = .Debug, .link_libc = true });
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/families/h3/geometry_test.zig"), .target = target, .imports = &.{.{ .name = "core", .module = core }} });
    const filter = b.option([]const u8, "h3-filter", "Run one H3 host regression");
    const cases = b.addTest(.{ .root_module = root, .filters = if (filter) |f| &.{f} else &.{} });
    const run = b.addRunArtifact(cases);
    b.step("test-h3-geometry", "H3 host admission and schedule regression fixtures").dependOn(&run.step);
    test_step.dependOn(&run.step);
    if (target.result.os.tag != .macos) return;
    const metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = target, .optimize = .Debug, .link_libc = true });
    metal.linkFramework("Metal", .{});
    metal.linkFramework("Foundation", .{});
    metal.linkFramework("IOSurface", .{});
    metal.linkSystemLibrary("objc", .{});
    @import("h3_image_encoder.zig").compileHost(b, target, metal);
    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") });
    const kernels = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/h3/kernels.zig") });
    const imports: []const std.Build.Module.Import = &.{ .{ .name = "metal", .module = metal }, .{ .name = "core", .module = core }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "h3_kernels", .module = kernels }, .{ .name = "gpu_turn", .module = b.createModule(.{ .root_source_file = b.path("zig/src/server/gpu_turn.zig"), .target = target, .optimize = .Debug }) } };
    const model = b.createModule(.{ .root_source_file = b.path("zig/src/families/h3/h3.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = imports });
    const tool = b.addExecutable(.{ .name = "tf-h3-host-compile", .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/h3_dit.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "h3", .module = model }, .{ .name = "metal", .module = metal } } }) });
    const picture_tool = b.addExecutable(.{ .name = "tf-h3-image-host-compile", .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/h3_image.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "h3", .module = model }, .{ .name = "metal", .module = metal }, .{ .name = "core", .module = core } } }) });
    const compile = b.step("compile-h3-host", "Compile the actual H3 tools (tf-h3-dit, tf-h3-image) without compiling or executing shaders");
    compile.dependOn(&tool.step);
    compile.dependOn(&picture_tool.step);
    const modulation = b.createModule(.{ .root_source_file = b.path("zig/src/families/h3/modulation.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "core", .module = core }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "h3_kernels", .module = kernels } } });
    const rounding = b.addRunArtifact(b.addTest(.{ .root_module = modulation, .filters = &.{"modulation bf16:"} }));
    b.step("test-h3-modulation-bf16", "H3's host bf16 rounding against the copy it replaced, no GPU").dependOn(&rounding.step);
    test_step.dependOn(&rounding.step);
    const block = b.createModule(.{ .root_source_file = b.path("zig/src/families/h3/block.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = imports });
    const bands = b.addRunArtifact(b.addTest(.{ .root_module = block, .filters = &.{"h3 gemm:"} }));
    b.step("test-h3-gemm", "H3's transformer products in 64-tile bands against MLX's band of 4, on the GPU").dependOn(&bands.step);
    test_step.dependOn(&bands.step);
    const ahead = b.createModule(.{ .root_source_file = b.path("zig/src/families/h3/read_ahead.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{.{ .name = "core", .module = core }} });
    const read_test = b.addTest(.{ .root_module = ahead });
    const read_step = b.step("test-h3-read-ahead", "H3 whole-shard and tensor-range reads, truncated or missing files, and prefetch disabled");
    for ([_][]const u8{ "16", "0" }) |count| {
        const reads = b.addRunArtifact(read_test);
        reads.setEnvironmentVariable("TF_LOAD_PREFETCH", count);
        read_step.dependOn(&reads.step);
    }
    test_step.dependOn(read_step);

    // the stereo WAV writer regression: planar planes interleaved
    const vae_audio = b.createModule(.{ .root_source_file = b.path("zig/src/families/h3/vae_audio.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{.{ .name = "core", .module = core }} });
    const audio_mod = b.createModule(.{ .root_source_file = b.path("zig/tests/h3_audio_decode.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "vae_audio", .module = vae_audio } } });
    const stereo = b.addRunArtifact(b.addTest(.{ .root_module = audio_mod }));
    b.step("test-h3-audio-stereo", "H3 stereo WAV interleaving keeps both planes").dependOn(&stereo.step);
    test_step.dependOn(&stereo.step);
}

pub fn targets(b: *std.Build, cuda: *std.Build.Module, all: *std.Build.Step) void {
    const m = module(b, b.graph.host, cuda);
    const groups = [_]struct { []const u8, []const u8, []const u8 }{
        .{ "test-h3-ownership", "h3 ownership:", "H3 CUDA buffers, parents and failed loads kept or released whole" },
        .{ "test-h3-metadata", "h3 metadata:", "H3 CUDA projection shapes refused before any allocation" },
        .{ "test-h3-arithmetic", "h3 arithmetic:", "H3 CUDA byte products, sizes and offsets checked for overflow" },
        .{ "test-h3-blocks", "h3 blocks:", "H3 CUDA checkpoints with missing, gapped or partial blocks refused" },
        .{ "test-h3-dit-cuda", "h3 cuda loop:", "H3 CUDA denoising loop on the runtime fake against a float64 reference" },
    };
    for (groups) |g| {
        b.step(g[0], g[2]).dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{g[1]} })).step);
    }
    const selected = b.option([]const u8, "h3-cuda-filter", "Select one H3 CUDA library regression");
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = if (selected) |v| &.{v} else &.{} }));
    run.has_side_effects = true;
    all.dependOn(&run.step);
    b.step("test-h3-boundaries", "H3 C ABI and weight fixtures without GPU execution").dependOn(&run.step);
    const compile_step = b.step("compile-h3-library", "Compile complete host and Linux H3 C libraries with test-only images");
    inline for (.{ false, true }) |cross| {
        const target = if (cross) b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = .linux, .abi = .gnu }) else b.graph.host;
        const runtime = if (cross) @import("cuda.zig").runtime(b, target, .debug, &.{}) else cuda;
        const lib = b.addLibrary(.{ .name = if (cross) "tf_h3_linux_compile_only" else "tf_h3_host_compile_only", .linkage = .dynamic, .root_module = module(b, target, runtime) });
        compile_step.dependOn(&b.addInstallArtifact(lib, .{ .dest_dir = .{ .override = .{ .custom = "host-checks" } } }).step);
    }
    const linux = b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = .linux, .abi = .gnu });
    const dit = ditTool(b, linux, .debug, @import("cuda.zig").runtime(b, linux, .debug, &.{}), b.addWriteFiles().add("h3-compile-only.fatbin", ""));
    b.step("compile-h3-dit-cuda", "Cross-compile tf-h3-dit-cuda for Linux without NVCC or running it").dependOn(&b.addInstallArtifact(dit, .{ .dest_dir = .{ .override = .{ .custom = "host-checks" } } }).step);
}

/// tf-h3-dit-cuda (zig/tests/h3_dit_cuda.zig): the denoising loop around the library's blocks, over `image`.
fn ditTool(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, image: std.Build.LazyPath) *std.Build.Step.Compile {
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/families/h3/cuda_loop.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = coreModule(b, target) } } });
    m.addAnonymousImport("fatbin_h3", .{ .root_source_file = image });
    return b.addExecutable(.{ .name = "tf-h3-dit-cuda", .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/h3_dit_cuda.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "h3_cuda_loop", .module = m }} }) });
}

fn module(b: *std.Build, target: std.Build.ResolvedTarget, cuda: *std.Build.Module) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/families/h3/cuda_lib.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = coreModule(b, target) } } });
    m.addAnonymousImport("fatbin_h3", .{ .root_source_file = b.addWriteFiles().add("h3-compile-only.fatbin", "") });
    m.addCSourceFile(.{ .file = b.path("zig/tests/cuda/h3_abi_test.c"), .flags = &.{"-std=c11"} });
    return m;
}

/// `zig build tf-h3 -Dnvcc=...`: libtf_h3.so, MiniMax H3's blocks for a host pipeline, with its own kernel image.
pub fn library(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, h3_image: ?std.Build.LazyPath) void {
    const step = b.step("tf-h3", "libtf_h3.so: MiniMax H3 / FastH3's transformer blocks on CUDA in bf16");
    const image = h3_image orelse {
        step.dependOn(&b.addFail("tf-h3 needs -Dnvcc").step);
        return;
    };
    const cuda = @import("cuda.zig").runtime(b, target, optimize, &.{});
    const lib = b.addLibrary(.{ .name = "tf_h3", .linkage = .dynamic, .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/families/h3/cuda_lib.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = coreModule(b, target) } },
    }) });
    lib.root_module.addAnonymousImport("fatbin_h3", .{ .root_source_file = image });
    step.dependOn(&b.addInstallArtifact(lib, .{}).step);
    b.step("tf-h3-dit-cuda", "tf-h3-dit's denoising loop over the H3 CUDA blocks: a case file's steps to float32 rows").dependOn(&b.addInstallArtifact(ditTool(b, target, optimize, cuda, image), .{}).step);
}

/// The core module for the CUDA side's checkpoint (h3/checkpoint.zig).
pub fn coreModule(b: *std.Build, target: std.Build.ResolvedTarget) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .link_libc = true });
}

/// H3's clip and picture tools share the maintained Metal family and core checkpoint reader.
pub fn metalTools(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, sources: *std.Build.Module) void {
    const kernels = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/h3/kernels.zig") });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const model = b.createModule(.{ .root_source_file = b.path("zig/src/families/h3/h3.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "core", .module = core }, .{ .name = "h3_kernels", .module = kernels }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "gpu_turn", .module = b.createModule(.{ .root_source_file = b.path("zig/src/server/gpu_turn.zig"), .target = target, .optimize = optimize }) } } });
    for ([_]struct { name: []const u8, file: []const u8, about: []const u8 }{
        .{ .name = "tf-h3-dit", .file = "h3_dit.zig", .about = "FastH3's Metal transformer against a case file: velocities, every step, timings" },
        .{ .name = "tf-h3-image", .file = "h3_image.zig", .about = "MiniMax-H3-Image's Metal transformer on a picture case: six distilled steps, teacher-forced and gated" },
    }) |tool| {
        const exe = b.addExecutable(.{ .name = tool.name, .root_module = b.createModule(.{ .root_source_file = b.path(b.fmt("zig/tests/{s}", .{tool.file})), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "h3", .module = model }, .{ .name = "core", .module = core } } }) });
        b.step(tool.name, tool.about).dependOn(&b.addInstallArtifact(exe, .{}).step);
    }
}
