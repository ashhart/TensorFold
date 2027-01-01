//! Build targets for the native EXL3 quantizer (Metal & CUDA): host tests, GPU tests, C-ABI lib, engine module.
const std = @import("std");
const cuda_catalog = @import("cuda_kernels.zig");
const cuda_fatbin = @import("cuda_fatbin.zig");

/// Builds a tiny shim module exporting exl3_format symbols from an existing `core` module.
pub fn exl3FormatShim(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    core: *std.Build.Module,
) *std.Build.Module {
    const wf = b.addWriteFiles();
    const src = wf.add("exl3_format_shim.zig",
        \\const f = @import("core").exl3_format;
        \\pub const Codebook = f.Codebook;
        \\pub const Width = f.Width;
        \\pub const Placement = f.Placement;
        \\pub const hadamard_dim = f.hadamard_dim;
        \\pub const Inst3Mul = f.Inst3Mul;
        \\pub const Inst3Add = f.Inst3Add;
        \\pub const McgMul = f.McgMul;
        \\pub const Mul1Mul = f.Mul1Mul;
        \\pub const codebookValue = f.codebookValue;
        \\pub const streamEnds = f.streamEnds;
        \\pub const tileStates = f.tileStates;
        \\pub const tilePlacement = f.tilePlacement;
        \\pub const unpack = f.unpack;
        \\pub const unpackSigns = f.unpackSigns;
        \\pub const rotate = f.rotate;
        \\pub const dequantize = f.dequantize;
        \\
    );
    return b.createModule(.{
        .root_source_file = src,
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "core", .module = core }},
    });
}

fn quantSourcesModule(b: *std.Build) *std.Build.Module {
    const eq = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/exl3_quant/sources.zig") });
    const wf = b.addWriteFiles();
    const src = wf.add("exl3_quant_ks.zig", "pub const exl3_quant = @import(\"exl3_quant_sources\");\n");
    return b.createModule(.{
        .root_source_file = src,
        .imports = &.{.{ .name = "exl3_quant_sources", .module = eq }},
    });
}

/// Registers host-only EXL3 quantizer tests on all operating systems and attaches them to `host_tests`.
pub fn hostTargets(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    host_tests: *std.Build.Step,
) void {
    const exl3_core = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_core_exports.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const exl3_fmt = exl3FormatShim(b, target, optimize, exl3_core);
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_quant/host_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "core", .module = exl3_core },
            .{ .name = "exl3_format", .module = exl3_fmt },
        },
    });
    if (target.result.os.tag == .macos) mod.linkFramework("Accelerate", .{});
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    run.setCwd(b.path("."));
    const step = b.step("test-exl3-quant", "EXL3 quantizer host tests (params, pack, scales, hessian, safetensors)");
    step.dependOn(&run.step);
    host_tests.dependOn(step);
}

/// Registers macOS-only GPU tests (`test-exl3-quant-gpu`) and C-ABI shared library (`exl3-quant-lib`).
pub fn metalTargets(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    metal: *std.Build.Module,
    exl3_core: *std.Build.Module,
    projection: *std.Build.Module,
) void {
    const exl3_fmt = exl3FormatShim(b, target, optimize, exl3_core);
    const quant_ks = quantSourcesModule(b);

    const gpu_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_quant/gpu_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "kernel_sources", .module = quant_ks },
            .{ .name = "exl3_format", .module = exl3_fmt },
            .{ .name = "exl3_projection", .module = projection },
        },
    });
    if (target.result.os.tag == .macos) gpu_mod.linkFramework("Accelerate", .{});
    const gpu_run = b.addRunArtifact(b.addTest(.{ .root_module = gpu_mod }));
    gpu_run.setCwd(b.path("."));
    b.step("test-exl3-quant-gpu", "EXL3 Metal quantizer GPU tests (FWHT, Viterbi, LDLQ, projection, C-ABI)")
        .dependOn(&gpu_run.step);

    const lib_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_quant/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "kernel_sources", .module = quant_ks },
            .{ .name = "exl3_format", .module = exl3_fmt },
        },
    });
    if (target.result.os.tag == .macos) lib_mod.linkFramework("Accelerate", .{});
    const lib = b.addLibrary(.{
        .name = "tf_exl3_quant",
        .linkage = .dynamic,
        .root_module = lib_mod,
    });
    const install_lib = b.addInstallArtifact(lib, .{});
    b.step("exl3-quant-lib", "Build libtf_exl3_quant dynamic library for Python/C EXL3 quantization")
        .dependOn(&install_lib.step);
}

/// Builds the Metal EXL3 quantizer module imported by `zig/src/tensorfold.zig` for `tensorfold exl3 quant`.
pub fn engineModule(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    metal: *std.Build.Module,
    sources: *std.Build.Module,
    engine: *std.Build.Module,
) *std.Build.Module {
    const exl3_fmt = exl3FormatShim(b, target, optimize, engine);
    return b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_quant/metal_engine.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "kernel_sources", .module = sources },
            .{ .name = "exl3_format", .module = exl3_fmt },
        },
    });
}

fn attachQuantFatbins(mod: *std.Build.Module, ops: std.Build.LazyPath, vit: std.Build.LazyPath, beam: std.Build.LazyPath) void {
    mod.addAnonymousImport("fatbin_exl3_quant_ops", .{ .root_source_file = ops });
    mod.addAnonymousImport("fatbin_exl3_quant_viterbi", .{ .root_source_file = vit });
    mod.addAnonymousImport("fatbin_exl3_quant_beam", .{ .root_source_file = beam });
}

/// Registers CUDA EXL3 quantizer C-ABI shared library (`exl3-quant-lib`) and live GPU test (`exl3-quant-cuda-test`).
pub fn cudaTargets(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    nvcc: ?[]const u8,
    version: ?std.Build.LazyPath,
    sms: []const u8,
) void {
    const lib_step = b.step("exl3-quant-lib", "Build libtf_exl3_quant dynamic library for Python/C EXL3 quantization (CUDA)");
    const test_step = b.step("exl3-quant-cuda-test", "Run native CUDA EXL3 quantizer GPU tests (requires -Dnvcc and NVIDIA GPU)");
    const bin_step = b.step("build-exl3-quant-cuda-test", "Install tf-exl3-quant-cuda-test binary (for compute-sanitizer)");
    const tool = nvcc orelse {
        lib_step.dependOn(&b.addFail("exl3-quant-lib on CUDA needs -Dnvcc").step);
        test_step.dependOn(&b.addFail("exl3-quant-cuda-test needs -Dnvcc").step);
        bin_step.dependOn(&b.addFail("build-exl3-quant-cuda-test needs -Dnvcc").step);
        return;
    };
    const ver = version orelse blk: {
        const run = b.addSystemCommand(&.{ tool, "--version" });
        run.has_side_effects = true;
        break :blk run.captureStdOut(.{});
    };
    const ops_fb = cuda_fatbin.fatbin(b, tool, ver, cuda_catalog.standalone[3], sms);
    const vit_fb = cuda_fatbin.fatbin(b, tool, ver, cuda_catalog.standalone[4], sms);
    const beam_fb = cuda_fatbin.fatbin(b, tool, ver, cuda_catalog.standalone[5], sms);
    const cuda_rt = @import("cuda_runtime.zig").runtime(b, target, optimize, &.{});

    const exl3_core = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_core_exports.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const exl3_fmt = exl3FormatShim(b, target, optimize, exl3_core);

    const lib_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_quant/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda_rt },
            .{ .name = "exl3_format", .module = exl3_fmt },
        },
    });
    attachQuantFatbins(lib_mod, ops_fb, vit_fb, beam_fb);
    const lib = b.addLibrary(.{ .name = "tf_exl3_quant", .linkage = .dynamic, .root_module = lib_mod });
    lib_step.dependOn(&b.addInstallArtifact(lib, .{}).step);

    const gpu_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_quant/cuda_gpu_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda_rt },
            .{ .name = "exl3_format", .module = exl3_fmt },
        },
    });
    attachQuantFatbins(gpu_mod, ops_fb, vit_fb, beam_fb);
    const gpu_test = b.addTest(.{ .name = "tf-exl3-quant-cuda-test", .root_module = gpu_mod });
    const gpu_run = b.addRunArtifact(gpu_test);
    gpu_run.setCwd(b.path("."));
    test_step.dependOn(&gpu_run.step);
    bin_step.dependOn(&b.addInstallArtifact(gpu_test, .{}).step);
}

/// Cross-compiles the CUDA EXL3 quantizer on any host using a Linux/GNU CUDA runtime module.
pub fn cudaHostCompileDefault(b: *std.Build) void {
    const cuda_target = b.resolveTargetQuery(.{ .cpu_arch = b.graph.host.result.cpu.arch, .os_tag = .linux, .abi = .gnu });
    const check_cuda = @import("cuda_runtime.zig").runtime(b, cuda_target, .debug, &.{});
    cudaHostCompile(b, cuda_target, check_cuda);
}

/// Cross-compiles the CUDA EXL3 quantizer C-ABI library and GPU tests on any host without NVCC or GPU execution.
pub fn cudaHostCompile(
    b: *std.Build,
    cuda_target: std.Build.ResolvedTarget,
    check_cuda: *std.Build.Module,
) void {
    const wf = b.addWriteFiles();
    const ops_stub = wf.add("exl3_quant_ops_stub.fatbin", "");
    const vit_stub = wf.add("exl3_quant_viterbi_stub.fatbin", "");
    const beam_stub = wf.add("exl3_quant_beam_stub.fatbin", "");
    const exl3_core = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_core_exports.zig"),
        .target = cuda_target,
        .optimize = .debug,
        .link_libc = true,
    });
    const exl3_fmt = exl3FormatShim(b, cuda_target, .debug, exl3_core);
    const lib_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_quant/c_api.zig"),
        .target = cuda_target,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = check_cuda },
            .{ .name = "exl3_format", .module = exl3_fmt },
        },
    });
    attachQuantFatbins(lib_mod, ops_stub, vit_stub, beam_stub);
    const lib = b.addLibrary(.{ .name = "tf_exl3_quant_cuda_compile_only", .linkage = .dynamic, .root_module = lib_mod });

    const test_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_quant/cuda_gpu_test.zig"),
        .target = cuda_target,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = check_cuda },
            .{ .name = "exl3_format", .module = exl3_fmt },
        },
    });
    attachQuantFatbins(test_mod, ops_stub, vit_stub, beam_stub);
    const gpu_test = b.addTest(.{ .name = "tf-exl3-quant-cuda-compile-only", .root_module = test_mod });

    const step = b.step("compile-exl3-quant-cuda", "Cross-compile CUDA EXL3 quantizer library and tests without NVCC");
    step.dependOn(&lib.step);
    step.dependOn(&gpu_test.step);

    const host_cuda = @import("cuda_runtime.zig").runtime(b, b.graph.host, .debug, &.{});
    const host_core = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_core_exports.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
    });
    const dispatch_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_quant/cuda_dispatch.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = host_cuda },
            .{ .name = "exl3_format", .module = exl3FormatShim(b, b.graph.host, .debug, host_core) },
        },
    });
    attachQuantFatbins(dispatch_mod, ops_stub, vit_stub, beam_stub);
    const dispatch_run = b.addRunArtifact(b.addTest(.{ .root_module = dispatch_mod }));
    b.step("test-exl3-quant-cuda-host", "Host mock-driver tests for CUDA EXL3 quantizer dispatch (no GPU)").dependOn(&dispatch_run.step);
}
