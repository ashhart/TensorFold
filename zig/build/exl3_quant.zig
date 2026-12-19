//! Build targets for the native Metal EXL3 quantizer: host tests, GPU tests, C-ABI dylib, and engine module.
const std = @import("std");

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

/// Builds the optional standalone CUDA fatbin (when nvcc is set) and registers EXL3 quantizer targets.
pub fn cudaSetup(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    nvcc: ?[]const u8,
    version: ?std.Build.LazyPath,
    sms: []const u8,
) void {
    const catalog = @import("cuda_kernels.zig");
    const image = if (nvcc) |tool| @import("cuda_fatbin.zig").fatbin(b, tool, version orelse blk: {
        const run = b.addSystemCommand(&.{ tool, "--version" });
        run.has_side_effects = true;
        break :blk run.captureStdOut(.{});
    }, catalog.standalone[3], sms) else null;
    const exl3_cuda = @import("cuda_runtime.zig").runtime(b, target, optimize, &.{});
    cudaTargets(b, target, optimize, exl3_cuda, image);
}

/// Registers CUDA EXL3 quantizer library (`exl3-quant-lib`), GPU tests (`test-exl3-quant-gpu`), and compile check.
pub fn cudaTargets(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    cuda: *std.Build.Module,
    image: ?std.Build.LazyPath,
) void {
    const exl3_core = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_core_exports.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const exl3_fmt = exl3FormatShim(b, target, optimize, exl3_core);
    const dummy = b.addWriteFiles().add("exl3-quant-compile-only.fatbin", "");

    const compile_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_quant/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "exl3_format", .module = exl3_fmt },
        },
    });
    compile_mod.addAnonymousImport("fatbin_exl3_quant", .{ .root_source_file = dummy });
    const compile_lib = b.addLibrary(.{ .name = "tf_exl3_quant_compile_only", .linkage = .dynamic, .root_module = compile_mod });
    b.step("compile-exl3-quant-cuda", "Compile libtf_exl3_quant for CUDA without nvcc or GPU execution")
        .dependOn(&b.addInstallArtifact(compile_lib, .{ .dest_dir = .{ .override = .{ .custom = "host-checks" } } }).step);

    const lib_step = b.step("exl3-quant-lib", "Build libtf_exl3_quant.so CUDA EXL3 quantizer shared library (needs -Dnvcc)");
    const fatbin = image orelse {
        lib_step.dependOn(&b.addFail("exl3-quant-lib on CUDA needs -Dnvcc").step);
        return;
    };

    const lib_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_quant/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "exl3_format", .module = exl3_fmt },
        },
    });
    lib_mod.addAnonymousImport("fatbin_exl3_quant", .{ .root_source_file = fatbin });
    const lib = b.addLibrary(.{ .name = "tf_exl3_quant", .linkage = .dynamic, .root_module = lib_mod });
    lib_step.dependOn(&b.addInstallArtifact(lib, .{}).step);

    const gpu_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_quant/cuda_gpu_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "exl3_format", .module = exl3_fmt },
        },
    });
    gpu_mod.addAnonymousImport("fatbin_exl3_quant", .{ .root_source_file = fatbin });
    const gpu_run = b.addRunArtifact(b.addTest(.{ .root_module = gpu_mod }));
    gpu_run.setCwd(b.path("."));
    b.step("test-exl3-quant-gpu", "EXL3 CUDA quantizer GPU tests (FWHT, Viterbi, LDLQ, cuBLAS X^T X, C-ABI)")
        .dependOn(&gpu_run.step);
}
