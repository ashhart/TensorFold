//! The actual MOSS-Image case driver on an inert backend, with no shader producers or device libraries.
const std = @import("std");
pub fn steps(b: *std.Build, all: *std.Build.Step) void {
    const st = b.createModule(.{ .root_source_file = b.path("zig/src/core/safetensors.zig"), .target = b.graph.host });
    st.addImport("sys", b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys.zig"), .target = b.graph.host, .link_libc = true }));
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/moss_image_run_host.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "safetensors", .module = st }} });
    const exe = b.addExecutable(.{ .name = "moss-teacher-host", .root_module = root });
    const opts = b.addOptions();
    opts.addOptionPath("probe", exe.getEmittedBin());
    const tests = b.createModule(.{ .root_source_file = b.path("zig/tests/moss_image_teacher_host_test.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "case_fixture", .module = b.createModule(.{ .root_source_file = b.path("zig/src/core/checkpoint_fixture.zig"), .target = b.graph.host }) }} });
    tests.addOptions("teacher_host_options", opts);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = tests }));
    const step = b.step("test-moss-teacher-host", "MOSS per-step teacher failure and inconclusive results on synthetic data");
    const unit = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/moss_image_teacher.zig"), .target = b.graph.host }) }));
    step.dependOn(&unit.step);
    all.dependOn(&unit.step);
    step.dependOn(&run.step);
    all.dependOn(&run.step);
    generateSteps(b, all);
    compileCuda(b);
    bindings(b, all);
    scheduleTests(b, all);
}

/// The generate driver on an inert backend: seeded latents, schedule, both branches, the two refusals, the seam.
fn generateSteps(b: *std.Build, all: *std.Build.Step) void {
    const st = b.createModule(.{ .root_source_file = b.path("zig/src/core/safetensors.zig"), .target = b.graph.host });
    const family = "zig/src/families/moss_image/";
    const diffusion = "zig/src/core/diffusion/";
    const files = b.addWriteFiles();
    for ([_][]const u8{ "config.zig", "schedule.zig", "schedule_torch.json", "generate.zig" }) |name| _ = files.addCopyFile(b.path(b.fmt("{s}{s}", .{ family, name })), name);
    _ = files.addCopyFile(b.path(b.fmt("{s}noise.zig", .{diffusion})), "noise.zig");
    _ = files.addCopyFile(b.path(b.fmt("{s}noise_torch.json", .{diffusion})), "noise_torch.json");
    const seam = files.add("moss_generate_tensorfold.zig", "pub const moss_image = .{ .config = @import(\"config.zig\"), .noise = @import(\"noise.zig\"), .schedule = @import(\"schedule.zig\"), .generate = @import(\"generate.zig\") };\n");
    const tensorfold = b.createModule(.{ .root_source_file = seam, .target = b.graph.host });
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/moss_image_generate_host.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "tensorfold", .module = tensorfold }, .{ .name = "safetensors", .module = st } } });
    const checks = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    const step = b.step("test-moss-generate-host", "MOSS generate driver on an inert backend: seed, both branches' skips, step indexing, the two refusals");
    step.dependOn(&checks.step);
    all.dependOn(&checks.step);
}

/// Type-check and link the real CUDA CLI with absent images, without loading a driver or running a model.
fn compileCuda(b: *std.Build) void {
    const cuda = @import("cuda_runtime.zig").runtime(b, b.graph.host, .Debug, &.{});
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = b.graph.host, .link_libc = true });
    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = b.graph.host, .link_libc = true });
    const moss = b.createModule(.{ .root_source_file = b.path("zig/src/families/moss_image/cuda.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core } } });
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/moss_image_cuda.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core }, .{ .name = "tokenizer", .module = tokenizer }, .{ .name = "moss_image", .module = moss } } });
    const exe = b.addExecutable(.{ .name = "moss-teacher-cuda-compile", .root_module = root });
    b.step("compile-moss-teacher-cuda", "Compile the MOSS CUDA teacher CLI without kernel images or execution").dependOn(&exe.step);
    const seam = b.createModule(.{ .root_source_file = b.path("zig/tests/moss_image_generate_seam.zig"), .target = b.graph.host, .imports = &.{.{ .name = "moss_image", .module = moss }} });
    const gen = b.createModule(.{ .root_source_file = b.path("zig/tests/moss_image_generate_cuda.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core }, .{ .name = "tokenizer", .module = tokenizer }, .{ .name = "moss_image", .module = moss }, .{ .name = "tensorfold", .module = seam } } });
    const gen_exe = b.addExecutable(.{ .name = "moss-generate-cuda-compile", .root_module = gen });
    b.step("compile-moss-generate-cuda", "Compile the MOSS CUDA generate CLI without kernel images or execution").dependOn(&gen_exe.step);
}

/// Compile the real Metal CLI on the host graph's empty test-only packed image, without shader producers.
pub fn compileMetal(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module) void {
    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = b.graph.host, .link_libc = true });
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/moss_image.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "tokenizer", .module = tokenizer } } });
    const exe = b.addExecutable(.{ .name = "moss-teacher-metal-compile", .root_module = root });
    const gen = b.createModule(.{ .root_source_file = b.path("zig/tests/moss_image_generate.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "tokenizer", .module = tokenizer } } });
    const gen_exe = b.addExecutable(.{ .name = "moss-generate-metal-compile", .root_module = gen });
    const step = b.step("compile-moss-teacher-metal", "Compile the MOSS Metal teacher and generate CLIs without shader compilation or execution");
    step.dependOn(&exe.step);
    step.dependOn(&gen_exe.step);
    const rotary = b.addRunArtifact(b.addTest(.{ .root_module = engine, .filters = &.{"moss image rotary:"} }));
    b.step("test-moss-image-rotary-host", "MOSS-Image encoder RoPE words and bf16 tables against the fp32-pow form, no device").dependOn(&rotary.step);
    const lora_host = b.addRunArtifact(b.addTest(.{ .root_module = engine, .filters = &.{"metal_lora host checks:"} }));
    b.step("test-moss-image-lora-host", "MOSS-Image Metal runtime LoRA names, key splitting, bf16 pieces and refusals, no device").dependOn(&lora_host.step);
}

/// Both transformer bindings (CUDA host, Metal aarch64-macos) compiled against transformer.zig and weight_names.zig.
fn bindings(b: *std.Build, all: *std.Build.Step) void {
    const step = b.step("check-moss-image-bindings", "Compile MOSS-Image transformer schedules over every backend's binding");
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = b.graph.host, .link_libc = true });
    const cuda = @import("cuda_runtime.zig").runtime(b, b.graph.host, .Debug, &.{});
    const cuda_moss = b.createModule(.{
        .root_source_file = b.path("zig/src/families/moss_image/cuda.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core } },
    });
    const mac = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos });
    const mac_metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = mac });
    const stub = b.addWriteFiles().add("moss_bindings_sources.zig", "pub const nax: []const u8 = \"\";\npub const core_qwen_vision: []const u8 = \"\";\npub const moss_image: []const u8 = \"\";\npub const moss_image_decoder: []const u8 = \"\";\n");
    const mac_moss = b.createModule(.{
        .root_source_file = b.path("zig/src/moss_image_metal.zig"),
        .target = mac,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = mac_metal },
            .{ .name = "kernel_sources", .module = b.createModule(.{ .root_source_file = stub, .target = mac }) },
        },
    });
    mac_moss.addImport("core", mac_moss);
    for ([_]struct { []const u8, *std.Build.Module }{ .{ "cuda", cuda_moss }, .{ "metal", mac_moss } }) |entry| {
        const root = b.createModule(.{
            .root_source_file = b.path("zig/tests/moss_image_bindings.zig"),
            .target = entry[1].resolved_target,
            .optimize = .debug,
            .link_libc = true,
            .imports = &.{.{ .name = "moss_image", .module = entry[1] }},
        });
        step.dependOn(&b.addObject(.{ .name = b.fmt("moss_image_{s}", .{entry[0]}), .root_module = root }).step);
    }
    all.dependOn(step);
}

fn scheduleTests(b: *std.Build, all: *std.Build.Step) void {
    const step = b.step("test-moss-image-host", "MOSS-Image shared transformer schedule and weight-names host tests");
    inline for (.{ "weight_names_test.zig", "transformer_test.zig" }) |file| {
        const mod = b.createModule(.{
            .root_source_file = b.path(b.fmt("zig/src/families/moss_image/{s}", .{file})),
            .target = b.graph.host,
            .optimize = .debug,
            .link_libc = true,
        });
        const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
        step.dependOn(&run.step);
        all.dependOn(&run.step);
    }
}
