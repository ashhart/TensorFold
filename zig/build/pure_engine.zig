//! Pure-engine build mode: builds engine servers, CLI and release archives without `zig/tests/`.
const std = @import("std");
const cuda_build = @import("cuda.zig");
const cuda_engines = @import("cuda_engines.zig");
const dist_build = @import("dist.zig");
const grammar_build = @import("grammar.zig");
const hip_build = @import("hip.zig");
const metal_build = @import("metal_targets.zig");
const metal_lists = @import("metal_source_lists.zig");
const metal_server = @import("metal_server.zig");
const server_build = @import("server.zig");
const vulkan_build = @import("vulkan.zig");

var active: ?bool = null;

/// True when `-Dpure-engine=true` is passed or `zig/tests` is absent on disk.
pub fn requested(b: *std.Build) bool {
    const explicit = b.option(bool, "pure-engine", "Build engine targets without zig/tests/ (auto-enabled when zig/tests/ is absent)");
    const result = if (explicit) |v| v else !hasTests(b);
    active = result;
    return result;
}

/// True when the active build graph should exclude `zig/tests/` references, including `-Dgpu=...` builds.
pub fn isPure(b: *std.Build) bool {
    if (active) |v| return v;
    return !hasTests(b);
}

fn hasTests(b: *std.Build) bool {
    std.Io.Dir.cwd().access(b.graph.io, "zig/tests", .{}) catch return false;
    return true;
}

/// Registers only engine, CLI, kernel, and release steps with zero references to `zig/tests/`.
pub fn build(b: *std.Build) void {
    const selected_optimize = b.option(std.builtin.OptimizeMode, "optimize", "debug, safe, fast or small (default fast)");
    const optimize = selected_optimize orelse .fast;
    const target = b.standardTargetOptions(.{});
    const release_version = b.option([]const u8, "version", "Release version, exactly MAJOR.MINOR.PATCH");
    if (release_version) |v| if (!dist_build.validVersion(v)) @panic("-Dversion must be exactly MAJOR.MINOR.PATCH");

    const build_options = b.addOptions();
    const myelin_opt = @import("myelin_opt.zig").Config.init(b);
    const manifest = @import("../../build.zig.zon");
    build_options.addOption([]const u8, "version", release_version orelse manifest.version);
    build_options.addOption(bool, "is_release", release_version != null);
    build_options.addOption(bool, "myelin", myelin_opt.enabled);
    build_options.addOption(u64, "mem_governor_budget", @import("mem_governor_host.zig").configuredBudget(b));
    const slide_test_hooks = b.option(bool, "slide-test-hooks", "Living Weights test hooks, such as TF_SLIDE_FORGET_FAIL (never in a release)") orelse false;
    if (slide_test_hooks and release_version != null) @panic("-Dslide-test-hooks is for test builds: a -Dversion release never carries it");
    build_options.addOption(bool, "slide_test_hooks", slide_test_hooks);

    const ids_files = b.addWriteFiles();
    _ = ids_files.addCopyFile(b.path("zig/src/families/nemotron/draft_ids.txt"), "draft_ids.txt");
    const draft_ids = b.createModule(.{ .root_source_file = ids_files.add("draft_ids.zig", "pub const text = @embedFile(\"draft_ids.txt\");\n") });

    const cuda_options = @import("options.zig").cuda(b);
    _ = @import("options.zig").tp(b);
    const metal_lib = b.option([]const u8, "metal-lib", "Library (.a or .so) exporting the ObjC/Metal C ABI for Linux arm64 Metal builds");
    const metal_std_opt = b.option([]const u8, "metal-std", "Metal language version override (dev: host default; dist: Metal 4 tier)");
    const with_hip = b.option(bool, "hip", "Enable the opt-in HIP backend and its host/device targets") orelse false;
    const hip_options = hip_build.options(b);
    const with_vulkan = b.option(bool, "vulkan", "Enable the opt-in Vulkan backend and its host/device targets") orelse false;
    _ = vulkan_build.options(b);
    const xgrammar = grammar_build.option(b);

    switch (target.result.os.tag) {
        .macos => metalTargets(b, target, optimize, draft_ids, build_options, null, metal_std_opt),
        .linux => if (metal_lib != null)
            metalTargets(b, target, optimize, draft_ids, build_options, metal_lib, metal_std_opt)
        else
            cudaTargets(b, target, optimize, draft_ids, build_options, cuda_options),
        .windows => cudaTargets(b, target, optimize, draft_ids, build_options, cuda_options),
        else => {},
    }

    cpuTarget(b, target, optimize, build_options, cuda_options.strip);
    _ = @import("product.zig").windowsCompile(b);

    const voice_tool = b.createModule(.{ .root_source_file = b.path("zig/src/server/drama_voice_tool.zig"), .target = target, .optimize = optimize });
    _ = server_build.addTo(b, voice_tool, target, optimize);
    const voice_exe = b.addExecutable(.{ .name = "drama3-voice", .root_module = voice_tool });
    b.step("drama3-voice", "Attested Drama voice files from reference WAVs, coded by drama3-generate --encode").dependOn(&b.addInstallArtifact(voice_exe, .{}).step);

    if (with_hip) hipTarget(b, target, optimize, build_options, hip_options);
    if (with_vulkan) b.step("vulkan", "Vulkan pure-engine target").dependOn(&b.addFail("Use -Dgpu=<arch> or standalone vulkan_tf for pure-engine Vulkan builds").step);

    dist_build.targets(b, draft_ids, build_options, release_version, xgrammar, metal_std_opt);
    @import("standalone_dist.zig").targets(b, release_version);
    const lanes_cpu = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    grammar_build.steps(b, target, xgrammar, lanes_cpu);

    b.step("test", "Unit tests (unavailable in pure-engine mode without zig/tests/)").dependOn(&b.addFail("Pure-engine build (-Dpure-engine=true or zig/tests/ absent): test suites are excluded; clone the full repository with tests to run zig build test").step);

    @import("mem_governor_host.zig").wire(b);
    @import("sys.zig").wire(b);
    @import("checkpoint_config.zig").wire(b);
    @import("save_guard.zig").wire(b);
    @import("bf16_round.zig").wire(b, null);
    @import("kv_compress_lossless_host.zig").wire(b);
    @import("tfq3_format.zig").wire(b, null);
    @import("qwen35_layers.zig").wire(b, null);
    @import("profile.zig").walk(b);
    myelin_opt.wire(b);
    @import("env_graph.zig").write(b);
}

fn cudaTargets(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    draft_ids: *std.Build.Module,
    build_options: *std.Build.Step.Options,
    opts: @import("options.zig").Cuda,
) void {
    const catalog = @import("cuda_kernels.zig");
    const nvcc = opts.nvcc;
    const prebuilt = opts.fatbins;
    const sms = opts.sms;
    const strip = opts.strip;
    const version: ?std.Build.LazyPath = if (prebuilt == null and nvcc != null) blk: {
        const run = b.addSystemCommand(&.{ nvcc.?, "--version" });
        run.has_side_effects = true;
        break :blk run.captureStdOut(.{});
    } else null;
    const compiler_check: ?*std.Build.Step = if (version) |v| @import("cuda_compiler.zig").checkStep(b, v, sms, opts.native_fp_decode) else null;
    var images: [catalog.kernels.len]?std.Build.LazyPath = @splat(null);
    const fatbin_step = b.step("fatbins", "Build and install the CUDA kernel fatbins alone");
    for (catalog.kernels, &images) |k, *image| {
        if (prebuilt) |dir| {
            image.* = b.graph.cwdRelativePath(b.pathJoin(&.{ dir, b.fmt("{s}.fatbin", .{k.name}) }));
        } else if (nvcc) |tool| {
            image.* = @import("cuda_fatbin.zig").fatbinGuarded(b, tool, version.?, catalog.nativeFp(b.allocator, k, opts.native_fp_decode), sms, compiler_check);
        }
        if (image.*) |file| fatbin_step.dependOn(&b.addInstallFile(file, b.fmt("fatbin/{s}.fatbin", .{k.name})).step);
    }
    @import("muse_glimmer_cuda.zig").configure(b, nvcc, version, prebuilt, sms, compiler_check, fatbin_step);
    const cuda = @import("cuda_runtime.zig").runtimeWithTargets(b, target, optimize, if (nvcc != null or prebuilt != null) &images else &.{}, null, if (nvcc != null and prebuilt == null) sms else "");
    const mods = cuda_build.family(b, target, optimize, cuda, draft_ids);
    const native = cuda_engines.engines(b, target, optimize, cuda, mods.core, mods.lanes, mods.nemotron, mods.heat, mods.qwen35, mods.qwen_vision);
    const cli = b.createModule(.{ .root_source_file = b.path("zig/src/cli/cuda_main.zig"), .target = target, .optimize = optimize, .link_libc = true, .strip = strip });
    for ([_]struct { []const u8, *std.Build.Module }{
        .{ "cuda", cuda },
        .{ "core", mods.core },
        .{ "lanes", mods.lanes },
        .{ "nemotron", mods.nemotron },
        .{ "dory", native.engines.import_table.get("dory").? },
        .{ "cluster", @import("cluster_cuda.zig").module(b, target, optimize, mods.lanes, mods.core, native.canon, native.verbs, native.fabric) },
        .{ "ricursive_cuda", native.engines.import_table.get("ricursive_cuda").? },
        .{ "native_engines", native.engines },
    }) |m| cli.addImport(m[0], m[1]);
    cli.addOptions("build_options", build_options);
    const checkpoint_cli = cuda_build.checkpointCli(b, target, optimize, strip, native.engines, mods.core);
    cli.addImport("checkpoint_cli", checkpoint_cli);
    cli.addImport("server_start", server_build.startModule(b, target, optimize, checkpoint_cli, native.api, mods.core, server_build.json(b, target, optimize)));
    const cli_exe = b.addExecutable(.{ .name = "tensorfold", .root_module = cli });
    b.installArtifact(cli_exe);
    b.step("compile-cuda-cli", "Compile the CUDA tensorfold CLI without executing a GPU").dependOn(&cli_exe.step);

    _ = cuda_build.nativeServer(b, target, optimize, cuda, mods.core, mods.lanes, mods.nemotron, mods.heat, mods.qwen35, mods.qwen_vision, mods.tokenizer, mods.living, build_options, true, strip);
    if (prebuilt == null and (nvcc == null or !catalog.anyImage(&catalog.kernels, sms))) {
        b.top_level_steps.get("native").?.step.dependOn(&b.addFail(if (nvcc == null)
            "zig build native embeds no CUDA kernels: pass -Dnvcc=PATH (optionally -Dsm=LIST for the card; default 121) or -Dfatbins=DIR with prebuilt images"
        else
            b.fmt("zig build native embeds no CUDA kernels: -Dsm={s} is below every kernel's min_sm", .{sms})).step);
    }
}

fn metalTargets(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    draft_ids: *std.Build.Module,
    build_options: *std.Build.Step.Options,
    metal_lib: ?[]const u8,
    metal_std_override: ?[]const u8,
) void {
    const metal_std_mod = @import("metal_std.zig");
    const metal_std = metal_std_override orelse metal_build.mlxMetalStd(b);
    const shaders = metal_build.hasMetalCompiler(b);
    const no_shaders = b.addWriteFiles().add("no-shaders.metallib", "");
    const no_compiler: ?*std.Build.Step = if (shaders) null else &b.addFail("this program embeds compiled Metal shaders: install Xcode").step;
    const mlx_flags = metal_build.mlxFlags(b, metal_std);
    const lib = metal_build.metallib(b, "tensorfold", &metal_lists.kernels, mlx_flags);
    const lib_install = b.addInstallFile(lib, "lib/tensorfold.metallib");
    b.step("metallib", "Compile zig/kernels/metal into tensorfold.metallib").dependOn(&lib_install.step);
    b.getInstallStep().dependOn(&lib_install.step);

    const mods = metal_build.metalEngineModules(b, target, optimize, draft_ids);
    if (metal_lib) |lib_path| {
        mods.metal.addObjectFile(.{ .cwd_relative = lib_path });
        mods.metal.link_libcpp = true;
    }
    const attached = metal_build.attachNativeEngines(b, target, optimize, mods, metal_std_mod.Plan.single(metal_std_mod.specFor(metal_std)), shaders, no_shaders, null, no_compiler);
    attached.engines.addOptions("build_options", build_options);

    const exe = metal_server.nativeServer(b, target, optimize, mods.metal, mods.engine, mods.living, attached.api, attached.engines, build_options, null, no_compiler);
    exe.root_module.strip = null;
    const install = b.addInstallArtifact(exe, .{ .dest_dir = .{ .override = .{ .custom = "native/bin" } } });
    const native = b.step("native", "tensorfold-native with the Metal engines into zig-out/native/bin (bundles: -Dcpu=apple_m1)");
    native.dependOn(&install.step);
    if (no_compiler) |fail| native.dependOn(fail);
    b.step("native-runtime", "tensorfold-native with runtime-compiled Metal engines without precompiled metallibs").dependOn(&install.step);

    const cluster = b.createModule(.{
        .root_source_file = b.path("zig/src/cluster/cluster.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "lanes", .module = mods.lanes }, .{ .name = "fabric", .module = mods.fabric }, .{ .name = "core", .module = mods.engine }, .{ .name = "canon", .module = cuda_engines.canonModule(b, target, optimize) } },
    });
    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const cli_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = mods.metal }, .{ .name = "tensorfold", .module = mods.engine }, .{ .name = "core", .module = mods.engine }, .{ .name = "cluster", .module = cluster }, .{ .name = "kernel_sources", .module = mods.sources }, .{ .name = "native_engines", .module = attached.engines }, .{ .name = "engine_api", .module = attached.api }, .{ .name = "tokenizer", .module = tokenizer }, @import("exlr8.zig").cliImport(b, target, optimize, mods.engine) },
    });
    cli_mod.addImport("glm_tfq3_check", mods.engine);
    _ = @import("hexagon.zig").addCheckpoint(b, cli_mod, target, optimize, mods.engine);
    const cli_exe = b.addExecutable(.{ .name = "tensorfold", .root_module = cli_mod });
    b.installArtifact(cli_exe);
    b.step("tensorfold", "The native engine's command line").dependOn(&b.addInstallArtifact(cli_exe, .{}).step);

    const cluster_exe = b.addExecutable(.{ .name = "tf-cluster", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/cluster/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "cluster", .module = cluster }},
    }) });
    b.installArtifact(cluster_exe);
    b.step("tf-cluster", "tensorfold cluster / serve --cluster / node").dependOn(&b.addInstallArtifact(cluster_exe, .{}).step);
}

fn cpuTarget(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    build_options: *std.Build.Step.Options,
    strip: bool,
) void {
    const m = @import("cpu.zig").modules(b, target, optimize);
    const template = b.createModule(.{ .root_source_file = b.path("zig/src/core/template/template.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    const exe = b.addExecutable(.{ .name = "tensorfold-native", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/server/main.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "core", .module = m.core }, .{ .name = "engine_api", .module = m.api }, .{ .name = "tokenizer", .module = m.tokenizer }, .{ .name = "template", .module = template }, .{ .name = "native_engines", .module = m.engines }, .{ .name = "living", .module = m.living }, .{ .name = "checkpoint_cli", .module = cuda_build.checkpointCli(b, target, .ReleaseSafe, null, m.engines, m.core) } },
    }) });
    exe.root_module.addOptions("build_options", build_options);
    exe.root_module.strip = strip;
    _ = server_build.addTo(b, exe.root_module, target, .ReleaseSafe);
    const install = b.addInstallArtifact(exe, .{ .dest_dir = .{ .override = .{ .custom = "native-cpu/bin" } } });
    b.step("native-cpu", "tensorfold-native with the CPU engine (Qwen3.5-2B) into zig-out/native-cpu/bin, on any OS").dependOn(&install.step);
}

fn hipTarget(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    build_options: *std.Build.Step.Options,
    o: hip_build.Options,
) void {
    const arch = o.hip_arch orelse "gfx1151";
    const hipcc = o.hipcc orelse "hipcc";
    const resolved = b.findProgram(.{ .names = &.{hipcc} }) orelse hipcc;
    const include = o.hip_include orelse b.pathResolve(&.{ std.fs.path.dirname(resolved) orelse "/opt/rocm/bin", "..", "include" });
    const objects = hip_build.kernelObjects(b, hipcc, resolved, o.device_lib, o.relax_branches, arch);
    const e = hip_build.engineModules(b, target, optimize, objects, include);
    const exe = hip_build.server(b, target, e, build_options);
    const install = b.addInstallArtifact(exe, .{ .dest_dir = .{ .override = .{ .custom = "native-hip/bin" } } });
    b.step("native-hip", "tensorfold-native with the HIP engines into zig-out/native-hip/bin").dependOn(&install.step);
}
