//! `zig build -Dgpu=<gpu>`: one stripped server for one hardware GPU, plus the Clef 2 library on Spark.
const std = @import("std");
const catalog = @import("cuda_kernels.zig");
const product_gpu = @import("product_gpu.zig");

/// The `-Dgpu` name, or null for the development build.
pub fn requested(b: *std.Build) ?[]const u8 {
    return b.option([]const u8, "gpu", "Build one server for one GPU: sm_70, sm_80, sm_86, sm_89, sm_110, sm_120, sm_121, thor, spark, or a HIP arch (gfx1201 ...)");
}

pub const Gpu = product_gpu.Gpu;
pub const parseGpu = product_gpu.parse;

/// Every option the product reads, declared before any refusal so that `zig build --help` with any option works.
const Options = struct {
    sm: bool,
    mem_governor_budget: u64,
    hip: bool,
    hip_options: @import("hip.zig").Options,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: bool,
    version: ?[]const u8,
    nvcc: ?[]const u8,
    prebuilt: ?[]const u8,
    dspark16: ?[]const u8,
    /// the first option given that the product does not read (a development build option, or none at all)
    other: ?[]const u8,

    fn declare(b: *std.Build) Options {
        var o: Options = .{
            .mem_governor_budget = @import("mem_governor_host.zig").configuredBudget(b),
            .sm = b.option([]const u8, "sm", "Refused with -Dgpu") != null,
            .hip = b.option(bool, "hip", "Refused with -Dgpu") != null,
            .hip_options = @import("hip.zig").options(b), // the only declaration of the HIP options, so they parse once
            .target = b.standardTargetOptions(.{}),
            .optimize = b.option(std.builtin.OptimizeMode, "optimize", "debug, safe, fast or small (default fast)") orelse .fast,
            .strip = b.option(bool, "strip", "No debug info in the server (default true with -Dgpu)") orelse true,
            .version = b.option([]const u8, "version", "Release version, exactly MAJOR.MINOR.PATCH"),
            .nvcc = b.option([]const u8, "nvcc", "nvcc (or a wrapper) that builds the kernel images"),
            .dspark16 = b.option([]const u8, "dspark16-src", "Optional pinned ALDRISE checkout for the Linux GB10 DSpark-16 backend"),
            .prebuilt = b.option([]const u8, "fatbins", "absolute directory of prebuilt <name>.fatbin files, each checked for its one SASS profile"),
            .other = null,
        };
        o.other = undeclared(b); // last: it declares only what the lines above did not
        return o;
    }
};

/// Declares each option given that the product does not read, so Zig accepts it; returns the first, for a refusal.
fn undeclared(b: *std.Build) ?[]const u8 {
    var first: ?[]const u8 = null;
    for (b.user_input_options.keys(), b.user_input_options.values()) |key, value| {
        if (b.available_options_map.contains(key)) continue;
        const what = "Refused: not an option of the -Dgpu build";
        switch (value) {
            .flag => _ = b.option(bool, key, what),
            .list => _ = b.option([]const []const u8, key, what),
            else => _ = b.option([]const u8, key, what),
        }
        first = first orelse key;
    }
    return first;
}

/// Why `-Dgpu=name` with these options builds nothing, or null when it builds.
fn refusal(b: *std.Build, name: []const u8, gpu: ?Gpu, o: Options) ?[]const u8 {
    const g = gpu orelse return b.fmt("-Dgpu={s}: not a GPU this build knows; use sm_70, sm_80, sm_86, sm_89, sm_110, sm_120, sm_121, thor, spark, or an exact HIP arch from zig/src/hip/caps.zig", .{name});
    if (o.sm) return "-Dsm: -Dgpu sets the architecture";
    if (o.hip) return b.fmt("-Dhip: -Dgpu={s} chooses the backend", .{name});
    if (o.hip_options.hip_arch != null) return "-Dhip-arch: -Dgpu sets the architecture";
    if (o.other) |key| return b.fmt("-D{s}: not an option of the -Dgpu={s} build; drop it, or build without -Dgpu", .{ key, name });
    const os = o.target.result.os.tag;
    if (o.dspark16) |src| {
        if (g != .cuda or !std.mem.eql(u8, g.cuda, "121") or os != .linux or o.target.result.cpu.arch != .aarch64 or o.target.result.abi != .gnu)
            return "-Ddspark16-src requires a Linux aarch64 GNU build with -Dgpu=spark";
        if (!std.fs.path.isAbsolute(src) or !std.fs.path.isAbsolute(o.nvcc orelse ""))
            return "-Ddspark16-src and -Dnvcc must be absolute paths";
    }
    switch (g) {
        .cuda => {
            for ([_][]const u8{ "hipcc", "hip-include", "hip-device-lib", "hip-relax-branches" }) |option| {
                if (b.user_input_options.contains(option)) return b.fmt("-D{s}: -Dgpu={s} builds CUDA, where the HIP options do not apply", .{ option, name });
            }
            if ((o.nvcc == null) == (o.prebuilt == null)) return b.fmt("-Dgpu={s} needs exactly one of -Dnvcc and -Dfatbins", .{name});
            if (os != .linux and os != .windows) return b.fmt("-Dgpu={s}: CUDA servers build for Linux and Windows targets", .{name});
        },
        .hip => {
            for ([_][]const u8{ "nvcc", "fatbins" }) |option| {
                if (b.user_input_options.contains(option)) return b.fmt("-D{s}: -Dgpu={s} builds HIP, where the CUDA options do not apply", .{ option, name });
            }
            if (os != .linux) return b.fmt("-Dgpu={s}: HIP servers build for Linux targets", .{name});
        },
    }
    if (o.version) |v| if (!@import("dist.zig").validVersion(v)) return "-Dversion must be exactly MAJOR.MINOR.PATCH";
    return null;
}

/// Every refusal waits for install step (fail step it depends on), so `--help`, `-l` and `uninstall` always work.
pub fn build(b: *std.Build, name: []const u8) void {
    const myelin_opt = @import("myelin_opt.zig").Config.init(b);
    const gpu = parseGpu(name);
    const o = Options.declare(b);
    if (refusal(b, name, gpu, o)) |why| return b.getInstallStep().dependOn(&b.addFail(why).step);
    const build_options = b.addOptions();
    build_options.addOption([]const u8, "version", o.version orelse @import("../../build.zig.zon").version);
    build_options.addOption(bool, "is_release", o.version != null);
    build_options.addOption(bool, "slide_test_hooks", false);
    build_options.addOption(bool, "myelin", myelin_opt.enabled);
    build_options.addOption(u64, "mem_governor_budget", o.mem_governor_budget);
    const exe = switch (gpu.?) {
        .cuda => |sm| cudaServer(b, o, build_options, sm),
        .hip => |arch| hipServer(b, o, build_options, arch),
    };
    exe.root_module.strip = o.strip; // before the install step, which decides then whether a .pdb comes with it
    const dir = switch (gpu.?) {
        .cuda => "native/bin",
        .hip => "native-hip/bin",
    };
    b.getInstallStep().dependOn(&b.addInstallArtifact(exe, .{ .dest_dir = .{ .override = .{ .custom = dir } } }).step);
    @import("mem_governor_host.zig").wire(b);
    @import("sys.zig").wire(b);
    @import("checkpoint_config.zig").wire(b);
    @import("save_guard.zig").wire(b);
    @import("bf16_round.zig").wire(b, null);
    @import("kv_compress_lossless_host.zig").wire(b);
    @import("tfq3_format.zig").wire(b, null);
    @import("qwen35_layers.zig").wire(b, null);
    myelin_opt.wire(b);
}

/// The development `native` server for one SM, with every image built for it (nvcc) or checked (prebuilt).
fn cudaServer(b: *std.Build, o: Options, build_options: *std.Build.Step.Options, sm: []const u8) *std.Build.Step.Compile {
    @import("tp.zig").configureProduct(b, o.nvcc, sm);
    return cudaProduct(b, o.target, o.optimize, o.nvcc, o.prebuilt, build_options, sm, o.dspark16);
}

/// Clef 2 calls host-side cuBLAS, so its CUDA implementation lives beside the server.
fn installClefCuda(b: *std.Build, nvcc: ?[]const u8, version: ?std.Build.LazyPath, guard: ?*std.Build.Step, prebuilt: ?[]const u8) void {
    const name = "libclef_cuda.so";
    const library = if (nvcc) |tool| blk: {
        // sm_121a: the fast tier's block-scaled tensor-core instructions are architecture-specific.
        const run = b.addSystemCommand(&.{ tool, "-gencode=arch=compute_121a,code=sm_121a", "-std=c++17", "-O3", "-Xcompiler=-fPIC", "--shared", "--cudart=shared" });
        if (guard) |g| run.step.dependOn(g);
        run.addFileInput(version.?);
        run.addFileArg(b.path("tools/clef2_cuda/clef_cuda.cu"));
        run.addFileInput(b.path("tools/clef2_cuda/shares.h"));
        for ([_][]const u8{ "common", "attention", "delta", "delta_fused", "experts", "flash", "mix_fast", "moe_mx8", "ple" }) |header|
            run.addFileInput(b.path(b.fmt("tools/clef2_cuda/{s}.cuh", .{header})));
        run.addArgs(&.{ "-lcublas", "-o" });
        break :blk run.addOutputFileArg(name);
    } else if (prebuilt) |dir| blk: {
        // Existing fatbin bundles without Clef 2 still build the server.
        const path = b.pathJoin(&.{ dir, name });
        std.Io.Dir.cwd().access(b.graph.io, path, .{}) catch return;
        break :blk b.graph.cwdRelativePath(path);
    } else return;
    b.getInstallStep().dependOn(&b.addInstallFile(library, "native/bin/" ++ name).step);
}

/// The CUDA server; with neither nvcc nor prebuilt images, every image is an empty file, for a compile-only check.
fn cudaProduct(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, nvcc: ?[]const u8, prebuilt: ?[]const u8, build_options: *std.Build.Step.Options, sm: []const u8, dspark16: ?[]const u8) *std.Build.Step.Compile {
    const cuda_build = @import("cuda.zig");
    const version: ?std.Build.LazyPath = if (nvcc) |tool| blk: {
        const run = b.addSystemCommand(&.{ tool, "--version" });
        run.has_side_effects = true;
        break :blk run.captureStdOut(.{});
    } else null;
    const compiler_check: ?*std.Build.Step = if (version) |v| @import("cuda_compiler.zig").checkStep(b, v, sm, false) else null;
    if (std.mem.eql(u8, sm, "121") and target.result.os.tag == .linux and (target.query.isNative() or prebuilt != null))
        installClefCuda(b, nvcc, version, compiler_check, prebuilt);
    const target_sm = catalog.Target.parse(sm);
    var images: [catalog.kernels.len]?std.Build.LazyPath = @splat(null);
    const check = b.addRunArtifact(b.addExecutable(.{ .name = "check-product-fatbins", .root_module = b.createModule(.{ .root_source_file = b.path("zig/build/check_product_fatbins.zig"), .target = b.graph.host }) }));
    const empty = b.addWriteFiles();
    for (catalog.kernels, &images) |k, *image| {
        if (nvcc) |tool| {
            image.* = @import("cuda_fatbin.zig").fatbinGuarded(b, tool, version.?, k, sm, compiler_check);
        } else if (prebuilt == null) {
            image.* = empty.add(b.fmt("{s}.fatbin", .{k.name}), "");
        } else {
            // an image outside its kernel's [min_sm, max_sm] is an inert empty file, as the nvcc path makes it
            if (catalog.profile(k, target_sm)) |p| {
                const path = b.graph.cwdRelativePath(b.pathJoin(&.{ prebuilt.?, b.fmt("{s}.fatbin", .{k.name}) }));
                image.* = path;
                check.addArg(b.fmt("{d}{s}", .{ p.number, if (p.arch_specific) "a" else "" }));
                check.addFileArg(path);
            } else {
                image.* = empty.add(b.fmt("unsupported-{s}.fatbin", .{k.name}), "");
            }
        }
    }
    const rt = @import("cuda_runtime.zig").runtimeWithTargets(b, target, optimize, &images, std.fmt.parseInt(u32, sm, 10) catch unreachable, "");
    @import("muse_glimmer_cuda.zig").configure(b, nvcc, version, prebuilt, sm, compiler_check, null);
    if (dspark16 != null) {
        const flags = b.addOptions();
        flags.addOption(bool, "dspark16", true);
        rt.addOptions("dspark_options", flags);
    }
    if (dspark16) |src| @import("dspark16.zig").attach(b, rt, target, nvcc.?, src);
    const ids_files = b.addWriteFiles();
    _ = ids_files.addCopyFile(b.path("zig/src/families/nemotron/draft_ids.txt"), "draft_ids.txt");
    const draft_ids = b.createModule(.{ .root_source_file = ids_files.add("draft_ids.zig", "pub const text = @embedFile(\"draft_ids.txt\");\n") });
    const mods = cuda_build.family(b, target, optimize, rt, draft_ids);
    const exe = cuda_build.nativeServer(b, target, optimize, rt, mods.core, mods.lanes, mods.nemotron, mods.heat, mods.qwen35, mods.qwen_vision, mods.tokenizer, mods.living, build_options, false, null);
    if (prebuilt != null) exe.step.dependOn(&check.step);
    return exe;
}

/// `compile-native-cuda-windows`: Windows CUDA product checked by the compiler from any host, emitting nothing.
pub fn windowsCompile(b: *std.Build) *std.Build.Step {
    const target = b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = .windows, .abi = .gnu, .cpu_model = .{ .explicit = &std.Target.x86.cpu.x86_64_v4 } });
    const options = b.addOptions();
    options.addOption([]const u8, "version", @import("../../build.zig.zon").version);
    options.addOption(bool, "is_release", false);
    options.addOption(bool, "slide_test_hooks", false);
    options.addOption(bool, "myelin", @import("myelin_opt.zig").isEnabled());
    options.addOption(u64, "mem_governor_budget", @import("mem_governor_host.zig").configuredBudget(b));
    const exe = cudaProduct(b, target, .ReleaseSafe, null, null, options, "120", null);
    const step = b.step("compile-native-cuda-windows", "Type-check the sm_120 Windows CUDA product (x86_64-windows-gnu), with empty kernel images");
    step.dependOn(&exe.step); // nothing asks for the binary, so the compiler checks without emitting or linking
    return step;
}

/// The development `native-hip` server for one arch.
fn hipServer(b: *std.Build, o: Options, build_options: *std.Build.Step.Options, arch: []const u8) *std.Build.Step.Compile {
    const hip_build = @import("hip.zig");
    const hipcc = o.hip_options.hipcc orelse "hipcc";
    const hipcc_resolved = b.findProgram(.{ .names = &.{hipcc} }) orelse hipcc;
    const hip_include = o.hip_options.hip_include orelse b.pathResolve(&.{ std.fs.path.dirname(hipcc_resolved) orelse "/opt/rocm/bin", "..", "include" });
    const objects = hip_build.kernelObjects(b, hipcc, hipcc_resolved, o.hip_options.device_lib, o.hip_options.relax_branches, arch);
    const e = hip_build.engineModules(b, o.target, o.optimize, objects, hip_include);
    return hip_build.server(b, o.target, e, build_options);
}
