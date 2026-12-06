const std = @import("std");

/// The EXLR8 core as the checkpoint CLI imports it (node pulls read manifests and the index), from `core`'s copy.
pub fn cliImport(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, core: *std.Build.Module) std.Build.Module.Import {
    return .{ .name = "exlr8", .module = coreAlias(b, target, optimize, core) };
}

/// EXLR8's host tests: the reader and decoder against the reference loader's fixtures (TF_EXLR8_DIR adds the layers).
pub fn hostTests(b: *std.Build, target: std.Build.ResolvedTarget, host_tests: *std.Build.Step) void {
    if (target.result.os.tag != .macos) {
        const metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = target, .link_libc = true });
        metal.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
        const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") });
        metalContractHost(b, target, metal, sources);
    }
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exlr8_oracle_test.zig"),
        .target = target,
        .optimize = .debug,
    }) });
    const dump = b.addExecutable(.{ .name = "tf-exlr8-dump", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exlr8_dump.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
    }) });
    b.step("tf-exlr8-dump", "Dump named EXLR8 matrices and expert projections as FP32 with xxhash64 and SHA256")
        .dependOn(&b.addInstallArtifact(dump, .{}).step);
    const run = b.addRunArtifact(tests);
    tests.root_module.addCSourceFile(.{ .file = b.path("zig/tests/exlr8_codebooks_host.cpp"), .flags = &.{ "-std=c++17", "-O2", "-ffp-contract=off", "-fno-exceptions", "-fno-rtti" } });
    run.setCwd(b.path("."));
    b.step("test-exlr8", "EXLR8 reader and decoder against the reference loader's layer fixtures").dependOn(&run.step);
    host_tests.dependOn(&run.step);
}

/// The shared test modules (FP64 references, synthetic cases, a real layer's jobs) over one `exlr8` core module.
pub fn testModules(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, core: *std.Build.Module) [3]std.Build.Module.Import {
    const ref = b.createModule(.{ .root_source_file = b.path("zig/tests/exlr8_ref.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "exlr8", .module = core }} });
    const shared: []const std.Build.Module.Import = &.{ .{ .name = "exlr8", .module = core }, .{ .name = "exlr8_ref", .module = ref } };
    return .{
        .{ .name = "exlr8_ref", .module = ref },
        .{ .name = "exlr8_cases", .module = b.createModule(.{ .root_source_file = b.path("zig/tests/exlr8_cases.zig"), .target = target, .optimize = optimize, .imports = shared }) },
        .{ .name = "exlr8_layer", .module = b.createModule(.{ .root_source_file = b.path("zig/tests/exlr8_layer.zig"), .target = target, .optimize = optimize, .imports = shared }) },
    };
}

/// The Metal projections' synthetic check, the real-layer bench, the dense-format check and their host tests.
pub fn metalTargets(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, sources: *std.Build.Module, host_tests: *std.Build.Step) void {
    metalContractHost(b, target, metal, sources);
    const em = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exlr8_metal.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } },
    });
    host_tests.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = em })).step);
    const core = alias(b, target, optimize, em, "ex");
    const shared = testModules(b, target, optimize, core);
    const dense_mods = denseModules(b, target, optimize, core, shared[0]);
    const imports: []const std.Build.Module.Import = &.{ .{ .name = "metal", .module = metal }, .{ .name = "exlr8", .module = core }, .{ .name = "exlr8_metal", .module = em }, shared[0], shared[1], shared[2], dense_mods[0], dense_mods[1] };
    for ([_][3][]const u8{
        .{ "tf-exlr8-check", "zig/tests/exlr8_check.zig", "EXLR8 Metal projections: codebook, FP64 bounds, row windows, frozen bytes (no models)" },
        .{ "tf-exlr8-bench", "zig/tests/exlr8_bench.zig", "EXLR8 Metal projections on a real MoE layer: FP64, row windows, then GB/s by stage" },
        .{ "tf-exlr8-dense-check", "zig/tests/exlr8_dense_check.zig", "EXLR8 dense formats on Metal: decode bit-equal to the reference, FP64, row windows (TF_EXLR8_DIR adds real matrices)" },
    }) |p| {
        const exe = b.addExecutable(.{ .name = p[0], .root_module = b.createModule(.{ .root_source_file = b.path(p[1]), .target = target, .optimize = optimize, .link_libc = true, .imports = imports }) });
        b.step(p[0], p[2]).dependOn(&b.addInstallArtifact(exe, .{}).step);
        if (std.mem.eql(u8, p[0], "tf-exlr8-check")) b.step("test-exlr8-gpu", "Run the EXLR8 Metal projection checks on this Mac's GPU").dependOn(&b.addRunArtifact(exe).step);
    }
    const tfq5_exe = b.addExecutable(.{
        .name = "tf-tfq5-metal-check",
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/tfq5_metal_check.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "exlr8_metal", .module = em } },
        }),
    });
    b.step("tf-tfq5-metal-check", "TFQ5 Metal Split-K decode, BM=64 NAX prefill parity, and head-to-head EXLR8 bench").dependOn(&b.addInstallArtifact(tfq5_exe, .{}).step);
    b.step("test-tfq5-metal", "Run TFQ5 Metal GPU parity (all 8 rates + TP) and head-to-head EXLR8 bench on this Mac").dependOn(&b.addRunArtifact(tfq5_exe).step);
}

/// The dense checks' shared modules: synthetic cases and real matrices with the reference's digests.
pub fn denseModules(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, core: *std.Build.Module, ref: std.Build.Module.Import) [2]std.Build.Module.Import {
    const imports: []const std.Build.Module.Import = &.{ .{ .name = "exlr8", .module = core }, ref };
    return .{
        .{ .name = "exlr8_dense_cases", .module = b.createModule(.{ .root_source_file = b.path("zig/tests/exlr8_dense_cases.zig"), .target = target, .optimize = optimize, .imports = imports }) },
        .{ .name = "exlr8_dense_real", .module = b.createModule(.{ .root_source_file = b.path("zig/tests/exlr8_dense_real.zig"), .target = target, .optimize = optimize, .imports = imports }) },
    };
}

/// The `exlr8` module where core/root.zig already holds the decoder (the CUDA side): its parts re-exported by name.
pub fn coreAlias(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, core: *std.Build.Module) *std.Build.Module {
    return alias(b, target, optimize, core, "exlr8");
}

/// An `exlr8` module whose parts are `field` of a module that already holds the decoder.
fn alias(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, core: *std.Build.Module, field: []const u8) *std.Build.Module {
    var text: []const u8 = b.fmt("const e = @import(\"core\").{s};\n", .{field});
    for ([_][]const u8{ "qualification", "codec", "experts", "dense", "job", "manifest", "metadata", "node", "pack", "release", "safetensors", "xxhash64" }) |name| text = b.fmt("{s}pub const {s} = e.{s};\n", .{ text, name, name });
    const file = b.addWriteFiles().add("exlr8_alias.zig", text);
    return b.createModule(.{ .root_source_file = file, .target = target, .optimize = optimize, .imports = &.{.{ .name = "core", .module = core }} });
}

/// GLM-5.3 (glm_moe_dsa) on EXLR8: a layer on Metal against the fp32 reference forward's tensors.
pub fn glmTargets(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, engine: *std.Build.Module) void {
    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    for ([_][3][]const u8{
        .{ "tf-glm-dsa-layer-check", "zig/tests/glm_dsa_layer_check.zig", "One GLM-5.3 layer on Metal against ref_layer.py's fp32 tensors (MODEL_DIR REF_DIR)" },
        .{ "tf-glm-dsa-tp-check", "zig/tests/glm_dsa_tp_check.zig", "Two ranks of one GLM-5.3 layer on one Mac, summed, against the reference (MODEL_DIR REF_DIR)" },
        .{ "tf-glm-dsa-run", "zig/tests/glm_dsa_run.zig", "GLM-5.3 on the pair without the server: a prompt's greedy reply (MODEL_DIR SETTINGS IDS_FILE)" },
        .{ "tf-glm-dsa-bench", "zig/tests/glm_dsa_bench.zig", "One rank's share of a GLM-5.3 layer timed piece by piece on the GPU (MODEL_DIR LAYER)" },
        .{ "tf-glm-dsa-index-check", "zig/tests/glm_dsa_index_check.zig", "The DSA indexer's Metal scan on synthetic keys: the blocked kernel against the row kernel" },
        .{ "tf-exlr8-prompt-check", "zig/tests/exlr8_prompt_check.zig", "The tensor-unit prompt kernel against the lane kernel on real expert halves (MODEL_DIR)" },
        .{ "tf-glm-dsa-prompt-check", "zig/tests/glm_dsa_prompt_check.zig", "A prompt window's experts against the decode path's 16-row windows (MODEL_DIR)" },
    }) |p| {
        const exe = b.addExecutable(.{ .name = p[0], .root_module = b.createModule(.{
            .root_source_file = b.path(p[1]),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "tokenizer", .module = tokenizer } },
        }) });
        b.step(p[0], p[2]).dependOn(&b.addInstallArtifact(exe, .{}).step);
    }
    const compile_mod = b.createModule(.{ .root_source_file = b.path("zig/glm_dsa_host_compile.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{.{ .name = "tensorfold", .module = engine }} });
    b.step("check-glm-dsa-metal-host", "Compile real GLM DSA serving bodies without shaders or device execution").dependOn(&b.addObject(.{ .name = "glm-dsa-metal-host", .root_module = compile_mod }).step);
    const parity_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/glm_dsa_decode_parity_test.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine } },
    });
    const parity_run = b.addRunArtifact(b.addTest(.{ .root_module = parity_mod }));
    parity_run.has_side_effects = true;
    b.step("test-glm-dsa-decode-parity", "GLM-5.3 Metal decode 0-bit parity and FP32 exactness: FP8 GEMV, EXLR8 dense, FP8 MoE, MLA UV").dependOn(&parity_run.step);
}

/// Actual CUDA contract call bodies, without a CUDA compiler or runtime execution.
pub fn cudaContractHost(b: *std.Build, target: std.Build.ResolvedTarget, cuda: *std.Build.Module, core: *std.Build.Module) void {
    const exlr8 = coreAlias(b, target, .ReleaseSafe, core);
    const shared = testModules(b, target, .ReleaseSafe, exlr8);
    const object = b.addObject(.{ .name = "exlr8-cuda-contract-host", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/exlr8_cuda_compile.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core }, .{ .name = "exlr8", .module = exlr8 }, shared[0], shared[1], shared[2], .{ .name = "exlr8_frozen", .module = b.createModule(.{ .root_source_file = b.path("zig/tests/fixtures/exlr8/frozen.zig"), .target = target }) } },
    }) });
    b.step("check-exlr8-cuda-host", "Compile actual EXLR8 CUDA contract calls without CUDA execution").dependOn(&object.step);
}
/// Actual Metal contract call bodies, without source compilation, linking or runtime execution.
pub fn metalContractHost(b: *std.Build, target: std.Build.ResolvedTarget, metal: *std.Build.Module, sources: *std.Build.Module) void {
    const facade = b.createModule(.{ .root_source_file = b.path("zig/src/core/exlr8_contract_exports.zig"), .target = target, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } } });
    const exlr8 = coreAlias(b, target, .ReleaseSafe, facade);
    const shared = testModules(b, target, .ReleaseSafe, exlr8);
    const object = b.addObject(.{ .name = "exlr8-metal-contract-host", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/exlr8_metal_compile.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = facade }, .{ .name = "contract", .module = @import("kernel_contract.zig").module(b, target, .ReleaseSafe) }, .{ .name = "exlr8", .module = exlr8 }, .{ .name = "exlr8_metal", .module = facade }, shared[0], shared[1], shared[2] },
    }) });
    b.step("check-exlr8-metal-host", "Compile actual EXLR8 Metal contract calls without Metal execution").dependOn(&object.step);
}
