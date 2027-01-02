//! DeepSeek-V4.1's Metal backend package (families/deepseek_v41/metal) and its device tests, on macOS.
const std = @import("std");

pub const Package = struct { pkg: *std.Build.Module, host: *std.Build.Module };

/// The package over the family's neutral host module; `metal` and `sources` are the engine's own modules.
pub fn package(b: *std.Build, metal: *std.Build.Module, sources: *std.Build.Module, optimize: std.builtin.OptimizeMode) Package {
    return packageOn(b, b.graph.host, metal, sources, optimize);
}

/// Target-parameterized DeepSeek-V4.1 Metal package for host or cross-targeted macOS release builds.
pub fn packageOn(b: *std.Build, target: std.Build.ResolvedTarget, metal: *std.Build.Module, sources: *std.Build.Module, optimize: std.builtin.OptimizeMode) Package {
    const host = @import("dsv41_shared.zig").moduleAt(b, target, optimize, "neutral.zig");
    host.addImport("fabric", b.createModule(.{
        .root_source_file = b.path("zig/src/fabric/fabric.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "verbs", .module = @import("tp.zig").verbsModule(b, target, optimize) }},
    }));
    // the lanes, the engine API and the served engine (serve_lanes) the backend's target and pass plug into
    @import("dsv41_draft.zig").addImportsAt(b, host, target, optimize);
    const pkg = b.createModule(.{
        .root_source_file = b.path("zig/src/families/deepseek_v41/dsv41_metal.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "dsv41", .module = host } },
    });
    const core = host.import_table.get("core").?;
    pkg.addImport("core", core); // the picture decoder image input reads
    const fsr_mod = b.createModule(.{ .root_source_file = b.path("zig/src/core/fsr/fsr.zig"), .target = target, .optimize = optimize, .link_libc = true });
    if (target.result.os.tag == .macos and b.graph.host.result.os.tag == .macos and target.query.isNative())
        fsr_mod.addCSourceFile(.{ .file = b.path("zig/src/core/fsr/aio_abi.c") });
    pkg.addImport("fsr", fsr_mod);
    const exl3_proj = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_metal_exports.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } },
    });
    pkg.addImport("exl3_proj", exl3_proj);
    return .{ .pkg = pkg, .host = host };
}

fn publishedFixtures(b: *std.Build, pkg: *std.Build.Module) void {
    pkg.addImport("dsv41_published", b.createModule(.{
        .root_source_file = b.path("zig/tests/fixtures/dsv41_published.zig"),
        .target = b.graph.host,
    }));
}

/// The native server's engine over the package: metal/entry.zig, the family's own serving modules beside it.
pub fn engine(b: *std.Build, metal: *std.Build.Module, sources: *std.Build.Module, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    return engineOn(b, b.graph.host, metal, sources, optimize);
}

/// Target-parameterized DeepSeek-V4.1 Metal server engine over `packageOn`.
pub fn engineOn(b: *std.Build, target: std.Build.ResolvedTarget, metal: *std.Build.Module, sources: *std.Build.Module, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    const p = packageOn(b, target, metal, sources, optimize);
    const m = b.createModule(.{
        .root_source_file = b.path("zig/src/families/deepseek_v41/metal/entry.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "dsv41_metal", .module = p.pkg }, .{ .name = "dsv41", .module = p.host }, .{ .name = "metal", .module = metal } },
    });
    for ([_][]const u8{ "engine_api", "core", "tokenizer", "dsv41_serve", "lanes", "json" }) |name| m.addImport(name, p.host.import_table.get(name).?);
    return m;
}

/// Release root module for macOS tensorfold-dsv41; `sdk == null` omits Apple link inputs for object-only checks.
pub fn distModule(b: *std.Build, target: std.Build.ResolvedTarget, build_options: *std.Build.Step.Options, sdk: ?[]const u8) *std.Build.Module {
    return distModuleAt(b, target, .ReleaseSafe, .ReleaseFast, build_options, sdk);
}

/// Target-parameterized tensorfold-dsv41 root module at explicit optimize modes for release or fast compile gates.
pub fn distModuleAt(b: *std.Build, target: std.Build.ResolvedTarget, server_opt: std.builtin.OptimizeMode, engine_opt: std.builtin.OptimizeMode, build_options: *std.Build.Step.Options, sdk: ?[]const u8) *std.Build.Module {
    const metal = b.createModule(.{
        .root_source_file = b.path("zig/src/metal/metal.zig"),
        .target = target,
        .optimize = engine_opt,
        .link_libc = true,
    });
    if (sdk) |sdk_dir| if (target.result.os.tag == .macos) {
        metal.linkFramework("Metal", .{});
        metal.linkFramework("Foundation", .{});
        metal.linkFramework("IOSurface", .{});
        metal.linkFramework("Accelerate", .{});
        metal.linkSystemLibrary("objc", .{});
        metal.addSystemFrameworkPath(b.graph.cwdRelativePath(b.pathJoin(&.{ sdk_dir, "System/Library/Frameworks" })));
        metal.addLibraryPath(b.graph.cwdRelativePath(b.pathJoin(&.{ sdk_dir, "usr/lib" })));
        metal.addSystemIncludePath(b.graph.cwdRelativePath(b.pathJoin(&.{ sdk_dir, "usr/include" })));
    };
    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") });
    sources.addAnonymousImport("nemotron_packed_metallib", .{ .root_source_file = b.addWriteFiles().add("dsv41-dist-empty.zig", "pub const bytes = \"\";\n") });
    return @import("dsv41_draft.zig").serverModule(b, target, server_opt, engineOn(b, target, metal, sources, engine_opt), build_options, true);
}

/// Stripped release tensorfold-dsv41 executable for macOS dist archives over `sdk`.
pub fn distServer(b: *std.Build, target: std.Build.ResolvedTarget, build_options: *std.Build.Step.Options, sdk: []const u8) *std.Build.Step.Compile {
    const exe = b.addExecutable(.{ .name = "tensorfold-dsv41", .root_module = distModule(b, target, build_options, sdk) });
    _ = exe.getEmittedBin();
    return exe;
}

/// The two deterministic profiler checks over host Metal stubs; no device step or Metal framework is run on Linux.
pub fn hostSteps(b: *std.Build) void {
    const metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = b.graph.host, .link_libc = true });
    if (b.graph.host.result.os.tag == .macos) {
        metal.linkFramework("Metal", .{});
        metal.linkFramework("Foundation", .{});
        metal.linkFramework("IOSurface", .{});
        metal.linkSystemLibrary("objc", .{});
    } else {
        metal.addCSourceFile(.{ .file = b.path("zig/tests/dsv41_metal_host_objc.c"), .flags = &.{} });
    }
    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") });
    sources.addAnonymousImport("nemotron_packed_metallib", .{ .root_source_file = b.addWriteFiles().add("dsv41-profile-empty.zig", "pub const bytes = \"\";\n") });
    const p = package(b, metal, sources, .Debug);
    publishedFixtures(b, p.pkg);
    const prompt_sets = b.step("test-dsv41-prompt-sets-host", "Prompt staging identity and overwrite failures in Debug and ReleaseSafe");
    const ix_i8 = b.step("test-dsv41-ix-i8-host", "INT8 prompt indexer against the stated order, bit for bit, in Debug and ReleaseSafe");
    for ([_]std.builtin.OptimizeMode{ .debug, .ReleaseSafe }) |mode| {
        const pkg = if (mode == .debug) p else package(b, metal, sources, mode);
        prompt_sets.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = pkg.pkg, .filters = &.{"prompt_sets_test"} })).step);
        ix_i8.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = pkg.pkg, .filters = &.{"dsv41 ix int8 (issue 11798)"} })).step);
    }
    b.top_level_steps.get("test-dsv41-non-bos-guard-host").?.step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = p.pkg, .filters = &.{"non-BOS Metal:"} })).step);
    const mk_dir = "zig/src/families/deepseek_v41/metal/";
    const mk_fake = b.createModule(.{ .root_source_file = b.path(mk_dir ++ "markov_fake_metal.zig"), .target = b.graph.host });
    const mk_root = b.createModule(.{ .root_source_file = b.path(mk_dir ++ "markov_overlap_test.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = mk_fake }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "dsv41", .module = p.host } } });
    const mk_step = b.step("test-dsv41-markov-overlap-host", "DeepSeek-V4.1 Metal: one ask's GPU top-K select beside the full-vocab Markov chain");
    mk_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mk_root })).step);
    if (b.graph.host.result.os.tag != .macos) {
        const host_step = b.step("test-dsv41-metal-host", "DeepSeek-V4.1 Metal package host checks without a device");
        const host_run = b.addRunArtifact(b.addTest(.{ .root_module = p.pkg }));
        host_step.dependOn(&host_run.step);
        host_step.dependOn(mk_step);
        const fp8_dir = "zig/src/families/deepseek_v41/metal/";
        const fp8_fake = b.createModule(.{ .root_source_file = b.path(fp8_dir ++ "fp8_dispatch_fake_metal.zig"), .target = b.graph.host });
        const fp8_root = b.createModule(.{ .root_source_file = b.path(fp8_dir ++ "fp8_nax_dec_dispatch_test.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = fp8_fake }, .{ .name = "kernel_sources", .module = sources } } });
        host_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = fp8_root })).step);
        const lanes_test = b.createModule(.{
            .root_source_file = b.path("zig/src/families/deepseek_v41/serve_lanes_test.zig"),
            .target = b.graph.host,
            .optimize = .Debug,
            .link_libc = true,
            .imports = &.{ .{ .name = "core", .module = p.host.import_table.get("core").? }, .{ .name = "engine_api", .module = p.host.import_table.get("engine_api").? }, .{ .name = "lanes", .module = p.host.import_table.get("lanes").? }, .{ .name = "tokenizer", .module = p.host.import_table.get("tokenizer").? }, .{ .name = "sessions", .module = p.host.import_table.get("sessions").? } },
        });
        host_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes_test })).step);
        const lanes_safe = b.createModule(.{ .root_source_file = lanes_test.root_source_file, .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true });
        for (lanes_test.import_table.keys(), lanes_test.import_table.values()) |name, module| lanes_safe.addImport(name, module);
        b.step("test-dsv41-serve-lanes-safe", "DeepSeek-V4.1 serve_lanes and prompt steps over the CPU twin in ReleaseSafe").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes_safe })).step);
        const published = b.addRunArtifact(b.addTest(.{ .root_module = p.pkg, .filters = &.{"published admission:"} }));
        b.step("test-dsv41-published-host", "Published EXL3/FP8 metadata admission and refusals").dependOn(&published.step);
    }
    @import("exl3_moe_host.zig").add(b, metal, sources, p.pkg);
    const prompt_calls = b.addRunArtifact(b.addTest(.{ .root_module = p.pkg, .filters = &.{ "EXL3 exact prompt caller:", "EXL3 scratch caps" } }));
    prompt_calls.has_side_effects = true;
    b.step("test-dsv41-exl3-prompt-host", "Production exact-expert prompt Calls and separate dense/head scratch caps").dependOn(&prompt_calls.step);
    const projection = p.pkg.import_table.get("exl3_proj").?;
    const rows = b.createModule(.{ .root_source_file = b.path("zig/src/core/exl3_rows_test.zig"), .target = b.graph.host, .link_libc = true });
    for (projection.import_table.keys(), projection.import_table.values()) |name, module| rows.addImport(name, module);
    const object = b.addTest(.{ .root_module = rows, .emit_object = true });
    _ = object.getEmittedBin();
    const compile_prompt = b.step("compile-dsv41-exl3-prompt-host", "Compile real gate/up and prefill contract fixtures without execution");
    compile_prompt.dependOn(&object.step);
    const fixture_core = b.createModule(.{ .root_source_file = b.path("zig/src/core/exl3_core_exports.zig"), .target = b.graph.host });
    const fixture_projection = b.createModule(.{ .root_source_file = b.path("zig/src/core/exl3_metal_exports.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "core", .module = fixture_core }, .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } } });
    const contract_root = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/metal_dsv41_exl3_prefill.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "tensorfold", .module = fixture_projection }, .{ .name = "contract", .module = @import("kernel_contract.zig").module(b, b.graph.host, .ReleaseSafe) } } });
    const contract_object = b.addTest(.{ .root_module = contract_root, .emit_object = true });
    _ = contract_object.getEmittedBin();
    compile_prompt.dependOn(&contract_object.step);
    const x3_host = b.createModule(.{
        .root_source_file = b.path("zig/src/dsv41_exl3_experts_host_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "core", .module = p.host.import_table.get("core").? }, .{ .name = "exl3_proj", .module = p.pkg.import_table.get("exl3_proj").? } },
    });
    const x3_host_run = b.addRunArtifact(b.addTest(.{ .root_module = x3_host }));
    b.step("test-dsv41-exl3-experts-host", "DeepSeek-V4.1 EXL3: Metal-free slot, dot and activation bit oracle").dependOn(&x3_host_run.step);
    const prefill = b.addRunArtifact(b.addTest(.{ .root_module = p.pkg, .filters = &.{ "dsv41 prefill:", "the cone's rows by layer" } }));
    b.step("test-dsv41-metal-prefill-host", "Metal prefill default selection and exact legacy bounds without a GPU").dependOn(&prefill.step);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = p.pkg, .filters = &.{ "a branched tree launch books", "drafter timings drained after", "fp8 projection shapes" } }));
    b.step("test-dsv41-round-prof-host", "DeepSeek-V4.1 Metal: deterministic round profile host regressions").dependOn(&run.step);
    const macro = b.addRunArtifact(b.addTest(.{ .root_module = p.pkg, .filters = &.{"dsv41 ssd macro"} }));
    b.step("test-dsv41-ssd-macro-host", "DeepSeek-V4.1 Metal: layer-major SSD prompt plan, refusals and order oracle").dependOn(&macro.step);
    const funnel = b.addRunArtifact(b.addTest(.{ .root_module = p.pkg, .filters = &.{"dsv41 shared nax funnel"} }));
    b.step("test-dsv41-shared-nax-funnel-host", "DeepSeek-V4.1 Metal: opt-in decode funnel plan and its bit oracle").dependOn(&funnel.step);
    const engram_st_dbg = b.addRunArtifact(b.addTest(.{ .root_module = p.pkg, .filters = &.{"dsv41 engram safetensors"} }));
    const p_safe = package(b, metal, sources, .ReleaseSafe);
    publishedFixtures(b, p_safe.pkg);
    const engram_st_safe = b.addRunArtifact(b.addTest(.{ .root_module = p_safe.pkg, .filters = &.{"dsv41 engram safetensors"} }));
    const engram_st = b.step("test-dsv41-engram-safetensors-host", "DeepSeek-V4.1 Metal: direct safetensors Engram reader and fallback policy (Debug and ReleaseSafe)");
    engram_st.dependOn(&engram_st_dbg.step);
    engram_st.dependOn(&engram_st_safe.step);
    const csa2_nax_run = b.addRunArtifact(b.addTest(.{ .root_module = p.pkg, .filters = &.{"dsv41 csa2 nax"} }));
    b.step("test-dsv41-csa2-nax-host", "DeepSeek-V4.1 Metal: opt-in Metal 4 NAX CSA2 prompt defaults and geometry").dependOn(&csa2_nax_run.step);
    const exl3_exact_host = b.addRunArtifact(b.addTest(.{ .root_module = p.pkg, .filters = &.{"dsv41 exl3 exact host:"} }));
    b.step("test-dsv41-exl3-exact-host", "DeepSeek-V4.1 Metal: TF_DSV41_EXL3_EXACT eligibility, launch choice, slab plan and scratch slices without a GPU").dependOn(&exl3_exact_host.step);
    const exl3_round_host = b.addRunArtifact(b.addTest(.{ .root_module = p.pkg, .filters = &.{"dsv41 exl3 round host:"} }));
    b.step("test-dsv41-exl3-round-host", "DeepSeek-V4.1 Metal: TF_DSV41_EXL3_ROUND scratch slices and the host reference sum's rounding, Inf and NaN without a GPU").dependOn(&exl3_round_host.step);
    const tfq_compile_src = b.addWriteFiles().add("dsv41_tfq_compile.zig",
        \\const m = @import("dsv41_metal");
        \\export fn compileDsv41TfqMetal() usize {
        \\    return @intFromPtr(&m.moe.encode) ^ @intFromPtr(&m.moe.encodeWith) ^ @intFromPtr(&m.moe.sharedUp) ^
        \\        @intFromPtr(&m.moe_tfq6.encode) ^ @intFromPtr(&m.moe_tfq6.encodeRouted) ^
        \\        @intFromPtr(&m.moe_tfq6.encodePrefillTiles) ^ @intFromPtr(&m.moe_tfq6.encodePrefillGuNax) ^
        \\        @intFromPtr(&m.moe_tfq6.encodePrefillDownNax) ^ @intFromPtr(&m.weights.loadFrom) ^
        \\        @intFromPtr(&m.weights.loadFromWith) ^ @intFromPtr(&m.weights_tfq6.load) ^
        \\        @intFromPtr(&m.weights_tfq6.detectActive) ^ @intFromPtr(&m.model_weights.Model.loadRange) ^
        \\        @intFromPtr(&m.model_weights.Model.loadRangeWith) ^ @intFromPtr(&m.pipelines.Pipelines.loadWith) ^
        \\        @intFromPtr(&m.prompt_layer.encode) ^ @intFromPtr(&m.prompt.Prompt.initWith) ^
        \\        @intFromPtr(&m.boot.Boot.open);
        \\}
        \\
    );
    const tfq_compile = b.addObject(.{
        .name = "dsv41-tfq-metal-compile",
        .root_module = b.createModule(.{ .root_source_file = tfq_compile_src, .target = b.graph.host, .optimize = .Debug, .link_libc = true, .imports = &.{.{ .name = "dsv41_metal", .module = p.pkg }} }),
    });
    b.step("compile-dsv41-tfq-metal-host", "DeepSeek-V4.1 Metal: analyze TFQ MoE, loader, prompt, and boot entrypoints").dependOn(&tfq_compile.step);
    const tfq_moe_run = b.addRunArtifact(b.addTest(.{ .root_module = p.pkg, .filters = &.{"dsv41 tfq"} }));
    const tfq_step = b.step("test-dsv41-tfq-moe-host", "DeepSeek-V4.1 Metal: native TFQ shard descriptor, detection, Args ABI, and entrypoint analysis");
    tfq_step.dependOn(&tfq_moe_run.step);
    tfq_step.dependOn(&tfq_compile.step);
    const mv_dir = "zig/src/core/";
    const fake = b.createModule(.{ .root_source_file = b.path(mv_dir ++ "metal_mv_fake_metal.zig"), .target = b.graph.host });
    const mv = b.createModule(.{ .root_source_file = b.path(mv_dir ++ "metal_mv.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "kernel_sources", .module = sources } } });
    const mv_root = b.createModule(.{ .root_source_file = b.path(mv_dir ++ "metal_mv_test.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "mv", .module = mv }, .{ .name = "metal", .module = fake } } });
    b.step("test-dsv41-metal-mv-host", "DeepSeek-V4.1 Metal mv pipeline loading releases what it made when a later pipeline fails").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mv_root })).step);
    const tail = b.step("test-deepseek-v41-tail", "DeepSeek-V4.1 3-node disaggregated stage, C1 KV sync, C2 idle reconnect, A3 headless prefill, and Metal tail checks");
    tail.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = p.pkg, .filters = &.{ "EXL3 tail", "EXL3 stage" } })).step);
    tail.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = @import("dsv41_cuda.zig").module(b, b.graph.host, "cuda_test.zig", false), .filters = &.{ "EXL3 tail", "EXL3 stage" } })).step);
    tail.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = @import("dsv41_cuda.zig").module(b, b.graph.host, "device_host_test.zig", false), .filters = &.{ "EXL3 tail", "EXL3 stage" } })).step);
}

/// `test-dsv41-metal`: package, layer and forward checks on this GPU; `test-dsv41-metal-real`: a TF_DSV41_REAL layer.
pub fn steps(b: *std.Build, metal: *std.Build.Module, sources: *std.Build.Module, test_step: *std.Build.Step) void {
    const p = package(b, metal, sources, .Debug);
    publishedFixtures(b, p.pkg);
    const tests = b.createModule(.{
        .root_source_file = b.path("zig/tests/dsv41_metal/layer_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "dsv41_metal", .module = p.pkg }, .{ .name = "metal", .module = metal }, .{ .name = "dsv41", .module = p.host } },
    });
    // the package's own checks run with the default test step; its device suites run from their named steps
    const pkg_run = b.addRunArtifact(b.addTest(.{ .root_module = p.pkg }));
    test_step.dependOn(&pkg_run.step);
    b.step("test-dsv41-metal-host", "DeepSeek-V4.1 Metal: the package's host checks alone, no device run").dependOn(&pkg_run.step);
    const oqh_run = b.addRunArtifact(b.addTest(.{ .root_module = p.pkg, .filters = &.{ "oQh", "grouped wo_a" } }));
    oqh_run.has_side_effects = true; // a device run: never cached
    b.step("test-dsv41-oqh-contract", "DeepSeek-V4.1 Metal: oQh v2 kernels against the float64 contract reference, controls planted").dependOn(&oqh_run.step);
    const published = b.addRunArtifact(b.addTest(.{
        .root_module = p.pkg,
        .filters = &.{"published admission:"},
    }));
    b.step("test-dsv41-published-host", "Published EXL3/FP8 metadata admission and varied refusals").dependOn(&published.step);
    const step = b.step("test-dsv41-metal", "DeepSeek-V4.1 Metal layer and forward: float64 stages, rows at once == one at a time");
    // serve_lanes over the CPU twin, checked here so no CUDA step has to depend on the neutral served engine
    const lanes_test = b.createModule(.{
        .root_source_file = b.path("zig/src/families/deepseek_v41/serve_lanes_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "core", .module = p.host.import_table.get("core").? }, .{ .name = "engine_api", .module = p.host.import_table.get("engine_api").? }, .{ .name = "lanes", .module = p.host.import_table.get("lanes").? }, .{ .name = "tokenizer", .module = p.host.import_table.get("tokenizer").? }, .{ .name = "sessions", .module = p.host.import_table.get("sessions").? } },
    });
    const lanes_run = b.addRunArtifact(b.addTest(.{ .root_module = lanes_test }));
    test_step.dependOn(&lanes_run.step);
    step.dependOn(&lanes_run.step);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = tests }));
    run.has_side_effects = true; // a device run: never cached
    step.dependOn(&run.step);
    // the served tiny model: serve_test.zig, whose test block brings in steps_test.zig (prompts in steps)
    const vis_run = b.addRunArtifact(b.addTest(.{ .root_module = tests, .filters = &.{"dsv41 metal vision"} }));
    vis_run.has_side_effects = true;
    const vis_step = b.step("test-dsv41-metal-vision", "DeepSeek-V4.1 Metal vision: the tower against float64, image rows in prompts");
    vis_step.dependOn(&vis_run.step);
    const prepare_run = b.addRunArtifact(b.addTest(.{ .root_module = p.pkg, .filters = &.{"prepare"} }));
    const prepare_test_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/dsv41_metal/vision_prepare_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "dsv41_metal", .module = p.pkg }},
    });
    const prepare_test_run = b.addRunArtifact(b.addTest(.{ .root_module = prepare_test_mod }));
    const prepare_step = b.step("test-dsv41-metal-prepare", "DeepSeek-V4.1 Metal: image bytes to patches");
    prepare_step.dependOn(&prepare_run.step);
    prepare_step.dependOn(&prepare_test_run.step);
    // the served engine over the tiny model: LaneHost replies, drafts, the prompt cache, seeds, cancels
    const serve = b.createModule(.{
        .root_source_file = b.path("zig/tests/dsv41_metal/serve_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "dsv41_metal", .module = p.pkg }, .{ .name = "metal", .module = metal }, .{ .name = "dsv41", .module = p.host } },
    });
    serve.addImport("dsv41_serve_fixtures", p.host.import_table.get("dsv41_serve").?.import_table.get("dsv41_serve_fixtures").?);
    const serve_run = b.addRunArtifact(b.addTest(.{ .root_module = serve }));
    serve_run.has_side_effects = true;
    step.dependOn(&serve_run.step);
    const serve_step = b.step("test-dsv41-metal-serve", "DeepSeek-V4.1 Metal served through LaneHost: concurrent, drafted, cached, seeded, cancelled, in steps");
    serve_step.dependOn(&serve_run.step);
    const prompt_rows_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/dsv41_metal/prompt_rows_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "dsv41_metal", .module = p.pkg }, .{ .name = "metal", .module = metal }, .{ .name = "dsv41", .module = p.host } },
    });
    const prompt_rows_run = b.addRunArtifact(b.addTest(.{ .root_module = prompt_rows_mod }));
    prompt_rows_run.has_side_effects = true;
    b.step("test-dsv41-metal-prompt-rows", "DeepSeek-V4.1 Metal: prompt_logprobs capability, exact prompt rows, single-token prompt and cache bypass").dependOn(&prompt_rows_run.step);
    // the slots over one shared pool (TF_DSV41_POOL_TOKENS): runs slide down, a full pool waits, replies equal serial
    const pool_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/dsv41_metal/pool_serve_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "dsv41_metal", .module = p.pkg }, .{ .name = "metal", .module = metal }, .{ .name = "dsv41", .module = p.host } },
    });
    const pool_run = b.addRunArtifact(b.addTest(.{ .root_module = pool_mod }));
    pool_run.has_side_effects = true;
    b.step("test-dsv41-metal-pool", "DeepSeek-V4.1 Metal: slots sharing one pool of positions, bit-equal to unpooled serial").dependOn(&pool_run.step);
    const fsr_mod_test = b.createModule(.{ .root_source_file = b.path("zig/tests/dsv41_metal/fsr_test.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "dsv41_metal", .module = p.pkg }, .{ .name = "metal", .module = metal }, .{ .name = "dsv41", .module = p.host } } });
    const fsr_run = b.addRunArtifact(b.addTest(.{ .root_module = fsr_mod_test }));
    fsr_run.has_side_effects = true;
    b.step("test-dsv41-metal-fsr", "DeepSeek-V4.1 Metal: bounded uncached SSD expert pool equals resident 0-ULP on GPU").dependOn(&fsr_run.step);
    // the release-checkpoint steps (TF_DSV41_REAL) stay opt-in, so the umbrella holds the default device suites
    const all = b.step("test-dsv41-metal-all", "DeepSeek-V4.1 Metal: every device test step on this GPU (layer, served, vision)");
    all.dependOn(step);
    all.dependOn(serve_step);
    all.dependOn(vis_step);
    const fast = package(b, metal, sources, .ReleaseSafe);
    const real = b.createModule(.{
        .root_source_file = b.path("zig/tests/dsv41_metal/real_test.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "dsv41_metal", .module = fast.pkg }, .{ .name = "metal", .module = metal }, .{ .name = "dsv41", .module = fast.host } },
    });
    const real_run = b.addRunArtifact(b.addTest(.{ .root_module = real }));
    real_run.has_side_effects = true;
    b.step("test-dsv41-metal-real", "DeepSeek-V4.1 Metal: one release layer (TF_DSV41_REAL) against float64").dependOn(&real_run.step);
    // the same layer's decode timed (GPU span, host encode, per-dispatch classes) at release speed
    const quick = package(b, metal, sources, .ReleaseFast);
    const timing = b.createModule(.{
        .root_source_file = b.path("zig/tests/dsv41_metal/timing_real.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .imports = &.{ .{ .name = "dsv41_metal", .module = quick.pkg }, .{ .name = "metal", .module = metal }, .{ .name = "dsv41", .module = quick.host }, .{ .name = "kernel_sources", .module = sources } },
    });
    const timing_run = b.addRunArtifact(b.addTest(.{ .root_module = timing }));
    timing_run.has_side_effects = true;
    b.step("time-dsv41-metal-real", "DeepSeek-V4.1 Metal: one release layer's decode timed at 1 and 4 rows").dependOn(&timing_run.step);
    // synthetic layers of the release's shapes (no checkpoint): dispatch classes a row at 1-16 rows and 4 slots
    const synth = b.createModule(.{
        .root_source_file = b.path("zig/tests/dsv41_metal/timing_synth.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .imports = &.{ .{ .name = "dsv41_metal", .module = quick.pkg }, .{ .name = "metal", .module = metal }, .{ .name = "dsv41", .module = quick.host }, .{ .name = "kernel_sources", .module = sources } },
    });
    const synth_run = b.addRunArtifact(b.addTest(.{ .root_module = synth }));
    synth_run.has_side_effects = true;
    b.step("time-dsv41-metal-synth", "DeepSeek-V4.1 Metal: synthetic release-shape layers timed per row and dispatch class").dependOn(&synth_run.step);
    // the release's own vision tower (TF_DSV41_REAL_VISION) against float64
    const vreal = b.createModule(.{
        .root_source_file = b.path("zig/tests/dsv41_metal/vision_real_test.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "dsv41_metal", .module = fast.pkg }, .{ .name = "metal", .module = metal }, .{ .name = "dsv41", .module = fast.host } },
    });
    const vreal_run = b.addRunArtifact(b.addTest(.{ .root_module = vreal }));
    vreal_run.has_side_effects = true;
    b.step("test-dsv41-metal-vision-real", "DeepSeek-V4.1 Metal: the release's vision tower (TF_DSV41_REAL_VISION) against float64").dependOn(&vreal_run.step);
    // the tiny forward's round at 1, 2 and 4 slots on synthetic weights: dispatches, barriers and time
    const slots = b.createModule(.{
        .root_source_file = b.path("zig/tests/dsv41_metal/slots_time.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .imports = &.{ .{ .name = "dsv41_metal", .module = quick.pkg }, .{ .name = "metal", .module = metal }, .{ .name = "dsv41", .module = quick.host } },
    });
    const slots_run = b.addRunArtifact(b.addTest(.{ .root_module = slots }));
    slots_run.has_side_effects = true;
    b.step("time-dsv41-metal-slots", "DeepSeek-V4.1 Metal: the tiny forward's round at 1, 2 and 4 slots (dispatches, time)").dependOn(&slots_run.step);
    const ptime = b.createModule(.{
        .root_source_file = b.path("zig/tests/dsv41_metal/prompt_time.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "dsv41_metal", .module = fast.pkg }, .{ .name = "metal", .module = metal }, .{ .name = "dsv41", .module = fast.host } },
    });
    const ptime_run = b.addRunArtifact(b.addTest(.{ .root_module = ptime }));
    ptime_run.has_side_effects = true;
    b.step("test-dsv41-metal-prompt-time", "DeepSeek-V4.1 Metal: ms a stage of one release layer's prompt chunks (TF_DSV41_REAL)").dependOn(&ptime_run.step);
    const prompt_tensorops_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/dsv41_metal/prompt_tensorops_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "dsv41_metal", .module = p.pkg }, .{ .name = "metal", .module = metal }, .{ .name = "dsv41", .module = p.host }, .{ .name = "exl3_proj", .module = p.pkg.import_table.get("exl3_proj").? } },
    });
    const prompt_tensorops_run = b.addRunArtifact(b.addTest(.{ .root_module = prompt_tensorops_mod }));
    prompt_tensorops_run.has_side_effects = true;
    b.step("test-dsv41-metal-prompt-tensorops", "DeepSeek-V4.1 Metal: h5 TensorOps projection and paired EXL3 prompt parity").dependOn(&prompt_tensorops_run.step);
    // tensorfold-dsv41 over Metal: the native server with this family's lane engine (the CUDA pair's macOS twin)
    const exe = @import("dsv41_draft.zig").serverOn(b, b.graph.host, .ReleaseSafe, engine(b, metal, sources, .ReleaseFast));
    b.step("dsv41-metal-serve", "Install tensorfold-dsv41 over Metal (DeepSeek-V4.1 release checkpoints on this Mac)").dependOn(&b.addInstallArtifact(exe, .{}).step);
    const pocket_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/dsv41_metal/pocket_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "dsv41_metal", .module = p.pkg }, .{ .name = "metal", .module = metal }, .{ .name = "core", .module = p.host.import_table.get("core").? } },
    });
    const pocket_run = b.addRunArtifact(b.addTest(.{ .root_module = pocket_mod }));
    pocket_run.has_side_effects = true;
    b.step("test-dsv41-metal-pocket", "DeepSeek-V4.1 Metal: Living Weights shared-expert SwiGLU pocket GPU parity and shard restart").dependOn(&pocket_run.step);
    const sgmm_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/dsv41_metal/csa2_sgmm_test.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "dsv41_metal", .module = quick.pkg }, .{ .name = "metal", .module = metal }, .{ .name = "dsv41", .module = quick.host } },
    });
    const sgmm_run = b.addRunArtifact(b.addTest(.{ .root_module = sgmm_mod }));
    sgmm_run.has_side_effects = true;
    b.step("test-dsv41-csa2-sgmm", "DeepSeek-V4.1 Metal: pure Metal 3.2 simdgroup_matrix sparse CSA2 GPU parity and benchmark").dependOn(&sgmm_run.step);
    const bytes_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/dsv41_metal/turbo_bytes_test.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "dsv41_metal", .module = quick.pkg }, .{ .name = "metal", .module = metal }, .{ .name = "dsv41", .module = quick.host }, .{ .name = "kernel_sources", .module = sources } },
    });
    const exl3_exact_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/dsv41_metal/exl3_exact_dense_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "dsv41_metal", .module = p.pkg }, .{ .name = "metal", .module = metal }, .{ .name = "dsv41", .module = p.host }, .{ .name = "exl3_proj", .module = p.pkg.import_table.get("exl3_proj").? }, .{ .name = "kernel_sources", .module = sources } },
    });
    const exl3_exact_test = b.addTest(.{ .root_module = exl3_exact_mod });
    const exl3_exact_run = b.addRunArtifact(exl3_exact_test);
    exl3_exact_run.has_side_effects = true;
    b.step("test-dsv41-metal-exl3-exact", "DeepSeek-V4.1 Metal: TF_DSV41_EXL3_EXACT against the default lane bit for bit at 1..16 rows on every dense shape, with controls, and decode's call sites with the switch off and on").dependOn(&exl3_exact_run.step);
    b.step("compile-dsv41-metal-exl3-exact", "DeepSeek-V4.1 Metal: compile the TF_DSV41_EXL3_EXACT device test without running it").dependOn(&exl3_exact_test.step);
    const exl3_round_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/dsv41_metal/exl3_round_dense_test.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "dsv41_metal", .module = p.pkg }, .{ .name = "metal", .module = metal }, .{ .name = "dsv41", .module = p.host }, .{ .name = "exl3_proj", .module = p.pkg.import_table.get("exl3_proj").? }, .{ .name = "kernel_sources", .module = sources } },
    });
    const exl3_round_test = b.addTest(.{ .root_module = exl3_round_mod });
    const exl3_round_run = b.addRunArtifact(exl3_round_test);
    exl3_round_run.has_side_effects = true;
    b.step("test-dsv41-metal-exl3-round", "DeepSeek-V4.1 Metal: TF_DSV41_EXL3_ROUND against a big-integer host sum at every row count from 1 to 256, with controls, and decode's and a prompt's call sites on a 6 and 8 bpw mcg fixture").dependOn(&exl3_round_run.step);
    b.step("compile-dsv41-metal-exl3-round", "DeepSeek-V4.1 Metal: compile the TF_DSV41_EXL3_ROUND device test without running it").dependOn(&exl3_round_test.step);
    const bytes_run = b.addRunArtifact(b.addTest(.{ .root_module = bytes_mod }));
    bytes_run.has_side_effects = true;
    b.step("test-dsv41-turbo-bytes", "DeepSeek-V4.1 Metal: each M5+ turbo decode launch writes the bytes of the launches it replaces").dependOn(&bytes_run.step);
}
