//! Runtime source assembly is device-free; the compiler gate requires a device and submits no work.
const std = @import("std");

fn inventoryModule(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module) *std.Build.Module {
    const target = metal.resolved_target orelse b.graph.host;
    const assembly = b.createModule(.{ .root_source_file = b.path("zig/runtime_sources/assembly_metal.zig"), .imports = &.{.{ .name = "real_metal", .module = metal }} });
    const inventory = b.createModule(.{ .root_source_file = b.path("zig/metal_runtime_inventory.zig"), .target = target, .optimize = .debug, .link_libc = true });
    inventory.addImport("flashnext_sources", b.createModule(.{ .root_source_file = b.path("zig/qwen4_flashnext_sources.zig"), .target = target, .optimize = .debug, .link_libc = true }));
    // sys.wire attaches this import to tensorfold after the inventory is assembled.
    inventory.addImport("flashnext_memory", b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/load_memory.zig"), .target = target }));
    var imports = engine.import_table.iterator();
    while (imports.next()) |entry| {
        // one file one module: inventory path-imports tensorfold.zig, so the dflash module bound to it stays out
        if (!std.mem.eql(u8, entry.key_ptr.*, "dflash") and entry.value_ptr.*.import_table.get("core") != engine) inventory.addImport(entry.key_ptr.*, entry.value_ptr.*);
    }
    inventory.addImport("dflash", b.createModule(.{ .root_source_file = b.path("zig/src/families/dflash/root.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "core", .module = inventory }, .{ .name = "metal", .module = assembly } } }));
    if (!inventory.import_table.contains("engine_api")) {
        const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .link_libc = true });
        api.addImport("lanes", engine.import_table.get("lanes").?);
        inventory.addImport("engine_api", api);
    }
    inventory.addImport("metal", assembly);
    inventory.addImport("core", inventory);
    inventory.addImport("exl3_quant", @import("exl3_quant.zig").engineModule(b, target, .debug, assembly, engine.import_table.get("kernel_sources").?, inventory));
    if (inventory.import_table.contains("exl3_proj")) inventory.addImport("exl3_proj", inventory);
    inline for (.{ "bf16_topk_gpu", "tree_round_gpu", "tree_commit_gpu", "draft_ops" }, .{ "bf16_topk_sources", "tree_round_sources", "tree_commit_sources", "draft_ops_sources" }) |owner, name| {
        inventory.addImport(name, engine.import_table.get(owner).?.import_table.get(name).?);
    }
    inventory.addImport("h3_kernels", b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/h3/kernels.zig") }));
    return inventory;
}

fn sharedInventoryTest(b: *std.Build, inventory: *std.Build.Module) *std.Build.Step.Compile {
    const zero_frame = (inventory.resolved_target orelse b.graph.host).result.os.tag == .macos;
    const gen = b.addExecutable(.{
        .name = if (zero_frame) "metal-inventory-runner-macos" else "metal-inventory-runner-filter",
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/build/test_runner_source.zig"),
            .target = b.graph.host,
            .optimize = .debug,
        }),
    });
    const run = b.addRunArtifact(gen);
    run.addFileArg(std.Build.LazyPath.zig_lib.path(b, "compiler/test_runner.zig"));
    const out = run.addOutputFileArg(if (zero_frame) "metal_runner_macos.zig" else "metal_runner_filter.zig");
    run.addArg(if (zero_frame) "--zero-frame" else "--filter-only");
    // Compile once with the superset filter so engine tests stay excluded while modeSteps filters at runtime.
    return b.addTest(.{
        .root_module = inventory,
        .filters = &.{"Metal runtime source"},
        .test_runner = .{ .path = out, .mode = .server },
    });
}

fn coverageSteps(b: *std.Build, inventory_test: *std.Build.Step.Compile, host_tests: *std.Build.Step) *std.Build.Step {
    const reg = b.step("test-metal-source-registry-host", "Every exported Metal source is assembled or explicitly excluded");
    for (@import("shard_helper.zig").attach(b, reg, inventory_test, 4)) |run| host_tests.dependOn(&run.step);
    return reg;
}

fn modeSteps(b: *std.Build, inventory_test: *std.Build.Step.Compile, host_tests: *std.Build.Step) *std.Build.Step.Run {
    const run = b.addRunArtifact(inventory_test);
    run.addArg("--tf-filter=Metal runtime source modes:");
    host_tests.dependOn(&run.step);
    b.step("test-metal-runtime-source-modes-host", "Runtime libraries match their loaders' device capability gates").dependOn(&run.step);
    return run;
}

const Loader = struct { host: *std.Build.Step.Compile, run: *std.Build.Step.Run };
fn loaderSteps(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module, host_tests: *std.Build.Step) Loader {
    const target = metal.resolved_target orelse b.graph.host;
    const recording = b.createModule(.{ .root_source_file = b.path("zig/lfm2_recording_metal.zig"), .imports = &.{.{ .name = "real_metal", .module = metal }} });
    const loader_host = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/lfm2_runtime_sources_host.zig"),
        .target = target,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = recording },
            .{ .name = "kernel_sources", .module = engine.import_table.get("kernel_sources").? },
        },
    }), .filters = &.{"LFM2 runtime inventory:"} });
    const loader_run = b.addRunArtifact(loader_host);
    host_tests.dependOn(&loader_run.step);
    b.step("test-lfm2-runtime-sources-host", "LFM2 source inventory equals its recording loader without a device").dependOn(&loader_run.step);
    return .{ .host = loader_host, .run = loader_run };
}

pub fn hostSteps(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module, host_tests: *std.Build.Step) void {
    _ = loaderSteps(b, metal, engine, host_tests);
    @import("exl3_walk_host.zig").compileRunner(b, metal, engine);
    const inventory = inventoryModule(b, metal, engine);
    const inventory_test = sharedInventoryTest(b, inventory);
    _ = modeSteps(b, inventory_test, host_tests);
    const coverage = coverageSteps(b, inventory_test, host_tests);
    lintSteps(b, inventory, coverage, host_tests);
}
pub fn steps(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module, host_tests: *std.Build.Step) void {
    const loader = loaderSteps(b, metal, engine, host_tests);
    const target = metal.resolved_target orelse b.graph.host;
    @import("exl3_walk_host.zig").compileRunner(b, metal, engine);
    const inventory = inventoryModule(b, metal, engine);
    const inventory_test = sharedInventoryTest(b, inventory);
    const mode_run = modeSteps(b, inventory_test, host_tests);
    const coverage_run = coverageSteps(b, inventory_test, host_tests);
    lintSteps(b, inventory, coverage_run, host_tests);
    const root = b.createModule(.{
        .root_source_file = b.path("zig/metal_runtime_sources_test.zig"),
        .target = target,
        .optimize = .debug,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "inventory", .module = inventory } },
    });
    const options = b.addOptions();
    options.addOption([]const u8, "family", b.option([]const u8, "metal-source-family", "Diagnostic family prefix; empty compiles all libraries") orelse "");
    root.addOptions("source_options", options);
    const tests = b.addTest(.{ .root_module = root, .filters = &.{"Metal runtime source compile gate:"} });
    const run = b.addRunArtifact(tests);
    run.has_side_effects = true;
    const step = b.step("test-metal-runtime-sources", "Compile every family's runtime source libraries; device required, no dispatch");
    step.dependOn(&loader.run.step);
    step.dependOn(&mode_run.step);
    step.dependOn(coverage_run);
    step.dependOn(&run.step);
    b.step("test-metal-compile", "Compile every runtime Metal source with a planted compiler-error control").dependOn(step);
    b.step("test-nemotron-prefill-metal-sources", "Alias for the complete runtime Metal source compiler gate").dependOn(step);
    const loader_object = b.addTest(.{ .root_module = loader.host.root_module, .filters = &.{"LFM2 runtime inventory:"}, .emit_object = true });
    const sources_object = b.addTest(.{ .root_module = root, .filters = &.{"Metal runtime source compile gate:"}, .emit_object = true });
    _ = loader_object.getEmittedBin();
    _ = sources_object.getEmittedBin();
    const compile_step = b.step("build-metal-runtime-sources", "Compile both runtime Metal source test objects without linking or execution");
    compile_step.dependOn(&loader_object.step);
    compile_step.dependOn(&sources_object.step);
    const emit_root = b.createModule(.{
        .root_source_file = b.path("zig/metal_runtime_sources_emit.zig"),
        .target = target,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{.{ .name = "inventory", .module = inventory }},
    });
    const emit = b.addExecutable(.{ .name = "tf-metal-runtime-sources", .root_module = emit_root });
    const emit_run = b.addRunArtifact(emit);
    emit_run.addArgs(b.option([]const []const u8, "source-args", "DIR UNITS (0|1), optional gen=N and os=N in either order") orelse &.{ "zig-out/runtime-metal-sources", "0" });
    b.step("emit-metal-runtime-sources", "Write the assembled runtime libraries without opening a device").dependOn(&emit_run.step);
    attachOffline(b, metal, engine);
}

fn offlineSteps(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module, all: *std.Build.Step) void {
    const target = metal.resolved_target orelse b.graph.host;
    const inventory = inventoryModule(b, metal, engine);
    const emit_root = b.createModule(.{
        .root_source_file = b.path("zig/metal_runtime_sources_emit.zig"),
        .target = target,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{.{ .name = "inventory", .module = inventory }},
    });
    const emitter = b.addExecutable(.{ .name = "tf-metal-runtime-compile-sources", .root_module = emit_root });
    const version = @import("metal_targets.zig").mlxMetalStd(b);
    for (@import("gpu_targets.zig").apple) |gpu| {
        const directory = b.pathJoin(&.{ "zig-out/compile-kernels", gpu.name });
        const emit = b.addRunArtifact(emitter);
        emit.has_side_effects = true;
        emit.addArgs(&.{ directory, if (gpu.tensor_units) "1" else "0", b.fmt("gen={d}", .{gpu.generation}) });
        const compile = b.addSystemCommand(&.{ "python3", "tools/zig/gpu_compile.py", "metal", gpu.name, directory });
        compile.has_side_effects = true;
        compile.step.dependOn(&emit.step);
        all.dependOn(&compile.step);
        const control = b.addSystemCommand(&.{
            "python3",                     "tools/zig/gpu_compile.py", "expect-failure",                   "zig/tests/gpu_compile_control.metal", gpu.name,
            "--",                          "xcrun",                    "-sdk",                             "macosx",                              "metal",
            b.fmt("-std={s}", .{version}), "-fmetal-math-mode=safe",   "-fmetal-math-fp32-functions=fast", "-c",
        });
        control.addFileArg(b.path("zig/tests/gpu_compile_control.metal"));
        control.addArg("-o");
        _ = control.addOutputFileArg(b.fmt("planted-{s}.air", .{gpu.name})); // its directory made by the build
        control.has_side_effects = true;
        all.dependOn(&control.step);
    }
}

fn attachOffline(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module) void {
    const all = b.top_level_steps.get("compile-kernels-all") orelse @panic("compile-kernels-all must be registered before Metal setup");
    if (b.graph.host.result.os.tag != .macos) return;
    if (b.runFallible(&.{ "xcrun", "-sdk", "macosx", "-f", "metal" }, .{ .stderr_behavior = .ignore }) != .success) {
        all.step.dependOn(&b.addSystemCommand(&.{ "python3", "tools/zig/gpu_compile.py", "skip", "Metal: macOS metal compiler not found" }).step);
        return;
    }
    offlineSteps(b, metal, engine, &all.step);
}

fn lintSteps(b: *std.Build, inventory: *std.Build.Module, coverage: *std.Build.Step, host_tests: *std.Build.Step) void {
    const python = @import("python.zig").find(b);
    const root = b.createModule(.{ .root_source_file = b.path("zig/metal_runtime_sources_emit.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "inventory", .module = inventory }} });
    const emit = b.addExecutable(.{ .name = "tf-metal-lint-sources", .root_module = root });
    const fixtures = std.Build.Step.Run.create(b, "Metal lint regression fixtures");
    fixtures.addFileArg(python);
    fixtures.addArg("-B");
    fixtures.addFileArg(b.path("tools/zig/test_metal_lint.py"));
    fixtures.addFileInput(b.path("tools/zig/metal_lint.py"));
    fixtures.addFileInput(b.path("tools/zig/metal_lint_preprocess.py"));
    inline for (.{ "threadgroup", "inputs", "inverse" }) |name|
        fixtures.addFileInput(b.path(b.fmt("tools/zig/fixtures/metal_lint/{s}.metal", .{name})));
    const check = std.Build.Step.Run.create(b, "Assembled Metal lint");
    check.addFileArg(python);
    check.addArg("-B");
    check.addFileArg(b.path("tools/zig/metal_lint.py"));
    check.addFileInput(b.path("tools/zig/metal_lint_preprocess.py"));
    check.step.dependOn(&fixtures.step);
    inline for (.{ .{ "0", "26" }, .{ "1", "26" }, .{ "1", "27" } }) |mode| {
        const run = b.addRunArtifact(emit);
        const directory = run.addOutputDirectoryArg(b.fmt("metal-lint-{s}-{s}", .{ mode[0], mode[1] }));
        run.addArgs(&.{ mode[0], b.fmt("os={s}", .{mode[1]}) });
        check.addDirectoryArg(directory);
    }
    check.addArg("--report");
    _ = check.addOutputFileArg("metal-lint.json");
    const gate = b.step("test-metal-lint-host", "Lint all assembled runtime Metal libraries without an Apple compiler or GPU");
    gate.dependOn(coverage);
    gate.dependOn(&check.step);
    host_tests.dependOn(gate);
}
