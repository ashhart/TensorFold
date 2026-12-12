const std = @import("std");
const Build = std.Build;

pub fn hosts(b: *Build, test_step: *Build.Step, target: Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) void {
    const umbrella = b.step("test-forced-path-host", "Run the complete host suite and generated forced-path coverage");
    umbrella.dependOn(test_step);

    const table_tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/platform/forced_path_switches_test.zig"),
        .target = target,
        .optimize = optimize,
    }) });
    const table_run = b.addRunArtifact(table_tests);
    const table_step = b.step("test-forced-path-table-host", "Parse every generated strict environment literal");
    table_step.dependOn(&table_run.step);
    test_step.dependOn(table_step);

    const orchestrator = b.addSystemCommand(&.{ "python3", "-m", "unittest", "-v", "forced_path_switches_test", "forced_path_serve_test", "forced_path_cache_test", "forced_path_tail_test" });
    orchestrator.setCwd(b.path("tools/zig"));
    orchestrator.setEnvironmentVariable("PYTHONDONTWRITEBYTECODE", "1");
    orchestrator.has_side_effects = true;
    const orchestrator_step = b.step("test-forced-path-orchestrator-host", "Check generation and exact native orchestration without devices");
    orchestrator_step.dependOn(&orchestrator.step);
    test_step.dependOn(orchestrator_step);

    const drift = b.addSystemCommand(&.{ "python3", "tools/zig/forced_path_switches.py", "--check" });
    drift.setCwd(b.path("."));
    drift.has_side_effects = true;
    const drift_step = b.step("test-forced-path-generator-host", "Reject stale generated switch tables");
    drift_step.dependOn(&drift.step);
    test_step.dependOn(drift_step);
}

pub fn qwenHost(b: *Build, cuda: *Build.Module, mods: anytype, step: *Build.Step) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/qwen35_forced_path_host.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "forced_path_switches", .module = b.createModule(.{ .root_source_file = b.path("zig/src/platform/forced_path_switches.zig"), .target = b.graph.host }) },
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = mods.core },
            .{ .name = "lanes", .module = mods.lanes },
            .{ .name = "living", .module = mods.living },
            .{ .name = "qwen35", .module = mods.qwen35 },
            .{ .name = "qwen_vision", .module = mods.qwen_vision },
            .{ .name = "stage", .module = mods.qwen35.import_table.get("stage").? },
            .{ .name = "engine_api", .module = mods.qwen35.import_table.get("engine_api").? },
        },
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    run.has_side_effects = true;
    const forced = b.step("test-qwen35-forced-path-host", "Qwen table values, seeded host outputs and recording dispatch without devices");
    forced.dependOn(&run.step);
    step.dependOn(forced);
}

fn deviceRoot(b: *Build, target: Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, path: []const u8, backend: []const u8, shared_switches: ?*Build.Module) *Build.Module {
    const selected = b.addOptions();
    selected.addOption([]const u8, "name", backend);
    const switches = shared_switches orelse b.createModule(.{ .root_source_file = b.path("zig/src/platform/forced_path_switches.zig"), .target = target });
    const root = b.createModule(.{
        .root_source_file = b.path(path),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "forced_path_switches", .module = switches }},
    });
    root.addOptions("forced_path_backend", selected);
    return root;
}

fn deviceTarget(b: *Build, family: []const u8, backend: []const u8, root: *Build.Module, server: *Build.Step.Compile) *Build.Step {
    const exe = b.addExecutable(.{ .name = b.fmt("tf-{s}-forced-path-{s}", .{ family, backend }), .root_module = root });
    const compile = b.step(b.fmt("compile-{s}-forced-path-{s}", .{ family, backend }), b.fmt("Compile the real {s} forced-path runner without device execution", .{backend}));
    compile.dependOn(&exe.step);
    const run = b.addSystemCommand(&.{"python3"});
    run.setCwd(b.path("."));
    run.addFileArg(b.path("tools/zig/forced_path_serve.py"));
    run.addArgs(&.{ "--family", family, "--backend", backend, "--table" });
    run.addFileArg(b.path(b.fmt("tools/zig/forced_path_{s}.json", .{family})));
    run.addArg("--device-root");
    run.addArtifactArg(exe);
    run.addArg("--binary");
    run.addArtifactArg(server);
    run.addArg("--checkpoint");
    run.addPassthruArgs();
    const step = b.step(b.fmt("device-{s}-{s}", .{ family, backend }), b.fmt("Sweep every generated {s}/{s} arm; pass checkpoint after --", .{ family, backend }));
    step.dependOn(&run.step);
    return step;
}

pub fn cudaDevices(b: *Build, target: Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *Build.Module, mods: anytype, server: *Build.Step.Compile) void {
    const qwen = deviceRoot(b, target, optimize, "zig/qwen35_forced_path_device.zig", "cuda", null);
    qwen.addImport("cuda", cuda);
    qwen.addImport("core", mods.core);
    for (mods.qwen35.import_table.keys()) |name| qwen.addImport(name, mods.qwen35.import_table.get(name).?);
    const inkling = deviceRoot(b, target, optimize, "zig/inkling2_forced_path_device.zig", "cuda", null);
    inkling.addImport("cuda", cuda);
    inkling.addImport("core", mods.core);
    inkling.addImport("lanes", mods.lanes);
    backendModule(b, qwen, target, optimize, "forced_qwen_device", "zig/src/families/qwen3_5/forced_path_device.zig");
    inkling.addImport("forced_tfq3_fixture", b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/tfq3_test_data.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "cuda", .module = cuda }},
    }));
    backendModule(b, inkling, target, optimize, "forced_inkling_device", "zig/src/families/inkling2/cuda_forced_path_device.zig");
    _ = deviceTarget(b, "qwen35", "cuda", qwen, server);
    _ = deviceTarget(b, "inkling2", "cuda", inkling, server);
}

pub fn hipDevices(b: *Build, target: Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, engine: anytype, server: *Build.Step.Compile) void {
    const inkling = deviceRoot(b, target, optimize, "zig/inkling2_forced_path_device.zig", "hip", null);
    inkling.addImport("hip", engine.hip);
    inkling.addImport("core", engine.hip.import_table.get("core").?);
    inkling.addImport("lanes", engine.lanes);
    backendModule(b, inkling, target, optimize, "forced_inkling_device", "zig/src/families/inkling2/cuda_forced_path_device.zig");
    _ = deviceTarget(b, "inkling2", "hip", inkling, server);
}

fn metalImports(root: *Build.Module, mods: anytype) void {
    root.addImport("forced_inkling_device", mods.engine);
    root.addImport("forced_qwen_device", mods.engine);
    mods.engine.addImport("forced_path_switches", root.import_table.get("forced_path_switches").?);
    root.addImport("metal", mods.metal);
    root.addImport("core", mods.engine);
    root.addImport("lanes", mods.lanes);
    root.addImport("kernel_sources", mods.sources);
    for (mods.engine.import_table.keys()) |name| {
        if (!std.mem.eql(u8, name, "core")) root.addImport(name, mods.engine.import_table.get(name).?);
    }
}

pub fn metalDevices(b: *Build, target: Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, mods: anytype, server: *Build.Step.Compile) void {
    const switches = b.createModule(.{ .root_source_file = b.path("zig/src/platform/forced_path_switches.zig"), .target = target });
    const qwen = deviceRoot(b, target, optimize, "zig/qwen35_forced_path_device.zig", "metal", switches);
    metalImports(qwen, mods);
    const inkling = deviceRoot(b, target, optimize, "zig/inkling2_forced_path_device.zig", "metal", switches);
    metalImports(inkling, mods);
    _ = deviceTarget(b, "qwen35", "metal", qwen, server);
    _ = deviceTarget(b, "inkling2", "metal", inkling, server);
}

pub fn vulkanDevices(b: *Build, target: Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, mods: anytype, server: *Build.Step.Compile) void {
    const qwen = deviceRoot(b, target, optimize, "zig/qwen35_forced_path_device.zig", "vulkan", null);
    qwen.addImport("qwen35_vulkan", mods.qwen35_vulkan);
    qwen.addImport("qwen35_shaders", mods.qwen35_shaders);
    qwen.addImport("vulkan", mods.qwen35_vulkan.import_table.get("vulkan").?);
    qwen.addImport("core", mods.core);
    qwen.addImport("lanes", mods.engine_api.import_table.get("lanes").?);
    qwen.addImport("engine_api", mods.engine_api);
    backendModule(b, qwen, target, optimize, "forced_qwen_device", "zig/src/families/qwen3_5/forced_path_device.zig");
    _ = deviceTarget(b, "qwen35", "vulkan", qwen, server);
}

/// Analyze the real entry points outside std.testing; no GPU/framework call runs.
pub fn compileMetal(b: *Build, target: Build.ResolvedTarget, mods: anytype) void {
    const root = deviceRoot(b, target, .debug, "zig/forced_path_metal_compile.zig", "metal", null);
    metalImports(root, mods);
    const object = b.addObject(.{ .name = "forced-path-metal", .root_module = root });
    _ = object.getEmittedBin();
    b.step("compile-forced-path-metal-host", "Compile actual Metal forced-path entry points without linking or devices").dependOn(&object.step);
}

fn backendModule(b: *Build, root: *Build.Module, target: Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, name: []const u8, path: []const u8) void {
    const mod = b.createModule(.{ .root_source_file = b.path(path), .target = target, .optimize = optimize, .link_libc = true });
    for (root.import_table.keys()) |key| mod.addImport(key, root.import_table.get(key).?);
    root.addImport(name, mod);
}
