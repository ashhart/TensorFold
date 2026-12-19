//! Drama host tests and code generation without CUDA, model weights or a Metal compiler.
const std = @import("std");

pub fn compile(b: *std.Build, step: *std.Build.Step, family: *std.Build.Module, name: []const u8) void {
    const obj = b.addObject(.{ .name = name, .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/drama_compile.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{.{ .name = "drama3", .module = family }},
    }) });
    step.dependOn(&obj.step);
    const tool = b.createModule(.{ .root_source_file = b.path("zig/src/families/drama3/generate.zig"), .target = b.graph.host, .link_libc = true });
    tool.addImport("drama3", family);
    tool.addImport("core", family.import_table.get("core").?);
    const wrapper = b.createModule(.{ .root_source_file = b.path("zig/tests/drama_tool_compile.zig"), .target = b.graph.host, .link_libc = true });
    wrapper.addImport("drama_generate", tool);
    step.dependOn(&b.addObject(.{ .name = b.fmt("{s}_tool", .{name}), .root_module = wrapper }).step);
}

pub fn native(b: *std.Build, step: *std.Build.Step, family: *std.Build.Module, core: *std.Build.Module, api: *std.Build.Module, cuda: ?*std.Build.Module, name: []const u8) void {
    const mod = b.createModule(.{ .root_source_file = b.path("zig/src/native/drama_compile.zig"), .target = b.graph.host, .link_libc = true });
    mod.addImport("drama3", family);
    mod.addImport("core", core);
    mod.addImport("engine_api", api);
    if (family.import_table.get("metal")) |runtime| mod.addImport("metal", runtime);
    if (cuda) |c| mod.addImport("cuda", c);
    step.dependOn(&b.addObject(.{ .name = name, .root_module = mod }).step);
    const tests = b.addTest(.{ .root_module = mod, .filters = &.{ "native silence guard:", "drama reference cache:", "drama voice encode:", "drama admission:", "drama codec:" } });
    step.dependOn(&b.addRunArtifact(tests).step);
}

pub fn metal(b: *std.Build, core: *std.Build.Module, api: *std.Build.Module) void {
    if (b.graph.host.result.os.tag != .macos) return;
    const runtime = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = b.graph.host });
    runtime.linkFramework("Metal", .{});
    runtime.linkFramework("Foundation", .{});
    runtime.linkSystemLibrary("objc", .{});
    const bytes = b.addWriteFiles().add("drama3_host_metallib.zig", "pub const bytes: []const u8 = &.{};\n");
    const family = b.createModule(.{
        .root_source_file = b.path("zig/src/families/drama3/drama3_metal.zig"),
        .target = b.graph.host,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = runtime }, .{ .name = "core", .module = core }, .{ .name = "drama3_metallib", .module = b.createModule(.{ .root_source_file = bytes }) } },
    });
    const step = b.step("check-drama-metal-host", "Compile Drama's Metal host entry points without compiling shaders");
    compile(b, step, family, "drama_metal_host");
    native(b, step, family, core, api, null, "drama_metal_native_host");
    const quant = b.addRunArtifact(b.addTest(.{
        .root_module = family,
        .filters = &.{ "NVFP4", "expert metadata", "independent scalar reference", "CFG" },
    }));
    b.step("test-drama-metal-quant-host", "Packed expert formats, pruning and CFG state without GPU execution").dependOn(&quant.step);
}

/// Every codec binding (CUDA for the host, Metal for aarch64-macos) compiled against codec_net.zig's schedules.
pub fn bindings(b: *std.Build, all: *std.Build.Step, cuda_family: *std.Build.Module) void {
    const step = b.step("check-drama-codec-bindings", "Compile Drama's codec schedules over every backend's binding");
    const mac = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos });
    const runtime = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = mac });
    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = mac, .link_libc = true });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = mac, .link_libc = true });
    core.addImport("tokenizer", tokenizer);
    const bytes = b.addWriteFiles().add("drama3_bindings_metallib.zig", "pub const bytes: []const u8 = &.{};\n");
    const metal_family = b.createModule(.{
        .root_source_file = b.path("zig/src/families/drama3/drama3_metal.zig"),
        .target = mac,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = runtime }, .{ .name = "core", .module = core }, .{ .name = "drama3_metallib", .module = b.createModule(.{ .root_source_file = bytes }) } },
    });
    for ([_]struct { []const u8, *std.Build.Module }{ .{ "cuda", cuda_family }, .{ "metal", metal_family } }) |e| {
        const root = b.createModule(.{
            .root_source_file = b.path("zig/tests/drama_codec_bindings.zig"),
            .target = e[1].resolved_target,
            .optimize = .debug,
            .link_libc = true,
            .imports = &.{.{ .name = "drama3", .module = e[1] }},
        });
        step.dependOn(&b.addObject(.{ .name = b.fmt("drama_codec_{s}", .{e[0]}), .root_module = root }).step);
    }
    all.dependOn(step);
}

/// Drama's prompt plan on the host: the single-row default and the opt-in batched plan.
pub fn plan(b: *std.Build, family: *std.Build.Module, core: *std.Build.Module, api: *std.Build.Module, cuda: *std.Build.Module) void {
    const host = b.createModule(.{ .root_source_file = b.path("zig/src/native/drama_host.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "drama3", .module = family }, .{ .name = "core", .module = core }, .{ .name = "engine_api", .module = api }, .{ .name = "cuda", .module = cuda } } });
    const tool = b.createModule(.{ .root_source_file = b.path("zig/src/families/drama3/generate.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "drama3", .module = family }, .{ .name = "core", .module = core } } });
    const plan_module = b.createModule(.{ .root_source_file = b.path("zig/tests/drama_prefill_plan.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "drama3", .module = family }, .{ .name = "drama_host", .module = host }, .{ .name = "drama_generate", .module = tool } } });
    const step = b.step("test-drama-prefill-host", "Drama 3's prompt prefill plan: the single-row default and the opt-in batched plan");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = plan_module })).step);
}

/// Drama's family module over a runtime and the core; its tests run on the host with mocked CUDA waits.
pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/families/drama3/drama3.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core } } });
}

/// Drama's CUDA-side host steps (its tests, the owners' filter, the CUDA entry points compiled); returns its module.
pub fn hostTests(b: *std.Build, step: *std.Build.Step, cuda: *std.Build.Module, core: *std.Build.Module) *std.Build.Module {
    const budget = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/native/drama_budget.zig"),
        .target = b.graph.host,
    }) }));
    step.dependOn(&budget.step);
    const drama3 = module(b, b.graph.host, .debug, cuda, core);
    compile(b, b.step("check-drama-cuda-host", "Compile Drama CUDA GPU entry points without running them"), drama3, "drama_cuda_host");
    b.step("test-drama-owner", "Drama's real Tts and Codec owners with mocked CUDA waits").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = drama3, .filters = &.{"drama owner:"} })).step);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = drama3 }));
    run.has_side_effects = true;
    step.dependOn(&run.step);
    b.step("test-drama-host", "Drama shared config, prompt and WAV host tests").dependOn(&run.step);
    return drama3;
}
