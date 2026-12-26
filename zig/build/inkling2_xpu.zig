//! Inkling 2 Mini's XPU package in the build: its module and its host regressions.
const std = @import("std");

/// The family's XPU package (config and the open's refusal) for the lane host.
pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/xpu.zig"), .target = target, .optimize = optimize, .link_libc = true });
}

/// The server build's forward: its core, the xpu package, lanes and the card's images (with the DPAS engines).
pub fn engine(mod: *std.Build.Module, core: *std.Build.Module, xpu: *std.Build.Module, lanes: *std.Build.Module, images: *std.Build.Module) void {
    mod.addImport("core", core);
    mod.addImport("lanes", lanes);
    mod.addImport("xpu", xpu);
    mod.addImport("xpu_inkling2_images", images);
}

/// The package as the source tests import it, and the lane host's construction test over that module.
pub fn hostSources(b: *std.Build, sources: *std.Build.Module, step: *std.Build.Step, core: *std.Build.Module, xpu: *std.Build.Module, lanes: *std.Build.Module) void {
    const mod = module(b, b.graph.host, .Debug);
    engine(mod, core, xpu, lanes, b.createModule(.{ .root_source_file = b.addWriteFiles().add("xpu_inkling2_images.zig", "") }));
    sources.addImport("inkling2_xpu", mod);
    if (b.graph.host.result.os.tag == .windows) return; // the lane host reaches the POSIX loader
    const run = b.addRunArtifact(b.addTest(.{ .root_module = sources, .filters = &.{"inkling2 host:"} }));
    b.step("test-inkling2-xpu-lane-host", "Inkling 2 XPU lane host construction under every allocation failure, without devices").dependOn(&run.step);
    step.dependOn(&run.step);
}

/// The package's own regressions, with no device and no Level Zero.
pub fn hostTests(b: *std.Build, step: *std.Build.Step) void {
    const run = b.addRunArtifact(b.addTest(.{ .root_module = module(b, b.graph.host, .Debug) }));
    b.step("test-inkling2-xpu-host", "Inkling 2 Mini XPU package: the open's refusal, without devices").dependOn(&run.step);
    step.dependOn(&run.step);
    const draw = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/families/inkling2/xpu_draw.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{.{ .name = "lanes", .module = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true }) }},
    }) }));
    b.step("test-inkling2-xpu-draw-host", "Inkling 2 XPU host draw: the whole row and wide top_k equal the sorted scan, in linear time").dependOn(&draw.step);
    step.dependOn(&draw.step);
    const attention = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/xpu_attention.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true }) }));
    b.step("test-inkling2-xpu-attention-host", "Inkling 2 XPU attention plan: chunks, tiles, refusals and the recorded launches, without devices").dependOn(&attention.step);
    step.dependOn(&attention.step);
    const glue = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/xpu_glue.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true }) }));
    b.step("test-inkling2-xpu-glue-host", "Inkling 2 XPU glue plan: geometry, tiles, refusals and the recorded launches, without devices").dependOn(&glue.step);
    step.dependOn(&glue.step);
    const experts = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/xpu_experts.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true }) }));
    b.step("test-inkling2-xpu-experts-host", "Inkling 2 XPU experts plan and weight layout: geometry, refusals and the tile order, without devices").dependOn(&experts.step);
    step.dependOn(&experts.step);
    const experts_config = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/xpu_experts_config.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true }) }));
    b.step("test-inkling2-xpu-experts-config-host", "Inkling 2 XPU experts geometry from Mini, the tiny Mini and the tiny checkpoint configs").dependOn(&experts_config.step);
    step.dependOn(&experts_config.step);
    const loop = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/xpu_loop.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true }) }));
    b.step("test-inkling2-xpu-loop-host", "Inkling 2 XPU loop plan: geometry, gate and message launches and their refusals, without devices").dependOn(&loop.step);
    step.dependOn(&loop.step);
    const weights = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/families/inkling2/xpu_weights.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "core", .module = fullCore(b, b.graph.host) }},
    }) }));
    b.step("test-inkling2-xpu-weights-host", "Inkling 2 XPU text weights: one arena, joined projections, refusals, over a recording device").dependOn(&weights.step);
    step.dependOn(&weights.step);
    const forward = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/families/inkling2/xpu_forward_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "core", .module = fullCore(b, b.graph.host) }},
    }) }));
    b.step("test-inkling2-xpu-forward-host", "Inkling 2 XPU forward: the 48 visits in the engine order over a recording device").dependOn(&forward.step);
    step.dependOn(&forward.step);
    const lanes_mod = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true });
    const logrow = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/families/inkling2/xpu_logrow.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "lanes", .module = lanes_mod }},
    }) }));
    b.step("test-inkling2-xpu-logrow-host", "Inkling 2 XPU logprob rows and decision scores: the normalizer, the best ids and the refusals").dependOn(&logrow.step);
    step.dependOn(&logrow.step);
    const mask_tests = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/families/inkling2/xpu_mask.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "lanes", .module = lanes_mod }},
    }) }));
    b.step("test-inkling2-xpu-mask-host", "Inkling 2 XPU structured output: a row's draw under a mask, ties to the lower id").dependOn(&mask_tests.step);
    step.dependOn(&mask_tests.step);
    const state = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/xpu_state_test.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true }) }));
    b.step("test-inkling2-xpu-state-host", "Inkling 2 XPU stream state: slot sizes on Mini and Mini-tiny, per-head snapshot copies, without devices").dependOn(&state.step);
    step.dependOn(&state.step);
    const dspark = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/xpu_dspark.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true }) }));
    b.step("test-inkling2-xpu-dspark-host", "Inkling 2 XPU DSpark plan: geometry from the draft head, sizes, launch order and the recorded launches, without devices").dependOn(&dspark.step);
    step.dependOn(&dspark.step);
    const dspark_weights = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/families/inkling2/xpu_dspark_weights.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{.{ .name = "core", .module = fullCore(b, b.graph.host) }},
    }) }));
    b.step("test-inkling2-xpu-dspark-weights-host", "Inkling 2 XPU DSpark weights: the head's arena, joined rows, tile tables and the binary64 fold, over a host device").dependOn(&dspark_weights.step);
    step.dependOn(&dspark_weights.step);
    const dspark_state = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/xpu_dspark_state.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true }) }));
    b.step("test-inkling2-xpu-dspark-state-host", "Inkling 2 XPU DSpark state: a slot's rings, f_rnn and tapped rows, and the snapshot copies, without devices").dependOn(&dspark_state.step);
    step.dependOn(&dspark_state.step);
    const dspark_run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/families/inkling2/xpu_dspark_run.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{.{ .name = "core", .module = fullCore(b, b.graph.host) }},
    }) }));
    b.step("test-inkling2-xpu-dspark-run-host", "Inkling 2 XPU DSpark drafter: absorb, the block pass, key ranges and kept states, over a recording device").dependOn(&dspark_run.step);
    step.dependOn(&dspark_run.step);
    const dspark_lane = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/families/inkling2/xpu_dspark_lane.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{
            .{ .name = "core", .module = fullCore(b, b.graph.host) },
            .{ .name = "lanes", .module = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true }) },
        },
    }) }));
    b.step("test-inkling2-xpu-dspark-lane-host", "Inkling 2 XPU DSpark lane drafter: absorbs, holds, fillers and chances over a fake backend").dependOn(&dspark_lane.step);
    const costs = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/families/inkling2/xpu_costs.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{.{ .name = "lanes", .module = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true }) }},
    }) }));
    b.step("test-inkling2-xpu-costs-host", "Inkling 2 XPU timed verify costs: monotone, and they reach the config as timed shared rounds").dependOn(&costs.step);
    step.dependOn(&costs.step);
    step.dependOn(&dspark_lane.step);
    const vision = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/xpu_vision.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true, .imports = &.{.{ .name = "core", .module = fullCore(b, b.graph.host) }} }) }));
    b.step("test-inkling2-xpu-vision-host", "Inkling 2 XPU tower plan: geometry, chunks and refusals, without devices").dependOn(&vision.step);
    step.dependOn(&vision.step);
    teardownTest(b, step);
}

/// The open's teardown order, over a Level Zero table that records: the real `Opened` and state pool.
fn teardownTest(b: *std.Build, step: *std.Build.Step) void {
    const host = b.graph.host;
    const core = fullCore(b, host);
    const ze = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/ze.zig"), .target = host, .optimize = .Debug, .link_libc = true });
    const options = b.addOptions();
    options.addOption(bool, "with_kernels", false);
    options.addOption(bool, "dpas", true);
    const xpu = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/root.zig"), .target = host, .optimize = .Debug, .link_libc = true });
    xpu.addOptions("kernel_options", options);
    xpu.addImport("ze", ze);
    xpu.addImport("core", core);
    const images = b.createModule(.{ .root_source_file = b.addWriteFiles().add("xpu_inkling2_images.zig", "") });
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = host, .optimize = .Debug, .link_libc = true });
    const imports: []const std.Build.Module.Import = &.{ .{ .name = "core", .module = core }, .{ .name = "xpu", .module = xpu }, .{ .name = "ze", .module = ze }, .{ .name = "lanes", .module = lanes }, .{ .name = "xpu_inkling2_images", .module = images } };
    if (host.result.os.tag == .linux) { // its fixture opens libc.so.6 for the open's close to unload
        const run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path("zig/src/families/inkling2/xpu_teardown_test.zig"),
            .target = host,
            .optimize = .Debug,
            .link_libc = true,
            .imports = imports,
        }), .filters = &.{"inkling2 xpu teardown:"} }));
        b.step("test-inkling2-xpu-teardown-host", "Inkling 2 XPU teardown: the stream drains before any release, or all is kept").dependOn(&run.step);
        step.dependOn(&run.step);
    }
    const staging = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/families/inkling2/xpu_staging_test.zig"),
        .target = host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = imports,
    }), .filters = &.{"inkling2 xpu staging:"} }));
    b.step("test-inkling2-xpu-staging-host", "Inkling 2 XPU host staging: a copy's host memory is kept until its wait is known").dependOn(&staging.step);
    step.dependOn(&staging.step);
}

/// The tree's `core` (checkpoint readers and all), as the other XPU runners build it.
pub fn fullCore(b: *std.Build, target: std.Build.ResolvedTarget) *std.Build.Module {
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    return core;
}

/// `tf-inkling2-weights-xpu`: loads Mini's text weights on a card and reports the device memory they take.
pub fn smoke(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) void {
    const core = fullCore(b, target);
    const ze = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/ze.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const options = b.addOptions();
    options.addOption(bool, "with_kernels", false);
    options.addOption(bool, "dpas", true);
    const xpu = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    xpu.addOptions("kernel_options", options);
    xpu.addImport("ze", ze);
    xpu.addImport("core", core);
    const weights = b.createModule(.{
        .root_source_file = b.path("zig/src/families/inkling2/xpu_weights.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "core", .module = core }},
    });
    const exe = b.addExecutable(.{ .name = "tf-inkling2-weights-xpu", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/xpu/inkling2_weights_smoke.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "xpu", .module = xpu }, .{ .name = "inkling2_weights", .module = weights } },
    }) });
    b.step("tf-inkling2-weights-xpu", "Build the Inkling 2 Mini text-weights load check for a card").dependOn(&b.addInstallArtifact(exe, .{}).step);
}
