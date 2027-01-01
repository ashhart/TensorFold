//! Residency accounting and owner inventories without shader compilation or device execution.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    @import("inkling2_safety_host.zig").steps(b);
    const finish_wait = b.createModule(.{ .root_source_file = b.path("zig/src/families/glm/finish_wait.zig"), .target = b.graph.host });
    const finish_step = b.step("test-glm-finish-boundary-host", "Command completion fences CPU consumers in wait and spin modes");
    finish_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = finish_wait })).step);
    const arm = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos });
    const arm_wait = b.createModule(.{ .root_source_file = b.path("zig/src/families/glm/finish_wait.zig"), .target = arm });
    const arm_root = b.createModule(.{ .root_source_file = b.addWriteFiles().add("finish-fence-export.zig", "export fn completionFence() void { @import(\"wait\").fence(); }\n"), .target = arm, .imports = &.{.{ .name = "wait", .module = arm_wait }} });
    finish_step.dependOn(&b.addObject(.{ .name = "glm-finish-fence-aarch64", .root_module = arm_root }).step);
    const metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = b.graph.host, .optimize = optimize, .link_libc = true });
    if (b.graph.host.result.os.tag == .macos) metal.linkSystemLibrary("objc", .{});
    const run = b.addRunArtifact(b.addTest(.{ .root_module = metal, .filters = &.{ "residency", "a set is built", "buffers made later", "a join whose", "an operator load ceiling", "parts:" } }));
    const kv_copy_mod = b.createModule(.{ .root_source_file = b.path("zig/src/metal/kv_copy.zig"), .target = b.graph.host, .optimize = optimize, .link_libc = true });
    const kv_snap_mod = b.createModule(.{ .root_source_file = b.path("zig/src/metal/kv_snapshot.zig"), .target = b.graph.host, .optimize = optimize, .link_libc = true });
    if (b.graph.host.result.os.tag == .macos) kv_snap_mod.linkSystemLibrary("objc", .{});
    const kv_copy_step = b.step("test-metal-kv-copy-host", "Parallel Metal KV snapshot copy, clearTail, and BufferPool host checks");
    kv_copy_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = kv_copy_mod })).step);
    kv_copy_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = kv_snap_mod })).step);
    const nc_snap_mod = b.createModule(.{ .root_source_file = b.path("zig/src/families/nemochonk/snapshot.zig"), .target = b.graph.host, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "metal", .module = metal }} });
    const snapshot_memory = b.createModule(.{ .root_source_file = b.path("zig/nemotron_snapshot_memory.zig"), .target = b.graph.host });
    const kimi_snap_mod = b.createModule(.{ .root_source_file = b.path("zig/src/families/kimi_k3/snapshot.zig"), .target = b.graph.host, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "metal", .module = snapshot_memory }} });
    const nc_snap_run = b.addRunArtifact(b.addTest(.{ .root_module = nc_snap_mod }));
    const nc_idle_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/nemochonk/idle_prefix.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const nc_idle_run = b.addRunArtifact(b.addTest(.{ .root_module = nc_idle_mod }));
    const nc_host = b.step("test-nemochonk-idle-prefix-host", "NemoChonk Metal idle prefix state and slot ownership");
    nc_host.dependOn(&nc_snap_run.step);
    nc_host.dependOn(&nc_idle_run.step);
    kv_copy_step.dependOn(nc_host);
    kv_copy_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = kimi_snap_mod })).step);
    const first_touch_mod = b.createModule(.{ .root_source_file = b.path("zig/src/metal/first_touch_test.zig"), .target = b.graph.host, .optimize = optimize, .link_libc = true });
    if (b.graph.host.result.os.tag == .macos) first_touch_mod.linkSystemLibrary("objc", .{});
    const first_touch_run = b.addRunArtifact(b.addTest(.{ .root_module = first_touch_mod, .filters = &.{"first touch:"} }));
    b.step("test-metal-first-touch-host", "Host-fenced first-touch weight residency without devices").dependOn(&first_touch_run.step);
    const epoch_mod = b.createModule(.{ .root_source_file = b.path("zig/src/metal/queue_epoch_test.zig"), .target = b.graph.host, .optimize = optimize, .link_libc = true });
    const epoch_run = b.addRunArtifact(b.addTest(.{ .root_module = epoch_mod, .filters = &.{"queue epoch:"} }));
    b.step("test-metal-queue-epoch-host", "Metal faulted command-queue epoch recovery and circuit breaker without devices").dependOn(&epoch_run.step);
    const load_budget_mod = b.createModule(.{ .root_source_file = b.path("zig/src/core/load_budget.zig"), .target = b.graph.host, .optimize = optimize });
    b.step("test-load-budget-host", "Core load budget limits, cache math and ledger bounds without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = load_budget_mod, .filters = &.{"load budget:"} })).step);
    const residency = b.step("test-metal-residency-host", "Unique residency allocations, limits, flags and lifetimes without devices");
    residency.dependOn(&run.step);
    residency.dependOn(&first_touch_run.step);
    residency.dependOn(&epoch_run.step);
    const chooser = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal4_residency.zig"), .target = b.graph.host, .optimize = optimize, .link_libc = true });
    if (b.graph.host.result.os.tag == .macos) chooser.linkSystemLibrary("objc", .{});
    residency.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = chooser })).step);
    const automatic_lanes = b.createModule(.{ .root_source_file = b.path("zig/src/native/automatic_lanes.zig"), .target = b.graph.host });
    b.step("test-automatic-lanes-host", "Family ceilings clamp automatic lane requests without hiding explicit refusals").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = automatic_lanes })).step);
    const timeline_module = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal4_timeline.zig"), .target = b.graph.host, .link_libc = true });
    const timeline = b.addRunArtifact(b.addTest(.{ .root_module = timeline_module, .filters = &.{ "timeline stage records:", "timeline rounds:", "timeline init:", "timeline kernels:", "timeline labels:" } }));
    b.step("test-metal-timeline-host", "Metal 4 timeline allocation failure boundaries without a device").dependOn(&timeline.step);
    const wait_sys = b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys.zig"), .target = b.graph.host, .link_libc = true });
    const wait_mod = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal4_wait.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "sys", .module = wait_sys }} });
    b.step("test-metal4-wait-host", "Metal 4 opt-in event spin-wait bounds without a device").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = wait_mod })).step);
    const recording = b.createModule(.{ .root_source_file = b.path("zig/residency_recording_metal.zig"), .target = b.graph.host, .optimize = optimize, .link_libc = true });
    if (b.graph.host.result.os.tag == .macos) recording.linkSystemLibrary("objc", .{});
    const recording_api_run = b.addRunArtifact(b.addTest(.{ .root_module = recording, .filters = &.{"residency recording metal:"} }));
    residency.dependOn(&recording_api_run.step);
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .link_libc = true });
    const nc_reclaim = b.createModule(.{
        .root_source_file = b.path("zig/src/families/nemochonk/backend_idle_reclaim_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = recording }, .{ .name = "lanes", .module = lanes } },
    });
    nc_host.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = nc_reclaim, .filters = &.{"idle prefix: cold reclaim"} })).step);
    // the prompt cache's budget over the same residency limits, so its no-footprint branch runs off macOS too
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const admission = b.step("test-native-metal-admission-host", "Spark retained buffers and Inkling default contexts without devices");
    const admission_module = b.createModule(.{ .root_source_file = b.path("zig/src/native_admission_host.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "engine_api", .module = api }, .{ .name = "automatic_lanes", .module = automatic_lanes } } });
    b.top_level_steps.get("test-automatic-lanes-host").?.step.dependOn(admission);
    admission.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = admission_module, .filters = &.{ "Metal capabilities:", "Inkling native" } })).step);
    const fit = b.createModule(.{ .root_source_file = b.path("zig/src/native/cache_fit.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "engine_api", .module = api } } });
    b.step("test-cache-fit-host", "Prompt-cache budgets, load ceilings and host memory counts without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = fit })).step);
    b.step("test-cache-maximum-host", "Automatic cache maximum with and without OS readings").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = fit, .filters = &.{"cache maximum:"} })).step);
    const fabric = b.createModule(.{ .root_source_file = b.path("zig/src/fabric/fabric.zig"), .target = b.graph.host, .link_libc = true });
    fabric.addImport("verbs", @import("tp.zig").verbsModule(b, b.graph.host, .debug));
    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") });
    sources.addAnonymousImport("nemotron_packed_metallib", .{ .root_source_file = b.addWriteFiles().add("residency-empty.zig", "pub const bytes = \"\";\n") });
    const owners = b.createModule(.{ .root_source_file = b.path("zig/residency_owner_tests.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = recording }, .{ .name = "lanes", .module = lanes }, .{ .name = "fabric", .module = fabric }, .{ .name = "kernel_sources", .module = sources } } });
    if (b.graph.host.result.os.tag == .macos) owners.linkSystemLibrary("objc", .{});
    b.step("test-flashnext-vision-memory-host", "Guarded tower startup and image/video output factories without shaders").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = owners, .filters = &.{"Flash Next vision memory:"} })).step);
    b.step("test-flashnext-cleanup-host", "Actual Flash Next constructor-prefix cleanup after later allocation refusals").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = owners, .filters = &.{"Flash Next cleanup:"} })).step);
    owners.addImport("engine_api", api);
    _ = @import("qwen27.zig").engineModules(b, b.graph.host, recording, sources, owners);
    owners.addImport("living", b.createModule(.{ .root_source_file = b.path("zig/src/living/living.zig"), .target = b.graph.host }));
    b.step("test-qwen27-dspine-residency-host", "DSpine live allocation inventory and lazy residency hooks without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = owners, .filters = &.{"residency owner Qwen27: DSpine"} })).step);
    b.step("test-metal-residency-owners-host", "Actual family allocations against the recorded residency inventory").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = owners, .filters = &.{"residency owner"} })).step);
}

pub fn compileHost(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module, lanes: *std.Build.Module, options: *std.Build.Module) void {
    compileTarget(b, b.graph.host, metal, engine, lanes, options);
}

pub fn compileTarget(b: *std.Build, target: std.Build.ResolvedTarget, metal: *std.Build.Module, engine: *std.Build.Module, lanes: *std.Build.Module, options: *std.Build.Module) void {
    const api = engine.import_table.get("engine_api") orelse b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    // the engine's own engine_api: a file belongs to one module, and native/inkling2.zig reads it there
    const host = b.createModule(.{ .root_source_file = b.path("zig/src/native/metal.zig"), .target = target, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api } } });
    host.addImport("automatic_lanes", engine.import_table.get("automatic_lanes") orelse @panic("the engine has no automatic_lanes import"));
    const bytes = b.createModule(.{ .root_source_file = b.addWriteFiles().add("residency-drama-empty.zig", "pub const bytes: []const u8 = &.{};\n") });
    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .link_libc = true });
    const rounds = b.createModule(.{ .root_source_file = b.path("zig/src/core/frame_rounds.zig"), .target = target });
    const shim = b.addWriteFiles().add("residency-drama-core.zig", "pub const safetensors = @import(\"tensorfold\").safetensors;\npub const kv_pool = @import(\"tensorfold\").kv_pool;\npub const kv_prompts = @import(\"tensorfold\").kv_prompts;\npub const tokenizer = @import(\"tokenizer\");\npub const frame_rounds = @import(\"frame_rounds\");\npub const torch_pth = @import(\"tensorfold\").torch_pth;\npub const wav = @import(\"tensorfold\").wav;\npub const digest_cache = @import(\"tensorfold\").digest_cache;\npub const checkpoint_identity = @import(\"tensorfold\").checkpoint_identity;\n");
    const core = b.createModule(.{ .root_source_file = shim, .target = target, .imports = &.{ .{ .name = "tensorfold", .module = engine }, .{ .name = "tokenizer", .module = tokenizer }, .{ .name = "frame_rounds", .module = rounds } } });
    const drama = b.createModule(.{ .root_source_file = b.path("zig/src/families/drama3/drama3_metal.zig"), .target = target, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "core", .module = core }, .{ .name = "drama3_metallib", .module = bytes } } });
    host.addImport("build_options", options);
    host.addImport("core", core);
    @import("zonos3_metal.zig").addNative(b, target, .debug, metal, host, lanes, b.addWriteFiles().add("empty.metallib", ""));
    host.addImport("tokenizer", tokenizer);
    host.addImport("drama3", drama);
    // native/metal_slide.zig imports living: the engine module's own (a file belongs to one module)
    host.addImport("living", engine.import_table.get("living") orelse @panic("the engine has no living import"));
    @import("qwen4.zig").metalNative(b, target, host);
    host.addImport("kimi_k3", @import("metal_targets.zig").kimiModule(b, target, .Debug, metal, engine, lanes));
    host.addImport("kimi_metallib", bytes);
    host.addImport("nemochonk", @import("metal_nemochonk.zig").module(b, target, .Debug, metal, engine, lanes));
    host.addImport("nemochonk_metallib", bytes);
    host.addImport("muse_glimmer", @import("metal_muse_glimmer.zig").module(b, target, .Debug, metal, engine, lanes));
    host.addImport("muse_glimmer_metallib", bytes);
    host.addImport("glm_loop", @import("metal_glm_loop.zig").module(b, target, .Debug, metal, engine, lanes));
    host.addImport("glm_loop_metallib", bytes);
    host.addImport("ling", @import("metal_targets.zig").lingModule(b, target, .Debug, metal, engine, lanes));
    if (target.result.os.tag == b.graph.host.result.os.tag) {
        b.step("test-metal-formats-host", "Actual Metal format offers with inert images and no device").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host, .filters = &.{ "Metal capabilities:", "Inkling native" } })).step);
        b.step("test-flashnext-vision-host", "Flash Next Metal pre-load vision refusals and image builder host contracts without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host, .filters = &.{ "openFlashNext refuses", "flashnext_images " } })).step);
        b.step("test-load-budget-metal-host", "Core and Metal family load budgets and stream ledgers without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = engine, .filters = &.{ "load budget:", "spark metal budget:", "llama budget:", "ricursive budget:", "two drafting streams", "a stream with drafting off", "the streamed prompt pass makes a drafter ring" } })).step);
    }
    const root = b.createModule(.{ .root_source_file = b.path("zig/residency_native_compile.zig"), .target = target, .link_libc = true, .imports = &.{.{ .name = "host", .module = host }} });
    const object = b.addObject(.{ .name = "metal-residency-native", .root_module = root });
    _ = object.getEmittedBin();
    b.step("compile-metal-residency-host", "Compile all native Metal open routes without shaders or execution").dependOn(&object.step);
}
