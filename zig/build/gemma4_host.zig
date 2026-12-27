//! Safe host targets. Recording fixtures execute no GPU call; compile objects use only embedded source strings.
const std = @import("std");
pub fn tests(b: *std.Build, sources: *std.Build.Module) *std.Build.Step {
    const rope_root = b.createModule(.{ .root_source_file = b.path("zig/gemma4_rope_host.zig"), .target = b.graph.host, .link_libc = true });
    const rope_opts = b.addOptions();
    rope_opts.addOption(bool, "negative", b.option(bool, "rope-negative", "Require canonical words from the unopted legacy table as a negative control") orelse false);
    rope_root.addOptions("rope_gate", rope_opts);
    const rope_run = b.addRunArtifact(b.addTest(.{ .root_module = rope_root, .filters = &.{"Gemma RoPE:"} }));
    rope_run.has_side_effects = true;
    b.step("test-gemma4-rope-host", "Actual Gemma rotary table dispatch with canonical opt-in and legacy defaults").dependOn(&rope_run.step);
    const parts = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/model_parts_test.zig"), .target = b.graph.host }) }));
    parts.has_side_effects = true;
    b.step("test-gemma4-load-parts-host", "Production late constructor with faulting GPU boundary").dependOn(&parts.step);
    const owner_fake = b.createModule(.{ .root_source_file = b.path("zig/gemma4_inert_metal.zig"), .target = b.graph.host });
    const owners = b.createModule(.{ .root_source_file = b.path("zig/gemma4_owners_test.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = owner_fake }, .{ .name = "kernel_sources", .module = sources } } });
    owners.addImport("core", owners); // checkpoint_metal.zig reaches its shard file cache through `core`
    const owner_run = b.addRunArtifact(b.addTest(.{ .root_module = owners }));
    owner_run.has_side_effects = true;
    b.step("test-gemma4-owners-host", "Actual Gemma ownership boundaries without a GPU").dependOn(&owner_run.step);

    const contract_module = @import("kernel_contract.zig").module(b, b.graph.host, .debug);
    const family_facade = b.createModule(.{ .root_source_file = b.path("zig/gemma4_contract_family.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = owner_fake }, .{ .name = "kernel_sources", .module = sources } } });
    const family_test = b.createModule(.{ .root_source_file = b.path("zig/gemma4_contract_test.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = owner_fake }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "contract", .module = contract_module }, .{ .name = "tensorfold", .module = family_facade } } });
    const contract_filter = b.option([]const u8, "gemma4-contract-filter", "One family contract host regression");
    const family_run = b.addRunArtifact(b.addTest(.{ .root_module = family_test, .filters = if (contract_filter) |f| &.{f} else &.{} }));
    family_run.has_side_effects = true;
    const family_step = b.step("test-gemma4-contract-host", "Family contract registration and launch declarations without a GPU");
    family_step.dependOn(&family_run.step);
    const config_run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/gemma4_config_test.zig"), .target = b.graph.host, .link_libc = true }) }));
    config_run.has_side_effects = true;
    b.step("test-gemma4-config", "Real Gemma parser fixtures without GPU dependencies").dependOn(&config_run.step);
    const ple_host = b.addExecutable(.{ .name = "tf-gemma4-e4b-ple-host", .root_module = b.createModule(.{ .root_source_file = b.path("zig/gemma4_e4b_ple_host.zig"), .target = b.graph.host, .optimize = .ReleaseFast, .link_libc = true }) });
    b.step("tf-gemma4-e4b-ple-host", "Build the host side of the E4B per-layer input check: layer_input.zig against tf-gemma4-e4b-ple's GPU dump").dependOn(&b.addInstallArtifact(ple_host, .{}).step);
    const fake = b.createModule(.{ .root_source_file = b.path("zig/gemma4_recording_metal.zig"), .target = b.graph.host });
    const root = b.createModule(.{ .root_source_file = b.path("zig/gemma4_shared_affine_test.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "kernel_sources", .module = sources } } });
    root.addImport("core", root); // checkpoint_metal.zig reaches its shard file cache through `core`
    const filter = b.option([]const u8, "gemma4-host-filter", "One portable shared affine regression");
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = if (filter) |f| &.{f} else &.{} }));
    run.has_side_effects = true;
    b.step("test-gemma4-affine-host", "Record actual shared dispatch without devices or shader compilation").dependOn(&run.step);
    const head_fake = b.createModule(.{ .root_source_file = b.path("zig/gemma4_head_metal.zig"), .target = b.graph.host });
    const head_root = b.createModule(.{ .root_source_file = b.path("zig/gemma4_head_test.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = head_fake }, .{ .name = "kernel_sources", .module = sources } } });
    head_root.addImport("core", head_root); // checkpoint_metal.zig reaches its shard file cache through `core`
    const head_run = b.addRunArtifact(b.addTest(.{ .root_module = head_root }));
    head_run.has_side_effects = true;
    b.step("test-gemma4-prompt-head-host", "Last prompt-row and decode projection bindings against synthetic layer logits").dependOn(&head_run.step);
    // Metal's prompt pass a chunk a call (#3021): its cuts, a decode between chunks, a drafter's taps, on a fake
    const step_lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .link_libc = true });
    const steps_root = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/prefill_steps.zig"), .target = b.graph.host, .imports = &.{.{ .name = "lanes", .module = step_lanes }} });
    const steps_run = b.addRunArtifact(b.addTest(.{ .root_module = steps_root, .filters = &.{"Gemma Metal steps:"} }));
    steps_run.has_side_effects = true;
    b.step("test-gemma4-metal-steps-host", "Gemma 4 Metal's stepped prompt pass on a recording fake, no GPU").dependOn(&steps_run.step);
    return family_step;
}

pub fn compileHost(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module, _: *std.Build.Module, sources: *std.Build.Module) void {
    const runner = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/metal_main.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "contract", .module = @import("kernel_contract.zig").module(b, b.graph.host, .debug) } } });
    runner.addImport("h3_kernels", b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/h3/kernels.zig") }));
    runner.addAnonymousImport("ling_metal", .{ .root_source_file = b.path("zig/kernels/metal/ling_sources.zig") });
    runner.addAnonymousImport("ling_route", .{ .root_source_file = b.path("zig/src/families/ling/route.zig") });
    @import("kernel_contract.zig").metalRootImports(b, engine, runner);
    runner.addImport("masked_sources", b.createModule(.{ .root_source_file = b.path("zig/masked_value_sources.zig"), .imports = &.{.{ .name = "kernel_sources", .module = sources }} }));
    const contract_root = b.createModule(.{ .root_source_file = b.path("zig/gemma4_contract_compile.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "runner", .module = runner }} });
    const contract_object = b.addObject(.{ .name = "gemma4-contract-compile", .root_module = contract_root });
    _ = contract_object.getEmittedBin();
    b.step("compile-gemma4-contract-host", "Compile normal contract runner, family hooks and reflection without a metallib").dependOn(&contract_object.step);
    b.step("test-glm-disk-charge-host", "Actual GLM snapshot save/read byte accounting without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = engine, .filters = &.{"GLM disk charge:"} })).step);
    const api = engine.import_table.get("engine_api").?;
    @import("disk_identity_host.zig").metal(b, metal, engine, api);
    const identity_root = b.createModule(.{ .root_source_file = b.path("zig/persistence_identity_test.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "engine_api", .module = api } } });
    identity_root.addImport("tensorfold", identity_root);
    const identity_filter = b.option([]const u8, "persistence-identity-filter", "One persisted-state identity regression");
    const identity_run = b.addRunArtifact(b.addTest(.{ .root_module = identity_root, .filters = if (identity_filter) |f| &.{f} else &.{"persistence identity:"} }));
    identity_run.has_side_effects = true;
    if (b.top_level_steps.get("test")) |all| all.step.dependOn(&identity_run.step);
    b.step("test-persistence-identity-host", "Actual checkpoint producers and safe stale namespace misses without a GPU").dependOn(&identity_run.step);
    const persistence_root = b.createModule(.{ .root_source_file = b.path("zig/flashnext_persistence_compile.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api } } });
    const persistence_object = b.addObject(.{ .name = "persistence-host-compile", .root_module = persistence_root });
    _ = persistence_object.getEmittedBin();
    b.step("compile-persistence-host", "Compile actual GLM and both Flash Next disk-store startup paths without devices").dependOn(&persistence_object.step);
    const host = b.createModule(.{ .root_source_file = b.path("zig/src/native/gemma4.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api } } });
    const root = b.createModule(.{ .root_source_file = b.path("zig/gemma4_host_compile.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "host", .module = host }, .{ .name = "tensorfold", .module = engine } } });
    const object = b.addObject(.{ .name = "gemma4-host-compile", .root_module = root });
    _ = object.getEmittedBin();
    b.step("compile-gemma4-host", "Compile actual startup and restored GLM/LFM2 callers without a metallib").dependOn(&object.step);
}
