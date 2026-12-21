//! Qwen2B prompt retention uses host buffers, and its served startup compiles without shaders or device execution.
const std = @import("std");

pub fn tests(b: *std.Build) void {
    const ane_policy = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_5/ane_policy.zig"), .target = b.graph.host, .optimize = .debug });
    b.step("test-qwen35-ane-host", "Qwen3.5 default-off ANE policy and malformed override refusal without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ane_policy })).step);
    const recording = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_5/schedule_fake_metal.zig"), .target = b.graph.host });
    const actual_sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = b.graph.host });
    const sys = b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys.zig"), .target = b.graph.host, .link_libc = true });
    const core = b.createModule(.{ .root_source_file = b.path("zig/qwen35_schedule_core.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = recording }, .{ .name = "kernel_sources", .module = actual_sources } } });
    const family = b.createModule(.{ .root_source_file = b.path("zig/qwen35_schedule_family.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = recording }, .{ .name = "kernel_sources", .module = actual_sources }, .{ .name = "sys", .module = sys }, .{ .name = "core", .module = core } } });
    const schedule = b.createModule(.{
        .root_source_file = b.path("zig/src/qwen35_schedule_test.zig"),
        .target = b.graph.host,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = recording }, .{ .name = "qwen35_family", .module = family } },
    });
    const threadgroup = b.createModule(.{ .root_source_file = b.path("zig/src/qwen35_threadgroup_test.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "qwen35_family", .module = family }, .{ .name = "kernel_sources", .module = actual_sources } } });
    b.step("test-qwen35-metal-threadgroup-host", "Every library the Qwen3.5 engine loads declares threadgroup arrays in kernels only (M3 refuses others)").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = threadgroup })).step);
    b.step("test-qwen35-metal-schedule-host", "Actual Qwen concurrent forward recording, serial opt-out and planted missing-barrier control").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = schedule })).step);
    const native_metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = b.graph.host, .link_libc = true });
    if (b.graph.host.result.os.tag == .macos) {
        native_metal.linkFramework("Metal", .{});
        native_metal.linkFramework("Foundation", .{});
        native_metal.linkSystemLibrary("objc", .{});
    }
    const fused = b.createModule(.{ .root_source_file = b.path("zig/src/qwen35_fused_test.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = native_metal }, .{ .name = "kernel_sources", .module = actual_sources } } });
    const fused_step = b.step("test-qwen35-fused-metal", "Synthetic Qwen fused kernels byte-equal at one and eight rows; GPU greedy equals host or falls back");
    if (b.graph.host.result.os.tag == .macos) {
        fused_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = fused })).step);
    } else fused_step.dependOn(&b.addObject(.{ .name = "qwen35-fused-compile", .root_module = fused }).step);
    const fake = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_speed_metal.zig"), .target = b.graph.host });
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .link_libc = true });
    const files = b.addWriteFiles();
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/kv_pages.h"), "kv_pages.h");
    const sources = b.createModule(.{ .root_source_file = files.add("sources.zig", "pub const kv_pages = @embedFile(\"kv_pages.h\");\n"), .target = b.graph.host });
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/qwen35_cache_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "lanes", .module = lanes }, .{ .name = "kernel_sources", .module = sources } },
    });
    b.step("test-qwen35-cache-host", "Qwen2B retained bytes, paged images and resumed host-reference tokens").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"Qwen retained:"} })).step);
    // Qwen2B's prompt pass a chunk a call (#3021): its cuts, its state, a resume, a cancel, decodes between chunks
    const steps = b.createModule(.{
        .root_source_file = b.path("zig/src/qwen35_prefill_steps_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "lanes", .module = lanes }, .{ .name = "kernel_sources", .module = sources } },
    });
    b.step("test-qwen35-metal-steps-host", "Qwen2B Metal's stepped prompt pass on host-backed caches, no GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = steps, .filters = &.{"Qwen2B Metal steps:"} })).step);
    const pure = &.{ "admit the affine 2B", "admit untied heads", "text_config parses", "a top-level config", "the geometry refuses", "the Python loader's refusals", "candidate selection preserves", "a masked draw", "bounded keyed draws", "the blocked selection", "a non-finite word inside", "a stream's cache bytes" };
    b.step("test-qwen35-metal-host", "Qwen2B geometry, keyed draws and state sizing on the CPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = pure })).step);
    const explain = b.createModule(.{ .root_source_file = b.path("zig/src/qwen35_explain_host_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    b.step("test-qwen35-explain-host", "Qwen Metal TF_EXPLAIN selector parity and captured reasons").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = explain })).step);
    const topk = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/sampling_row_topk.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    const select = &.{ "bounded BF16 keys", "the blocked selection", "a non-finite word inside", "BF16 span bound" };
    b.step("test-lanes-topk-host", "Bounded top-k keys and blocked selection on the CPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = topk, .filters = select })).step);
}

pub fn compileHost(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module, lanes: *std.Build.Module) void {
    const api = engine.import_table.get("engine_api") orelse b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const host = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen35.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "core", .module = engine }, .{ .name = "engine_api", .module = api }, .{ .name = "living", .module = engine.import_table.get("living").? } } });
    const object = b.addObject(.{ .name = "qwen35-cache-compile", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/qwen35_cache_compile.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{.{ .name = "host", .module = host }},
    }) });
    _ = object.getEmittedBin();
    b.step("check-qwen35-cache-host", "Compile Qwen2B served startup with a test-only empty packed image").dependOn(&object.step);
    const default_cache_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/native/qwen35.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "core", .module = engine }, .{ .name = "engine_api", .module = api }, .{ .name = "living", .module = engine.import_table.get("living").? } },
    });
    if (b.graph.host.result.os.tag != .macos) {
        default_cache_mod.addCSourceFile(.{ .file = b.path("zig/tests/dsv41_metal_host_objc.c"), .flags = &.{} });
    }
    const default_cache_run = b.addRunArtifact(b.addTest(.{ .root_module = default_cache_mod, .filters = &.{"qwen3.5 Metal prompt cache:"} }));
    b.step("test-qwen35-metal-default-cache-host", "Qwen3.5-2B Metal default-on prompt cache sizing and opt-out without a GPU").dependOn(&default_cache_run.step);
}
