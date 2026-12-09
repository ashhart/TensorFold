//! Gemma EXLR8 complete inventory placement, raw admission and actual backend bindings without GPU execution.
const std = @import("std");
pub fn hostTests(b: *std.Build, parent: *std.Build.Step) void {
    const options = b.addOptions();
    options.addOption([]const u8, "dir", b.option([]const u8, "gemma4-exlr8-inputs", "Supplied Gemma release header/config/profile directory") orelse "");
    const metadata = b.createModule(.{ .root_source_file = b.path("zig/gemma4_exlr8_host.zig"), .target = b.graph.host, .link_libc = true });
    metadata.addOptions("gemma4_exlr8_inputs", options);
    const placement = b.addRunArtifact(b.addTest(.{ .root_module = metadata, .filters = &.{"Gemma EXLR8"} }));
    placement.setCwd(b.path("."));
    const admission = b.createModule(.{ .root_source_file = b.path("zig/gemma4_exlr8_admission_host.zig"), .target = b.graph.host, .link_libc = true });
    admission.addOptions("gemma4_exlr8_inputs", options);
    admission.addImport("core", admission);
    const admitted = b.addRunArtifact(b.addTest(.{ .root_module = admission, .filters = &.{"Gemma EXLR8 admission"} }));
    admitted.setCwd(b.path("."));
    const host = b.step("test-gemma4-exlr8-host", "Place all supplied release headers under every profile and admit the raw config");
    admitted.step.dependOn(&placement.step);
    host.dependOn(&admitted.step);
    parent.dependOn(host);
    const reader = b.createModule(.{ .root_source_file = b.path("zig/gemma4_exlr8_reader_host.zig"), .target = b.graph.host, .link_libc = true });
    reader.addOptions("gemma4_exlr8_inputs", options);
    const read = b.addRunArtifact(b.addTest(.{ .root_module = reader, .filters = &.{"Gemma EXLR8"} }));
    read.setCwd(b.path("."));
    host.dependOn(&read.step);
    const values = b.createModule(.{ .root_source_file = b.path("zig/gemma4_exlr8_weights_host.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true });
    values.addCSourceFile(.{ .file = b.path("zig/tests/exlr8_codebooks_host.cpp"), .flags = &.{ "-std=c++17", "-O2", "-ffp-contract=off", "-fno-exceptions", "-fno-rtti" } });
    const exact = b.addRunArtifact(b.addTest(.{ .root_module = values, .filters = &.{"Gemma EXLR8 weights"} }));
    exact.step.dependOn(&admitted.step);
    host.dependOn(&exact.step);
    const ids = b.createModule(.{ .root_source_file = b.addWriteFiles().add("gemma-exlr8-ids.zig", "pub const text = \"\";\n") });
    const metal = @import("metal_targets.zig").metalEngineModules(b, b.graph.host, .debug, ids);
    const stub = b.createModule(.{ .root_source_file = b.addWriteFiles().add("gemma-exlr8-stub-metallib.zig", "pub const bytes = \"\";\n") });
    metal.sources.addImport("nemotron_packed_metallib", stub);
    const mr = b.createModule(.{ .root_source_file = b.path("zig/gemma4_exlr8_bindings.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "core", .module = metal.engine }} });
    const source_host = b.createModule(.{ .root_source_file = b.path("zig/gemma4_exlr8_sources_host.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "core", .module = metal.engine }} });
    host.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = source_host, .filters = &.{"Gemma EXLR8 source geometry"} })).step);
    const mo = b.addObject(.{ .name = "gemma4-exlr8-metal-bindings", .root_module = mr });
    const mc = b.createModule(.{ .root_source_file = b.path("zig/gemma4_exlr8_contract_compile.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "tensorfold", .module = metal.engine }, .{ .name = "metal", .module = metal.metal }, .{ .name = "kernel_sources", .module = metal.sources }, .{ .name = "contract", .module = @import("kernel_contract.zig").module(b, b.graph.host, .debug) } } });
    const mco = b.addObject(.{ .name = "gemma4-exlr8-contract-bindings", .root_module = mc });
    mo.step.dependOn(&mco.step);

    const cu = @import("cuda_runtime.zig").runtime(b, b.graph.host, .debug, &.{});
    const family = @import("cuda.zig").family(b, b.graph.host, .debug, cu, ids);
    const cr = b.createModule(.{ .root_source_file = b.path("zig/gemma4_exlr8_cuda_bindings.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "gemma4", .module = @import("gemma4_cuda.zig").module(b, b.graph.host, .debug, cu, family.core, family.lanes, family.api) }, .{ .name = "cuda", .module = cu } } });
    const co = b.addObject(.{ .name = "gemma4-exlr8-cuda-bindings", .root_module = cr });
    co.step.dependOn(&mo.step);
    b.step("check-gemma4-exlr8-bindings", "Compile actual Gemma EXLR8 weight, forward and prompt paths without a GPU").dependOn(&co.step);
}
