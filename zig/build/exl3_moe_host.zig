//! Host coverage checks and object emission for the real registered MoE fixtures.
const std = @import("std");

pub fn add(b: *std.Build, metal: *std.Build.Module, sources: *std.Build.Module, family: *std.Build.Module) void {
    const contracts = b.createModule(.{
        .root_source_file = b.addWriteFiles().add("exl3-moe-contract.zig", "pub const spec = @import(\"core\").contract.spec;\npub const gates = @import(\"core\").contract.gates;\npub const rows = @import(\"core\").contract.rows;\npub const register = @import(\"core\").contract.register;\n"),
        .imports = &.{.{ .name = "core", .module = family.import_table.get("core").? }},
    });
    const root = b.createModule(.{
        .root_source_file = b.path("zig/exl3_moe_contract_host.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "kernel_sources", .module = sources },
            .{ .name = "dsv41_metal", .module = family },
            .{ .name = "exl3_proj", .module = family.import_table.get("exl3_proj").? },
            .{ .name = "contract", .module = contracts },
        },
    });
    root.addImport("tensorfold", root);
    const checks = b.addTest(.{ .root_module = root, .filters = &.{"MoE contract host:"} });
    b.step("test-exl3-moe-contract-host", "MoE numerical registrations, source controls and independent stress declarations").dependOn(&b.addRunArtifact(checks).step);
    const compile_root = b.createModule(.{
        .root_source_file = b.path("zig/exl3_moe_contract_compile.zig"),
        .target = b.graph.host,
        .link_libc = true,
        .imports = &.{.{ .name = "fixture", .module = root }},
    });
    const object = b.addTest(.{ .root_module = compile_root, .emit_object = true });
    _ = object.getEmittedBin();
    b.step("compile-exl3-moe-contract-host", "Emit the real registered MoE and projection fixtures without executing a device").dependOn(&object.step);
}
