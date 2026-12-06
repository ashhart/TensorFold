//! Complete-call contracts share the runner's family, core and contract type identities.
const std = @import("std");
pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, family: *std.Build.Module, core: *std.Build.Module, contract: *std.Build.Module) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/inkling2_exlr8.zig"), .target = target, .optimize = optimize, .link_libc = true });
    m.addImport("family", family);
    m.addImport("core", core);
    m.addImport("contract", contract);
    for ([_][]const u8{ "cuda", "metal", "kernel_sources", "inkling2_metal" }) |name| if (family.import_table.get(name)) |env| m.addImport(name, env);
    return m;
}
pub fn cudaModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, family: *std.Build.Module, core: *std.Build.Module) *std.Build.Module {
    const alias = b.addWriteFiles().add("inkling2_contract_alias.zig", "const c = @import(\"core\").contract;\npub const spec = c.spec;\npub const gates = c.gates;\npub const bf16_round = c.bf16_round;\n");
    const contract = b.createModule(.{ .root_source_file = alias, .target = target, .optimize = optimize, .imports = &.{.{ .name = "core", .module = core }} });
    return module(b, target, optimize, family, core, contract);
}
pub fn cudaHost(b: *std.Build, target: std.Build.ResolvedTarget, family: *std.Build.Module, core: *std.Build.Module) void {
    const m = cudaModule(b, target, .safe, family, core);
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/inkling2_exlr8_cuda_compile.zig"), .target = target, .optimize = .safe, .link_libc = true });
    root.addImport("probe", m);
    root.addImport("contract", m.import_table.get("contract").?);
    root.addImport("cuda", family.import_table.get("cuda").?);
    const obj = b.addObject(.{ .name = "inkling2-exlr8-cuda-contract", .root_module = root });
    _ = obj.getEmittedBin();
    b.step("check-inkling2-exlr8-cuda-host", "Compile actual Mini CUDA complete-call gates without CUDA execution").dependOn(&obj.step);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Mini EXLR8 A12"} }));
    b.step("test-inkling2-exlr8-contract-host", "Exact A12 rounding witness without a GPU").dependOn(&run.step);
}
pub fn metalHost(b: *std.Build, target: std.Build.ResolvedTarget, metal: *std.Build.Module, sources: *std.Build.Module) void {
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/tensorfold.zig"), .target = target, .link_libc = true });
    for ([_][]const u8{ "core", "metal", "kernel_sources", "inkling2_metal" }, [_]*std.Build.Module{ core, metal, sources, @import("inkling2_sources.zig").module(b, target, .safe, sources) }) |name, env| core.addImport(name, env);
    const contract = @import("kernel_contract.zig").module(b, target, .safe);
    const m = module(b, target, .safe, core, core, contract);
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/inkling2_exlr8_metal_compile.zig"), .target = target, .optimize = .safe, .link_libc = true });
    root.addImport("probe", m);
    root.addImport("contract", contract);
    root.addImport("metal", metal);
    const obj = b.addObject(.{ .name = "inkling2-exlr8-metal-contract", .root_module = root });
    _ = obj.getEmittedBin();
    b.step("check-inkling2-exlr8-metal-host", "Compile actual Mini Metal complete-call gates without shaders or devices").dependOn(&obj.step);
}
