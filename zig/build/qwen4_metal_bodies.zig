//! Cross-compile the real Qwen4 Metal library adapters and native owner without an Apple SDK link or execution.
const std = @import("std");
pub fn steps(b: *std.Build) void {
    const target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos });
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = target });
    const core = b.createModule(.{ .root_source_file = b.path("zig/qwen4_core_host.zig"), .target = target, .imports = &.{ .{ .name = "lanes", .module = lanes }, .{ .name = "engine_api", .module = api } } });
    const topk_contract = b.createModule(.{ .root_source_file = b.addWriteFiles().add("qwen4_topk_contract.zig", "const c = @import(\"owner\").bf16_topk;\npub const max_rows=c.max_rows; pub const max_k=c.max_k; pub const Row=c.Row; pub const Params=c.Params; pub const check=c.check; pub const decode=c.decode;\n"), .target = target, .imports = &.{.{ .name = "owner", .module = core }} });
    const draft_ops = b.createModule(.{ .root_source_file = b.path("zig/src/core/draft_ops.zig"), .target = target, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "draft_ops_sources", .module = b.createModule(.{ .root_source_file = b.path("zig/draft_ops_sources.zig") }) } } });
    const bf16_topk_gpu = b.createModule(.{ .root_source_file = b.path("zig/src/core/bf16_topk_gpu.zig"), .target = target, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "bf16_topk", .module = topk_contract }, .{ .name = "bf16_topk_sources", .module = b.createModule(.{ .root_source_file = b.path("zig/bf16_topk_sources.zig") }) } } });
    core.addImport("draft_ops", draft_ops);
    core.addImport("bf16_topk_gpu", bf16_topk_gpu);
    const cuda = @import("cuda_runtime.zig").runtime(b, target, .Debug, &.{});
    const cp = b.createModule(.{ .root_source_file = b.path("zig/src/core/weight_only_cuda.zig"), .target = target, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "cuda", .module = cuda } } });
    const mp = b.createModule(.{ .root_source_file = b.path("zig/src/core/weight_only_metal.zig"), .target = target, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "metal", .module = metal } } });
    const root = b.createModule(.{ .root_source_file = b.path("zig/qwen4_projection_bodies.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "cuda", .module = cuda }, .{ .name = "metal", .module = metal }, .{ .name = "cuda_projection", .module = cp }, .{ .name = "metal_projection", .module = mp }, .{ .name = "lanes", .module = lanes }, .{ .name = "engine_api", .module = api }, .{ .name = "tensorfold", .module = core } } });
    const family = @import("qwen4.zig").module(b, target, .Debug, core, api);
    @import("qwen_contract.zig").q4wide(b, family, cuda);
    root.addImport("qwen4", family);
    const joint = b.createModule(.{ .root_source_file = b.path("zig/src/cuda/joint_schema/joint_schema.zig"), .target = target, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "cuda", .module = cuda } } });
    root.addImport("qwen35", b.createModule(.{ .root_source_file = b.addWriteFiles().add("qwen4_qwen35_shim.zig", "pub const joint_schema = @import(\"joint\");\n"), .target = target, .imports = &.{.{ .name = "joint", .module = joint }} }));
    root.addImport("tp", @import("tp.zig").module(b, target, .Debug, cuda));
    root.addOptions("dspark_options", b.addOptions());
    root.addImport("kernel_sources", b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = target }));
    root.addImport("contract", b.createModule(.{ .root_source_file = b.path("zig/qwen4_contract_facade.zig"), .target = target, .imports = &.{.{ .name = "core", .module = core }} }));
    const small = b.createModule(.{ .root_source_file = b.path("zig/qwen4_small_row_contract_bodies.zig"), .target = target, .optimize = .Debug, .link_libc = true });
    for (root.import_table.keys(), root.import_table.values()) |name, dependency| small.addImport(name, dependency);
    small.addImport("weight_only_metal_main", b.createModule(.{ .root_source_file = b.path("zig/tests/fixtures/weight_only_metal_main.zig"), .target = target }));
    const small_object = b.addObject(.{ .name = "qwen4-small-row-contract-bodies", .root_module = small });
    _ = small_object.getEmittedBin();
    b.step("test-qwen4-small-row-contract-bodies", "Compile actual small-row Metal qualification and split contract hooks without shaders").dependOn(&small_object.step);
    const object = b.addObject(.{ .name = "qwen4-metal-library-bodies", .root_module = root });
    _ = object.getEmittedBin();
    b.step("test-qwen4-metal-library-bodies", "aarch64-macos Qwen4 library, launch and native owner bodies without shaders").dependOn(&object.step);
}
