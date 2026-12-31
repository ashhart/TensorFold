//! Inkling 2's CUDA family in the build: its module, its check tools and its host regressions.
const std = @import("std");

/// The Inkling 2 CUDA family over the runtime, the core and the lane core.
pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/inkling2.zig"), .target = target, .optimize = optimize, .link_libc = true });
    m.addImport("cuda", cuda);
    m.addImport("core", core);
    m.addImport("lanes", lanes);
    return m;
}

/// The family in tf-cuda-test's `runner`, where the kernel contract reaches its launchers.
pub fn targets(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, runner: *std.Build.Module) void {
    _ = strip;
    runner.addImport("inkling2", module(b, target, optimize, cuda, core, lanes));
}

/// The family's host regressions (config, chat wiring, reply split, admission, the attention plan) in `all`.
pub fn hostTests(b: *std.Build, host: std.Build.ResolvedTarget, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, all: *std.Build.Step) void {
    const fam = module(b, host, .debug, cuda, core, lanes);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = fam }));
    const step = b.step("test-inkling2-cuda-host", "Inkling 2's CUDA family host regressions (no GPU work)");
    step.dependOn(&run.step);
    const masks = b.addRunArtifact(b.addTest(.{ .root_module = fam, .filters = &.{"Inkling grammar:"} }));
    b.step("test-inkling2-cuda-grammar-host", "Mini grammar geometry, draws, verifier and capability without a GPU").dependOn(&masks.step);
    const graphs = b.addRunArtifact(b.addTest(.{ .root_module = fam, .filters = &.{"Inkling decode graph"} }));
    const graph_step = b.step("test-inkling2-cuda-graphs-host", "Actual Mini round launch/copy order and live-argument graph refresh without a GPU");
    graph_step.dependOn(&graphs.step);
    const shared = b.addRunArtifact(b.addTest(.{ .root_module = cuda, .filters = &.{ "graph cache", "graph refresh", "CUDA graph" } }));
    graph_step.dependOn(&shared.step);
    all.dependOn(&run.step);
    // the projection groups' contract registrations: shapes, controls and launch hooks, type-checked without nvcc
    const group5 = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_inkling2_group5.zig"), .target = host, .optimize = .debug, .link_libc = true });
    for ([_][]const u8{ "cuda", "core", "inkling2" }, [_]*std.Build.Module{ cuda, core, fam }) |n, m| group5.addImport(n, m);
    const contract = b.addRunArtifact(b.addTest(.{ .root_module = group5, .filters = &.{"contract_inkling2_group5:"} }));
    step.dependOn(&contract.step);
    all.dependOn(&contract.step);
    const staged = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_inkling2_rowdot_stage.zig"), .target = host, .optimize = .debug });
    staged.addImport("core", core);
    const staged_fixture = b.addRunArtifact(b.addTest(.{ .root_module = staged }));
    step.dependOn(&staged_fixture.step);
    all.dependOn(&staged_fixture.step);
    const stage_words = b.createModule(.{ .root_source_file = b.path("zig/inkling2_rowdot_stage_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .link_libcpp = true });
    stage_words.addIncludePath(b.path("zig/kernels/cuda"));
    stage_words.addCSourceFile(.{ .file = b.path("zig/tests/cuda/inkling2_rowdot_stage_host.cpp"), .flags = &.{"-std=c++17"} });
    const stage_test = b.addRunArtifact(b.addTest(.{ .root_module = stage_words }));
    b.step("test-inkling2-rowdot-stage-host", "Production row-dot staging loads on host words, without CUDA").dependOn(&stage_test.step);
    step.dependOn(&stage_test.step);
    all.dependOn(&stage_test.step);
    const dflash = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_inkling2_dflash2.zig"), .target = host, .optimize = .debug, .link_libc = true });
    for ([_][]const u8{ "cuda", "core", "inkling2" }, [_]*std.Build.Module{ cuda, core, fam }) |n, m| dflash.addImport(n, m);
    const dflash_contract = b.addRunArtifact(b.addTest(.{ .root_module = dflash, .filters = &.{"CUDA DFlash2 contract"} }));
    step.dependOn(&dflash_contract.step);
    all.dependOn(&dflash_contract.step);
    const ops_mix = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_inkling2_ops_mix.zig"), .target = host, .optimize = .safe, .link_libc = true });
    for ([_][]const u8{ "cuda", "core", "inkling2" }, [_]*std.Build.Module{ cuda, core, fam }) |n, m| ops_mix.addImport(n, m);
    const mix_host = b.addRunArtifact(b.addTest(.{ .root_module = ops_mix }));
    step.dependOn(&mix_host.step);
    all.dependOn(&mix_host.step);
    const conv_bytes = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_inkling2_conv_bytes.zig"), .target = host, .optimize = .debug, .link_libc = true });
    for ([_][]const u8{ "cuda", "core", "inkling2" }, [_]*std.Build.Module{ cuda, core, fam }) |n, m| conv_bytes.addImport(n, m);
    const conv_host = b.addRunArtifact(b.addTest(.{ .root_module = conv_bytes, .filters = &.{"Inkling conv byte oracle"} }));
    step.dependOn(&conv_host.step);
    all.dependOn(&conv_host.step);
    const shared_kv_dbg = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/loop_shared_kv.zig"), .target = host, .optimize = .debug });
    const shared_kv_safe = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/loop_shared_kv.zig"), .target = host, .optimize = .safe });
    const shared_kv_dbg_run = b.addRunArtifact(b.addTest(.{ .root_module = shared_kv_dbg }));
    const shared_kv_safe_run = b.addRunArtifact(b.addTest(.{ .root_module = shared_kv_safe }));
    const shared_kv_step = b.step("test-inkling2-loop-shared-kv-host", "Inkling 2 Mini lossless BF16 shared-KV VMM, host-RAM swap, and exact block verify");
    shared_kv_step.dependOn(&shared_kv_dbg_run.step);
    shared_kv_step.dependOn(&shared_kv_safe_run.step);
    step.dependOn(shared_kv_step);
    all.dependOn(shared_kv_step);
}
