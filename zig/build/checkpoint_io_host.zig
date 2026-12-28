//! The checkpoint I/O regressions alone, Debug and ReleaseFast, for -Dtarget; `test` runs them in their full binaries.
const std = @import("std");

pub fn steps(b: *std.Build, target: std.Build.ResolvedTarget) void {
    const disk = b.createModule(.{ .root_source_file = b.path("zig/src/native/gemma4_disk_layout.zig"), .target = b.graph.host });
    b.step("test-gemma4-disk-host", "Check the native Gemma snapshot layout and transfer ranges").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = disk })).step);
    const geometry = b.createModule(.{ .root_source_file = b.path("zig/gemma4_disk_geometry_test.zig"), .target = b.graph.host, .link_libc = true });
    b.top_level_steps.get("test-gemma4-disk-host").?.step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = geometry })).step);
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .link_libc = true });
    const ownership = b.createModule(.{ .root_source_file = b.path("zig/gemma4_disk_owner_host.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const cleanup = b.addRunArtifact(b.addTest(.{ .root_module = ownership, .filters = &.{"Gemma disk owner:"} }));
    b.step("test-gemma4-disk-owner-host", "Actual native row ownership survives clear and failed startup").dependOn(&cleanup.step);
    b.top_level_steps.get("test-gemma4-disk-host").?.step.dependOn(&cleanup.step);
    for ([_]std.builtin.OptimizeMode{ .debug, .fast }) |mode| {
        const name = if (mode == .fast) "test-checkpoint-io-fast" else "test-checkpoint-io-host";
        const step = b.step(name, "Header-only checkpoint admission, Qwen shard release and header checks without a GPU");
        const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = mode, .link_libc = true });
        core.addImport("core", core);
        core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
        core.addImport("tokenizer", b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = mode, .link_libc = true }));
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = core, .filters = &.{ "checkpoint admission:", "checkpoint pread:" } })).step);
        if (mode == .debug) b.step("test-modelopt-part-host", "The shared ModelOpt part reader (core/modelopt_part.zig) without a GPU")
            .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = core, .filters = &.{"part:"} })).step);
        if (mode == .debug) b.step("test-fp8-block-host", "The shared block-FP8 reader and exact scale widening (core/quant/fp8.zig)")
            .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = core, .filters = &.{"fp8 block:"} })).step);
        if (mode == .debug) b.step("test-sparse-index-host", "The shared sparse-attention indexer reference and NVFP4 row storage (core/sparse_index.zig, core/nvfp4_store.zig)")
            .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = core, .filters = &.{ "sparse index:", "nvfp4 store:", "sparse topology:", "index rows:" } })).step);
        if (mode == .debug) b.step("test-gptq-reader-host", "The shared GPTQ reader on a synthetic checkpoint, against binary64 (core/quant/gptq.zig)")
            .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = core, .filters = &.{"gptq:"} })).step);
        if (mode == .debug) b.step("test-pack-quantized-host", "The shared compressed-tensors pack-quantized reader (core/quant/pack_quantized.zig)")
            .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = core, .filters = &.{"pack-quantized:"} })).step);
        if (mode == .debug) b.step("test-artifact-resolution-host", "Pinned target/proposal tuple resolution before model replacement")
            .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = core, .filters = &.{"artifact resolution"} })).step);
        if (mode == .debug) b.step("test-expert-stripes-host", "Multi-disk expert stripes, exact fallback and restart accounting without a GPU")
            .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = core, .filters = &.{"expert stripe"} })).step);
        if (mode == .debug) b.step("test-low-memory-plan-host", "Measured-byte placement and exact fallback without devices")
            .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/core/low_memory_plan.zig"), .target = target, .optimize = mode }) })).step);
        if (mode == .debug) b.step("test-direct-io-host", "Direct, F_NOCACHE and short-read checkpoint reads (core/direct_io.zig)")
            .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = core, .filters = &.{"direct_io.test."} })).step);
        if (mode == .debug) b.step("test-workspace-manifest-host", "Exact workspace prompt reuse, provenance, invalidation and symlink refusal")
            .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = core, .filters = &.{"workspace manifest"} })).step);
        const qwen = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_5/loader.zig"), .target = target, .optimize = mode, .link_libc = true, .imports = &.{.{ .name = "core", .module = core }} });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = qwen, .filters = &.{"Qwen shard integrity:"} })).step);
        if (mode == .debug) step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = qwen, .filters = &.{"MTP source:"} })).step);
    }
}
