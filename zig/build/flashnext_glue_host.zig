//! The flashnext prompt contract's host checks: the served row range and the state alias, without a device.
const std = @import("std");

pub fn steps(b: *std.Build, cuda: *std.Build.Module, core: *std.Build.Module, family: *std.Build.Module, all: *std.Build.Step) void {
    const profiler = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/cuda_round_prof.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core } } });
    b.step("test-flashnext-round-prof-host", "Round times and dropped CUDA-event segments without a device").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = profiler, .filters = &.{"round profiler:"} })).step);
    b.step("test-flashnext-single-slice-host", "Reduced native slices and unchanged zero-addition bits without a device").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = family, .filters = &.{"single slice:"} })).step);
    const reduced = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_flashnext_reduced_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core }, .{ .name = "flashnext", .module = family } } });
    const reduced_run = b.addRunArtifact(b.addTest(.{ .root_module = reduced }));
    b.step("test-flashnext-reduced-contract-host", "Count-zero replacement registration and signed-zero controls without a GPU").dependOn(&reduced_run.step);
    all.dependOn(&reduced_run.step);
    const compose = b.step("test-flashnext-compose-host", "Dense heads and shared expert composition without a GPU");
    compose.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = family, .filters = &.{ "split out lane", "head split", "dense split", "full heads", "half the heads", "shared expert composition" } })).step);
    const modelopt = b.step("test-flashnext-modelopt-host", "Flash Next ModelOpt formats, exact stored bytes, cuts and admission without a GPU");
    modelopt.dependOn(&b.addFmt(.{ .paths = &.{ b.path("zig/build/flashnext_glue_host.zig"), b.path("zig/src/families/flashnext/cuda_batch.zig"), b.path("zig/src/families/flashnext/cuda_batch_hc.zig"), b.path("zig/src/families/flashnext/cuda_config.zig"), b.path("zig/src/families/flashnext/cuda_config_test.zig"), b.path("zig/src/families/flashnext/cuda_dense_split.zig"), b.path("zig/src/families/flashnext/cuda_mtp_load.zig"), b.path("zig/src/families/flashnext/cuda_projection.zig"), b.path("zig/src/families/flashnext/cuda_projection_load.zig"), b.path("zig/src/families/flashnext/cuda_projection_load_test.zig"), b.path("zig/src/families/flashnext/cuda_prompt.zig"), b.path("zig/src/families/flashnext/cuda_prompt_wt.zig"), b.path("zig/src/families/flashnext/cuda_rank_memory.zig") }, .check = true }).step);
    modelopt.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = family, .filters = &.{ "MXFP8", "NVFP4", "BF16", "stitchCut", "Q2-full", "rank estimates", "dense split", "head split", "split cuts", "mixed precision" } })).step);
    const lifetime = b.step("test-flashnext-rank-lifetime-host", "Rank startup, media, cache restore and failed collective ownership without a GPU");
    const lifetime_run = b.addRunArtifact(b.addTest(.{ .root_module = family, .filters = &.{ "rank start:", "rank identity:", "rank cache restore:", "rank cache save:", "a follower that restored", "an image lane restores", "image rows reach", "image rows and their", "after the image broadcast", "image broadcast fails", "rounds and windows keep", "rows cover a split pass", "a split pass reduce-scatters", "the reduce-scatter keeps", "decode graph keys" } }));
    if (b.option(bool, "flashnext-rank-progress", "Print every rank lifetime host test while diagnosing a stalled fixture") orelse false) lifetime_run.stdio = .inherit;
    lifetime.dependOn(&lifetime_run.step);
    const graphs = b.step("test-flashnext-rank-graphs-host", "Head and rollback graphs with a rank's collective, and their keys");
    graphs.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = family, .filters = &.{ "rank graphs:", "window graph", "graph tail:", "flashnext TF_ROCE_MAX_KB" } })).step);
    const tp4 = b.addRunArtifact(b.addTest(.{ .root_module = family, .filters = &.{"flashnext tp4:"} }));
    b.step("test-flashnext-tp4-host", "Flash Next CUDA TP=4 rank validation, sharding, 4-rank collectives, and >262k BF16 KV planning").dependOn(&tp4.step);
    all.dependOn(&tp4.step);
    const penalties = b.addRunArtifact(b.addTest(.{ .root_module = family, .filters = &.{ "flashnext cuda penalties:", "shared verify dispatch:", "shared verify frame:", "penalty rows:", "penalties:" } }));
    b.step("test-flashnext-cuda-penalties-host", "Presence and frequency penalties on Flash Next CUDA lanes: staging, shared rows, drafts and rollback, the switch, without a GPU").dependOn(&penalties.step);
    all.dependOn(&penalties.step);
    const loop_snap = b.addRunArtifact(b.addTest(.{ .root_module = family, .filters = &.{ "loop snapshot:", "paged snapshots:", "a state's bytes", "a state at a rank's half", "a state of the whole layer", "the image's parts" } }));
    b.step("test-flashnext-loop-snap-host", "Prompt states with --loop-adapter's extra slots: bytes, order, save and restore, without a GPU").dependOn(&loop_snap.step);
    all.dependOn(&loop_snap.step);
    const loop_graphs = b.addRunArtifact(b.addTest(.{ .root_module = family, .filters = &.{ "loop graphs:", "loop late:", "loop open:", "window graph", "graph tail:", "rank graphs:" } }));
    b.step("test-flashnext-loop-graphs-host", "--loop-adapter at two passes: graph keys with the extra passes' Keep and scratch, the slots' pending-row logs, open under host allocation failure, without a GPU").dependOn(&loop_graphs.step);
    all.dependOn(&loop_graphs.step);
    b.step("test-flashnext-mtp-prefill-host", "Lean MTP prefill cache bytes, poisoned outputs, eager pieces and each shape's default without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = family, .filters = &.{"Flash Next MTP lean prefill:"} })).step);
    const routed = b.step("test-flashnext-routed-plan-host", "One-rank routed plans exclude the shared placeholder with identical launch descriptors");
    routed.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = family, .filters = &.{"CUDA routed plan:"} })).step);
    all.dependOn(routed);
    const moe = b.step("test-moetile-host", "Shared down slot fixtures, launch dispatch and contract records without a GPU");
    all.dependOn(moe);
    moe.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cuda, .filters = &.{ "shared down stride", "experts FACT layout" } })).step);
    moe.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = family, .filters = &.{ "K32 family dispatch", "FACT_ROWS 128" } })).step);
    const fixtures = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/moetile_tests.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core }, .{ .name = "flashnext", .module = family } } });
    moe.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = fixtures })).step);
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_flashnext_glue_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core }, .{ .name = "flashnext", .module = family } } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    all.dependOn(&run.step);
    const loop_cd = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_flashnext_loop_cd_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "core", .module = core }} });
    const loop_cd_run = b.addRunArtifact(b.addTest(.{ .root_module = loop_cd }));
    all.dependOn(&loop_cd_run.step);
    b.step("test-flashnext-loop-contract-host", "LoopCD kernel contract: fn_loop_cd emulated on the CPU through the gates references, and its planted faults").dependOn(&loop_cd_run.step);
    b.step("test-flashnext-glue-contract-host", "The flashnext prompt contract's served row range and its state alias").dependOn(&run.step);
    const message_starts = b.step("test-flashnext-message-starts-host", "Flash Next's message-start counts, adapters and cache-off parity in Debug and ReleaseSafe");
    for ([_]std.builtin.OptimizeMode{ .debug, .ReleaseSafe }) |mode| {
        const msg_starts = b.createModule(.{ .root_source_file = b.path("zig/src/native/flashnext_message_starts_test.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true, .imports = &.{ .{ .name = "engine_api", .module = family.import_table.get("engine_api").? }, .{ .name = "core", .module = core }, .{ .name = "cuda", .module = cuda }, .{ .name = "flashnext", .module = family } } });
        message_starts.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = msg_starts, .filters = &.{"flashnext message starts:"} })).step);
    }
    all.dependOn(message_starts);
    const gdn_vsplit = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/cuda_gdn_vsplit_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    const gdn_vsplit_run = b.addRunArtifact(b.addTest(.{ .root_module = gdn_vsplit }));
    b.step("test-flashnext-gdn-vsplit-host", "Parallel-V bit-exact GDN prefill math and contract, without a GPU").dependOn(&gdn_vsplit_run.step);
    all.dependOn(&gdn_vsplit_run.step);
    const vs_contract = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_gdn_vsplit_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core }, .{ .name = "flashnext", .module = family } } });
    vs_contract.addAnonymousImport("fatbin_contract_controls", .{ .root_source_file = b.addWriteFiles().add("empty-gdn-controls.fatbin", "") });
    const vs_contract_run = b.addRunArtifact(b.addTest(.{ .root_module = vs_contract }));
    b.step("test-flashnext-gdn-vsplit-contract-host", "Real parallel-V launch packing, complete adapter compile and independent FP32 witness without devices").dependOn(&vs_contract_run.step);
    all.dependOn(&vs_contract_run.step);
}
