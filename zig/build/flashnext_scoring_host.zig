//! Flash Next's existing proposal checks and its decision capability share one production module.
const std = @import("std");
pub fn steps(b: *std.Build, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, family: *std.Build.Module, parent: *std.Build.Step) void {
    @import("flashnext_proposal_host.zig").steps(b, cuda, core, lanes, family);
    const draws = b.addRunArtifact(b.addTest(.{ .root_module = family, .filters = &.{ "Flash Next nonfinite:", "Flash Next batch draws:" } }));
    b.step("test-flashnext-draw-host", "Production row draws and launch grids on the recording CUDA device").dependOn(&draws.step);
    parent.dependOn(&draws.step);
    const qwen4_rollback = b.addRunArtifact(b.addTest(.{ .root_module = family, .filters = &.{"host rollback bookkeeping and launch geometry"} }));
    const qwen4_restore = b.addRunArtifact(b.addTest(.{ .root_module = family, .filters = &.{"rank cache restore:"} }));
    qwen4_restore.setEnvironmentVariable("TF_FLASHNEXT_KV_PAGE_TEST", "128");
    const qwen4_lifecycle = b.step("test-qwen4-qsa-lifecycle-host", "Production MTP rollback and QSA snapshot restore on reversed pages without a GPU");
    qwen4_lifecycle.dependOn(&qwen4_rollback.step);
    qwen4_lifecycle.dependOn(&qwen4_restore.step);

    const scoring = b.addRunArtifact(b.addTest(.{ .root_module = family, .filters = &.{
        "decision capability:",
        "the logsumexp",
        "QSA cache descriptors",
        "kept-state facts distinguish BF16 and FP8 Qwen4 representations",
        "fp8 is admitted only with the qwen4_moe set",
        "loop snapshot: each extra slot",
        "captured dispatch keeps FP8 QSA",
        "paged launches:",
        "FP8 QSA paged launches",
        "a sequence's device bytes",
        "Qwen4 target and MTP QSA cache accounting derives bytes from the selected descriptor",
        "a stream at 65,536 tokens",
        "a draft at 65,536 tokens",
        "a state's bytes",
        "a page's parts tile it in order",
        "the image covers a state's device bytes",
        "the image's parts are cuda_snap.move's pieces",
    } }));
    b.step("test-flashnext-score-host", "Flash Next scoring and QSA cache layout contracts without devices").dependOn(&scoring.step);
    parent.dependOn(&scoring.step);
    const screen = b.addRunArtifact(b.addTest(.{ .root_module = family, .filters = &.{ "head screen:", "shared verify dispatch:" } }));
    b.step("test-flashnext-head-screen-host", "Head screen operator, consumer, cleanup, FP32 enclosure and negative controls without devices").dependOn(&screen.step);
    parent.dependOn(&screen.step);
    const shared_graphs = b.addRunArtifact(b.addTest(.{ .root_module = family, .filters = &.{ "lanes' DeltaNet steps:", "PleLanes and TapLanes:", "SharedKey.initStaged", "canStageAll", "shared graph cache:", "Flash Next DFlash2" } }));
    b.step("test-flashnext-shared-graphs-host", "Device-staged GDN/PLE/tap lanes, slot-agnostic SharedKey graphs, and GPU sampled DFlash2 host controls").dependOn(&shared_graphs.step);
    parent.dependOn(&shared_graphs.step);
}
