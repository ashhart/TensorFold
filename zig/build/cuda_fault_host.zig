//! CUDA failure recovery and serving readiness exercised on host-only runtime/family modules.
const std = @import("std");

pub fn steps(b: *std.Build, cuda: *std.Build.Module, flashnext: *std.Build.Module, native: *std.Build.Module) void {
    b.step("test-flashnext-warm-host", "Actual CUDA warm image policy and lane admission without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = flashnext, .filters = &.{ "a reply's warm pass", "four concurrent streams all retain MTP", "eight concurrent streams all retain MTP" } })).step);
    const pieces = b.addRunArtifact(b.addTest(.{ .root_module = flashnext, .filters = &.{ "cuda_kv_pieces_test.", "cuda_kv_init_test.", "cuda_lanes_verify_test.", "graph tail:", "window graph" } }));
    b.step("test-flashnext-state-pages-host", "State pieces, scattered-page lookahead and failed opens without devices").dependOn(&pieces.step);
    const rule_tests = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/cuda_lanes_draft_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    var rule_imports = flashnext.import_table.iterator();
    while (rule_imports.next()) |entry| rule_tests.addImport(entry.key_ptr.*, entry.value_ptr.*);
    b.step("test-flashnext-draft-rule-host", "Shared greedy drafting keeps the configured confidence without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = rule_tests })).step);
    const dflash = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/cuda_dflash2_host_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    var dflash_imports = flashnext.import_table.iterator();
    while (dflash_imports.next()) |entry| dflash.addImport(entry.key_ptr.*, entry.value_ptr.*);
    b.step("test-flashnext-dflash2-host", "DFlash2 lane ownership, failed uploads and drain recovery without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = dflash, .filters = &.{"DFlash2"} })).step);
    b.step("test-cuda-context-health-host", "Sticky CUDA context faults and real graph-instantiation refusal without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cuda, .filters = &.{ "CUDA context health:", "CUDA graph refusal:" } })).step);
    b.step("test-flashnext-loader-host", "The threaded NVFP4 expert loader: the loop's words, no pinned or device memory left after a failed load, geometry first").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = flashnext, .filters = &.{"Flash Next expert loader:"} })).step);
    b.step("test-flashnext-completion-host", "Actual CUDA sequence rollback drains asynchronous destinations before release").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"Flash Next completion:"} })).step);
    b.step("test-flashnext-share-host", "TF_KV_SHARE on Flash Next: the load's decision and plan, lanes' own states, adopted pages, kept states, the query").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = flashnext, .filters = &.{ "Flash Next share:", "Flash Next's load refusals are worded" } })).step);
    b.step("test-flashnext-window-host", "The served copy window, retained snapshot policy, cache representation and geometry").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = flashnext, .filters = &.{ "the served copy window widens", "the boot check's sweep", "a draft at 65,536 tokens", "the saved pieces follow", "the window's waits", "a state's bytes", "a state at a rank's half", "Qwen4 drafter rows in a 1M prompt ladder", "Qwen4 cache and draft-window geometry", "default-off snapshot charging", "disk row image keeps a uniform full layout", "target-only snapshot refuses a drafted restore", "target-only prepared prefix finishes with a live drafter", "only Qwen4 drops cached drafter rows" } })).step);
    const cache_planner_tests = b.createModule(.{ .root_source_file = b.path("zig/src/core/prompt_cache_intermediate_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    var cache_planner_imports = flashnext.import_table.iterator();
    while (cache_planner_imports.next()) |entry| cache_planner_tests.addImport(entry.key_ptr.*, entry.value_ptr.*);
    b.step("test-flashnext-cache-planner-host", "Drafted MTP requests prefer reusable full ladder checkpoints over target-only cuts").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cache_planner_tests, .filters = &.{
        "a drafted query replaces a target-only endpoint with the nearest full checkpoint",
        "a target-only endpoint yields the deepest fitting full rung, including when the endpoint exceeds budget",
        "a target-only shared cut does not take the only slot from a drafted replacement rung",
        "guarded admission evicts an unrelated entry for the selected full replacement rung",
        "memory pressure does not reserve or evict for a selective replacement rung",
    } })).step);
    b.step("test-nemotron-reset-host", "Nemotron fixed-state reset preserves contiguous and paged KV capacity").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"Nemotron copies: reset clears fixed state"} })).step);
    const closure = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/cuda_draft_closure_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    var closure_imports = flashnext.import_table.iterator();
    while (closure_imports.next()) |entry| closure.addImport(entry.key_ptr.*, entry.value_ptr.*);
    b.step("test-indexed-suffix-flashnext-host", "Copy-only absorption beside MTP drafting at both Flash Next geometries").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = closure, .filters = &.{"indexed suffix:"} })).step);
    b.step("test-flashnext-draft-closure-host", "Production draft entries and select keys at both window geometries").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = closure, .filters = &.{ "Flash Next long context:", "decode graph keys" } })).step);
    b.step("test-flashnext-long-context-host", "Long windows with MTP drafts: select-form graph keys, draft rooms, score reservations, 64-bit kept-state walks").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = flashnext, .filters = &.{ "Flash Next long context:", "rank graphs:", "window graphs:", "decode graph keys", "the cluster form takes" } })).step);
    b.step("test-flashnext-prompt-failure-host", "A failed prompt-buffer fill frees the current and earlier buffers").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = flashnext, .filters = &.{"a failed fill frees the buffer it was filling and every one before it"} })).step);
    b.step("test-cuda-fault-admission-host", "Sticky context health reaches native status and queue admission").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"CUDA context health:"} })).step);
    b.step("test-cuda-readiness-host", "Real native readiness and synchronous startup preparation without shaders").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"family readiness reaches"} })).step);
    b.step("test-startup-log-host", "Ordered startup logs and early P2P facts without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cuda, .filters = &.{"startup log:"} })).step);
}
