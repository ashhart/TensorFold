//! CPU checks for halt ordering, with the real lane host and fake target.
const std = @import("std");

pub fn steps(b: *std.Build) void {
    const packed_tests = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/packed_prompt_index_test.zig"), .target = b.graph.host, .optimize = .ReleaseSafe });
    b.step("test-packed-prompt-lookup-host", "Exact packed prompt lookup, allocation rollback and one-million-token footprint").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = packed_tests, .filters = &.{"packed prompt lookup:"} })).step);
    @import("draft_hint_host.zig").steps(b);
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    b.step("test-first-draw-ownership-host", "First-token handles drain on forced admission and failure unwind").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{ "first draw ownership:", "open_first_test" } })).step);
    b.step("test-shared-price-config-host", "Shared draft price predicate accepts every measured or nonshared shape").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"checkSharedPrices:"} })).step);
    b.step("test-path-b-admit-host", "Path B shared admission and priced windows; main's plain-copy rule without majority proposers").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{ "path b:", "a shared minority yields" } })).step);
    const path_b = b.createModule(.{ .root_source_file = b.path("zig/src/native/path_b_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    path_b.addImport("sys", b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys.zig"), .target = b.graph.host, .link_libc = true }));
    b.step("test-path-b-host", "Path B startup refusals on a fake host and its history proposer, without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = path_b })).step);
    b.step("test-adaptive-flags-host", "Strict production adaptive-setting readers and named blank refusals").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"adaptive flags:"} })).step);
    const context_tests = b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"ctx "} }));
    b.step("test-context-depth-host", "Context price isolation and mixed-context draft budgets without devices").dependOn(&context_tests.step);
    b.step("test-x3-copy-cap-host", "Copy-window prefix caps preserve real lane output bytes, sampled and greedy").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"copy cap:"} })).step);
    @import("structured_drafts_host.zig").steps(b, lanes);
    const lone_copy = b.step("test-lone-copy-host", "Lone-copy pricing and all existing lane depth/verification regressions without devices");
    b.step("test-lanes-host", "All core lane regressions without devices").dependOn(lone_copy);
    b.step("test-suffix-vote-host", "Suffix agreement, inactive callback and verifier regressions").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"suffix vote:"} })).step);
    b.step("test-copy-index-host", "Indexed verbatim-suffix copy drafter against a brute-force scan, its caps and skip bar").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"copy index:"} })).step);
    b.step("test-indexed-suffix-host", "Bounded suffix index, copy-first MTP bypass and exact target verification").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"indexed suffix:"} })).step);
    _ = @import("shard_helper.zig").attach(b, lone_copy, b.addTest(.{ .root_module = lanes }), 4);
    b.step("test-draft-replay-host", "MTP and DFlash2-style drafting replayed from kept states mid-reply, without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"draft replay:"} })).step);
    b.step("test-draft-hint-host", "Non-binding grammar draft hint exactness, zero-masking and miss-bypass checks without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"draft hint:"} })).step);
    b.step("test-metal-cost-host", "Metal window timing and retained-price healing without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"Metal window prices:"} })).step);
    b.step("test-metal-cost-review-host", "Warm-budget and tile-edge regression controls without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"Metal review:"} })).step);
    @import("metal_cost_host.zig").steps(b, lanes);
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const startup = b.createModule(.{ .root_source_file = b.path("zig/lane_start_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "lanes", .module = lanes }, .{ .name = "engine_api", .module = api } } });
    b.step("test-lane-startup-host", "Actual startup refusal before cache, trace and worker side effects").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = startup, .filters = &.{"lane startup:"}, .test_runner = .{ .path = b.path("zig/lane_start_runner.zig"), .mode = .simple } })).step);
    const warm = b.createModule(.{ .root_source_file = b.path("zig/src/native/planned_warm.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "lanes", .module = lanes }, .{ .name = "engine_api", .module = api } } });
    b.step("test-metal-planned-warm-host", "Planned cache warm policy and unchanged normal marks without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = warm })).step);
    const interrupted = b.createModule(.{ .root_source_file = b.path("zig/src/core/lane_host_interrupted_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    b.step("test-preempt-prefill-host", "Retain completed prefill without a backend cancellation hook").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = interrupted, .filters = &.{"preempt prefill:"} })).step);
    b.step("test-lane-interrupted-host", "Interrupted prompt retention and clean retries without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = interrupted, .filters = &.{"interrupted prefill:"} })).step);
    const seeds = b.addOptions(); // -Dexplore-seeds=N sweeps N schedules; -Dexplore-seed=S replays one
    seeds.addOption(u32, "seeds", b.option(u32, "explore-seeds", "Schedules test-lane-explore-host runs a scenario") orelse 200);
    seeds.addOption(?u64, "seed", b.option(u64, "explore-seed", "One lane host schedule to replay (a failure prints it)"));
    seeds.addOption(bool, "tally", b.option(bool, "explore-tally", "Print what the explored schedules did") orelse false);
    const explore = b.createModule(.{ .root_source_file = b.path("zig/src/core/lane_host_explore_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    explore.addOptions("explore_options", seeds);
    b.step("test-lane-explore-host", "Lane host invariants under seeded arrivals, cancels, room and pressure, without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = explore, .filters = &.{"explore:"} })).step);
    b.step("test-lanes-sampler-launch-host", "A Metal sampler launch of many rows binds each row's one-row bytes, without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"sampler launch:"} })).step);
    const entropy_gov = b.step("test-entropy-draft-gov-host", "Entropy/fork-guided strictly-exact speculative draft-depth governor in Debug and ReleaseSafe");
    for ([_]std.builtin.OptimizeMode{ .debug, .ReleaseSafe }) |mode| {
        const m = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true });
        entropy_gov.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"entropy draft gov:"} })).step);
    }
    const forced_room = b.step("test-forced-room-host", "#11470: forced closes stay within the context window, in Debug and ReleaseSafe");
    for ([_]std.builtin.OptimizeMode{ .debug, .ReleaseSafe }) |mode| {
        const m = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true });
        forced_room.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"forced room:"} })).step);
    }
    b.step("test-forced-drain-host", "Forced think and loop closes read the queued draws they replace, past a 64-draw ring, without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"forced drain:"} })).step);
    b.step("test-lanes-stage-host", "Pipelined shared rounds on a fake two-stage target: k = 1 today's rounds, drains first").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"stage rounds:"} })).step);
    b.step("test-shared-reprobe-host", "Zero-grant shared streams re-probe with backoff, keep the floor, and fail by name").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"shared re-probe:"} })).step);
    b.step("test-lane-slot-reuse-host", "Drafted replies equal plain ones as streams join, end, cancel and reuse slots").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"slot reuse:"} })).step);
    b.step("test-lane-invariance-host", "Batch-composition token, stop and RNG-position invariance with a fake target").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"lane invariance:"} })).step);
    const strand = b.createModule(.{ .root_source_file = b.path("zig/src/core/lane_host_strand_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    b.step("test-lane-strand-host", "Refused, cancelled and failed requests give back every lane, page and slot without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = strand, .filters = &.{"lane strand:"} })).step);
    const telemetry = b.step("test-adaptive-depth-telemetry-host", "#8034: TF_ADAPTIVE_DEPTH's adjusted estimates, counted and reported by the real lane worker");
    for ([_]*std.Build.Module{ lanes, api }) |m| telemetry.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"adaptive depth telemetry:"} })).step);
    b.step("test-lane-condition-stress-host", "A held score asker's wake is not taken by the lane thread's timed idle waits, without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{"lane condition stress:"} })).step);
    const halt = b.addTest(.{ .root_module = api, .filters = &.{ "halt (", "halt fails" } });
    b.step("test-lane-halt-host", "Halt ordering with a fake backend and no GPU dependencies").dependOn(&b.addRunArtifact(halt).step);
    b.step("test-lane-lone-host", "Existing lone-driver handoff and reclaim with a fake backend").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{"lone driver"} })).step);
    b.step("test-priced-shared-startup-host", "Priced recording targets and actual unpriced startup refusal").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{ "lane_root_copy_test", "lane_host_first_test", "lane_host_many_test", "unpriced" } })).step);
    @import("unbounded_core_host.zig").steps(b, lanes, api);
    const lane_api = b.step("test-lane-api-host", "Shared lane host and engine API CPU regressions");
    _ = @import("shard_helper.zig").attach(b, lane_api, b.addTest(.{ .root_module = api }), 4);
    const warm_cache = b.step("test-lane-cache-warm-host", "Idle warming preserves foreground cache states in Debug and ReleaseSafe");
    for ([_]std.builtin.OptimizeMode{ .debug, .ReleaseSafe }) |mode| {
        const warm_lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true });
        const warm_api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = warm_lanes }} });
        warm_cache.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = warm_api, .filters = &.{ "warm cache:", "idle-only warm:", "held warm:", "queued cache: progress", "lane_host_warm_test", "cache info:" } })).step);
    }
    b.step("test-drafter-shared-prices-host", "Legacy drafter prices and explicitly measured shared rounds through the real configuration").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"drafter shared prices:"} })).step);
    b.step("test-shared-price-learning-host", "Independent plain prices and signed row learning together without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{ "shared combined prices:", "shared price modes:" } })).step);
    b.step("test-hold-pass-host", "A drafter's timed hold pass priced against copy rounds under a legacy cap, without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"hold pass:"} })).step);
    b.step("test-lazy-absorb-host", "Depth-0 rows owed to a drafter and absorbed before its next hold, as eager absorbing, without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"lazy absorb:"} })).step);
    b.step("test-wait-reasons-host", "Stored wait reasons in the load ledger with a fake backend and planner").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{"wait reason ledger:"} })).step);
    const spares = b.step("test-cache-spares-host", "Fallback and guarded keeps preserve cache retention");
    for ([_][]const u8{ "lane_cache_promise_test.zig", "prompt_cache_promised_test.zig" }) |file| {
        const m = b.createModule(.{ .root_source_file = b.path(b.fmt("zig/src/core/{s}", .{file})), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
        spares.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"queued cache: spares:"} })).step);
    }
    b.step("test-conversation-cache-host", "Returning conversation eviction and queued-resume regressions without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{ "newest cache:", "queued cache:" } })).step);
    const lookup_failure = b.createModule(.{ .root_source_file = b.path("zig/src/core/lane_cache_lookup_fail_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    b.step("test-cache-lookup-failure-host", "A failed prompt-cache lookup runs cold, named and counted once; planners free on failure").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lookup_failure, .filters = &.{"prompt cache lookup failure:"} })).step);
    b.step("test-cache-progress-host", "One-state follow-ups and new conversations keep their next endpoint").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{"queued cache: progress"} })).step);
    b.step("test-snapshot-index-host", "Prompt-cache lookup index against the whole-store scan, without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{"snapshot index:"} })).step);
    b.step("test-rows-prefetch-host", "Disk states read ahead for queued requests: equality, cancellation, fallbacks").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{"prefetch:"} })).step);
    b.step("test-embedding-lane-host", "Prompt-only embedding jobs on the actual lane worker without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{"embedding lane:"} })).step);
    b.step("test-prefill-service-host", "The opt-in prompt-row budget beside decoding streams on the lane host with a fake backend").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{"prefill service:"} })).step);
    b.top_level_steps.get("test-indexed-suffix-host").?.step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{"indexed suffix:"} })).step);
    const copies = b.step("test-root-copy-host", "Root copy precedence, drafter absorption and real worker checks without GPU");
    copies.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{ "root copy:", "earlier answer realigns" } })).step);
    copies.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{"root copy:"} })).step);
}
