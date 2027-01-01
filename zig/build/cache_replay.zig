//! Host-only prompt snapshot eviction measurement; it neither imports a device backend nor changes the engine.
const std = @import("std");
pub fn steps(b: *std.Build) void {
    @import("imprint_forget_host.zig").steps(b);
    const target = b.graph.host;
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    const cache = b.createModule(.{ .root_source_file = b.path("zig/src/core/prompt_cache.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const imports: []const std.Build.Module.Import = &.{.{ .name = "cache", .module = cache }};
    const lanes_debug = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = .debug, .link_libc = true });
    const cache_debug = b.createModule(.{ .root_source_file = b.path("zig/src/core/prompt_cache.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes_debug }} });
    const debug_imports: []const std.Build.Module.Import = &.{.{ .name = "cache", .module = cache_debug }};
    const tool = b.addExecutable(.{ .name = "tf-cache-replay", .root_module = b.createModule(.{ .root_source_file = b.path("zig/cache_replay.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = imports }) });
    b.step("compile-cache-replay-host", "Compile the host-only snapshot eviction replay").dependOn(&b.addInstallArtifact(tool, .{}).step);
    const replay = b.addRunArtifact(tool);
    replay.addPassthruArgs();
    replay.has_side_effects = true;
    b.step("cache-replay", "Replay synthetic agent traces on native main and experimental eviction selectors").dependOn(&replay.step);
    const tests = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/cache_replay_test.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = debug_imports }), .filters = &.{"cache replay:"} });
    b.step("test-cache-replay-host", "Replay equivalence, ownership, accounting and selector witnesses without devices").dependOn(&b.addRunArtifact(tests).step);
    const existing = b.addTest(.{ .root_module = cache_debug });
    const prompt_cache = b.step("test-prompt-cache-host", "The snapshot store's existing host suite without a device backend");
    _ = @import("shard_helper.zig").attach(b, prompt_cache, existing, 4);
    const message_starts = b.step("test-prompt-head-message-starts-host", "Early message starts and default tail cuts in Debug and ReleaseSafe");
    for ([_]*std.Build.Module{ cache_debug, cache }) |module| {
        const focused = b.addTest(.{ .root_module = module, .filters = &.{ "head message starts:", "cuts picks the latest" } });
        message_starts.dependOn(&b.addRunArtifact(focused).step);
    }
    const shared_tail = b.step("test-prompt-shared-tail-host", "Shared system-prompt protection and tail-edit prefix reuse in Debug and ReleaseSafe");
    for ([_]*std.Build.Module{ cache_debug, cache }) |module| {
        shared_tail.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = module, .filters = &.{ "shared prefix:", "tail edit:" } })).step);
    }
    const budget_tests = b.addTest(.{ .root_module = cache_debug, .filters = &.{"cache budget fallback:"} });
    b.step("test-prompt-cache-budget-host", "Affordable legal cold checkpoints and exact state reuse without devices").dependOn(&b.addRunArtifact(budget_tests).step);
    const miss_tests = b.addTest(.{ .root_module = cache_debug, .filters = &.{"miss reasons:"} });
    b.step("test-prompt-cache-miss-host", "Prompt-cache miss attribution without a device backend").dependOn(&b.addRunArtifact(miss_tests).step);
    const paged = b.createModule(.{ .root_source_file = b.path("zig/src/core/prompt_radix.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes_debug }} });
    b.step("test-paged-prompt-cache-host", "Paged prompt lookup, ownership, eviction and miss reasons without a device").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = paged, .filters = &.{ "paged miss why:", "head message starts:" } })).step);
    const store_tests = b.addTest(.{ .root_module = cache_debug, .filters = &.{ "prompt_cache", "prompt_radix" } });
    b.step("test-cache-store-host", "Snapshot store lookup, lifetime, reservation and eviction tests without devices").dependOn(&b.addRunArtifact(store_tests).step);
    const point = b.step("test-cache-touch-core-host", "Durable point tickets: publish association, refusal and metadata-only touch in Debug and ReleaseSafe");
    for ([_]*std.Build.Module{ cache_debug, cache }) |module| {
        const point_tests = b.addTest(.{ .root_module = module, .filters = &.{"durable point:"} });
        point.dependOn(&b.addRunArtifact(point_tests).step);
    }
    const trust = b.step("test-cache-trust-host", "SSD cache unavailability, miss attribution, and shared-prefix safety in Debug and ReleaseSafe");
    for ([_]*std.Build.Module{ cache_debug, cache }) |module| {
        const trust_tests = b.addTest(.{ .root_module = module, .filters = &.{"cache trust:"} });
        trust.dependOn(&b.addRunArtifact(trust_tests).step);
    }
    const agent = b.addExecutable(.{ .name = "tf-cache-agent-replay", .root_module = b.createModule(.{ .root_source_file = b.path("zig/cache_agent_replay.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = imports }) });
    const agent_run = b.addRunArtifact(agent);
    agent_run.has_side_effects = true;
    b.step("cache-agent-replay", "Fixed long shared-system agents, phased chats and one-off prompt traces").dependOn(&agent_run.step);
    const agent_tests = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/cache_agent_test.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = imports }), .filters = &.{"agent cache replay:"} });
    b.step("test-cache-agent-host", "Native shared-prefix replay, adapter equivalence and exact rows without devices").dependOn(&b.addRunArtifact(agent_tests).step);
    const decay_tests = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/cache_decay_test.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = debug_imports }), .filters = &.{"cache decay:"} });
    b.step("test-cache-decay-host", "Bounded resume priority, cohort replacement and native eviction protections").dependOn(&b.addRunArtifact(decay_tests).step);
    const confirm = b.addExecutable(.{ .name = "tf-cache-confirm-replay", .root_module = b.createModule(.{ .root_source_file = b.path("zig/cache_confirm_replay.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = imports }) });
    const confirm_main = b.addRunArtifact(confirm);
    confirm_main.addArg("main");
    confirm_main.has_side_effects = true;
    b.step("cache-confirm-main", "Native baseline on the fixed confirmation seeds").dependOn(&confirm_main.step);
    const confirm_decay = b.addRunArtifact(confirm);
    confirm_decay.addArg("decayed_resume");
    confirm_decay.has_side_effects = true;
    b.step("cache-confirm-decayed", "Frozen selector on the fixed confirmation seeds").dependOn(&confirm_decay.step);
    const confirm_native = b.addRunArtifact(confirm);
    confirm_native.addArg("native_decayed");
    confirm_native.has_side_effects = true;
    b.step("cache-confirm-native", "Native store opt-in on the fixed confirmation seeds").dependOn(&confirm_native.step);
    const confirm_tests = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/cache_confirm_test.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = imports }), .filters = &.{"cache confirm:"} });
    b.step("test-cache-confirm-host", "Native replay equivalence on fresh confirmation seeds").dependOn(&b.addRunArtifact(confirm_tests).step);
}

pub fn replyPoint(b: *std.Build, api_mod: *std.Build.Module) *std.Build.Step {
    const step = b.step("test-lane-reply-point-host", "Finished replies carry a durable point ticket only after publish, and touch without inference");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api_mod, .filters = &.{"prompt_cache durable point:"} })).step);
    return step;
}
