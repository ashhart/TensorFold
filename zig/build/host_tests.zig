//! Native Linux CI collects named host tests and compile checks after every build module has registered its steps.

// `test-host-a` and `test-host-b` partition named checks; `test-host` runs their combined coverage.

// Every other named check lands in exactly one shard; a build-time check rejects a name that is missing or doubled.

// Slow names are pinned by group: A gets the CUDA host, the nightly host suite and DeepSeek's long AOT tests.

// A also gets every suite pull requests run: its CI job alone saves the build cache that pull requests restore.

// B gets the server and the compile and HIP suites with their check-* gates.

// The rest go by the low bit of FNV-1a of the name, stable across runs and independent of registration order.

// Named checks often share actions, so B leaves out each one A runs: only both shards together are a full run.

const std = @import("std");
const Step = std.Build.Step;
const Set = std.AutoHashMapUnmanaged(*Step, void);

const Exclusion = struct { name: []const u8, reason: []const u8 };
const exclusions = [_]Exclusion{
    .{ .name = "test-grammar-budget", .reason = "Requires the optional xgrammar checkout and -Dxgrammar=DIR" },
    .{ .name = "test-grammar-tools", .reason = "Requires the optional xgrammar checkout and -Dxgrammar=DIR" },
    .{ .name = "check-release-paths", .reason = "The release-paths CI job checks the separately built release server" },
    .{ .name = "test-startup-states-timing", .reason = "Manual disk startup timing seeds up to 100,000 states" },
    .{ .name = "test-imprint-ops-timing", .reason = "Manual Imprint timing seeds up to 100,000 learned states" },
    .{ .name = "test-host-draw-timing", .reason = "Manual CPU row-draw timing, outside test and CI (#2846)" },
};

// A holds the long execution suites; B holds the compile-heavy and the remaining standalone suites.

const heavy_a = [_][]const u8{
    "test",
    "test-cuda-host",
    "test-host-ci-linux-fast",
    "test-kernel-contract",
    "test-golden",
    "test-gradient-serving",
    "test-qwen-serving-host",
    "test-glm-pdl-scan",
    "test-server-security",
    "test-pull-security",
    "test-host-ci-linux-host",
    "test-host-ci-linux-deepseek",
    "test-dsv41-device-host",
    "test-dsv41-forward",
    "test-sessions-writes-host",
};

const heavy_b = [_][]const u8{
    "test-server-cpu",
    "test-host-ci-linux-compile",
    "test-host-ci-linux-hip",
    "check-drama-cuda-host",
    "check-glm-gather-gpu-host",
    "test-glm-index-emulate",
    "test-glm-rev25-host",
};

pub fn sharedReads(b: *std.Build) void {
    const reads_step = b.step("test-kv-reads-host", "Shared KV layout and bit-exact sparse reads without a GPU");
    reads_step.dependOn(sharedReadsRun(b, .Debug));
    // A changed `@exp` or FMA lowering shows only in an optimizing mode, so the same pins run as ReleaseSafe too.
    const safe_step = b.step("test-kv-reads-safe-host", "The shared KV attention pins under ReleaseSafe, without a GPU");
    safe_step.dependOn(sharedReadsRun(b, .ReleaseSafe));
    if (b.top_level_steps.get("test")) |tests| {
        tests.step.dependOn(reads_step);
        tests.step.dependOn(safe_step);
    }
}

fn sharedReadsRun(b: *std.Build, optimize: std.builtin.OptimizeMode) *Step {
    const reads = b.createModule(.{ .root_source_file = b.path("zig/src/core/shared_kv.zig"), .target = b.graph.host, .optimize = optimize });
    return &b.addRunArtifact(b.addTest(.{ .root_module = reads })).step;
}

pub fn wire(b: *std.Build, target: std.Build.ResolvedTarget) void {
    const host = b.graph.host.result;
    if (host.os.tag != .linux or target.result.os.tag != host.os.tag or
        target.result.cpu.arch != host.cpu.arch or target.result.abi != host.abi) return;

    const all = b.step("test-host", "Native Linux host tests and compile checks with reviewed exclusions");
    const shard_a = b.step("test-host-a", "First shard of the native Linux host tests and compile checks");
    const shard_b = b.step("test-host-b", "Second shard of the native Linux host tests and compile checks, less what test-host-a runs");
    all.dependOn(shard_a);
    all.dependOn(shard_b);

    var reach_a: Set = .empty;
    var reach_b: Set = .empty;
    for (heavy_a) |name| if (b.top_level_steps.get(name)) |top| collect(b.allocator, &top.step, &reach_a);
    for (heavy_b) |name| if (b.top_level_steps.get(name)) |top| collect(b.allocator, &top.step, &reach_b);

    var rejected: std.ArrayList(*Step) = .empty;
    for (b.top_level_steps.values()) |top| {
        const name = top.step.name;
        const step = &top.step;
        if (step == all or step == shard_a or step == shard_b or !isCheck(name) or exclusion(name) != null) continue;
        if (step.dependencies.items.len == 0)
            reject(b, &rejected, b.fmt("test-host: named check {s} has no build steps", .{name}));
        if (shardForStep(step, name, &reach_a, &reach_b) == 0) shard_a.dependOn(step) else shard_b.dependOn(step);
    }

    // Read the shards back instead of trusting the loop: a doubled name must fail before CI runs it twice.
    var in_a: Set = .empty;
    var in_b: Set = .empty;
    for (shard_a.dependencies.items) |dep| _ = in_a.getOrPut(b.allocator, dep) catch @panic("OOM");
    for (shard_b.dependencies.items) |dep| _ = in_b.getOrPut(b.allocator, dep) catch @panic("OOM");
    for (shard_b.dependencies.items) |dep| {
        if (in_a.contains(dep))
            reject(b, &rejected, b.fmt("test-host: check {s} is in both shards", .{dep.name}));
    }
    for (b.top_level_steps.values()) |top| {
        const name = top.step.name;
        const step = &top.step;
        if (step == all or step == shard_a or step == shard_b or !isCheck(name) or exclusion(name) != null) continue;
        if (!in_a.contains(step) and !in_b.contains(step))
            reject(b, &rejected, b.fmt("test-host: check {s} is in neither shard", .{name}));
    }

    // An excluded step may still be reached through an alias declared in either shard.
    var included: Set = .empty;
    collect(b.allocator, shard_a, &included);
    collect(b.allocator, shard_b, &included);
    for (exclusions) |entry| {
        const top = b.top_level_steps.get(entry.name) orelse {
            reject(b, &rejected, b.fmt("test-host: stale exclusion {s}: {s}", .{ entry.name, entry.reason }));
            continue;
        };
        var visited: Set = .empty;
        if (includedBoundary(b.allocator, &top.step, &included, &visited))
            reject(b, &rejected, b.fmt("test-host reaches excluded {s}: {s}", .{ entry.name, entry.reason }));
    }
    if (rejected.items.len != 0) {
        all.dependencies = rejected;
    } else {
        // Taken before the dedup, which only swaps a test run for broader ones that A keeps.
        var ran: Set = .empty;
        collect(b.allocator, shard_a, &ran);
        @import("host_test_dedup.zig").wire(b);
        leaveOut(b, shard_b, &ran);
    }
}

/// Drops every action in `ran` from `shard`, opening named steps that mix both kinds.
fn leaveOut(b: *std.Build, shard: *Step, ran: *const Set) void {
    var seen: Set = .empty;
    var rest: std.ArrayList(*Step) = .empty;
    for (shard.dependencies.items) |dep| keepNew(b, dep, ran, &seen, &rest);
    shard.dependencies = rest;
}

fn keepNew(b: *std.Build, step: *Step, ran: *const Set, seen: *Set, rest: *std.ArrayList(*Step)) void {
    if (ran.contains(step)) return;
    if ((seen.getOrPut(b.allocator, step) catch @panic("OOM")).found_existing) return;
    if (step.tag == .top_level and step.max_rss == 0 and step.owner == b) {
        for (step.dependencies.items) |dep| keepNew(b, dep, ran, seen, rest);
    } else {
        rest.append(b.allocator, step) catch @panic("OOM");
    }
}

fn reject(b: *std.Build, rejected: *std.ArrayList(*Step), message: []const u8) void {
    rejected.append(b.allocator, &b.addFail(message).step) catch @panic("OOM");
}

fn isCheck(name: []const u8) bool {
    return std.mem.eql(u8, name, "test") or std.mem.startsWith(u8, name, "test-") or
        std.mem.startsWith(u8, name, "check-");
}

fn exclusion(name: []const u8) ?Exclusion {
    for (exclusions) |entry| if (std.mem.eql(u8, name, entry.name)) return entry;
    return null;
}

fn shardForStep(step: *Step, name: []const u8, reach_a: *const Set, reach_b: *const Set) u1 {
    for (heavy_a) |heavy| if (std.mem.eql(u8, name, heavy)) return 0;
    for (heavy_b) |heavy| if (std.mem.eql(u8, name, heavy)) return 1;
    const in_a = reach_a.contains(step);
    const in_b = reach_b.contains(step);
    if (in_a and !in_b) return 0;
    if (in_b and !in_a) return 1;
    return shardFor(name);
}

fn shardFor(name: []const u8) u1 {
    for (heavy_a) |heavy| if (std.mem.eql(u8, name, heavy)) return 0;
    for (heavy_b) |heavy| if (std.mem.eql(u8, name, heavy)) return 1;
    var h: u64 = 14695981039346656037;
    for (name) |c| h = (h ^ c) *% 1099511628211;
    return @intCast(h & 1);
}

fn collect(a: std.mem.Allocator, root: *Step, seen: *Set) void {
    if ((seen.getOrPut(a, root) catch @panic("OOM")).found_existing) return;
    for (root.dependencies.items) |dep| collect(a, dep, seen);
}

fn includedBoundary(a: std.mem.Allocator, root: *Step, included: *const Set, seen: *Set) bool {
    if ((seen.getOrPut(a, root) catch @panic("OOM")).found_existing) return false;
    if (included.contains(root)) return true;
    if (root.tag != .top_level) return false;
    for (root.dependencies.items) |dep| if (includedBoundary(a, dep, included, seen)) return true;
    return false;
}
