//! Shares one compiled binary across host test steps that share a root module (unfiltered or filtered-only).
const std = @import("std");
const Step = std.Build.Step;

const GroupKey = struct {
    root_module: *std.Build.Module,
    use_llvm: ?bool,
    use_lld: ?bool,
    linkage: ?std.builtin.LinkMode,
    bundle_compiler_rt: ?bool,
    pie: ?bool,
    lto: ?std.zig.LtoMode,
    max_rss: u64,
};

const Group = struct {
    runs: std.ArrayList(*Step.Run) = .empty,
    compiles: std.AutoHashMapUnmanaged(*Step.Compile, void) = .empty,
    has_filtered: bool = false,
    has_unfiltered: bool = false,
    has_runtime_args: bool = false,
};

fn runnerSource(b: *std.Build, zero_frame: bool) std.Build.LazyPath {
    const generator = b.addExecutable(.{
        .name = if (zero_frame) "test-runner-source-macos" else "test-runner-source-filter",
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/build/test_runner_source.zig"),
            .target = b.graph.host,
            .optimize = .debug,
        }),
    });
    const run = b.addRunArtifact(generator);
    run.addFileArg(std.Build.LazyPath.zig_lib.path(b, "compiler/test_runner.zig"));
    const out = run.addOutputFileArg(if (zero_frame) "test_runner_macos.zig" else "test_runner_filter.zig");
    run.addArg(if (zero_frame) "--zero-frame" else "--filter-only");
    return out;
}

pub fn checks(b: *std.Build) void {
    const step = b.step("test-shared-filtered-tests-host", "Shared runtime-filtered test runner selects matching tests and isolates planted failures");
    const pass_opts = b.addOptions();
    pass_opts.addOption(bool, "fail", false);
    const pass_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/shared_filter_probe.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    });
    pass_mod.addOptions("filter_probe", pass_opts);
    // Unfiltered + filtered on the same root module: wire() shares one compiled binary.
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = pass_mod })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = pass_mod, .filters = &.{"keep:"} })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = pass_mod, .filters = &.{ "keep:", "also:" } })).step);

    // Filtered-only sharing compiles once with the union of requested filters, excluding unselected failures.
    const filtered_only_opts = b.addOptions();
    filtered_only_opts.addOption(bool, "fail", true);
    const filtered_only_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/shared_filter_probe.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    });
    filtered_only_mod.addOptions("filter_probe", filtered_only_opts);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = filtered_only_mod, .filters = &.{"keep:"} })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = filtered_only_mod, .filters = &.{"also:"} })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = filtered_only_mod, .filters = &.{"myprobe's ok:"} })).step);

    // Planted failure probe verifies --tf-filter skips unselected failures and catches selected ones.
    const fail_opts = b.addOptions();
    fail_opts.addOption(bool, "fail", true);
    const fail_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/shared_filter_probe.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    });
    fail_mod.addOptions("filter_probe", fail_opts);
    const filter_src = runnerSource(b, false);
    const fail_server_exe = b.addTest(.{ .root_module = fail_mod, .test_runner = .{ .path = filter_src, .mode = .server } });
    const skip_planted = b.addRunArtifact(fail_server_exe);
    skip_planted.addArg("--tf-filter=keep:");
    step.dependOn(&skip_planted.step);

    const fail_simple_exe = b.addTest(.{ .root_module = fail_mod, .test_runner = .{ .path = filter_src, .mode = .simple } });
    const run_planted = b.addRunArtifact(fail_simple_exe);
    run_planted.addArg("--tf-filter=planted:");
    run_planted.setName("shared filter runner executes selected failing test");
    run_planted.expectExitCode(1);
    step.dependOn(&run_planted.step);
    const runtime_filter = b.addRunArtifact(b.addTest(.{ .root_module = fail_mod }));
    runtime_filter.addArg("--tf-filter=keep:");
    step.dependOn(&runtime_filter.step);

    // Shard flags partition one compiled test binary across parallel runs with zero dropped tests.
    const shard_exe = b.addTest(.{ .root_module = pass_mod });
    inline for (0..2) |shard_i| {
        const shard_run = b.addRunArtifact(shard_exe);
        shard_run.addArg(std.fmt.comptimePrint("--tf-shard={d}/2", .{shard_i}));
        step.dependOn(&shard_run.step);
    }
}

pub fn wire(b: *std.Build) void {
    var visited: std.AutoHashMapUnmanaged(*Step, void) = .empty;
    var non_run_refs: std.AutoHashMapUnmanaged(*Step.Compile, void) = .empty;
    var runs: std.ArrayList(*Step.Run) = .empty;

    for (b.top_level_steps.values()) |top| {
        collect(b.allocator, &top.step, null, &visited, &non_run_refs, &runs);
    }

    var groups: std.AutoHashMapUnmanaged(GroupKey, Group) = .empty;
    for (runs.items) |run| {
        const compile = eligibleCompile(run, &non_run_refs) orelse continue;
        const key: GroupKey = .{
            .root_module = compile.root_module,
            .use_llvm = compile.use_llvm,
            .use_lld = compile.use_lld,
            .linkage = compile.linkage,
            .bundle_compiler_rt = compile.bundle_compiler_rt,
            .pie = compile.pie,
            .lto = compile.lto,
            .max_rss = compile.step.max_rss,
        };
        const gop = groups.getOrPut(b.allocator, key) catch @panic("OOM");
        if (!gop.found_existing) gop.value_ptr.* = .{};
        gop.value_ptr.runs.append(b.allocator, run) catch @panic("OOM");
        _ = gop.value_ptr.compiles.getOrPut(b.allocator, compile) catch @panic("OOM");
        if (compile.filters.len > 0) {
            gop.value_ptr.has_filtered = true;
        } else {
            gop.value_ptr.has_unfiltered = true;
        }
        if (run.argv.items.len > 1) gop.value_ptr.has_runtime_args = true;
    }

    var filter_runner: ?std.Build.LazyPath = null;
    var macos_runner: ?std.Build.LazyPath = null;

    var it = groups.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        const group = entry.value_ptr.*;
        // Sharing filters, runtime filter/shard args, or apostrophe filters requires the custom runner.
        const has_quote_filter = groupHasQuoteFilter(group.runs.items);
        if (!group.has_runtime_args and !has_quote_filter and (!group.has_filtered or group.compiles.count() < 2)) continue;
        if (!sameCompileDeps(group.runs.items)) continue;

        const first_compile = group.runs.items[0].producer.?;
        const is_macos = key.root_module.resolved_target.?.result.os.tag == .macos;
        const rsrc = if (is_macos) blk: {
            if (macos_runner == null) macos_runner = runnerSource(b, true);
            break :blk macos_runner.?;
        } else blk: {
            if (filter_runner == null) filter_runner = runnerSource(b, false);
            break :blk filter_runner.?;
        };

        // Filtered-only groups compile once with the sorted filter union so stubbed modules skip unselected tests.
        const shared_filters: []const []const u8 = if (group.has_unfiltered) &.{} else unionFilters(b.allocator, group.runs.items);

        const shared = b.addTest(.{
            .root_module = key.root_module,
            .filters = shared_filters,
            .test_runner = .{ .path = rsrc, .mode = .server },
            .use_llvm = key.use_llvm,
            .use_lld = key.use_lld,
            .max_rss = key.max_rss,
        });
        shared.linkage = key.linkage;
        shared.bundle_compiler_rt = key.bundle_compiler_rt;
        shared.pie = key.pie;
        shared.lto = key.lto;
        _ = shared.getEmittedBin();
        for (first_compile.step.dependencies.items) |dep| {
            addUniqueDep(b.allocator, &shared.step, dep);
        }

        for (group.runs.items) |run| {
            const old = run.producer.?;
            run.producer = shared;
            for (run.argv.items) |*arg| {
                if (arg.* == .artifact and arg.artifact.artifact == old) {
                    arg.artifact.artifact = shared;
                }
            }
            replaceDep(b.allocator, &run.step, &old.step, &shared.step);
            for (old.filters) |flt| {
                run.addArg(b.fmt("--tf-filter={s}", .{flt}));
            }
        }
    }
}

/// Returns a quote-free substring of `flt` so Windows `@responsefile` args never hit Zig's `'` tokenizer bug.
fn safeCompileFilter(flt: []const u8) []const u8 {
    if (std.mem.indexOfScalar(u8, flt, '\'') == null) return flt;
    var best: []const u8 = "";
    var it = std.mem.splitScalar(u8, flt, '\'');
    while (it.next()) |part| {
        const trimmed = std.mem.trim(u8, part, " ");
        if (trimmed.len > best.len) best = trimmed;
    }
    return best;
}

fn groupHasQuoteFilter(runs: []*Step.Run) bool {
    for (runs) |run| {
        for (run.producer.?.filters) |flt| {
            if (std.mem.indexOfScalar(u8, flt, '\'') != null) return true;
        }
    }
    return false;
}

fn unionFilters(a: std.mem.Allocator, runs: []*Step.Run) []const []const u8 {
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    var out: std.ArrayList([]const u8) = .empty;
    for (runs) |run| {
        for (run.producer.?.filters) |flt| {
            const safe = safeCompileFilter(flt);
            if (safe.len == 0) return &.{};
            if (!(seen.getOrPut(a, safe) catch @panic("OOM")).found_existing) {
                out.append(a, safe) catch @panic("OOM");
            }
        }
    }
    std.mem.sort([]const u8, out.items, {}, lessThanStr);
    return out.items;
}

fn lessThanStr(_: void, lhs: []const u8, rhs: []const u8) bool {
    return std.mem.order(u8, lhs, rhs) == .lt;
}

fn eligibleCompile(run: *Step.Run, non_run_refs: *const std.AutoHashMapUnmanaged(*Step.Compile, void)) ?*Step.Compile {
    if (run.stdio != .zig_test) return null;
    if (run.argv.items.len == 0) return null;
    for (run.argv.items[1..]) |arg| {
        if (arg != .bytes or (!std.mem.startsWith(u8, arg.bytes, "--tf-shard=") and
            !std.mem.startsWith(u8, arg.bytes, "--tf-filter="))) return null;
    }
    if (run.argv.items[0] != .artifact) return null;
    const compile = run.producer orelse return null;
    if (run.argv.items[0].artifact.artifact != compile) return null;
    if (compile.kind != .@"test") return null;
    if (compile.test_runner != null) return null;
    if (compile.root_module.resolved_target == null) return null;
    if (non_run_refs.contains(compile)) return null;
    return compile;
}

fn sameCompileDeps(runs: []*Step.Run) bool {
    const base_deps = runs[0].producer.?.step.dependencies.items;
    for (runs[1..]) |run| {
        const deps = run.producer.?.step.dependencies.items;
        if (deps.len != base_deps.len) return false;
        for (deps, base_deps) |a, b_dep| {
            if (a != b_dep) return false;
        }
    }
    return true;
}

fn addUniqueDep(a: std.mem.Allocator, step: *Step, dep: *Step) void {
    for (step.dependencies.items) |existing| {
        if (existing == dep) return;
    }
    step.dependencies.append(a, dep) catch @panic("OOM");
}

fn replaceDep(a: std.mem.Allocator, step: *Step, old_dep: *Step, new_dep: *Step) void {
    var replaced = false;
    for (step.dependencies.items) |*dep| {
        if (dep.* == old_dep) {
            dep.* = new_dep;
            replaced = true;
        }
    }
    if (!replaced) addUniqueDep(a, step, new_dep);
}

fn collect(
    a: std.mem.Allocator,
    step: *Step,
    parent: ?*Step,
    visited: *std.AutoHashMapUnmanaged(*Step, void),
    non_run_refs: *std.AutoHashMapUnmanaged(*Step.Compile, void),
    runs: *std.ArrayList(*Step.Run),
) void {
    if (step.cast(Step.Compile)) |compile| {
        const owned_by_parent_run = if (parent) |p| blk: {
            if (p.cast(Step.Run)) |prun| break :blk prun.producer == compile;
            break :blk false;
        } else false;
        if (!owned_by_parent_run) {
            _ = non_run_refs.getOrPut(a, compile) catch @panic("OOM");
        }
    }
    if ((visited.getOrPut(a, step) catch @panic("OOM")).found_existing) return;
    if (step.cast(Step.Run)) |run| {
        runs.append(a, run) catch @panic("OOM");
        for (run.argv.items, 0..) |arg, i| {
            if (arg == .artifact and (i > 0 or run.producer != arg.artifact.artifact)) {
                _ = non_run_refs.getOrPut(a, arg.artifact.artifact) catch @panic("OOM");
            }
        }
    }
    for (step.dependencies.items) |dep| {
        collect(a, dep, step, visited, non_run_refs, runs);
    }
}
