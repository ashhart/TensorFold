//! Aggregate dependencies omit covered test runs while individual named steps keep their original selections.
const std = @import("std");
const Step = std.Build.Step;
const Set = std.AutoHashMapUnmanaged(*Step, void);
const Replacements = std.AutoHashMapUnmanaged(*Step, []const *Step);
const Shard = struct { index: usize, count: usize };
const Selection = struct { filters: []const []const u8, shard: ?Shard };
const TestRun = struct { run: *Step.Run, selection: Selection };

pub fn wire(b: *std.Build) void {
    // These invocations test the runner's filter/shard behavior itself, not just the selected test bodies.
    var protected: Set = .empty;
    if (b.top_level_steps.get("test-shared-filtered-tests-host")) |top|
        protect(b, &top.step, &protected);
    for (b.top_level_steps.values()) |top| {
        const name = top.step.name;
        if (!std.mem.eql(u8, name, "test") and !std.mem.startsWith(u8, name, "test-") and
            !std.mem.startsWith(u8, name, "check-")) continue;
        var seen: Set = .empty;
        var runs: std.ArrayList(TestRun) = .empty;
        collect(b, &top.step, &protected, &seen, &runs);
        if (runs.items.len < 2) continue;
        var replacements: Replacements = .empty;
        for (runs.items, 0..) |candidate, i| {
            for (runs.items, 0..) |cover, j| {
                if (i == j or !sameContext(candidate.run, cover.run)) continue;
                if (!covers(cover.selection, candidate.selection)) continue;
                if (covers(candidate.selection, cover.selection) and j > i) continue;
                const replacement = b.allocator.dupe(*Step, &.{&cover.run.step}) catch @panic("OOM");
                replacements.put(b.allocator, &candidate.run.step, replacement) catch @panic("OOM");
                break;
            }
            if (replacements.contains(&candidate.run.step) or candidate.selection.filters.len == 0) continue;
            if (partition(b, candidate, runs.items)) |full|
                replacements.put(b.allocator, &candidate.run.step, full) catch @panic("OOM");
        }
        if (replacements.count() == 0) continue;
        var emitted: Set = .empty;
        var dependencies: std.ArrayList(*Step) = .empty;
        for (top.step.dependencies.items) |dep| flatten(b, dep, &replacements, &emitted, &dependencies);
        top.step.dependencies = dependencies;
    }
}

fn protect(b: *std.Build, step: *Step, seen: *Set) void {
    if ((seen.getOrPut(b.allocator, step) catch @panic("OOM")).found_existing) return;
    for (step.dependencies.items) |dep| protect(b, dep, seen);
}

fn collect(b: *std.Build, step: *Step, protected: *const Set, seen: *Set, runs: *std.ArrayList(TestRun)) void {
    if (protected.contains(step)) return;
    if ((seen.getOrPut(b.allocator, step) catch @panic("OOM")).found_existing) return;
    if (step.cast(Step.Run)) |run| {
        if (selection(b, run)) |selected|
            runs.append(b.allocator, .{ .run = run, .selection = selected }) catch @panic("OOM");
    }
    for (step.dependencies.items) |dep| collect(b, dep, protected, seen, runs);
}

fn selection(b: *std.Build, run: *Step.Run) ?Selection {
    if (run.stdio != .zig_test or run.has_side_effects or run.argv.items.len == 0) return null;
    const compile = run.producer orelse return null;
    if (compile.kind != .@"test" or run.argv.items[0] != .artifact or
        run.argv.items[0].artifact.artifact != compile) return null;
    if (compile.test_runner != null and !runtimeRunner(compile)) return null;
    var filters: std.ArrayList([]const u8) = .empty;
    var shard: ?Shard = null;
    for (run.argv.items[1..]) |arg| {
        if (arg != .bytes or !runtimeRunner(compile)) return null;
        if (std.mem.startsWith(u8, arg.bytes, "--tf-filter=")) {
            filters.append(b.allocator, arg.bytes["--tf-filter=".len..]) catch @panic("OOM");
        } else if (std.mem.startsWith(u8, arg.bytes, "--tf-shard=")) {
            if (shard != null) return null;
            const text = arg.bytes["--tf-shard=".len..];
            const slash = std.mem.indexOfScalar(u8, text, '/') orelse return null;
            const index = std.fmt.parseInt(usize, text[0..slash], 10) catch return null;
            const count = std.fmt.parseInt(usize, text[slash + 1 ..], 10) catch return null;
            if (count == 0 or index >= count) return null;
            shard = .{ .index = index, .count = count };
        } else return null;
    }
    return .{ .filters = filters.items, .shard = shard };
}

fn runtimeRunner(compile: *Step.Compile) bool {
    const runner = compile.test_runner orelse return false;
    if (runner.mode != .server or runner.path != .generated) return false;
    const owner = compile.step.owner.graph.generated_files.items[@backingInt(runner.path.generated.index)];
    const generator = owner.cast(Step.Run) orelse return false;
    const exe = generator.producer orelse return false;
    const source = exe.root_module.root_source_file orelse return false;
    return source == .src_path and std.mem.eql(u8, source.src_path.sub_path, "zig/build/test_runner_source.zig");
}

fn sameContext(a: *Step.Run, b: *Step.Run) bool {
    if (a.producer != b.producer or a.step.owner != b.step.owner or a.step.max_rss != b.step.max_rss) return false;
    if (!std.meta.eql(a.argv.items[0], b.argv.items[0])) return false;
    if (!sameInputs(a.file_inputs.items, b.file_inputs.items)) return false;
    inline for (comptime std.meta.fieldNames(Step.Run)) |field| {
        if (comptime !std.mem.eql(u8, field, "step") and !std.mem.eql(u8, field, "argv") and
            !std.mem.eql(u8, field, "producer") and !std.mem.eql(u8, field, "file_inputs"))
        {
            if (!std.meta.eql(@field(a, field), @field(b, field))) return false;
        }
    }
    const ad = a.step.dependencies.items;
    const bd = b.step.dependencies.items;
    return std.mem.eql(*Step, ad, bd);
}

/// Each run holds its own copy of the files it declares, so compare names; any path but a source file differs.
fn sameInputs(a: []const std.Build.LazyPath, b: []const std.Build.LazyPath) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| {
        if (x != .src_path or y != .src_path or x.src_path.owner != y.src_path.owner) return false;
        if (!std.mem.eql(u8, x.src_path.sub_path, y.src_path.sub_path)) return false;
    }
    return true;
}

fn covers(broad: Selection, narrow: Selection) bool {
    if (broad.shard) |s| {
        const n = narrow.shard orelse return false;
        if (!std.meta.eql(s, n)) return false;
    }
    if (broad.filters.len == 0) return true;
    if (narrow.filters.len == 0) return false;
    for (narrow.filters) |nf| {
        for (broad.filters) |bf| {
            if (std.mem.indexOf(u8, nf, bf) != null) break;
        } else return false;
    }
    return true;
}

fn partition(b: *std.Build, candidate: TestRun, runs: []const TestRun) ?[]const *Step {
    for (runs) |first| {
        const shard = first.selection.shard orelse continue;
        if (shard.index != 0 or first.selection.filters.len != 0 or !sameContext(candidate.run, first.run)) continue;
        var parts: std.ArrayList(*Step) = .empty;
        var index: usize = 0;
        while (index < shard.count) : (index += 1) {
            for (runs) |part| {
                const s = part.selection.shard orelse continue;
                if (s.index == index and s.count == shard.count and part.selection.filters.len == 0 and
                    sameContext(candidate.run, part.run))
                {
                    parts.append(b.allocator, &part.run.step) catch @panic("OOM");
                    break;
                }
            } else break;
        }
        if (index == shard.count) return parts.items;
    }
    return null;
}

fn flatten(b: *std.Build, step: *Step, replacements: *const Replacements, emitted: *Set, deps: *std.ArrayList(*Step)) void {
    if ((emitted.getOrPut(b.allocator, step) catch @panic("OOM")).found_existing) return;
    if (replacements.get(step)) |replacement| {
        for (replacement) |part| flatten(b, part, replacements, emitted, deps);
    } else if (step.tag == .top_level and step.max_rss == 0 and step.owner == b) {
        // Anonymous top-level copies would become public CLI aliases when Zig 0.17 serializes the graph.
        for (step.dependencies.items) |dep| flatten(b, dep, replacements, emitted, deps);
    } else {
        deps.append(b.allocator, step) catch @panic("OOM");
    }
}
