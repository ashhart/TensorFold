//! test-mem-governor-host: self-healing memory pressure governor & committed-prefill preservation (std only).
const std = @import("std");
var selected_budget: ?u64 = null;

pub fn configuredBudget(b: *std.Build) u64 {
    if (selected_budget) |value| return value;
    selected_budget = b.option(u64, "mem-governor-budget", "Opt-in serving memory budget in bytes; 0 compiles out the governor") orelse 0;
    return selected_budget.?;
}

pub fn tests(b: *std.Build, selected_optimize: ?std.builtin.OptimizeMode, test_step: *std.Build.Step) void {
    const step = b.step(
        "test-mem-governor-host",
        "Memory pressure governor: 4-stage hysteresis, committed-prefill rollback/resume, ordered shedding and 503",
    );
    if (selected_optimize) |opt| {
        const mod = b.createModule(.{
            .root_source_file = b.path("zig/src/core/mem_governor/mem_governor.zig"),
            .target = b.graph.host,
            .optimize = opt,
        });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mod })).step);
    } else {
        const debug_mod = b.createModule(.{
            .root_source_file = b.path("zig/src/core/mem_governor/mem_governor.zig"),
            .target = b.graph.host,
            .optimize = .Debug,
        });
        const safe_mod = b.createModule(.{
            .root_source_file = b.path("zig/src/core/mem_governor/mem_governor.zig"),
            .target = b.graph.host,
            .optimize = .ReleaseSafe,
        });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = debug_mod })).step);
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = safe_mod })).step);
    }
    test_step.dependOn(step);
}

pub fn servingTests(b: *std.Build, selected_optimize: ?std.builtin.OptimizeMode) void {
    const step = b.step("test-mem-governor-serving-host", "Actual serving admission, allocator drops and committed chunk hooks");
    for ([_]std.builtin.OptimizeMode{ .debug, .safe }) |mode| {
        if (selected_optimize) |selected| if (mode != selected) continue;
        const lanes = b.createModule(.{
            .root_source_file = b.path("zig/src/core/lanes/lanes.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .link_libc = true,
        });
        const api = b.createModule(.{
            .root_source_file = b.path("zig/src/core/engine_api.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .link_libc = true,
            .imports = &.{.{ .name = "lanes", .module = lanes }},
        });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{"serving governor:"} })).step);
        for ([_]u64{ 0, 10_000 }) |budget| {
            const probe_options = b.addOptions();
            probe_options.addOption(u64, "budget", budget);
            const probe = b.createModule(.{
                .root_source_file = b.path("zig/mem_governor_serving_probe.zig"),
                .target = b.graph.host,
                .optimize = mode,
                .link_libc = true,
                .imports = &.{.{ .name = "engine_api", .module = api }},
            });
            probe.addOptions("mem_probe", probe_options);
            step.dependOn(&b.addRunArtifact(b.addExecutable(.{ .name = "mem-governor-serving-probe", .root_module = probe })).step);
        }
    }
}

/// Share one library instance per target so core exports and serving owners use identical types.
pub fn wire(b: *std.Build) void {
    var walk: Walk = .{ .b = b };
    for (b.top_level_steps.values()) |top| walk.step(&top.step);
}

const Walk = struct {
    b: *std.Build,
    steps: std.AutoHashMapUnmanaged(*std.Build.Step, void) = .empty,
    modules: std.AutoHashMapUnmanaged(*std.Build.Module, void) = .empty,
    libraries: std.StringHashMapUnmanaged(*std.Build.Module) = .empty,

    fn step(w: *Walk, s: *std.Build.Step) void {
        if ((w.steps.getOrPut(w.b.allocator, s) catch @panic("OOM")).found_existing) return;
        if (s.cast(std.Build.Step.Compile)) |compile| w.module(compile.root_module, compile.root_module.resolved_target);
        for (s.dependencies.items) |dep| w.step(dep);
    }

    fn module(w: *Walk, m: *std.Build.Module, inherited: ?std.Build.ResolvedTarget) void {
        if ((w.modules.getOrPut(w.b.allocator, m) catch @panic("OOM")).found_existing) return;
        const target = m.resolved_target orelse inherited orelse w.b.graph.host;
        if (m.root_source_file) |root| if (root == .src_path and
            !std.mem.endsWith(u8, root.src_path.sub_path, "mem_governor/mem_governor.zig") and
            !m.import_table.contains("mem_governor"))
        {
            const key = target.result.zigTriple(w.b.allocator) catch @panic("OOM");
            const library = w.libraries.getOrPut(w.b.allocator, key) catch @panic("OOM");
            if (!library.found_existing) library.value_ptr.* = w.b.createModule(.{
                .root_source_file = w.b.path("zig/src/core/mem_governor/mem_governor.zig"),
                .target = target,
            });
            m.addImport("mem_governor", library.value_ptr.*);
        };
        for (m.import_table.values()) |dep| w.module(dep, target);
    }
};
