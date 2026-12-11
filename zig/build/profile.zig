//! One switch registry shared by the core and engine API, including builds that consume both modules.
const std = @import("std");

pub fn wire(b: *std.Build, parent: *std.Build.Step) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/core/profile.zig"), .target = b.graph.host, .link_libc = true }) });
    const step = b.step("test-profile", "Stable profile registry and raw environment precedence");
    step.dependOn(&b.addRunArtifact(tests).step);
    parent.dependOn(step);
    const enabled = b.option(bool, "cuda-round-attribution", "Build experimental complete CUDA round instrumentation") orelse false;
    const source = b.option([]const u8, "attribution-source", "Source commit/tree identity embedded in attribution records");
    if (enabled and source == null) @panic("-Dcuda-round-attribution requires -Dattribution-source=COMMIT:TREE");
    walkWith(b, enabled, source orelse "unrecorded");
}

/// Every top-level step's modules import the registry, one module a target (the -Dgpu server's included).
pub fn walk(b: *std.Build) void {
    walkWith(b, false, "unrecorded");
}

fn walkWith(b: *std.Build, enabled: bool, source: []const u8) void {
    const options = b.addOptions();
    options.addOption(bool, "enabled", enabled);
    options.addOption([]const u8, "source", source);
    var seen_steps: std.AutoHashMapUnmanaged(*std.Build.Step, void) = .empty;
    var seen_mods: std.AutoHashMapUnmanaged(*std.Build.Module, void) = .empty;
    var per_target: std.StringHashMapUnmanaged(*std.Build.Module) = .empty;
    var w: Walk = .{ .b = b, .options = options.createModule(), .seen_steps = &seen_steps, .seen_mods = &seen_mods, .per_target = &per_target };
    for (b.top_level_steps.values()) |top| w.step(&top.step);
}

const Walk = struct {
    b: *std.Build,
    options: *std.Build.Module,
    seen_steps: *std.AutoHashMapUnmanaged(*std.Build.Step, void),
    seen_mods: *std.AutoHashMapUnmanaged(*std.Build.Module, void),
    per_target: *std.StringHashMapUnmanaged(*std.Build.Module),

    fn step(w: *Walk, s: *std.Build.Step) void {
        if ((w.seen_steps.getOrPut(w.b.allocator, s) catch @panic("OOM")).found_existing) return;
        if (s.cast(std.Build.Step.Compile)) |compile| w.module(compile.root_module, compile.root_module.resolved_target);
        for (s.dependencies.items) |dep| w.step(dep);
    }

    fn module(w: *Walk, m: *std.Build.Module, inherited: ?std.Build.ResolvedTarget) void {
        if ((w.seen_mods.getOrPut(w.b.allocator, m) catch @panic("OOM")).found_existing) return;
        const target = m.resolved_target orelse inherited orelse w.b.graph.host;
        if (m.root_source_file) |root| if (root == .src_path and isProfileSource(root.src_path.sub_path))
            m.addImport("round_attribution_options", w.options);
        if (m.root_source_file) |root| if (root == .src_path and !m.import_table.contains("profile") and !isProfileSource(root.src_path.sub_path))
            m.addImport("profile", w.registry(target));
        for (m.import_table.values()) |dep| w.module(dep, target);
    }

    fn registry(w: *Walk, target: std.Build.ResolvedTarget) *std.Build.Module {
        const key = target.result.zigTriple(w.b.allocator) catch @panic("OOM");
        const slot = w.per_target.getOrPut(w.b.allocator, key) catch @panic("OOM");
        if (!slot.found_existing) slot.value_ptr.* = w.b.createModule(.{
            .root_source_file = w.b.path("zig/src/core/profile.zig"),
            .target = target,
            .link_libc = true,
            .imports = &.{.{ .name = "round_attribution_options", .module = w.options }},
        });
        return slot.value_ptr.*;
    }
};

fn isProfileSource(sub_path: []const u8) bool {
    return std.mem.endsWith(u8, sub_path, "core/profile.zig") or std.mem.endsWith(u8, sub_path, "core\\profile.zig");
}
