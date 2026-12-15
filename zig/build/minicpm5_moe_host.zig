//! MiniCPM5 MoE's host checks, and its admission module for every native engine root (what serve answers for it).
const std = @import("std");

pub fn steps(b: *std.Build, test_step: *std.Build.Step) void {
    const family = b.createModule(.{ .root_source_file = b.path("zig/src/families/minicpm5_moe/minicpm5_moe.zig"), .target = b.graph.host, .link_libc = true });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = family }));
    const checks = b.step("test-minicpm5-moe-host", "MiniCPM5 MoE host: release config and index, sidecars, fit, serve answer, CPU reference against its oracle");
    checks.dependOn(&run.step);
    test_step.dependOn(checks);
}

/// After `tfq3_format.wire`: each module rooted in zig/src/native imports `minicpm5_moe` over that module's own format.
pub fn wire(b: *std.Build) void {
    var seen_steps: std.AutoHashMapUnmanaged(*std.Build.Step, void) = .empty;
    var seen_mods: std.AutoHashMapUnmanaged(*std.Build.Module, void) = .empty;
    var per_format: std.AutoHashMapUnmanaged(*std.Build.Module, *std.Build.Module) = .empty;
    var w: Walk = .{ .b = b, .seen_steps = &seen_steps, .seen_mods = &seen_mods, .per_format = &per_format };
    for (b.top_level_steps.values()) |top| w.step(&top.step);
}

const Walk = struct {
    b: *std.Build,
    seen_steps: *std.AutoHashMapUnmanaged(*std.Build.Step, void),
    seen_mods: *std.AutoHashMapUnmanaged(*std.Build.Module, void),
    per_format: *std.AutoHashMapUnmanaged(*std.Build.Module, *std.Build.Module),

    fn step(w: *Walk, s: *std.Build.Step) void {
        if ((w.seen_steps.getOrPut(w.b.allocator, s) catch @panic("OOM")).found_existing) return;
        if (s.cast(std.Build.Step.Compile)) |compile| w.module(compile.root_module, compile.root_module.resolved_target);
        for (s.dependencies.items) |dep| w.step(dep);
    }

    fn module(w: *Walk, m: *std.Build.Module, inherited: ?std.Build.ResolvedTarget) void {
        if ((w.seen_mods.getOrPut(w.b.allocator, m) catch @panic("OOM")).found_existing) return;
        const target = m.resolved_target orelse inherited orelse w.b.graph.host;
        if (m.root_source_file) |root| if (root == .src_path and native(root.src_path.sub_path) and !m.import_table.contains("minicpm5_moe")) {
            const format = m.import_table.get("tfq3_format") orelse @panic("minicpm5_moe wire runs after tfq3_format wire");
            m.addImport("minicpm5_moe", w.family(target, format, "zig/src/families/minicpm5_moe/serve.zig"));
        };
        for (m.import_table.values()) |dep| w.module(dep, target);
    }

    /// One admission module per format module, so each compilation keeps a single owner of every file.
    fn family(w: *Walk, target: std.Build.ResolvedTarget, format: *std.Build.Module, root: []const u8) *std.Build.Module {
        const slot = w.per_format.getOrPut(w.b.allocator, format) catch @panic("OOM");
        if (!slot.found_existing) slot.value_ptr.* = w.b.createModule(.{
            .root_source_file = w.b.path(root),
            .target = target,
            .imports = &.{.{ .name = "tfq3_format", .module = format }},
        });
        return slot.value_ptr.*;
    }
};

fn native(path: []const u8) bool {
    return std.mem.indexOf(u8, path, "zig/src/native/") != null or std.mem.indexOf(u8, path, "zig\\src\\native\\") != null;
}
