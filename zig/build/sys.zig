//! `sys` and `snapshot_file`: one shared module per target, wired across each declared source graph.

const std = @import("std");

pub fn wire(b: *std.Build) void {
    var seen_steps: std.AutoHashMapUnmanaged(*std.Build.Step, void) = .empty;
    var seen_mods: std.AutoHashMapUnmanaged(*std.Build.Module, void) = .empty;
    var per_target: std.StringHashMapUnmanaged(*std.Build.Module) = .empty;
    var snapshot_targets: std.StringHashMapUnmanaged(*std.Build.Module) = .empty;
    var memory_targets: std.StringHashMapUnmanaged(*std.Build.Module) = .empty;
    var w: Walk = .{ .b = b, .seen_steps = &seen_steps, .seen_mods = &seen_mods, .per_target = &per_target, .memory_targets = &memory_targets, .snapshot_targets = &snapshot_targets };
    for (b.top_level_steps.values()) |top| w.step(&top.step);
}

const Walk = struct {
    b: *std.Build,
    seen_steps: *std.AutoHashMapUnmanaged(*std.Build.Step, void),
    seen_mods: *std.AutoHashMapUnmanaged(*std.Build.Module, void),
    per_target: *std.StringHashMapUnmanaged(*std.Build.Module),

    snapshot_targets: *std.StringHashMapUnmanaged(*std.Build.Module),
    memory_targets: *std.StringHashMapUnmanaged(*std.Build.Module),

    fn step(w: *Walk, s: *std.Build.Step) void {
        if ((w.seen_steps.getOrPut(w.b.allocator, s) catch @panic("OOM")).found_existing) return;
        if (s.cast(std.Build.Step.Compile)) |compile| w.module(compile.root_module, compile.root_module.resolved_target);
        for (s.dependencies.items) |dep| w.step(dep);
    }

    fn module(w: *Walk, m: *std.Build.Module, inherited: ?std.Build.ResolvedTarget) void {
        if ((w.seen_mods.getOrPut(w.b.allocator, m) catch @panic("OOM")).found_existing) return;
        const target = m.resolved_target orelse inherited orelse w.b.graph.host;
        // only TensorFold's own sources see it; the sys module itself and generated modules do not
        if (m.root_source_file) |root| if (root == .src_path and !m.import_table.contains("sys") and !ends(root.src_path.sub_path, "platform/sys.zig"))
            m.addImport("sys", w.sys(target));
        if (m.root_source_file) |root| if (root == .src_path and !m.import_table.contains("snapshot_file") and !std.mem.endsWith(u8, root.src_path.sub_path, "core/snapshot_file.zig"))
            m.addImport("snapshot_file", w.snapshot(target));
        if (m.root_source_file) |root| if (root == .src_path) {
            const path = root.src_path.sub_path;
            if ((ends(path, "native/metal.zig") or ends(path, "tests/contract/metal_main.zig")) and !m.import_table.contains("qwen4"))
                @import("qwen4.zig").metalNative(w.b, target, m);
            const needs_memory = std.mem.indexOf(u8, path, "flashnext") != null or
                std.mem.indexOf(u8, path, "residency") != null or ends(path, "cli/tests.zig") or
                ends(path, "src/tensorfold.zig") or ends(path, "cli/cli.zig") or
                ends(path, "native/metal.zig") or ends(path, "src/main.zig");
            if (needs_memory and !ends(path, "flashnext/load_memory.zig") and !m.import_table.contains("flashnext_memory"))
                m.addImport("flashnext_memory", w.memory(target));
        };
        for (m.import_table.values()) |dep| w.module(dep, target);
    }

    fn memory(w: *Walk, target: std.Build.ResolvedTarget) *std.Build.Module {
        const key = target.result.zigTriple(w.b.allocator) catch @panic("OOM");
        const slot = w.memory_targets.getOrPut(w.b.allocator, key) catch @panic("OOM");
        if (!slot.found_existing) slot.value_ptr.* = w.b.createModule(.{ .root_source_file = w.b.path("zig/src/families/flashnext/load_memory.zig"), .target = target });
        return slot.value_ptr.*;
    }

    fn snapshot(w: *Walk, target: std.Build.ResolvedTarget) *std.Build.Module {
        const key = target.result.zigTriple(w.b.allocator) catch @panic("OOM");
        const slot = w.snapshot_targets.getOrPut(w.b.allocator, key) catch @panic("OOM");
        if (!slot.found_existing) slot.value_ptr.* = w.b.createModule(.{ .root_source_file = w.b.path("zig/src/core/snapshot_file.zig"), .target = target, .link_libc = true });
        return slot.value_ptr.*;
    }

    fn sys(w: *Walk, target: std.Build.ResolvedTarget) *std.Build.Module {
        const key = target.result.zigTriple(w.b.allocator) catch @panic("OOM");
        const slot = w.per_target.getOrPut(w.b.allocator, key) catch @panic("OOM");
        if (!slot.found_existing) slot.value_ptr.* = w.b.createModule(.{ .root_source_file = w.b.path("zig/src/platform/sys.zig"), .target = target, .link_libc = true });
        return slot.value_ptr.*;
    }
};

/// `std.mem.endsWith` on a module sub_path, with '\\' matching '/' (Windows hosts give backslash sub_paths).
fn ends(path: []const u8, suffix: []const u8) bool {
    if (path.len < suffix.len) return false;
    for (path[path.len - suffix.len ..], suffix) |a, b| if (a != b and !(a == '\\' and b == '/')) return false;
    return true;
}
