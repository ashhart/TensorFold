//! `sys` and `boot_diet` for every module the build compiles, by one walk of the step graph once declared.

const std = @import("std");

pub fn wire(b: *std.Build) void {
    var seen_steps: std.AutoHashMapUnmanaged(*std.Build.Step, void) = .empty;
    var seen_mods: std.AutoHashMapUnmanaged(*std.Build.Module, void) = .empty;
    var per_target: std.StringHashMapUnmanaged(*std.Build.Module) = .empty;
    var memory_targets: std.StringHashMapUnmanaged(*std.Build.Module) = .empty;
    var asd_targets: std.StringHashMapUnmanaged(*std.Build.Module) = .empty;
    var diet_targets: std.StringHashMapUnmanaged(*std.Build.Module) = .empty;
    var pack_cores: std.AutoHashMapUnmanaged(*std.Build.Module, *std.Build.Module) = .empty;
    var tfimage_targets: std.StringHashMapUnmanaged(*std.Build.Module) = .empty;
    var w: Walk = .{ .b = b, .seen_steps = &seen_steps, .seen_mods = &seen_mods, .per_target = &per_target, .memory_targets = &memory_targets, .asd_targets = &asd_targets, .diet_targets = &diet_targets, .pack_cores = &pack_cores, .tfimage_targets = &tfimage_targets };
    for (b.top_level_steps.values()) |top| w.step(&top.step);
}

const Walk = struct {
    b: *std.Build,
    seen_steps: *std.AutoHashMapUnmanaged(*std.Build.Step, void),
    seen_mods: *std.AutoHashMapUnmanaged(*std.Build.Module, void),
    per_target: *std.StringHashMapUnmanaged(*std.Build.Module),

    memory_targets: *std.StringHashMapUnmanaged(*std.Build.Module),
    asd_targets: *std.StringHashMapUnmanaged(*std.Build.Module),
    diet_targets: *std.StringHashMapUnmanaged(*std.Build.Module),
    pack_cores: *std.AutoHashMapUnmanaged(*std.Build.Module, *std.Build.Module),
    tfimage_targets: *std.StringHashMapUnmanaged(*std.Build.Module),
    cli_opts: ?*std.Build.Step.Options = null,

    fn step(w: *Walk, s: *std.Build.Step) void {
        if ((w.seen_steps.getOrPut(w.b.allocator, s) catch @panic("OOM")).found_existing) return;
        if (s.cast(std.Build.Step.Compile)) |compile| w.module(compile.root_module, compile.root_module.resolved_target);
        for (s.dependencies.items) |dep| w.step(dep);
    }

    fn module(w: *Walk, m: *std.Build.Module, inherited: ?std.Build.ResolvedTarget) void {
        if ((w.seen_mods.getOrPut(w.b.allocator, m) catch @panic("OOM")).found_existing) return;
        const target = m.resolved_target orelse inherited orelse w.b.graph.host;
        // only TensorFold's own sources see them; generated modules and the two modules themselves do not
        if (m.root_source_file) |root| if (root == .src_path and !m.import_table.contains("sys") and !ends(root.src_path.sub_path, "platform/sys.zig"))
            m.addImport("sys", w.sys(target));
        if (m.root_source_file) |root| if (root == .src_path and !m.import_table.contains("boot_diet") and !ends(root.src_path.sub_path, "boot_diet/image.zig"))
            m.addImport("boot_diet", w.bootDiet(target));
        if (m.root_source_file) |root| if (root == .src_path) {
            const path = root.src_path.sub_path;
            if ((ends(path, "native/metal.zig") or ends(path, "tests/contract/metal_main.zig")) and !m.import_table.contains("qwen4"))
                @import("qwen4.zig").metalNative(w.b, target, m);
            const needs_memory = std.mem.indexOf(u8, path, "flashnext") != null or
                std.mem.indexOf(u8, path, "residency") != null or ends(path, "cli/tests.zig") or
                ends(path, "src/tensorfold.zig") or ends(path, "cli/cli.zig") or ends(path, "cli/cli_dispatch_test.zig") or
                ends(path, "cli/cli_wiring_ux_test.zig") or ends(path, "native/metal.zig") or ends(path, "src/main.zig");
            if (needs_memory and !ends(path, "flashnext/load_memory.zig") and !m.import_table.contains("flashnext_memory"))
                m.addImport("flashnext_memory", w.memory(target));
            const needs_cli_opts = ends(path, "cli/cli.zig") or ends(path, "cli/cli_dispatch_test.zig") or
                ends(path, "cli/cli_wiring_ux_test.zig") or ends(path, "cli/tests.zig") or ends(path, "cli/update_cmd.zig") or
                ends(path, "cli/bench.zig") or ends(path, "cli/bench_test.zig") or ends(path, "cli/image_cmd_test.zig") or
                ends(path, "src/main.zig");
            if (needs_cli_opts and !m.import_table.contains("cli_build_options"))
                m.addOptions("cli_build_options", w.cliOptions());
            const needs_asd = ends(path, "cli/cli.zig") or ends(path, "cli/tests.zig") or
                ends(path, "cli/cli_dispatch_test.zig") or ends(path, "cli/cli_wiring_ux_test.zig") or
                ends(path, "cli/fit_recommend_cmd.zig") or ends(path, "src/main.zig");
            if (needs_asd and !m.import_table.contains("auto_serve_defaults"))
                m.addImport("auto_serve_defaults", w.autoServeDefaults(target));
            const needs_tfdelta = ends(path, "cli/cli.zig") or ends(path, "cli/tests.zig") or
                ends(path, "cli/cli_dispatch_test.zig") or ends(path, "cli/cli_wiring_ux_test.zig") or
                ends(path, "cli/delta_test.zig") or ends(path, "src/main.zig");
            if (needs_tfdelta and !m.import_table.contains("tfdelta")) if (m.import_table.get("core")) |core|
                m.addImport("tfdelta", w.tfdelta(m, core, target));
            const needs_tfimage = std.mem.indexOf(u8, path, "src/cli/") != null or
                std.mem.indexOf(u8, path, "src/server/") != null or
                std.mem.indexOf(u8, path, "src\\cli\\") != null or
                std.mem.indexOf(u8, path, "src\\server\\") != null or
                ends(path, "src/main.zig");
            if (needs_tfimage and !m.import_table.contains("tfimage"))
                m.addImport("tfimage", w.tfimage(target));
        };
        for (m.import_table.values()) |dep| w.module(dep, target);
    }

    fn cliOptions(w: *Walk) *std.Build.Step.Options {
        if (w.cli_opts) |o| return o;
        const o = w.b.addOptions();
        o.addOption([]const u8, "version", @import("../../build.zig.zon").version);
        o.addOption(bool, "myelin", @import("myelin_opt.zig").isEnabled());
        w.cli_opts = o;
        return o;
    }

    fn autoServeDefaults(w: *Walk, target: std.Build.ResolvedTarget) *std.Build.Module {
        const key = target.result.zigTriple(w.b.allocator) catch @panic("OOM");
        const slot = w.asd_targets.getOrPut(w.b.allocator, key) catch @panic("OOM");
        if (!slot.found_existing) slot.value_ptr.* = w.b.createModule(.{ .root_source_file = w.b.path("zig/src/native/auto_serve_defaults.zig"), .target = target });
        return slot.value_ptr.*;
    }

    /// Model delta packs over the caller's own `core`. Packs are downloads, so release builds keep safety checks.
    fn tfdelta(w: *Walk, m: *std.Build.Module, core: *std.Build.Module, target: std.Build.ResolvedTarget) *std.Build.Module {
        const slot = w.pack_cores.getOrPut(w.b.allocator, core) catch @panic("OOM");
        if (!slot.found_existing) slot.value_ptr.* = w.b.createModule(.{
            .root_source_file = w.b.path("zig/src/formats/tfdelta/root.zig"),
            .target = target,
            .optimize = if ((m.optimize orelse .debug) == .debug) .debug else .safe,
            .link_libc = true,
            .imports = &.{.{ .name = "core", .module = core }},
        });
        return slot.value_ptr.*;
    }

    fn memory(w: *Walk, target: std.Build.ResolvedTarget) *std.Build.Module {
        const key = target.result.zigTriple(w.b.allocator) catch @panic("OOM");
        const slot = w.memory_targets.getOrPut(w.b.allocator, key) catch @panic("OOM");
        if (!slot.found_existing) slot.value_ptr.* = w.b.createModule(.{ .root_source_file = w.b.path("zig/src/families/flashnext/load_memory.zig"), .target = target });
        return slot.value_ptr.*;
    }

    fn bootDiet(w: *Walk, target: std.Build.ResolvedTarget) *std.Build.Module {
        const key = target.result.zigTriple(w.b.allocator) catch @panic("OOM");
        const slot = w.diet_targets.getOrPut(w.b.allocator, key) catch @panic("OOM");
        if (!slot.found_existing) slot.value_ptr.* = w.b.createModule(.{ .root_source_file = w.b.path("zig/src/core/boot_diet/image.zig"), .target = target });
        return slot.value_ptr.*;
    }

    fn tfimage(w: *Walk, target: std.Build.ResolvedTarget) *std.Build.Module {
        const key = target.result.zigTriple(w.b.allocator) catch @panic("OOM");
        const slot = w.tfimage_targets.getOrPut(w.b.allocator, key) catch @panic("OOM");
        if (!slot.found_existing) slot.value_ptr.* = w.b.createModule(.{
            .root_source_file = w.b.path("zig/src/formats/tfimage/root.zig"),
            .target = target,
            .link_libc = true,
        });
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
