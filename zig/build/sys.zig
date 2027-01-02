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
    var qwen4_utq_cores: std.AutoHashMapUnmanaged(*std.Build.Module, *std.Build.Module) = .empty;
    var qwen4_utq_families: std.AutoHashMapUnmanaged(*std.Build.Module, *std.Build.Module) = .empty;
    var tfimage_targets: std.StringHashMapUnmanaged(*std.Build.Module) = .empty;
    var w: Walk = .{ .b = b, .seen_steps = &seen_steps, .seen_mods = &seen_mods, .per_target = &per_target, .memory_targets = &memory_targets, .asd_targets = &asd_targets, .diet_targets = &diet_targets, .pack_cores = &pack_cores, .qwen4_utq_cores = &qwen4_utq_cores, .qwen4_utq_families = &qwen4_utq_families, .tfimage_targets = &tfimage_targets };
    for (b.top_level_steps.values()) |top| w.step(&top.step);
    @import("mongrelkv.zig").wire(b);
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
    qwen4_utq_cores: *std.AutoHashMapUnmanaged(*std.Build.Module, *std.Build.Module),
    qwen4_utq_families: *std.AutoHashMapUnmanaged(*std.Build.Module, *std.Build.Module),
    tfimage_targets: *std.StringHashMapUnmanaged(*std.Build.Module),
    cli_opts: ?*std.Build.Step.Options = null,
    qwen4_utq_alias_src: ?std.Build.LazyPath = null,
    qwen4_rel_alias_src: ?std.Build.LazyPath = null,

    fn step(w: *Walk, s: *std.Build.Step) void {
        if ((w.seen_steps.getOrPut(w.b.allocator, s) catch @panic("OOM")).found_existing) return;
        if (s.cast(std.Build.Step.Compile)) |compile| {
            w.module(compile.root_module, compile.root_module.resolved_target);
            w.wireQwen4Utq(compile.root_module, compile.root_module.resolved_target);
        }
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

    /// Wires `qwen4_utq_serve` into CLI modules without duplicating Qwen4 file ownership.
    fn wireQwen4Utq(w: *Walk, root: *std.Build.Module, inherited: ?std.Build.ResolvedTarget) void {
        var visited: std.AutoHashMapUnmanaged(*std.Build.Module, void) = .empty;
        var cli_mods: std.ArrayList(*std.Build.Module) = .empty;
        var q4_mod: ?*std.Build.Module = null;
        var rel_mod: ?*std.Build.Module = null;
        w.scanQwen4Utq(root, &visited, &cli_mods, &q4_mod, &rel_mod);
        if (cli_mods.items.len == 0) return;
        const target = root.resolved_target orelse inherited orelse w.b.graph.host;
        for (cli_mods.items) |m| {
            const core = m.import_table.get("core") orelse continue;
            const mod_target = m.resolved_target orelse target;
            const utq_mod = if (q4_mod) |q4| w.qwen4UtqFromFamily(q4, mod_target, m.optimize orelse .debug) else w.qwen4UtqStandalone(m, core, mod_target);
            m.addImport("qwen4_utq_serve", utq_mod);
            if (q4_mod == null) if (rel_mod) |rel| {
                if (rel.root_source_file) |rf| if (rf == .src_path and ends(rf.src_path.sub_path, "qwen4/tfq_release.zig")) {
                    rel.root_source_file = w.qwen4RelAlias();
                    rel.addImport("qwen4_utq_serve", utq_mod);
                };
            };
        }
    }

    fn scanQwen4Utq(w: *Walk, m: *std.Build.Module, visited: *std.AutoHashMapUnmanaged(*std.Build.Module, void), cli_mods: *std.ArrayList(*std.Build.Module), q4_mod: *?*std.Build.Module, rel_mod: *?*std.Build.Module) void {
        if ((visited.getOrPut(w.b.allocator, m) catch @panic("OOM")).found_existing) return;
        if (m.root_source_file) |rf| if (rf == .src_path) {
            const path = rf.src_path.sub_path;
            const needs = std.mem.indexOf(u8, path, "src/cli/") != null or
                std.mem.indexOf(u8, path, "src\\cli\\") != null or
                ends(path, "src/main.zig") or ends(path, "src/tensorfold.zig");
            if (needs and !m.import_table.contains("qwen4_utq_serve") and m.import_table.contains("core"))
                cli_mods.append(w.b.allocator, m) catch @panic("OOM");
        };
        if (q4_mod.* == null) if (m.import_table.get("qwen4")) |q4| {
            q4_mod.* = q4;
        };
        if (rel_mod.* == null) if (m.import_table.get("qwen4_release")) |rel| {
            rel_mod.* = rel;
        };
        for (m.import_table.values()) |dep| w.scanQwen4Utq(dep, visited, cli_mods, q4_mod, rel_mod);
    }

    fn qwen4UtqFromFamily(w: *Walk, q4: *std.Build.Module, target: std.Build.ResolvedTarget, opt: std.builtin.OptimizeMode) *std.Build.Module {
        const slot = w.qwen4_utq_families.getOrPut(w.b.allocator, q4) catch @panic("OOM");
        if (!slot.found_existing) {
            const src = w.qwen4_utq_alias_src orelse blk: {
                const s = w.b.addWriteFiles().add(
                    "qwen4_utq_serve.zig",
                    "const u = @import(\"qwen4\").family.utq_serve;\n" ++
                        "pub const manifestServingStatus = u.manifestServingStatus;\n" ++
                        "pub const matches = u.matches;\n" ++
                        "pub const config = u.config;\n" ++
                        "pub const native_admission = u.native_admission;\n" ++
                        "pub const checkUtqGeometry = u.checkUtqGeometry;\n" ++
                        "pub const checkNativeGeometry = u.checkNativeGeometry;\n" ++
                        "pub const tfq_release = u.tfq_release;\n",
                );
                w.qwen4_utq_alias_src = s;
                break :blk s;
            };
            slot.value_ptr.* = w.b.createModule(.{
                .root_source_file = src,
                .target = target,
                .optimize = opt,
                .imports = &.{.{ .name = "qwen4", .module = q4 }},
            });
        }
        return slot.value_ptr.*;
    }

    fn qwen4UtqStandalone(w: *Walk, m: *std.Build.Module, core: *std.Build.Module, target: std.Build.ResolvedTarget) *std.Build.Module {
        const slot = w.qwen4_utq_cores.getOrPut(w.b.allocator, core) catch @panic("OOM");
        if (!slot.found_existing) {
            const mod = w.b.createModule(.{
                .root_source_file = w.b.path("zig/src/families/qwen4/utq_manifest_serve.zig"),
                .target = target,
                .optimize = m.optimize orelse .debug,
                .link_libc = true,
                .imports = &.{.{ .name = "core", .module = core }},
            });
            w.module(mod, target);
            slot.value_ptr.* = mod;
        }
        return slot.value_ptr.*;
    }

    fn qwen4RelAlias(w: *Walk) std.Build.LazyPath {
        return w.qwen4_rel_alias_src orelse blk: {
            const s = w.b.addWriteFiles().add("qwen4_release_utq.zig", "pub const v2b = @import(\"qwen4_utq_serve\").tfq_release.v2b;\n");
            w.qwen4_rel_alias_src = s;
            break :blk s;
        };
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
