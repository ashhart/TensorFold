//! Opt-in build wiring for canonical MongrelKV (<mongrelkv.h>) with zero default-build network fetch.
const std = @import("std");

var resolved_once: bool = false;
var cached_include_dir: ?std.Build.LazyPath = null;
var cached_conformance_dir: ?[]const u8 = null;

fn probeSiblingConformance(b: *std.Build, inc_dir: []const u8) ?[]const u8 {
    const cand = std.fs.path.resolve(b.allocator, &.{ inc_dir, "..", "conformance" }) catch @panic("OOM");
    const probe = b.pathJoin(&.{ cand, "vectors.json" });
    std.Io.Dir.cwd().access(b.graph.io, probe, .{}) catch return null;
    return cand;
}

/// Resolve canonical `<mongrelkv.h>` dir only when opted in via `-Dmongrelkv-include-dir`, env, or `-Dmongrelkv=true`.
pub fn resolveIncludeDir(b: *std.Build) ?std.Build.LazyPath {
    if (resolved_once) return cached_include_dir;
    resolved_once = true;
    const enabled = b.option(bool, "mongrelkv", "Include optional visorcraft/MongrelKV C11 codec (default: false)") orelse false;
    const opt_dir = b.option([]const u8, "mongrelkv-include-dir", "Directory containing canonical mongrelkv.h (or MONGRELKV_INCLUDE_DIR env)");
    if (opt_dir) |opt| {
        if (opt.len > 0) {
            cached_include_dir = .{ .cwd_relative = opt };
            cached_conformance_dir = probeSiblingConformance(b, opt);
            return cached_include_dir;
        }
    }
    if (b.graph.environ_map.get("MONGRELKV_INCLUDE_DIR")) |env_dir| {
        if (env_dir.len > 0) {
            cached_include_dir = .{ .cwd_relative = env_dir };
            cached_conformance_dir = probeSiblingConformance(b, env_dir);
            return cached_include_dir;
        }
    }
    if (!enabled) return null;
    if (b.lazyDependency("mongrelkv", .{})) |dep| {
        cached_include_dir = dep.path("c");
        cached_conformance_dir = dep.builder.root.joinString(b.allocator, "conformance") catch @panic("OOM");
    }
    return cached_include_dir;
}

/// Create the shared `mongrelkv` module (pure-Zig disabled stub by default; C11 codec when opted in).
pub fn createModule(b: *std.Build, target: std.Build.ResolvedTarget) *std.Build.Module {
    const inc = resolveIncludeDir(b);
    const mk_build = b.createModule(.{
        .root_source_file = b.path(if (inc != null)
            "zig/src/core/mongrelkv/build_enabled.zig"
        else
            "zig/src/core/mongrelkv/build_disabled.zig"),
        .target = target,
    });
    const mk_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/mongrelkv/root.zig"),
        .target = target,
        .link_libc = true,
    });
    mk_mod.addImport("mongrelkv_build", mk_build);
    if (inc) |dir| {
        mk_mod.addIncludePath(dir);
        mk_mod.addCSourceFile(.{
            .file = b.path("zig/src/core/mongrelkv/mongrelkv_codec.c"),
            .flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Werror" },
        });
        if (target.result.os.tag != .windows and target.result.os.tag != .macos) {
            mk_mod.linkSystemLibrary("m", .{});
        }
    }
    return mk_mod;
}

/// Wire the single shared `mongrelkv` module across repo source modules per target (matching `sys.zig`).
pub fn wire(b: *std.Build) void {
    var seen_steps: std.AutoHashMapUnmanaged(*std.Build.Step, void) = .empty;
    var seen_mods: std.AutoHashMapUnmanaged(*std.Build.Module, void) = .empty;
    var per_target: std.StringHashMapUnmanaged(*std.Build.Module) = .empty;
    var w: Walk = .{ .b = b, .seen_steps = &seen_steps, .seen_mods = &seen_mods, .per_target = &per_target };
    for (b.top_level_steps.values()) |top| w.step(&top.step);
}

const Walk = struct {
    b: *std.Build,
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
        if (m.root_source_file) |root| if (root == .src_path) {
            const path = root.src_path.sub_path;
            const is_mk_impl = std.mem.indexOf(u8, path, "core/mongrelkv/root.zig") != null or
                std.mem.indexOf(u8, path, "core\\mongrelkv\\root.zig") != null or
                std.mem.indexOf(u8, path, "core/mongrelkv/build_") != null or
                std.mem.indexOf(u8, path, "core\\mongrelkv\\build_") != null;
            if (!is_mk_impl and !ends(path, "boot_diet/image.zig") and
                !ends(path, "platform/sys.zig") and
                target.result.os.tag != .ios and target.result.os.tag != .freestanding and
                !m.import_table.contains("mongrelkv"))
            {
                const mk_mod = w.moduleFor(target);
                m.addImport("mongrelkv", mk_mod);
            }
        };
        for (m.import_table.values()) |dep| w.module(dep, target);
    }

    fn moduleFor(w: *Walk, target: std.Build.ResolvedTarget) *std.Build.Module {
        const key = target.result.zigTriple(w.b.allocator) catch @panic("OOM");
        const slot = w.per_target.getOrPut(w.b.allocator, key) catch @panic("OOM");
        if (!slot.found_existing) slot.value_ptr.* = createModule(w.b, target);
        return slot.value_ptr.*;
    }
};

fn ends(path: []const u8, suffix: []const u8) bool {
    if (path.len < suffix.len) return false;
    for (path[path.len - suffix.len ..], suffix) |a, b| if (a != b and !(a == '\\' and b == '/')) return false;
    return true;
}

/// Host test step covering MongrelKV pure-Zig, ABI, conformance, security, LaneHost, and HTTP server tests.
pub fn steps(b: *std.Build, all: *std.Build.Step) void {
    const target = b.graph.host;
    const core_test = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/src/core/mongrelkv/test_root.zig"),
            .target = target,
            .optimize = .Debug,
            .link_libc = true,
        }),
    });
    const run_core = b.addRunArtifact(core_test);
    run_core.has_side_effects = true;

    const lanes = b.createModule(.{
        .root_source_file = b.path("zig/src/core/lanes/lanes.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
    });
    const api = b.createModule(.{
        .root_source_file = b.path("zig/src/core/engine_api.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "lanes", .module = lanes }},
    });
    const run_api = b.addRunArtifact(b.addTest(.{
        .root_module = api,
        .filters = &.{"mongrelkv:"},
    }));
    run_api.has_side_effects = true;

    const server = @import("server.zig").plain(b, "zig/src/server/root.zig", target, .Debug, lanes);
    const run_server = b.addRunArtifact(b.addTest(.{
        .root_module = server,
        .filters = &.{ "mongrelkv:", "cache_salt_test." },
    }));
    run_server.has_side_effects = true;

    _ = resolveIncludeDir(b);
    if (b.graph.environ_map.get("MONGRELKV_CONFORMANCE_DIR") == null) {
        if (cached_conformance_dir) |conf_dir| {
            run_core.setEnvironmentVariable("MONGRELKV_CONFORMANCE_DIR", conf_dir);
            run_server.setEnvironmentVariable("MONGRELKV_CONFORMANCE_DIR", conf_dir);
        }
    }

    const step = b.step("test-mongrelkv-host", "Mindfall MongrelKV conformance, security, lossless BF16 hydration, and HTTP server tests");
    step.dependOn(&run_core.step);
    step.dependOn(&run_api.step);
    step.dependOn(&run_server.step);
    all.dependOn(step);
}
