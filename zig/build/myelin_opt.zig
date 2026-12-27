//! Optional `-Dmyelin=true` loader for `ashhart/tf-myelin`; default `-Dmyelin=false` never loads Myelin/Hive.
const std = @import("std");

var global_enabled: bool = false;

pub fn isEnabled() bool {
    return global_enabled;
}

pub const Config = struct {
    enabled: bool,
    has_hive_v1: bool,
    has_league: bool,
    has_muse_glimmer: bool,
    local_path: ?[]const u8,
    dep: ?*std.Build.Dependency,
    options: *std.Build.Step.Options,
    options_mod: *std.Build.Module,

    pub fn init(b: *std.Build) Config {
        const enabled = b.option(bool, "myelin", "Include optional ashhart/tf-myelin runtime (default: false)") orelse false;
        global_enabled = enabled;
        const local_path = b.option([]const u8, "myelin-path", "Local tf-myelin checkout directory (used with -Dmyelin=true)");
        const dep: ?*std.Build.Dependency = if (enabled and local_path == null)
            b.lazyDependency("tf_myelin", .{})
        else
            null;
        const has_hive_v1 = hasSub(b, enabled, local_path, dep, "src/hive_v1_pkg.zig", "hive_v1");
        const has_league = hasSub(b, enabled, local_path, dep, "src/league/root.zig", "league");
        const has_muse_glimmer = hasFile(b, enabled, local_path, dep, muse_glimmer_bridge);
        const options = b.addOptions();
        options.addOption(bool, "enabled", enabled);
        options.addOption(bool, "has_hive_v1", has_hive_v1);
        options.addOption(bool, "has_league", has_league);
        options.addOption(bool, "has_muse_glimmer", has_muse_glimmer);
        options.addOption([]const u8, "package", "tf_myelin");
        return .{
            .enabled = enabled,
            .has_hive_v1 = has_hive_v1,
            .has_league = has_league,
            .has_muse_glimmer = has_muse_glimmer,
            .local_path = local_path,
            .dep = dep,
            .options = options,
            .options_mod = options.createModule(),
        };
    }

    fn hasSub(
        b: *std.Build,
        enabled: bool,
        local_path: ?[]const u8,
        dep: ?*std.Build.Dependency,
        rel_file: []const u8,
        mod_name: []const u8,
    ) bool {
        if (!enabled) return false;
        if (local_path) |dir| {
            const file = std.fs.path.join(b.allocator, &.{ dir, rel_file }) catch @panic("OOM");
            std.Io.Dir.cwd().access(b.graph.io, file, .{}) catch return false;
            return true;
        }
        return if (dep) |pkg| pkg.builder.modules.contains(mod_name) else false;
    }

    /// Whether the package holds `rel_file`: a bridge it ships as a source file, not an exported module.
    fn hasFile(b: *std.Build, enabled: bool, local_path: ?[]const u8, dep: ?*std.Build.Dependency, rel_file: []const u8) bool {
        if (!enabled) return false;
        if (local_path) |dir| {
            const file = std.fs.path.join(b.allocator, &.{ dir, rel_file }) catch @panic("OOM");
            std.Io.Dir.cwd().access(b.graph.io, file, .{}) catch return false;
            return true;
        }
        const pkg = dep orelse return false;
        pkg.builder.root.access(b.graph.io, rel_file, .{}) catch return false;
        return true;
    }

    pub fn pkgPath(c: Config, b: *std.Build, sub: []const u8) std.Build.LazyPath {
        if (c.local_path) |dir| {
            const joined = std.fs.path.join(b.allocator, &.{ dir, sub }) catch @panic("OOM");
            return .{ .cwd_relative = joined };
        }
        return c.dep.?.path(sub);
    }

    /// Walks the build graph to wire `myelin_build_options` and opt-in `tf_myelin_*` modules.
    pub fn wire(c: Config, b: *std.Build) void {
        var seen_steps: std.AutoHashMapUnmanaged(*std.Build.Step, void) = .empty;
        var seen_mods: std.AutoHashMapUnmanaged(*std.Build.Module, void) = .empty;
        var hive_v1_targets: std.StringHashMapUnmanaged(*std.Build.Module) = .empty;
        var day0_admit_targets: std.StringHashMapUnmanaged(*std.Build.Module) = .empty;
        var hive_eng_targets: std.StringHashMapUnmanaged(*std.Build.Module) = .empty;
        var w: Walk = .{
            .b = b,
            .cfg = c,
            .seen_steps = &seen_steps,
            .seen_mods = &seen_mods,
            .hive_v1_targets = &hive_v1_targets,
            .day0_admit_targets = &day0_admit_targets,
            .hive_eng_targets = &hive_eng_targets,
        };
        for (b.top_level_steps.values()) |top| w.step(&top.step);
    }

    /// Registers default zero-Myelin + settings-hive host tests and opt-in tf-myelin tests (when enabled).
    pub fn steps(c: Config, b: *std.Build, optimize: std.builtin.OptimizeMode, all: *std.Build.Step) void {
        const update_mod = b.createModule(.{
            .root_source_file = b.path("zig/src/cli/update.zig"),
            .target = b.graph.host,
            .optimize = .Debug,
            .link_libc = true,
        });
        const audit_mod = b.createModule(.{
            .root_source_file = b.path("zig/tests/myelin_zero_extract_host_test.zig"),
            .target = b.graph.host,
            .optimize = .Debug,
            .link_libc = true,
            .imports = &.{
                .{ .name = "myelin_build_options", .module = c.options_mod },
                .{ .name = "cli_update", .module = update_mod },
            },
        });
        const audit_run = b.addRunArtifact(b.addTest(.{ .name = "myelin-zero-extract-audit", .root_module = audit_mod }));
        const audit_step = b.step("test-myelin-zero-extract-host", "Verify zero Myelin/Hive/NVRTC/HTML code in default builds and sticky edition selection");
        audit_step.dependOn(&audit_run.step);
        all.dependOn(audit_step);

        const settings_mod = b.createModule(.{
            .root_source_file = b.path("zig/src/cli/settings_hive.zig"),
            .target = b.graph.host,
            .optimize = .Debug,
            .link_libc = true,
            .imports = &.{.{ .name = "myelin_build_options", .module = c.options_mod }},
        });
        const settings_test_mod = b.createModule(.{
            .root_source_file = b.path("zig/tests/settings_hive_host_test.zig"),
            .target = b.graph.host,
            .optimize = .Debug,
            .link_libc = true,
            .imports = &.{
                .{ .name = "myelin_build_options", .module = c.options_mod },
                .{ .name = "settings_hive", .module = settings_mod },
            },
        });
        const settings_run = b.addRunArtifact(b.addTest(.{ .name = "settings-hive-host", .root_module = settings_test_mod }));
        const settings_step = b.step("test-settings-hive-host", "Verify tensorfold settings hive dispatch in standard and -Dmyelin=true builds");
        settings_step.dependOn(&settings_run.step);
        all.dependOn(settings_step);
        @import("muse_glimmer_myelin_host.zig").steps(b, c.options_mod, c.has_muse_glimmer, all);

        if (!c.enabled) return;
        if (c.local_path == null and c.dep == null) return;

        const hive_engine_mod = b.createModule(.{
            .root_source_file = c.pkgPath(b, "src/core/hive_engine.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        });
        const hive_v1_mod: ?*std.Build.Module = if (c.has_hive_v1) b.createModule(.{
            .root_source_file = c.pkgPath(b, "src/hive_v1_pkg.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        }) else null;
        if (c.has_hive_v1) {
            const mo_stub = b.createModule(.{
                .root_source_file = c.pkgPath(b, "src/module_ownership_stub.zig"),
                .target = b.graph.host,
                .optimize = optimize,
            });
            const mo_admit = b.createModule(.{
                .root_source_file = c.pkgPath(b, "src/core/day0_admit.zig"),
                .target = b.graph.host,
                .optimize = optimize,
                .link_libc = true,
            });
            const mo_core = b.createModule(.{
                .root_source_file = c.pkgPath(b, "src/core/root.zig"),
                .target = b.graph.host,
                .optimize = optimize,
                .link_libc = true,
                .imports = &.{
                    .{ .name = "tf_myelin_day0_admit", .module = mo_admit },
                    .{ .name = "tf_host", .module = mo_stub },
                    .{ .name = "metal", .module = mo_stub },
                    .{ .name = "lanes", .module = mo_stub },
                    .{ .name = "sys", .module = mo_stub },
                },
            });
            const mo_server = b.createModule(.{
                .root_source_file = c.pkgPath(b, "src/server/routes.zig"),
                .target = b.graph.host,
                .optimize = optimize,
                .link_libc = true,
                .imports = &.{
                    .{ .name = "hive_engine", .module = hive_engine_mod },
                    .{ .name = "tf_myelin_hive_v1", .module = hive_v1_mod.? },
                    .{ .name = "engine_api", .module = mo_stub },
                    .{ .name = "json", .module = mo_stub },
                },
            });
            const mo_mod = b.createModule(.{
                .root_source_file = c.pkgPath(b, "src/module_ownership_test.zig"),
                .target = b.graph.host,
                .optimize = optimize,
                .link_libc = true,
                .imports = &.{
                    .{ .name = "tf_myelin_core", .module = mo_core },
                    .{ .name = "tf_myelin_server", .module = mo_server },
                    .{ .name = "tf_myelin_hive_v1", .module = hive_v1_mod.? },
                    .{ .name = "tf_myelin_day0_admit", .module = mo_admit },
                },
            });
            const mo_run = b.addRunArtifact(b.addTest(.{ .name = "myelin-module-ownership-host", .root_module = mo_mod }));
            const mo_step = b.step("test-myelin-module-ownership-host", "Verify tf_myelin_core, tf_myelin_server, tf_myelin_hive_v1, and tf_myelin_day0_admit own disjoint files");
            mo_step.dependOn(&mo_run.step);
            all.dependOn(mo_step);
        }
        const standalone = [_]struct { step: []const u8, about: []const u8, path: []const u8, need_v1: bool = false, need_league: bool = false }{
            .{ .step = "test-myelin-hive-v1-host", .about = "Canonical Hive v1 protocol, Ed25519 verification, and loopback mock-HTTP E2E loop", .path = "src/hive_v1_e2e_test.zig", .need_v1 = true },
            .{ .step = "test-myelin-league-host", .about = "Contributor opt-in, private storage and exact promotion eligibility", .path = "src/league/test.zig", .need_league = true },
            .{ .step = "test-myelin-hive-routes-host", .about = "Hive HTTP route dispatch, owner guard, body cap and JSON contract", .path = "src/server/myelin_hive_routes_test.zig" },
            .{ .step = "test-myelin-hive-runtime-host", .about = "Per-server HiveRuntime lifecycle, isolation and landscape dispatch", .path = "src/server/myelin_hive_runtime_test.zig" },
            .{ .step = "test-myelin-install-observation-host", .about = "Install observation parser and landscape producer contracts", .path = "src/server/myelin_install_observation_test.zig" },
            .{ .step = "test-myelin-hive-client-host", .about = "Pure-Zig Hive HTTP/HTTPS sync client, SSRF guard and JSON contract", .path = "src/core/hive_client_test.zig" },
            .{ .step = "test-hive-daemon-host", .about = "Hive config URL guard, thermal-budget idle daemon and retry state", .path = "src/core/hive_daemon_test.zig" },
            .{ .step = "test-myelin-hive-cli-host", .about = "Pure-Zig Hive CLI argument bounds, redaction and human/JSON status formatting", .path = "src/core/hive_cli_test.zig" },
            .{ .step = "test-myelin-hive-cli-main-host", .about = "Operational Pure-Zig Hive CLI executable landscape and canonical Hive v1 status", .path = "src/core/hive_cli_main.zig" },
            .{ .step = "test-myelin-hive-engine-host", .about = "Pure-Zig Hive orchestrator engine lifecycle, thermal gate and fail-closed verification", .path = "src/core/hive_engine_test.zig" },
            .{ .step = "test-myelin-hive-pckg-verify-host", .about = "Pure-Zig Hive PCKG v1 verifier and static safety pre-screen", .path = "src/core/hive_pckg_verify_test.zig" },
            .{ .step = "test-myelin-hive-reputation-host", .about = "Pure-Zig Hive Sybil-resistant quorum consensus and anti-poisoning reputation", .path = "src/core/hive_reputation_test.zig" },
            .{ .step = "test-myelin-hive-journal-host", .about = "Pure-Zig Hive atomic snapshots and hash-chained journal", .path = "src/core/hive_journal_test.zig" },
            .{ .step = "test-myelin-hive-metrics-host", .about = "Pure-Zig Hive lock-free metrics, latency histograms and redacted exporters", .path = "src/core/hive_metrics_test.zig" },
            .{ .step = "test-myelin-hive-allele-diff-host", .about = "Pure-Zig Hive ancestor canonical unified-diff parser, applier and screen", .path = "src/core/hive_allele_diff_test.zig" },
            .{ .step = "test-myelin-hive-hgt-host", .about = "Pure-Zig Hive HGT recombination, lineage checks and emergent smuggling defense", .path = "src/core/hive_hgt_test.zig" },
            .{ .step = "test-myelin-hive-landscape-host", .about = "Pure-Zig Hive per-environment epistasis fitness landscape and recommendations", .path = "src/core/hive_landscape_test.zig" },
        };
        for (standalone) |s| {
            if (s.need_v1 and !c.has_hive_v1) continue;
            if (s.need_league and !c.has_league) continue;
            const mod = b.createModule(.{
                .root_source_file = c.pkgPath(b, s.path),
                .target = b.graph.host,
                .optimize = optimize,
                .link_libc = true,
            });
            mod.addImport("hive_engine", hive_engine_mod);
            if (std.mem.eql(u8, s.path, "src/core/hive_cli_main.zig")) {
                if (hive_v1_mod) |v1| mod.addImport("tf_myelin_hive_v1", v1);
            }
            const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
            const st = b.step(s.step, s.about);
            st.dependOn(&run.step);
            all.dependOn(st);
        }
    }
};

const Walk = struct {
    b: *std.Build,
    cfg: Config,
    seen_steps: *std.AutoHashMapUnmanaged(*std.Build.Step, void),
    seen_mods: *std.AutoHashMapUnmanaged(*std.Build.Module, void),
    hive_v1_targets: *std.StringHashMapUnmanaged(*std.Build.Module),
    day0_admit_targets: *std.StringHashMapUnmanaged(*std.Build.Module),
    hive_eng_targets: *std.StringHashMapUnmanaged(*std.Build.Module),

    fn cachedMod(w: *Walk, map: *std.StringHashMapUnmanaged(*std.Build.Module), target: std.Build.ResolvedTarget, sub: []const u8) *std.Build.Module {
        const key = target.result.zigTriple(w.b.allocator) catch @panic("OOM");
        const slot = map.getOrPut(w.b.allocator, key) catch @panic("OOM");
        if (!slot.found_existing) {
            slot.value_ptr.* = w.b.createModule(.{
                .root_source_file = w.cfg.pkgPath(w.b, sub),
                .target = target,
                .link_libc = true,
            });
        }
        return slot.value_ptr.*;
    }

    fn hiveV1Mod(w: *Walk, target: std.Build.ResolvedTarget) *std.Build.Module {
        return w.cachedMod(w.hive_v1_targets, target, "src/hive_v1_pkg.zig");
    }

    fn day0AdmitMod(w: *Walk, target: std.Build.ResolvedTarget) *std.Build.Module {
        return w.cachedMod(w.day0_admit_targets, target, "src/core/day0_admit.zig");
    }

    fn hiveEngMod(w: *Walk, target: std.Build.ResolvedTarget) *std.Build.Module {
        return w.cachedMod(w.hive_eng_targets, target, "src/core/hive_engine.zig");
    }

    /// The Muse Glimmer Metal bridge, beside qwen27's: `native/muse_glimmer_myelin.zig` imports it when compiled.
    fn attachMuseGlimmer(w: *Walk, m: *std.Build.Module, tf_mod: *std.Build.Module, core: *std.Build.Module, target: std.Build.ResolvedTarget, opt: ?std.builtin.OptimizeMode) void {
        if (m.import_table.contains("tf_myelin_muse_glimmer")) return;
        const mg = w.b.createModule(.{
            .root_source_file = w.cfg.pkgPath(w.b, muse_glimmer_bridge),
            .target = target,
            .optimize = opt,
            .link_libc = true,
            .imports = &.{ .{ .name = "tensorfold", .module = tf_mod }, .{ .name = "tf_myelin_core", .module = core } },
        });
        for ([_][]const u8{ "metal", "engine_api", "sys", "muse_glimmer" }) |name| if (m.import_table.get(name)) |v| mg.addImport(name, v);
        m.addImport("tf_myelin_muse_glimmer", mg);
    }

    fn step(w: *Walk, s: *std.Build.Step) void {
        if ((w.seen_steps.getOrPut(w.b.allocator, s) catch @panic("OOM")).found_existing) return;
        if (s.cast(std.Build.Step.Compile)) |compile| w.module(compile.root_module, compile.root_module.resolved_target);
        for (s.dependencies.items) |dep| w.step(dep);
    }

    fn module(w: *Walk, m: *std.Build.Module, inherited: ?std.Build.ResolvedTarget) void {
        if ((w.seen_mods.getOrPut(w.b.allocator, m) catch @panic("OOM")).found_existing) return;
        const target = m.resolved_target orelse inherited orelse w.b.graph.host;
        const opt = m.optimize;
        if (m.root_source_file) |root| if (root == .src_path) {
            const path = root.src_path.sub_path;
            if (!m.import_table.contains("myelin_build_options"))
                m.addImport("myelin_build_options", w.cfg.options_mod);
            if (w.cfg.enabled and (w.cfg.local_path != null or w.cfg.dep != null)) {
                w.attachOptional(m, path, target, opt);
            }
        };
        for (m.import_table.values()) |dep| w.module(dep, target);
    }

    fn attachOptional(w: *Walk, m: *std.Build.Module, path: []const u8, target: std.Build.ResolvedTarget, opt: ?std.builtin.OptimizeMode) void {
        if (w.cfg.has_hive_v1 and (ends(path, "src/main.zig") or ends(path, "cli/cli.zig") or ends(path, "cli/cli_dispatch_test.zig") or ends(path, "cli/tests.zig") or ends(path, "server/main.zig") or ends(path, "cli/cuda_main.zig") or ends(path, "cli/settings_hive.zig") or ends(path, "tests/muse_glimmer_myelin_compile.zig")) and !m.import_table.contains("tf_myelin_hive_v1")) {
            m.addImport("tf_myelin_hive_v1", w.hiveV1Mod(target));
        }
        if ((ends(path, "server/main.zig") or ends(path, "server/root.zig") or ends(path, "server/tool_parse_test.zig")) and !m.import_table.contains("tf_myelin_server")) {
            const eng_mod = w.hiveEngMod(target);
            const srv_mod = w.b.createModule(.{
                .root_source_file = w.cfg.pkgPath(w.b, "src/server/routes.zig"),
                .target = target,
                .optimize = opt,
                .link_libc = true,
            });
            srv_mod.addImport("hive_engine", eng_mod);
            if (w.cfg.has_hive_v1) {
                srv_mod.addImport("tf_myelin_hive_v1", w.hiveV1Mod(target));
            }
            if (m.import_table.get("engine_api")) |v| srv_mod.addImport("engine_api", v);
            if (m.import_table.get("json")) |v| srv_mod.addImport("json", v);
            m.addImport("tf_myelin_server", srv_mod);
        }
        if ((ends(path, "native/cuda.zig") or ends(path, "config_size_host.zig")) and !m.import_table.contains("tf_myelin_cuda")) {
            if (m.import_table.get("cuda")) |cuda_mod| {
                const my_cuda = w.b.createModule(.{
                    .root_source_file = w.cfg.pkgPath(w.b, "src/cuda/root.zig"),
                    .target = target,
                    .optimize = opt,
                    .link_libc = true,
                    .imports = &.{.{ .name = "tf_cuda", .module = cuda_mod }},
                });
                if (m.import_table.get("sys")) |v| my_cuda.addImport("sys", v);
                m.addImport("tf_myelin_cuda", my_cuda);
                if (ends(path, "native/cuda.zig") and !m.import_table.contains("tf_myelin_day0_cuda")) {
                    const d0 = w.b.createModule(.{
                        .root_source_file = w.cfg.pkgPath(w.b, "src/native/day0_cuda.zig"),
                        .target = target,
                        .optimize = opt,
                        .link_libc = true,
                        .imports = &.{
                            .{ .name = "cuda", .module = cuda_mod },
                            .{ .name = "tf_myelin_cuda", .module = my_cuda },
                        },
                    });
                    if (m.import_table.get("engine_api")) |v| d0.addImport("engine_api", v);
                    if (m.import_table.get("lanes")) |v| d0.addImport("lanes", v);
                    if (m.import_table.get("sys")) |v| d0.addImport("sys", v);
                    m.addImport("tf_myelin_day0_cuda", d0);
                }
            }
        }
        if ((ends(path, "native/metal.zig") or ends(path, "native/muse_glimmer_metal.zig")) and !m.import_table.contains("tf_myelin_core")) {
            if (m.import_table.get("tensorfold")) |tf_mod| {
                const my_core = w.b.createModule(.{
                    .root_source_file = w.cfg.pkgPath(w.b, "src/core/root.zig"),
                    .target = target,
                    .optimize = opt,
                    .link_libc = true,
                    .imports = &.{
                        .{ .name = "tf_host", .module = tf_mod },
                        .{ .name = "tf_myelin_day0_admit", .module = w.day0AdmitMod(target) },
                    },
                });
                if (m.import_table.get("metal")) |v| my_core.addImport("metal", v);
                if (tf_mod.import_table.get("lanes")) |v| my_core.addImport("lanes", v);
                if (m.import_table.get("sys")) |v| my_core.addImport("sys", v);
                m.addImport("tf_myelin_core", my_core);

                const d0m = w.b.createModule(.{
                    .root_source_file = w.cfg.pkgPath(w.b, "src/native/day0_metal.zig"),
                    .target = target,
                    .optimize = opt,
                    .link_libc = true,
                    .imports = &.{
                        .{ .name = "tensorfold", .module = tf_mod },
                        .{ .name = "tf_myelin_core", .module = my_core },
                    },
                });
                if (m.import_table.get("metal")) |v| d0m.addImport("metal", v);
                if (m.import_table.get("engine_api")) |v| d0m.addImport("engine_api", v);
                if (m.import_table.get("sys")) |v| d0m.addImport("sys", v);
                m.addImport("tf_myelin_day0_metal", d0m);

                const q27m = w.b.createModule(.{
                    .root_source_file = w.cfg.pkgPath(w.b, "src/native/qwen27_myelin.zig"),
                    .target = target,
                    .optimize = opt,
                    .link_libc = true,
                    .imports = &.{
                        .{ .name = "tensorfold", .module = tf_mod },
                        .{ .name = "tf_myelin_core", .module = my_core },
                    },
                });
                if (m.import_table.get("metal")) |v| q27m.addImport("metal", v);
                if (m.import_table.get("engine_api")) |v| q27m.addImport("engine_api", v);
                if (m.import_table.get("sys")) |v| q27m.addImport("sys", v);
                m.addImport("tf_myelin_qwen27", q27m);
                if (w.cfg.has_muse_glimmer) w.attachMuseGlimmer(m, tf_mod, my_core, target, opt);
            }
        }
        if (ends(path, "core/root.zig") and !m.import_table.contains("tf_myelin_day0_admit")) {
            m.addImport("tf_myelin_day0_admit", w.day0AdmitMod(target));
        }
    }
};

pub const muse_glimmer_bridge = "src/native/muse_glimmer_myelin.zig";

fn ends(path: []const u8, suffix: []const u8) bool {
    if (path.len < suffix.len) return false;
    for (path[path.len - suffix.len ..], suffix) |a, b| if (a != b and !(a == '\\' and b == '/')) return false;
    return true;
}
