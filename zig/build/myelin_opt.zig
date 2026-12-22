//! Optional `-Dmyelin=true` loader for `ashhart/tf-myelin`; default `-Dmyelin=false` never loads Myelin/Hive.
const std = @import("std");

var global_enabled: bool = false;

pub fn isEnabled() bool {
    return global_enabled;
}

pub const Config = struct {
    enabled: bool,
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
        const options = b.addOptions();
        options.addOption(bool, "enabled", enabled);
        options.addOption([]const u8, "package", "tf_myelin");
        return .{
            .enabled = enabled,
            .local_path = local_path,
            .dep = dep,
            .options = options,
            .options_mod = options.createModule(),
        };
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
        var w: Walk = .{ .b = b, .cfg = c, .seen_steps = &seen_steps, .seen_mods = &seen_mods };
        for (b.top_level_steps.values()) |top| w.step(&top.step);
    }

    /// Registers the default zero-Myelin audit host test (always) and opt-in tf-myelin tests (when enabled).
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

        if (!c.enabled) return;
        if (c.local_path == null and c.dep == null) return;

        const hive_engine_mod = b.createModule(.{
            .root_source_file = c.pkgPath(b, "src/core/hive_engine.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        });
        const standalone = [_]struct { step: []const u8, about: []const u8, path: []const u8 }{
            .{ .step = "test-myelin-hive-routes-host", .about = "Hive HTTP route dispatch, owner guard, body cap and JSON contract", .path = "src/server/myelin_hive_routes_test.zig" },
            .{ .step = "test-myelin-hive-client-host", .about = "Pure-Zig Hive HTTP/HTTPS sync client, SSRF guard and JSON contract", .path = "src/core/hive_client_test.zig" },
            .{ .step = "test-hive-daemon-host", .about = "Hive config URL guard, thermal-budget idle daemon and retry state", .path = "src/core/hive_daemon_test.zig" },
            .{ .step = "test-myelin-hive-cli-host", .about = "Pure-Zig Hive CLI argument bounds, redaction and human/JSON status formatting", .path = "src/core/hive_cli_test.zig" },
            .{ .step = "test-myelin-hive-cli-main-host", .about = "Operational Pure-Zig Hive CLI executable landscape and status commands", .path = "src/core/hive_cli_main.zig" },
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
            const mod = b.createModule(.{
                .root_source_file = c.pkgPath(b, s.path),
                .target = b.graph.host,
                .optimize = optimize,
                .link_libc = true,
            });
            if (std.mem.eql(u8, s.step, "test-myelin-hive-routes-host")) {
                mod.addImport("hive_engine", hive_engine_mod);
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
        if ((ends(path, "server/main.zig") or ends(path, "server/root.zig") or ends(path, "server/tool_parse_test.zig")) and !m.import_table.contains("tf_myelin_server")) {
            const eng_mod = w.b.createModule(.{
                .root_source_file = w.cfg.pkgPath(w.b, "src/core/hive_engine.zig"),
                .target = target,
                .optimize = opt,
                .link_libc = true,
            });
            const srv_mod = w.b.createModule(.{
                .root_source_file = w.cfg.pkgPath(w.b, "src/server/routes.zig"),
                .target = target,
                .optimize = opt,
                .link_libc = true,
            });
            srv_mod.addImport("hive_engine", eng_mod);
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
        if (ends(path, "native/metal.zig") and !m.import_table.contains("tf_myelin_core")) {
            if (m.import_table.get("tensorfold")) |tf_mod| {
                const my_core = w.b.createModule(.{
                    .root_source_file = w.cfg.pkgPath(w.b, "src/core/root.zig"),
                    .target = target,
                    .optimize = opt,
                    .link_libc = true,
                    .imports = &.{.{ .name = "tf_host", .module = tf_mod }},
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
            }
        }
        if (ends(path, "core/root.zig") and !m.import_table.contains("tf_myelin_day0_admit")) {
            const admit = w.b.createModule(.{
                .root_source_file = w.cfg.pkgPath(w.b, "src/core/day0_admit.zig"),
                .target = target,
                .optimize = opt,
                .link_libc = true,
            });
            m.addImport("tf_myelin_day0_admit", admit);
        }
    }
};

fn ends(path: []const u8, suffix: []const u8) bool {
    if (path.len < suffix.len) return false;
    for (path[path.len - suffix.len ..], suffix) |a, b| if (a != b and !(a == '\\' and b == '/')) return false;
    return true;
}
