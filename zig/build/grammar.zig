//! libtfgrammar, structured output's optional runtime library (tf_grammar.cc over xgrammar), built beside bin/.

const std = @import("std");

/// The xgrammar release the shim is written and checked against (its masks against the Python package's).
pub const pinned = @import("../src/platform/grammar_library.zig").pinned;
pub const pinned_sha = @import("../src/platform/grammar_library.zig").pinned_sha;
pub const dlpack_sha = @import("../src/platform/grammar_library.zig").dlpack_sha;

pub const clone = @import("../src/platform/grammar_library.zig").clone;

/// The -Dxgrammar checkout, if given (`zig build grammar` and `zig build dist` both build from it).
pub fn option(b: *std.Build) ?[]const u8 {
    return b.option([]const u8, "xgrammar", "An xgrammar " ++ pinned ++ " checkout with its submodules (zig build grammar, dist)");
}

pub fn steps(b: *std.Build, target: std.Build.ResolvedTarget, dir: ?[]const u8, lanes: *std.Build.Module) void {
    const step = b.step("grammar", "libtfgrammar (structured output) from an xgrammar " ++ pinned ++ " checkout: -Dxgrammar=DIR");
    const budget = b.step("test-grammar-budget", "grammar_budget's masks against brute force through a real libtfgrammar: -Dxgrammar=DIR");
    const tools = b.step("test-grammar-tools", "tool_grammar's call grammars walked through a real libtfgrammar: -Dxgrammar=DIR");
    // Declared before the early returns, so every target lists it (tools/zig/build_options_test.py).
    const real_tokenizer = b.option([]const u8, "grammar-real-tokenizer", "Real Qwen3.8 tokenizer.json for the CPU budget regression");
    const root = dir orelse {
        step.dependOn(&b.addFail("zig build grammar needs -Dxgrammar=DIR: " ++ clone).step);
        budget.dependOn(&b.addFail("zig build test-grammar-budget needs -Dxgrammar=DIR: " ++ clone).step);
        tools.dependOn(&b.addFail("zig build test-grammar-tools needs -Dxgrammar=DIR: " ++ clone).step);
        return;
    };
    const lib = library(b, target, root) orelse {
        const fail = b.addFail(b.fmt("-Dxgrammar={s} is not an xgrammar " ++ pinned ++ " (" ++ pinned_sha ++ ") checkout with pinned 3rdparty/dlpack: " ++ clone, .{root}));
        step.dependOn(&fail.step);
        budget.dependOn(&fail.step);
        tools.dependOn(&fail.step);
        return;
    };
    for (installDevelopment(b, lib)) |install| step.dependOn(&install.step);
    const host = if (hostCompatible(target, b.graph.host)) lib else library(b, b.graph.host, root).?;
    const options = b.addOptions();
    options.addOptionPath("library", host.getEmittedBin());
    const check = b.createModule(.{ .root_source_file = b.path("zig/grammar_budget_host.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    check.addOptions("grammar_budget_library", options);
    const mask_checks = b.addRunArtifact(b.addTest(.{ .root_module = check }));
    budget.dependOn(&mask_checks.step);
    // Optional real-checkpoint CPU regression; ordinary host checks need neither tokenizer files nor xgrammar.
    if (real_tokenizer) |tokenizer| {
        const real_options = b.addOptions();
        real_options.addOptionPath("library", host.getEmittedBin());
        real_options.addOption([]const u8, "tokenizer", tokenizer);
        const real = @import("server.zig").plain(b, "zig/src/server/grammar_real_budget_host.zig", b.graph.host, .debug, lanes);
        real.addOptions("grammar_real_budget", real_options);
        const run = b.addRunArtifact(b.addTest(.{ .root_module = real, .filters = &.{"real grammar budget:"} }));
        run.has_side_effects = true;
        const real_step = b.step("test-grammar-real-budget-host", "Real Qwen3.8 fixed/client budget policy, cache isolation, masks and server refusals, CPU only");
        real_step.dependOn(&run.step);
        real_step.dependOn(&mask_checks.step);
    }
    const walk = @import("server.zig").plain(b, "zig/src/server/tool_grammar_xgrammar_test.zig", b.graph.host, .debug, lanes);
    walk.addOptions("grammar_library", options);
    tools.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = walk, .filters = &.{
        "tool_grammar_xgrammar_test.",
        "recipient_grammar_xgrammar_test.",
        "structural_tag_xgrammar_test.",
        "tool_grammar.",
        "tool_grammar_xml_schema.",
        "tool_grammar_hy4.",
        "tool_grammar_hy4_test.",
        "tool_grammar_auto_test.",
        "tool_grammar_deepseek_test.",
        "tool_grammar_atem.",
        "tool_grammar_inkling.",
        "hf_hy4.",
    } })).step);
}

const development_lib_dirs = [_][]const u8{ "native/lib", "native-hip/lib", "native-cpu/lib", "xpu/lib" };

fn installDevelopment(b: *std.Build, lib: *std.Build.Step.Compile) [development_lib_dirs.len]*std.Build.Step.InstallArtifact {
    var installs: [development_lib_dirs.len]*std.Build.Step.InstallArtifact = undefined;
    for (development_lib_dirs, &installs, 0..) |dir, *install, i| {
        install.* = b.addInstallArtifact(lib, .{
            .dest_dir = .{ .override = .{ .custom = dir } },
            .implib_dir = if (i == 0) .default else .disabled,
            .pdb_dir = if (i == 0) .default else .disabled,
        });
    }
    return installs;
}

/// Layout and compiler checks without xgrammar, plus an installed-library check when xgrammar is built for the host.
pub fn hostTests(b: *std.Build, all: *std.Build.Step, lanes: *std.Build.Module, optimize: std.builtin.OptimizeMode, with_hip: bool) void {
    const options = b.addOptions();
    const server_dirs = [_][]const u8{
        serverDir(b, "native", "native/bin"),
        serverDir(b, "native-hip", if (with_hip) null else "native-hip/bin"),
        serverDir(b, "native-cpu", null),
        serverDir(b, "xpu-native", null),
    };
    options.addOption([]const []const u8, "server_dirs", &server_dirs);
    inline for (.{ .linux, .macos, .windows }) |os| {
        const target = b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = os });
        const lib = b.addLibrary(.{ .name = "grammar-layout", .linkage = .dynamic, .root_module = b.createModule(.{ .target = target }) });
        const installs = installDevelopment(b, lib);
        var dirs: [installs.len][]const u8 = undefined;
        for (installs, &dirs) |install, *dir| dir.* = relativeDir(install.dest_dir.?);
        options.addOption([]const []const u8, @tagName(os), &dirs);
    }
    const v3 = b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = .linux, .abi = .gnu, .cpu_model = .{ .explicit = &std.Target.x86.cpu.x86_64_v3 } });
    const v4 = b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = .linux, .abi = .gnu, .cpu_model = .{ .explicit = &std.Target.x86.cpu.x86_64_v4 } });
    const v3_mod = b.createModule(.{ .target = v3, .optimize = .ReleaseFast, .link_libcpp = true, .strip = true });
    const v4_mod = b.createModule(.{ .target = v4, .optimize = .ReleaseFast, .link_libcpp = true, .strip = true });
    const avx512f = @backingInt(std.Target.x86.Feature.avx512f);
    options.addOption(bool, "v3_has_avx512f", v3_mod.resolved_target.?.result.cpu.features.isEnabled(avx512f));
    options.addOption(bool, "v4_has_avx512f", v4_mod.resolved_target.?.result.cpu.features.isEnabled(avx512f));
    options.addOption(bool, "v3_matches_v3", hostCompatible(v3, v3));
    options.addOption(bool, "v4_matches_v3", hostCompatible(v4, v3));
    options.addOption(bool, "v3_matches_v4", hostCompatible(v3, v4));
    const root = b.createModule(.{ .root_source_file = b.path("zig/grammar_install_host.zig"), .target = b.graph.host, .optimize = optimize });
    root.addOptions("grammar_layout", options);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{ "grammar install:", "grammar cpu:" } }));
    const layout = b.step("test-grammar-install-host", "Grammar installs beside the development servers on every OS and prefix");
    layout.dependOn(&run.step);
    all.dependOn(&run.step);
    const grammar = &b.top_level_steps.get("grammar").?.step;
    for (grammar.dependencies.items) |dep| {
        const install = dep.cast(std.Build.Step.InstallArtifact) orelse continue;
        if (hostCompatible(install.artifact.root_module.resolved_target.?, b.graph.host)) {
            const installed = b.createModule(.{ .root_source_file = root.root_source_file, .target = b.graph.host, .optimize = optimize, .link_libc = true });
            installed.addImport("lanes", lanes);
            installed.addOptions("grammar_layout", options);
            const check = b.addRunArtifact(b.addTest(.{ .root_module = installed, .filters = &.{"grammar installed:"} }));
            check.step.dependOn(grammar);
            check.setCwd(.{ .relative = .{ .base = .install_prefix, .sub_path = "" } });
            check.has_side_effects = true;
            layout.dependOn(&check.step);
        }
        break;
    }
    const runner = b.createModule(.{ .root_source_file = b.path("zig/grammar_compile_host.zig"), .target = b.graph.host, .link_libc = true, .link_libcpp = true });
    runner.addCSourceFile(.{ .file = b.path("zig/src/grammar/tf_compile_test.cc"), .flags = &.{ "-std=c++17", "-fexceptions" } });
    const compiles = b.addRunArtifact(b.addTest(.{ .root_module = runner }));
    all.dependOn(&compiles.step);
    const step = b.step("test-grammar-compile-host", "Grammar compile deadlines, slots, shared jobs and the lock-free caller without xgrammar");
    step.dependOn(&compiles.step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"grammar compile:"} })).step);
}

/// Verify `dir` is checked out at the immutable pinned xgrammar and 3rdparty/dlpack commit SHAs.
pub fn verifyCheckout(b: *std.Build, dir: []const u8) bool {
    var code: u8 = 0;
    const head = b.runAllowFail(&.{ "git", "-C", dir, "rev-parse", "--verify", "HEAD^{commit}" }, &code, .ignore) catch return false;
    if (!std.mem.eql(u8, std.mem.trim(u8, head, " \t\r\n"), pinned_sha)) return false;
    const dlpack_dir = b.pathJoin(&.{ dir, "3rdparty", "dlpack" });
    const dl_head = b.runAllowFail(&.{ "git", "-C", dlpack_dir, "rev-parse", "--verify", "HEAD^{commit}" }, &code, .ignore) catch return false;
    return std.mem.eql(u8, std.mem.trim(u8, dl_head, " \t\r\n"), dlpack_sha);
}

/// libtfgrammar for `target` from the checkout at `dir`; null unless `dir` matches the immutable pinned commit SHAs.
pub fn library(b: *std.Build, target: std.Build.ResolvedTarget, dir: []const u8) ?*std.Build.Step.Compile {
    if (!verifyCheckout(b, dir)) return null;
    const root: std.Build.LazyPath = .{ .cwd_relative = dir };
    const mod = b.createModule(.{ .target = target, .optimize = .ReleaseFast, .link_libcpp = true, .strip = true });
    // xgrammar's checks keep __FILE__: the map keeps the checkout's absolute path out of the shipped library
    const map = b.fmt("-ffile-prefix-map={s}=xgrammar", .{dir});
    const flags = [_][]const u8{ "-std=c++17", "-DXGRAMMAR_ENABLE_CPPTRACE=0", "-fexceptions", "-Wno-everything", map };
    mod.addIncludePath(root.path(b, "include"));
    mod.addIncludePath(root.path(b, "3rdparty/picojson"));
    mod.addIncludePath(root.path(b, "3rdparty/dlpack/include"));
    mod.addIncludePath(root.path(b, "cpp"));
    mod.addCSourceFiles(.{ .root = root, .files = sources(b, dir), .flags = &flags });
    mod.addCSourceFile(.{ .file = b.path("zig/src/grammar/tf_grammar.cc"), .flags = &flags });
    mod.addCSourceFile(.{ .file = b.path("zig/src/grammar/tf_budget.cc"), .flags = &flags });
    return b.addLibrary(.{ .name = "tfgrammar", .linkage = .dynamic, .root_module = mod });
}

/// An archive's grammar files: lib/libtfgrammar for `target`, and xgrammar's license, notice and picojson's notice.
pub fn overlay(b: *std.Build, target: std.Build.ResolvedTarget, dir: []const u8) ?std.Build.LazyPath {
    const lib = library(b, target, dir) orelse return null;
    const files = b.addWriteFiles();
    const name = switch (target.result.os.tag) {
        .macos => "libtfgrammar.dylib",
        .windows => "tfgrammar.dll",
        else => "libtfgrammar.so",
    };
    _ = files.addCopyFile(lib.getEmittedBin(), b.fmt("lib/{s}", .{name}));
    const root: std.Build.LazyPath = .{ .cwd_relative = dir };
    _ = files.addCopyFile(root.path(b, "LICENSE"), "LICENSES/xgrammar-Apache-2.0.txt");
    _ = files.addCopyFile(root.path(b, "NOTICE"), "LICENSES/xgrammar-NOTICE.txt");
    _ = files.addCopyFile(root.path(b, "3rdparty/dlpack/LICENSE"), "LICENSES/dlpack-Apache-2.0.txt");
    return files.getDirectory();
}

/// xgrammar's library sources as its CMakeLists globs them: every .cc under cpp but the Python bindings (cpp/tvm_ffi).
fn sources(b: *std.Build, dir: []const u8) []const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    const io = b.graph.io;
    var cpp = std.Io.Dir.cwd().openDir(io, b.pathJoin(&.{ dir, "cpp" }), .{ .iterate = true }) catch return &.{};
    defer cpp.close(io);
    var walk = cpp.walk(b.allocator) catch @panic("OOM");
    defer walk.deinit();
    while (walk.next(io) catch null) |e| {
        if (e.kind != .file or !std.mem.endsWith(u8, e.path, ".cc") or std.mem.startsWith(u8, e.path, "tvm_ffi")) continue;
        out.append(b.allocator, b.pathJoin(&.{ "cpp", e.path })) catch @panic("OOM");
    }
    std.mem.sort([]const u8, out.items, {}, struct {
        fn less(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.less);
    return out.items;
}

fn relativeDir(dir: std.Build.InstallDir) []const u8 {
    return switch (dir) {
        .custom => |path| path,
        .bin => "bin",
        .lib => "lib",
        .header => "include",
        .prefix => "",
    };
}

fn serverDir(b: *std.Build, name: []const u8, fallback: ?[]const u8) []const u8 {
    const server = b.top_level_steps.get(name) orelse return fallback orelse std.debug.panic("missing build step: {s}", .{name});
    for (server.step.dependencies.items) |dep| {
        const install = dep.cast(std.Build.Step.InstallArtifact) orelse continue;
        if (install.dest_dir) |dir| return relativeDir(dir);
    }
    std.debug.panic("missing server install destination: {s}", .{name});
}

/// Whether `target` matches `host` closely enough for host grammar tests to reuse `lib` directly.
pub fn hostCompatible(target: std.Build.ResolvedTarget, host: std.Build.ResolvedTarget) bool {
    return target.result.os.tag == host.result.os.tag and
        target.result.cpu.arch == host.result.cpu.arch and
        target.result.cpu.model == host.result.cpu.model and
        target.result.cpu.features.eql(host.result.cpu.features);
}
