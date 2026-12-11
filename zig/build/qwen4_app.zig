//! The app host library: `zig build qwen4-app-lib -Dios-zig-lib=DIR` emits zig-out/ios/libtfqwen4.a (aarch64-ios).
const std = @import("std");
const metal_build = @import("metal_targets.zig");

fn engine(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, draft_ids: *std.Build.Module, root: []const u8, object_only: bool) *std.Build.Module {
    const m = metal_build.metalEngineModules(b, target, optimize, draft_ids);
    if (object_only) {
        m.metal.frameworks.clearRetainingCapacity();
        m.metal.link_objects.clearRetainingCapacity();
    }
    m.sources.addImport("nemotron_packed_metallib", metal_build.embedded(b, b.addWriteFiles().add("qwen4-app-no-packed.metallib", ""), "nemotron_packed.metallib"));
    const mod = b.createModule(.{ .root_source_file = b.path(root), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = m.metal }, .{ .name = "tensorfold", .module = m.engine } } });
    @import("qwen4.zig").metalNative(b, target, mod);
    // the server's tokenizer and Jinja engine, for the chat session
    mod.addImport("tokenizer", b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = optimize, .link_libc = true }));
    mod.addImport("template", b.createModule(.{ .root_source_file = b.path("zig/src/core/template/template.zig"), .target = target, .optimize = optimize, .link_libc = true }));
    return mod;
}

pub fn steps(b: *std.Build, draft_ids: *std.Build.Module) void {
    if (b.graph.host.result.os.tag != .macos) return;
    const ios_lib = b.option([]const u8, "ios-zig-lib", "Zig lib dir with the iOS Io.Threaded fix (tools/ios/zig_lib_ios.sh), for qwen4-app-lib");
    const ios = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .ios, .os_version_min = .{ .semver = .{ .major = 17, .minor = 0, .patch = 0 } } });
    const lib = b.addLibrary(.{ .name = "tfqwen4", .linkage = .static, .root_module = engine(b, ios, .fast, draft_ids, "zig/qwen4_app_lib.zig", true) });
    lib.bundle_compiler_rt = true;
    if (ios_lib) |dir| lib.zig_lib_dir = .{ .cwd_relative = dir };
    const step = b.step("qwen4-app-lib", "libtfqwen4.a: the Qwen4 Metal engine's tf_qwen4_greedy and chat session for aarch64-ios (needs -Dios-zig-lib)");
    if (ios_lib == null) step.dependOn(&b.addFail("qwen4-app-lib needs -Dios-zig-lib=DIR from tools/ios/zig_lib_ios.sh").step);
    step.dependOn(&b.addInstallArtifact(lib, .{ .dest_dir = .{ .override = .{ .custom = "ios" } } }).step);
    step.dependOn(&b.addInstallFileWithDir(b.path("tools/ios/tfqwen4.h"), .{ .custom = "ios" }, "tfqwen4.h").step);
    // The same library for the iOS Simulator on an Apple Silicon Mac (zig-out/ios-sim): an app host without a device.
    const sim = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .ios, .abi = .simulator, .os_version_min = .{ .semver = .{ .major = 17, .minor = 0, .patch = 0 } } });
    const sim_lib = b.addLibrary(.{ .name = "tfqwen4", .linkage = .static, .root_module = engine(b, sim, .fast, draft_ids, "zig/qwen4_app_lib.zig", true) });
    sim_lib.bundle_compiler_rt = true;
    if (ios_lib) |dir| sim_lib.zig_lib_dir = .{ .cwd_relative = dir };
    const sim_step = b.step("qwen4-app-lib-sim", "libtfqwen4.a for the aarch64 iOS Simulator, into ios-sim (needs -Dios-zig-lib)");
    if (ios_lib == null) sim_step.dependOn(&b.addFail("qwen4-app-lib-sim needs -Dios-zig-lib=DIR from tools/ios/zig_lib_ios.sh").step);
    sim_step.dependOn(&b.addInstallArtifact(sim_lib, .{ .dest_dir = .{ .override = .{ .custom = "ios-sim" } } }).step);
    sim_step.dependOn(&b.addInstallFileWithDir(b.path("tools/ios/tfqwen4.h"), .{ .custom = "ios-sim" }, "tfqwen4.h").step);
    const app = engine(b, b.graph.host, .fast, draft_ids, "zig/qwen4_app_lib.zig", false);
    const check_root = b.createModule(.{ .root_source_file = b.path("zig/qwen4_app_check.zig"), .target = b.graph.host, .optimize = .fast, .link_libc = true, .imports = &.{.{ .name = "app", .module = app }} });
    const exe = b.addExecutable(.{ .name = "qwen4-app-check", .root_module = check_root });
    b.step("qwen4-app-check", "the app library's entries (tf_qwen4_greedy, the chat session) as a macOS check tool into zig-out/bin").dependOn(&b.addInstallArtifact(exe, .{}).step);
    const dump = b.addExecutable(.{ .name = "qwen4-node-dump", .root_module = engine(b, b.graph.host, .fast, draft_ids, "zig/qwen4_node_dump.zig", false) });
    b.step("qwen4-node-dump", "Diagnostic: the Metal engine's storage nodes for chosen positions as manifest.json + NNNN.bin (the CPU node dump's format)").dependOn(&b.addInstallArtifact(dump, .{}).step);
}
