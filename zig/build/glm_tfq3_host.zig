//! GLM TFQ3's file checks, refusal fixtures and fusion/KDA predicates on any host (no Metal, no device).
const std = @import("std");

pub fn steps(b: *std.Build, test_step: *std.Build.Step) void {
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/families/glm/tfq3_check.zig"), .target = b.graph.host, .optimize = .debug });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-glm-tfq3-host", "TFQ3 header, section and record refusals, shared fusion and GLU contiguity rules").dependOn(&run.step);
    test_step.dependOn(&run.step);
    const diag_sys = b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys.zig"), .target = b.graph.host, .link_libc = true });
    const diag = b.createModule(.{ .root_source_file = b.path("zig/src/families/glm/nonfinite_diag.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "sys", .module = diag_sys }} });
    b.step("test-glm-nonfinite-diag-host", "TF_GLM_AM_NONFINITE_DIAG: unset keeps every exact define, mm and all drop theirs").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = diag })).step);
    const recording = b.createModule(.{ .root_source_file = b.path("zig/glm_rows_recording_metal.zig"), .target = b.graph.host });
    const sys = b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys.zig"), .target = b.graph.host, .link_libc = true });
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "sys", .module = sys }} });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "lanes", .module = lanes }, .{ .name = "sys", .module = sys } } });
    const signs = b.createModule(.{ .root_source_file = b.path("zig/glm_tfq3_sign_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = recording }, .{ .name = "sys", .module = sys } } });
    signs.addImport("engine_api", api);
    const sign_run = b.addRunArtifact(b.addTest(.{ .root_module = signs, .filters = &.{"TFQ3 signs:"} }));
    b.step("test-glm-tfq3-sign-host", "Actual TFQ3 record boundaries through dense and KDA dispatch without Metal").dependOn(&sign_run.step);
    test_step.dependOn(&sign_run.step);
}

/// Compile the complete real Metal test module without linking; run its dry file tests on a matching host only.
pub fn compileSteps(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module) void {
    const target = metal.resolved_target orelse b.graph.host;
    const imports: []const std.Build.Module.Import = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine } };
    const sync_root = b.createModule(.{ .root_source_file = b.path("zig/flashnext_tp_compile.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = imports });
    const sync_object = b.addTest(.{ .root_module = sync_root, .emit_object = true });
    _ = sync_object.getEmittedBin();
    b.step("build-flashnext-tp-sync", "Compile full Flash Next TP decode, MTP, prompt, load and teardown without linking").dependOn(&sync_object.step);
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/glm_tfq3_test.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = imports });
    const object = b.addTest(.{ .root_module = root, .emit_object = true });
    _ = object.getEmittedBin();
    b.step("build-glm-tfq3", "Compile the complete GLM TFQ3 Metal test object without linking or device execution").dependOn(&object.step);
    if (target.result.os.tag != b.graph.host.result.os.tag or target.result.cpu.arch != b.graph.host.result.cpu.arch) return;
    const dry_root = if (target.result.os.tag == .macos) root else b.createModule(.{ .root_source_file = b.path("zig/tests/glm_tfq3_dry_host.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = imports });
    const dry = b.addTest(.{ .root_module = dry_root, .filters = &.{ "tfq3: a dry load", "tfq3: the loader checks", "tfq3: a 4-bit", "tfq3: a stray" } });
    b.step("test-glm-tfq3-dry-host", "GLM TFQ3's actual file and dry-load tests; non-Mac hosts trap every Apple runtime call").dependOn(&b.addRunArtifact(dry).step);
}
