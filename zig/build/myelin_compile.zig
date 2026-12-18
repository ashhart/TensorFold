//! Myelin's Metal code compiled to an object for the build's target, without linking, shaders or a device.
const std = @import("std");

pub fn compileSteps(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module) void {
    const target = metal.resolved_target orelse b.graph.host;
    // Share one module root in zig/src/native so day0_metal and qwen27_myelin share helpers cleanly.
    const native_myelin = b.createModule(.{ .root_source_file = b.path("zig/src/native/myelin_compile_root.zig"), .target = target, .optimize = .debug, .link_libc = true });
    var it = engine.import_table.iterator();
    while (it.next()) |e| native_myelin.addImport(e.key_ptr.*, e.value_ptr.*);
    native_myelin.addImport("metal", metal);
    native_myelin.addImport("tensorfold", engine);
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/myelin_compile.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "native_myelin", .module = native_myelin } } });
    const object = b.addTest(.{ .root_module = root, .emit_object = true });
    _ = object.getEmittedBin();
    b.step("build-myelin", "Compile every Myelin declaration and its Qwen27 and Day-0 hooks to an object, no link or device").dependOn(&object.step);
}
