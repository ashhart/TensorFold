//! Myelin's Metal code compiled to an object for the build's target, without linking, shaders or a device.
const std = @import("std");

pub fn compileSteps(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module) void {
    const target = metal.resolved_target orelse b.graph.host;
    const api = engine.import_table.get("engine_api").?;
    const day0 = b.createModule(.{ .root_source_file = b.path("zig/src/native/day0_metal.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "engine_api", .module = api }, .{ .name = "tensorfold", .module = engine } } });
    // the 27B bridge reads served state from qwen27_served.zig, which takes the engine module's own imports
    const q27 = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_myelin.zig"), .target = target, .optimize = .debug, .link_libc = true });
    var it = engine.import_table.iterator();
    while (it.next()) |e| q27.addImport(e.key_ptr.*, e.value_ptr.*);
    q27.addImport("tensorfold", engine);
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/myelin_compile.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "day0_metal", .module = day0 }, .{ .name = "qwen27_myelin", .module = q27 } } });
    const object = b.addTest(.{ .root_module = root, .emit_object = true });
    _ = object.getEmittedBin();
    b.step("build-myelin", "Compile every Myelin declaration and its Qwen27 and Day-0 hooks to an object, no link or device").dependOn(&object.step);
}
