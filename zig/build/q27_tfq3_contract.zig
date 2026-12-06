//! Compile actual numeric adapters using the engine's complete Metal module graph, without shaders.
const std = @import("std");
pub fn steps(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module) void {
    const contract = @import("kernel_contract.zig").module(b, b.graph.host, .debug);
    const root = b.createModule(.{ .root_source_file = b.path("zig/q27_tfq3_contract_compile.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "contract", .module = contract } } });
    const object = b.addObject(.{ .name = "q27-tfq3-contract", .root_module = root });
    _ = object.getEmittedBin();
    b.step("compile-qwen27-tfq3-contract-host", "Compile every TFQ3 numeric hook without shaders, device calls or linking").dependOn(&object.step);
}
