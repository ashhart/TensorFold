//! MiniMax-M3's shared forward schedule compiled over the Metal binding, for a foreign macOS target.
const std = @import("std");

/// forward_schedule.zig instantiated over forward.zig's Bind inside the Metal engine module, emitted as an object.
pub fn metalBinding(b: *std.Build, target: std.Build.ResolvedTarget, engine: *std.Build.Module, all: *std.Build.Step) void {
    const wrapper = b.addWriteFiles().add("minimax_forward_family_metal.zig", "const tf = @import(\"tensorfold\");\npub const forward = tf.minimax_m3.forward;\npub const schedule = tf.minimax_m3.schedule;\n");
    const family = b.createModule(.{ .root_source_file = wrapper, .target = target, .optimize = .debug, .link_libc = true });
    family.addImport("tensorfold", engine);
    const obj = b.addObject(.{ .name = "minimax-forward-metal-binding", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/minimax_forward_bindings.zig"),
        .target = target,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{.{ .name = "family", .module = family }},
    }) });
    b.step("check-minimax-forward-metal-binding", "Compile MiniMax-M3's shared forward schedule over the Metal binding").dependOn(&obj.step);
    all.dependOn(&obj.step);
}
