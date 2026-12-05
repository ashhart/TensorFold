//! The two names the shared LFM3 admission (config.zig, weights.zig) imports, for the Metal engine module.
const std = @import("std");

/// `rope_freq` and `safetensors` over the engine's own exports, as lfm3_cuda.zig gives them over core.
pub fn addImports(b: *std.Build, engine: *std.Build.Module) void {
    const core: []const std.Build.Module.Import = &.{.{ .name = "core", .module = engine }};
    const rope = b.addWriteFiles().add("rope_freq.zig", "const r = @import(\"core\").rope_freq;\npub const inverseFrequencies = r.inverseFrequencies;\npub const proportional = r.proportional;\n");
    engine.addImport("rope_freq", b.createModule(.{ .root_source_file = rope, .imports = core }));
    engine.addImport("safetensors", b.createModule(.{ .root_source_file = b.path("zig/src/families/lfm3/cuda_safetensors.zig"), .imports = core }));
}
