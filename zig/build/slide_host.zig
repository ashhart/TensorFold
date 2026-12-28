//! Learning admission and the unchanged Metal lesson fixtures, with inert images and no GPU work.
const std = @import("std");

pub fn metal(b: *std.Build, m: anytype) void {
    const target = b.graph.host;
    @import("locate_host.zig").compile(b, m.engine, "metal");
    const api = m.engine.import_table.get("engine_api") orelse b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = m.lanes }} });
    const native = b.createModule(.{ .root_source_file = b.path("zig/src/native/metal.zig"), .target = target, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = m.metal }, .{ .name = "tensorfold", .module = m.engine }, .{ .name = "engine_api", .module = api } } });
    native.addImport("living", m.living);
    native.addImport("lanes", m.lanes);
    native.addImport("automatic_lanes", m.engine.import_table.get("automatic_lanes").?);
    @import("qwen4.zig").metalNative(b, target, native);
    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .link_libc = true });
    const rounds = b.createModule(.{ .root_source_file = b.path("zig/src/core/frame_rounds.zig"), .target = target });
    const files = b.addWriteFiles();
    const core = b.createModule(.{ .root_source_file = files.add("slide-drama-core.zig", "pub const safetensors = @import(\"tensorfold\").safetensors;\npub const kv_pool = @import(\"tensorfold\").kv_pool;\npub const kv_prompts = @import(\"tensorfold\").kv_prompts;\npub const tokenizer = @import(\"tokenizer\");\npub const frame_rounds = @import(\"frame_rounds\");\npub const torch_pth = @import(\"tensorfold\").torch_pth;\npub const wav = @import(\"tensorfold\").wav;\npub const digest_cache = @import(\"tensorfold\").digest_cache;\npub const checkpoint_identity = @import(\"tensorfold\").checkpoint_identity;\n"), .target = target, .imports = &.{ .{ .name = "tensorfold", .module = m.engine }, .{ .name = "tokenizer", .module = tokenizer }, .{ .name = "frame_rounds", .module = rounds } } });
    const bytes = b.createModule(.{ .root_source_file = files.add("slide-inert-metallib.zig", "pub const bytes: []const u8 = &.{};\n") });
    native.addImport("kimi_k3", @import("metal_targets.zig").kimiModule(b, target, .Debug, m.metal, m.engine, m.lanes));
    native.addImport("kimi_metallib", bytes);
    native.addImport("nemochonk", @import("metal_nemochonk.zig").module(b, target, .Debug, m.metal, m.engine, m.lanes));
    native.addImport("nemochonk_metallib", bytes);
    native.addImport("muse_glimmer", @import("metal_muse_glimmer.zig").module(b, target, .Debug, m.metal, m.engine, m.lanes));
    native.addImport("muse_glimmer_metallib", bytes);
    native.addImport("glm_loop", @import("metal_glm_loop.zig").module(b, target, .Debug, m.metal, m.engine, m.lanes));
    native.addImport("glm_loop_metallib", bytes);
    native.addImport("ling", @import("metal_targets.zig").lingModule(b, target, .Debug, m.metal, m.engine, m.lanes));
    const drama = b.createModule(.{ .root_source_file = b.path("zig/src/families/drama3/drama3_metal.zig"), .target = target, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = m.metal }, .{ .name = "core", .module = core }, .{ .name = "drama3_metallib", .module = bytes } } });
    native.addImport("drama3", drama);
    native.addImport("core", core);
    native.addImport("tokenizer", tokenizer);
    b.step("test-slide-metal-host", "Metal learning admission and registration without shaders or devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{ "slide admission:", "Metal learner:" } })).step);
    b.step("test-dory-metal-refusal-host", "Dory Metal option refusals and single model release, without shaders or devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"dory Metal refusal"} })).step);
    const fixtures = b.createModule(.{ .root_source_file = b.path("zig/nemotron_living_host.zig"), .target = target, .link_libc = true, .imports = &.{.{ .name = "living", .module = m.living }} });
    b.step("test-living-metal-host", "Unchanged Nemotron lesson and pocket shard fixtures without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = fixtures })).step);
}
