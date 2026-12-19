//! Source assembly shares one module owner with the engine's family and core files.
pub const metal_runtime_sources = @import("runtime_sources/root.zig");
const engine = @import("src/tensorfold.zig");
pub const replay_glue = @import("src/families/flashnext/replay_glue_source.zig").text;
pub const gpu_profile = engine.gpu_profile;
pub const sys = @import("sys");
pub const rope_freq = engine.rope_freq;
pub const weight_only = engine.weight_only;
pub const bf16_round = engine.bf16_round;
pub const tokenizer = engine.tokenizer;
pub const exl3_format = engine.exl3_format;
pub const exl3_load = engine.exl3_load;
pub const exl3_projection = engine.exl3_projection;
pub const exl3_projection_row_ref = engine.exl3_projection_row_ref;
pub const exl3_projection_decode = engine.exl3_projection_decode;

test {
    _ = @import("runtime_sources/modes_test.zig");
    _ = @import("runtime_sources/registry_test.zig");
    _ = @import("runtime_sources/coverage_test.zig");
    if (@import("builtin").target.os.tag != .macos) _ = @import("runtime_sources/objc_stubs.zig");
}
