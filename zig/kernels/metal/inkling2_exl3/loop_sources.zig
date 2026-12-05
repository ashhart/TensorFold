//! Inkling 2 Mini's cross-pass message and rank-64 gate shaders.
pub const loop = @embedFile("loop.metal") ++ "\n" ++ @embedFile("loop_prefill_w7.metal") ++ "\n" ++ @embedFile("loop_prefill_fuse.metal");
pub const loop_vec4 = @embedFile("loop_vec4.metal");
