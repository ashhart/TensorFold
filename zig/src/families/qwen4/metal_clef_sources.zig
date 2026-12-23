//! Compile the same sources and math options for execution and kernel checks.
const exp = @import("core").joint_schema.exp.metal;
const rsqrt = @embedFile("clef_rsqrt.metal");
const step = @embedFile("clef_step.metal");
const projection = @embedFile("clef_projection.metal");
const rope = @embedFile("clef_rope.metal");

pub fn options(comptime M: type) M.CompileOptions {
    var opts = M.CompileOptions.mlx();
    opts.math_functions = .precise;
    return opts;
}

const mma = @embedFile("clef_mma.metal");
const dot = @embedFile("clef_dot.metal");
const projs = mma ++ step ++ dot ++ projection;
pub const text = exp ++ "\n" ++ rsqrt ++ "\n" ++ projs ++ @embedFile("clef.metal");
pub const gdn = mma ++ "\n" ++ exp ++ "\n" ++ rsqrt ++ "\n" ++ @embedFile("clef_gdn.metal");
pub const attention = mma ++ "\n" ++ rsqrt ++ "\n" ++ exp ++ "\n" ++ rope ++ @embedFile("clef_attention.metal");
pub const vision = exp ++ "\n" ++ rsqrt ++ "\n" ++ projs ++ rope ++ @embedFile("clef_vision.metal");
