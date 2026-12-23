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

pub fn Sources(comptime gb10: bool) type {
    return struct {
        const mma = if (gb10) @embedFile("clef_gb10_mma.metal") else @embedFile("clef_mma.metal");
        const dot = if (gb10) @embedFile("clef_gb10_projection.metal") else @embedFile("clef_dot.metal");
        const projs = mma ++ step ++ dot ++ projection;
        pub const text = exp ++ "\n" ++ rsqrt ++ "\n" ++ projs ++ @embedFile("clef.metal");
        pub const gdn = mma ++ "\n" ++ exp ++ "\n" ++ rsqrt ++ "\n" ++ @embedFile("clef_gdn.metal");
        pub const attention = mma ++ "\n" ++ rsqrt ++ "\n" ++ exp ++ "\n" ++ rope ++ @embedFile("clef_attention.metal");
        pub const vision = exp ++ "\n" ++ rsqrt ++ "\n" ++ projs ++ rope ++ @embedFile("clef_vision.metal");
    };
}

pub fn select(comptime name: []const u8, gb10: bool) []const u8 {
    return if (gb10) @field(Sources(true), name) else @field(Sources(false), name);
}

pub const text = Sources(false).text;
pub const attention = Sources(false).attention;
pub const gdn = Sources(false).gdn;
pub const vision = Sources(false).vision;
