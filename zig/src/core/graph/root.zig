//! TensorFold Pillar 1: Declarative Block-Graph IR, static scratch zone planner, and FP64 oracle.
pub const ir = @import("ir.zig");
pub const zones = @import("zones.zig");
pub const interp = @import("interp.zig");
pub const recipes = @import("recipes.zig");

test {
    _ = ir;
    _ = zones;
    _ = interp;
    _ = recipes;
    _ = @import("ir_digest_test.zig");
    _ = @import("interp_attn_test.zig");
}
