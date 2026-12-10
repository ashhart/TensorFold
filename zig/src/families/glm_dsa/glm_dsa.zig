//! GLM-5.3 (model_type glm_moe_dsa) on EXLR8 weights: MLA with a DSA indexer, 256 experts, on the core's kernels.
pub const config = @import("config.zig");
pub const weights = @import("weights.zig");
pub const weights_exl3 = @import("weights_exl3.zig");
pub const precision = @import("precision.zig");
pub const dflash2 = @import("dflash2.zig");
pub const kernels = @import("kernels.zig");
pub const gpu = @import("gpu.zig");
pub const layer = @import("layer.zig");
pub const layer_prompt = @import("layer_prompt.zig");
pub const moe = @import("moe.zig");
pub const model = @import("model.zig");
pub const engine = @import("engine.zig");
pub const follow = @import("follow.zig");
pub const backend = @import("backend.zig");
pub const snap = @import("snap.zig");

test {
    _ = config;
    _ = weights;
    _ = kernels;
    _ = moe;
    _ = precision;
    _ = @import("../../core/pair.zig");
}

pub const residency = @import("residency.zig");
