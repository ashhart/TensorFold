//! Gemma 4 dense on Metal: config admission and the decode glue around the core lane projections.
pub const config = @import("config.zig");
pub const kernels = @import("kernels.zig");
pub const weights = @import("weights.zig");
pub const weight_loader = @import("weight_loader.zig");
pub const state = @import("state.zig");
pub const forward = @import("forward.zig");
pub const prompt = @import("prompt.zig");
pub const Model = @import("model.zig").Model;
pub const backend = @import("backend.zig");
pub const dflash = @import("dflash.zig");
pub const dflash_weights = @import("dflash_weights.zig");
pub const assistant = @import("assistant.zig");
pub const assistant_weights = @import("assistant_weights.zig");
pub const image = @import("image.zig");
pub const image_steps = image.For(@import("../../core/picture/picture.zig"));
pub const vision = @import("vision.zig");
pub const vision_unified = @import("vision_unified.zig");
pub const residency = @import("residency.zig");
pub const snapshot = @import("snapshot.zig");

test {
    _ = backend;
    _ = @import("model.zig");
    _ = assistant;
    _ = assistant_weights;
    _ = config;
    _ = @import("config_test.zig").Tests(config);
    _ = dflash_weights;
    _ = image;
    _ = snapshot;
    _ = state;
    _ = forward;
    _ = vision;
    _ = weights;
    _ = weight_loader;
}

pub const affine_mm = @import("affine_mm.zig");

pub const contracts = @import("contracts.zig");
pub const fused_lane = @import("fused_lane.zig");

pub const exlr8_cases = @import("exlr8_contract_cases.zig");
