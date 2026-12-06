//! Mistral-Multimodal-Embed-1B (mistral_contrastive) family exports.
pub const config = @import("config.zig");
pub const weights = @import("weights.zig");
pub const image = @import("image.zig");
pub const video = @import("video.zig");
pub const kernels = @import("kernels.zig");
pub const contracts = @import("contracts.zig");
pub const engine = @import("engine.zig");
pub const Engine = engine.Engine;
const lane = @import("lane.zig");

pub fn Prompt(comptime engine_api: type) type {
    return lane.PromptWithApi(Engine, engine_api);
}

test {
    _ = config;
    _ = image;
    _ = video;
    _ = engine;
    _ = @import("text_forward.zig");
}
