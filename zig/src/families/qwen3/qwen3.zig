//! Qwen3 dense checkpoints on the native HIP engine: config, BF16 weights on the device and the batched prompt pass.

pub const config = @import("config.zig");
pub const names = @import("names.zig");
pub const head = @import("head.zig");
pub const lane = @import("lane.zig");
pub const model = @import("model.zig");
pub const forward = @import("forward.zig");
pub const score = @import("score.zig");
pub const engine = @import("engine.zig");
pub const prompt = @import("prompt.zig");
pub const native = @import("native.zig");
pub const Spec = config.Spec;
pub const Model = model.Model;
pub const Layout = model.Layout;
pub const readRows = model.readRows;
pub const readVector = model.readVector;
pub const readSpec = model.readSpec;
pub const scopedKey = model.scopedKey;
pub const lastRows = forward.lastRows;
pub const layerInputs = forward.layerInputs;
pub const Taps = forward.Taps;

test {
    _ = @import("bias.zig");
    _ = config;
    _ = names;
    _ = head;
    _ = lane;
    _ = model;
    _ = forward;
    _ = score;
    _ = engine;
    _ = prompt;
    _ = native;
}
