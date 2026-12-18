//! ACE-Music-V1-Flash Metal family root: release contract, prompt/flow/iSTFT, and native Metal engines.
pub const release = @import("release.zig");
pub const prompt = @import("prompt.zig");
pub const sampling = @import("sampling.zig");
pub const flow = @import("flow.zig");
pub const istft = @import("istft.zig");
pub const request = @import("request.zig");
pub const gpu = @import("metal/gpu.zig");
pub const kernels = @import("metal/kernels.zig");
pub const qwen_layer = @import("metal/qwen_layer.zig");
pub const lm = @import("metal/lm.zig");
pub const dspark = @import("metal/dspark.zig");
pub const dit = @import("metal/dit.zig");
pub const decoder = @import("metal/decoder.zig");
pub const pipeline = @import("metal/pipeline.zig");

test {
    _ = release;
    _ = prompt;
    _ = sampling;
    _ = flow;
    _ = istft;
}
