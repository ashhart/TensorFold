//! TF_QWEN35_GPU_ACCEPT: the drafted verify's acceptance stays on the host unless this is exactly 1.
const environment = @import("sys").environment;

pub const name = "TF_QWEN35_GPU_ACCEPT";

/// Unset, blank or 0: off. 1: the engine makes the GPU tree round. Any other text is refused by name.
pub fn parse(raw: ?[]const u8) !bool {
    return environment.value(bool, name, raw, false);
}

pub fn enabled() !bool {
    return environment.read(bool, name, false);
}
