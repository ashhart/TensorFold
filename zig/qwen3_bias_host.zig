//! Qwen3 Metal bias admission remains testable without the Metal runtime or shaders.
test {
    _ = @import("src/families/qwen3/metal/config.zig");
    _ = @import("src/families/llama/state.zig");
}
