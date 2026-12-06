//! Analyze the Inkling 2 Mini opener inside the Metal engine, where `core` is the engine module, without shaders.
export fn compileInkling2MetalEngine() usize {
    return @intFromPtr(&@import("tensorfold").inkling2_native.open);
}
