//! Compiles weight_names.zig's map and transformer.zig's schedules over each backend's bindings.
const moss = @import("moss_image");

comptime {
    const M = moss.Model;
    _ = &M.load;
    _ = &M.prompt;
    _ = &M.forward;
    _ = &M.steps;
    _ = &moss.weights.load;
}
