//! MOSS-Image in the CUDA server: its picture request limits, plus the shared registry's recognition and refusals.
const std = @import("std");
const api = @import("engine_api");
const registry = @import("core").pipeline_registry;

/// The diffusers class a checkpoint's model_index.json must name; no other checkpoint opens as a picture engine.
pub const class_name = registry.moss_image_class;
/// A side, the pixels, the steps and the prompt's tokens a request may ask for: the route's own limits, unchanged.
pub const max_side: u16 = 1536;
pub const max_pixels: u32 = 1_572_864;
pub const max_steps: u32 = 200;
/// The prompt encoder's 4,096 rows less the chat template's own tokens around a prompt, as the pipeline cuts it.
pub const max_prompt_tokens: u32 = 4096 - 32;

/// The limits the host publishes in its `Info.image`.
pub fn limits() api.ImageInfo {
    return .{
        .max_side = max_side,
        .max_pixels = max_pixels,
        .max_steps = max_steps,
        .max_prompt_tokens = max_prompt_tokens,
    };
}

/// Whether `dir` holds this checkpoint: its model_index.json names the publisher's pipeline class.
pub fn recognize(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    return registry.recognizeMoss(gpa, io, dir);
}

/// Every text-engine option a MOSS-Image host refuses by name, or null when `o` only asks for a picture engine.
pub fn refusal(o: api.Open) ?[]const u8 {
    return registry.mossImageRefusal(o);
}
