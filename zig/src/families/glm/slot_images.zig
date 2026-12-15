//! A stream's images through the tower into the engine's image rows, injected over placeholders by its prompt chunks.
const std = @import("std");
const mtl = @import("metal");
const vision_mod = @import("vision.zig");
const Slots = @import("slots.zig").Slots;
const Image = @import("lanes").stream.Image;
const shape = @import("slot_images_shape.zig");

/// Slot `i`'s images into the engine's image rows, one image a command buffer: the tower's host scratch is shared.
pub fn encode(sl: *Slots, i: u32, imgs: []const Image) !void {
    const e = sl.e;
    const v = e.vision orelse return error.NoVision;
    if (imgs.len > e.vision_limits.max_images) return error.TooManyImages;
    if (i >= sl.slots.len or !sl.slots[i].used) return error.SlotOutOfStep;
    try shape.validate(imgs, sl.slots[i].prompt_len, e.vision_limits.image_tokens, e.vision_limits.max_images, v.max_patches, vision_mod);
    v.spans.clearRetainingCapacity();
    try sl.flush();
    try e.sync();
    var row: u32 = 0;
    for (imgs) |img| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const b = e.begin();
        try v.encode(b.enc, img.pixels, img.gh, img.gw, e.vision_rows.at(@as(usize, row) * e.c.hidden * 2), null);
        try e.finish(b.cb, b.enc);
        try v.spans.append(v.gpa, .{ .at = img.at, .n = img.tokens, .row = row });
        row += img.tokens;
    }
    v.inject = .{ .slot = i, .v = .{ .rows = e.vision_rows, .spans = v.spans.items } };
}

/// The stream's prompt pass is over: the chunks after it inject nothing.
pub fn end(sl: *Slots) void {
    if (sl.e.vision) |v| v.inject = null;
}
