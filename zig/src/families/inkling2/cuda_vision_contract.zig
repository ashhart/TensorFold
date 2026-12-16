//! Inkling 2 Mini's CUDA image contract: what a CUDA vision open would admit, decided before any file or device opens.
const std = @import("std");
const config = @import("config.zig");
const image = @import("image.zig");

/// The tower shapes the CUDA kernels are built for (vision.zig); any other vision_config is refused by name.
pub const tower = struct {
    pub const width: u32 = 1024;
    pub const heads: u32 = 16;
    pub const depth: u32 = 23;
    pub const mlp_ratio: u32 = 4;
};

/// Native patches a decoder token merges (2 x 2), and one token's fp32 pixels (40 x 40 x 3).
pub const patches_per_token: u32 = image.merge * image.merge;
pub const token_pixels: u32 = image.side * image.side * 3;
/// The most image tokens an open may budget: their patch rows stay launchable as i32 grid rows.
pub const max_image_tokens: u32 = std.math.maxInt(i32) / patches_per_token;

pub const Error = error{
    Inkling2VisionTextOnly,
    Inkling2VisionLayout,
    Inkling2VisionTokens,
    Inkling2VisionImages,
    Inkling2VisionTooLarge,
    Inkling2VisionGrid,
    Inkling2VisionPlacement,
};

/// What the server asks for: the image tokens one stream may hold and the pictures one request may carry.
pub const Request = struct { image_tokens: u32, max_images: u32 };

/// An admitted request: the budget, and the sizes a CUDA tower and its rows would take for it.
pub const Plan = struct {
    image_tokens: u32,
    max_images: u32,
    text_hidden: u32,
    patch_rows: u32, // the tower's rows for a full budget: four native patches a token
    pixel_bytes: u64, // the prepared fp32 pixels for a full budget
    row_bytes: u64, // the BF16 rows the decoder splices for a full budget, [tokens][text_hidden]
};

/// Null when no images are asked for; refusals run: no tower, not the CUDA tower, token budget, pictures, sizes.
pub fn admit(c: *const config.Config, request: ?Request) Error!?Plan {
    const r = request orelse return null;
    if (!c.has_vision) return error.Inkling2VisionTextOnly;
    try layout(c.vision, c.text.hidden);
    if (r.image_tokens == 0) return error.Inkling2VisionTokens;
    if (r.image_tokens > max_image_tokens) return error.Inkling2VisionTooLarge;
    if (r.max_images == 0 or r.max_images > r.image_tokens) return error.Inkling2VisionImages;
    const tokens: u64 = r.image_tokens;
    const pixels = std.math.mul(u64, tokens, token_pixels) catch return error.Inkling2VisionTooLarge;
    const rows = std.math.mul(u64, tokens, @as(u64, c.text.hidden) * 2) catch return error.Inkling2VisionTooLarge;
    return .{
        .image_tokens = r.image_tokens,
        .max_images = r.max_images,
        .text_hidden = c.text.hidden,
        .patch_rows = r.image_tokens * patches_per_token,
        .pixel_bytes = std.math.mul(u64, pixels, 4) catch return error.Inkling2VisionTooLarge,
        .row_bytes = rows,
    };
}

/// config.json's vision_config against the CUDA tower: width, heads, depth, MLP, patch, merge and position grid.
pub fn layout(v: config.Vision, text_hidden: u32) Error!void {
    if (v.hidden != tower.width or v.heads != tower.heads or v.layers != tower.depth) return error.Inkling2VisionLayout;
    if (v.mlp_ratio != tower.mlp_ratio or v.patch != image.patch or v.merge != image.merge) return error.Inkling2VisionLayout;
    if (v.grid != image.grid or v.proj_hidden == 0 or v.text_hidden != text_hidden) return error.Inkling2VisionLayout;
}

/// A picture's token grid: one token per 40-pixel cell of its padded size, as image.tokensFor counts.
pub const Grid = struct {
    rows: u32,
    cols: u32,

    pub fn tokens(g: Grid) u32 {
        return g.rows * g.cols; // gridFor admits only grids whose product fits the plan
    }
};

/// The grid of a `w` x `h` picture, refused when empty or past the plan's budget, with no step that can overflow.
pub fn gridFor(plan: Plan, w: usize, h: usize) Error!Grid {
    if (w == 0 or h == 0) return error.Inkling2VisionGrid;
    const rows = h / image.side + @intFromBool(h % image.side != 0);
    const cols = w / image.side + @intFromBool(w % image.side != 0);
    const tokens = std.math.mul(usize, rows, cols) catch return error.Inkling2VisionTooLarge;
    if (tokens > plan.image_tokens) return error.Inkling2VisionTooLarge;
    return .{ .rows = @intCast(rows), .cols = @intCast(cols) };
}

/// A prepared picture as the lanes carry it: a non-empty grid whose product is its tokens, and pixels filling them.
pub fn picture(plan: Plan, gh: u32, gw: u32, tokens: u32, pixels: usize) Error!void {
    if (gh == 0 or gw == 0) return error.Inkling2VisionGrid;
    if (@as(u64, gh) * gw != tokens) return error.Inkling2VisionGrid;
    if (tokens > plan.image_tokens) return error.Inkling2VisionTooLarge;
    const want = std.math.mul(usize, tokens, token_pixels) catch return error.Inkling2VisionTooLarge;
    if (pixels != want) return error.Inkling2VisionGrid;
}

/// One picture's placeholder rows in a prompt.
pub const Span = struct { at: u64, tokens: u32 };

/// A prompt's pictures: at most max_images, each inside the prompt, in order without overlap, within the budget.
pub fn placement(plan: Plan, spans: []const Span, prompt_len: u64) Error!u64 {
    if (spans.len > plan.max_images) return error.Inkling2VisionImages;
    var end: u64 = 0;
    var total: u64 = 0;
    for (spans) |s| {
        if (s.tokens == 0 or s.at < end or s.at > prompt_len or s.tokens > prompt_len - s.at) return error.Inkling2VisionPlacement;
        end = s.at + s.tokens;
        total += s.tokens;
        if (total > plan.image_tokens) return error.Inkling2VisionTooLarge;
    }
    return total;
}

/// The words for a refusal the server cannot word itself.
pub fn problem(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.Inkling2VisionTextOnly => "this Inkling 2 checkpoint has no image tower: images are refused",
        error.Inkling2VisionLayout => "Inkling 2's vision_config is not the tower the CUDA kernels run",
        error.Inkling2VisionTokens => "an Inkling 2 CUDA image budget needs at least one image token",
        error.Inkling2VisionImages => "an Inkling 2 CUDA image request needs 1 to image_tokens pictures",
        error.Inkling2VisionTooLarge => "the images do not fit the Inkling 2 CUDA image token budget",
        error.Inkling2VisionGrid => "an Inkling 2 picture's grid, tokens and pixels disagree",
        error.Inkling2VisionPlacement => "an Inkling 2 picture's rows fall outside the prompt or overlap another's",
        else => null,
    };
}
