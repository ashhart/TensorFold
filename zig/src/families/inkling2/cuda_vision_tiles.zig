//! Inkling 2 Mini CUDA image framing: each token's pixel tile, a prepared picture's padding, prompt markers.
const std = @import("std");
const image = @import("image.zig");
const vc = @import("cuda_vision_contract.zig");

pub const Error = error{ Inkling2VisionTile, Inkling2VisionPixels, Inkling2VisionFrame } || vc.Error;

/// A pixel rectangle [x0, x1) x [y0, y1) of the picture, clipped to its real size; the cell's rest is padding.
pub const Tile = struct {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,

    pub fn area(r: Tile) u64 {
        return @as(u64, r.x1 - r.x0) * (r.y1 - r.y0);
    }
};

/// The grid of a `w` x `h` picture, checked against `g`: a prepared grid that disagrees is refused.
fn agrees(g: vc.Grid, w: u32, h: u32) Error!void {
    if (w == 0 or h == 0) return error.Inkling2VisionGrid;
    const rows = h / image.side + @intFromBool(h % image.side != 0);
    const cols = w / image.side + @intFromBool(w % image.side != 0);
    if (g.rows != rows or g.cols != cols) return error.Inkling2VisionGrid;
}

/// The real pixels under a cell of `side` pixels at grid (r, c).
fn clip(w: u32, h: u32, comptime side: u32, r: u64, c: u64) Error!Tile {
    const x0 = c * side;
    const y0 = r * side;
    if (x0 >= w or y0 >= h) return error.Inkling2VisionTile;
    return .{ .x0 = @intCast(x0), .y0 = @intCast(y0), .x1 = @intCast(@min(x0 + side, w)), .y1 = @intCast(@min(y0 + side, h)) };
}

/// Decoder token `token`'s tile, in the processor's raster order (row-major over the 40-pixel grid).
pub fn tile(g: vc.Grid, w: u32, h: u32, token: u32) Error!Tile {
    try agrees(g, w, h);
    if (token >= @as(u64, g.rows) * g.cols) return error.Inkling2VisionTile;
    return clip(w, h, image.side, token / g.cols, token % g.cols);
}

/// Native patch `i`'s tile in merge order (image.place), or null when the patch lies wholly in the padding.
pub fn patchTile(g: vc.Grid, w: u32, h: u32, i: u64) Error!?Tile {
    try agrees(g, w, h);
    if (i >= @as(u64, g.rows) * g.cols * vc.patches_per_token) return error.Inkling2VisionTile;
    const at = image.place(@intCast(i), g.cols);
    return clip(w, h, image.patch, at[0], at[1]) catch null;
}

/// The normalized value a padded pixel holds: (-1 - 127.5) / 127.5 in f32, as image.patches writes it.
pub const pad_value: f32 = @as(f32, -1.0 - 127.5) / @as(f32, 127.5);

/// True when `x` is (v - 127.5) / 127.5 in f32 for some 8-bit sample v, bit for bit.
pub fn isSample(x: f32) bool {
    if (!std.math.isFinite(x) or x < -1 or x > 1) return false;
    const v = @round(x * 127.5 + 127.5);
    return @as(u32, @bitCast((v - 127.5) / 127.5)) == @as(u32, @bitCast(x));
}

/// A prepared picture of a `w` x `h` source: its grid, its pixel count, samples inside and exact padding outside.
pub fn checkPixels(p: image.Prepared, w: u32, h: u32) Error!void {
    const g: vc.Grid = .{ .rows = p.rows, .cols = p.cols };
    try agrees(g, w, h);
    const tokens = std.math.mul(usize, p.rows, p.cols) catch return error.Inkling2VisionTooLarge;
    const want = std.math.mul(usize, tokens, vc.token_pixels) catch return error.Inkling2VisionTooLarge;
    if (p.pixels.len != want) return error.Inkling2VisionGrid;
    for (0..tokens) |token| {
        const r = try tile(g, w, h, @intCast(token));
        const base = token * vc.token_pixels;
        for (0..image.side) |y| for (0..image.side) |x| {
            const inside = r.x0 + x < r.x1 and r.y0 + y < r.y1;
            for (p.pixels[base + (y * image.side + x) * 3 ..][0..3]) |v| {
                const ok = if (inside) isSample(v) else @as(u32, @bitCast(v)) == @as(u32, @bitCast(pad_value));
                if (!ok) return error.Inkling2VisionPixels;
            }
        };
    }
}

/// The tokens the release's chat template writes around an image: `<|content_image|>` and `<|end_message|>`.
pub const Frame = struct {
    open: u32 = 200005,
    placeholder: u32 = image.image_token,
    close: u32 = 200010,
};

/// Each open holds one placeholder run then a close, no run is bare, and runs match `tokens` in order; the total.
pub fn framed(ids: []const u32, f: Frame, tokens: []const u32) Error!u64 {
    if (f.open == f.placeholder or f.close == f.placeholder or f.open == f.close) return error.Inkling2VisionFrame;
    var i: usize = 0;
    var n: usize = 0;
    var total: u64 = 0;
    while (i < ids.len) : (i += 1) {
        if (ids[i] == f.placeholder) return error.Inkling2VisionFrame;
        if (ids[i] != f.open) continue;
        const at = i + 1;
        var end = at;
        while (end < ids.len and ids[end] == f.placeholder) end += 1;
        if (end == at or end == ids.len or ids[end] != f.close) return error.Inkling2VisionFrame;
        if (n == tokens.len) return error.Inkling2VisionImages;
        if (end - at != tokens[n]) return error.Inkling2VisionPlacement;
        total += tokens[n];
        n += 1;
        i = end;
    }
    if (n != tokens.len) return error.Inkling2VisionImages;
    return total;
}

/// The words for this module's own refusals; the contract's words otherwise.
pub fn problem(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.Inkling2VisionTile => "an Inkling 2 picture tile lies outside its grid or wholly in the padding",
        error.Inkling2VisionPixels => "an Inkling 2 picture's prepared pixels are not its samples padded with -1",
        error.Inkling2VisionFrame => "an Inkling 2 prompt's image placeholders are not framed by its image markers",
        else => vc.problem(err),
    };
}
