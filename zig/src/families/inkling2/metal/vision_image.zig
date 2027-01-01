//! Inkling 2's image processor for the Metal tower: merge-block patches, resized only to fit the token budget.
const std = @import("std");
const core = @import("core");
const base = @import("../image.zig");

const picture = core.picture;
const identity = picture.identity;

/// The tower's native patch side, the merge side, and so the pixels one image token covers (40 x 40).
pub const patch = base.patch;
pub const merge = base.merge;
pub const cell = base.side;
/// The learned position table's side.
pub const grid = base.grid;
/// One patch's values: rows, columns, channels (HWC), the order the patch projection's weight reads.
pub const patch_width = base.patch_width;
/// One token's values: its 4 patches in merge-block order (row, column), each `patch_width`.
pub const token_width = merge * merge * patch_width;
/// Image tokens an image of this pixel size takes: its 40-pixel cells.
pub const tokensOf = base.tokensFor;

/// The processor's rescale factor and mean / std (all channels), applied as two roundings like the reference.
const rescale: f32 = 0.00392156862745098;
const mean: f32 = 0.5;
const std_dev: f32 = 0.5;
const pad_value: f32 = -1.0;

/// An image as tower input: `tokens` = gh * gw rows of the language model's, `pixels` = tokens * token_width f32.
pub const Prepared = struct {
    pixels: []f32,
    gh: u32,
    gw: u32,
    tokens: u32,
    hash: u64,
};

pub const Error = picture.Error || error{NoImageBudget};

/// The words for a refusal the server cannot word itself.
pub fn problem(err: anyerror) ?[]const u8 {
    if (err == error.NoImageBudget) return "the request has no image token budget left";
    return picture.decoderProblem(err);
}

fn cells(n: usize) usize {
    if (n == 0) return 0;
    return (n - 1) / cell + 1;
}

/// The patches of `rgb` (w x h, three bytes a pixel) padded to whole cells, in token raster and merge-block order.
pub fn patchify(gpa: std.mem.Allocator, rgb: []const u8, w: usize, h: usize) ![]f32 {
    const rows = cells(h);
    const cols = cells(w);
    const out = try gpa.alloc(f32, rows * cols * token_width);
    errdefer gpa.free(out);
    for (0..rows) |tr| for (0..cols) |tc| {
        const token = out[(tr * cols + tc) * token_width ..][0..token_width];
        for (0..merge * merge) |q| {
            const y0 = tr * cell + (q / merge) * patch;
            const x0 = tc * cell + (q % merge) * patch;
            const dst = token[q * patch_width ..][0..patch_width];
            for (0..patch) |py| for (0..patch) |px| for (0..3) |c| {
                const y = y0 + py;
                const x = x0 + px;
                const v: f32 = if (y < h and x < w) @floatFromInt(rgb[(y * w + x) * 3 + c]) else pad_value;
                dst[(py * patch + px) * 3 + c] = (v * rescale - mean) / std_dev;
            };
        }
    };
    return out;
}

/// The largest size within `budget` tokens that keeps the aspect: only an over-budget image is resized.
fn fit(w: usize, h: usize, budget: usize) [2]usize {
    if (w == 0 or h == 0 or budget == 0) return .{ 0, 0 };
    if ((std.math.mul(usize, cells(w), cells(h)) catch std.math.maxInt(usize)) <= budget) return .{ w, h };
    const wf: f64 = @floatFromInt(w);
    const hf: f64 = @floatFromInt(h);
    const budget_px = @as(f64, @floatFromInt(budget)) * @as(f64, @floatFromInt(cell * cell));
    const scale = @sqrt(budget_px / (wf * hf));
    const sw = @floor(wf * scale);
    const sh = @floor(hf * scale);
    const cap_f: f64 = @floatFromInt(std.math.maxInt(usize));
    var nw: usize = if (!std.math.isFinite(sw) or sw <= 1.0) 1 else if (sw >= cap_f) w else @min(w, @as(usize, @intFromFloat(sw)));
    var nh: usize = if (!std.math.isFinite(sh) or sh <= 1.0) 1 else if (sh >= cap_f) h else @min(h, @as(usize, @intFromFloat(sh)));
    while ((std.math.mul(usize, cells(nw), cells(nh)) catch std.math.maxInt(usize)) > budget) {
        if (nw >= nh and nw > 1) nw -= 1 else if (nh > 1) nh -= 1 else break;
    }
    return .{ nw, nh };
}

/// Oriented RGB to tower input within `max_tokens`; the hash covers `bytes_hash` and the grid.
pub fn fromRgb(gpa: std.mem.Allocator, rgb: picture.Rgb, bytes_hash: u64, max_tokens: u32) !Prepared {
    if (max_tokens == 0) return error.NoImageBudget;
    if (rgb.width == 0 or rgb.height == 0) return error.Invalid;
    const size = fit(rgb.width, rgb.height, max_tokens);
    var resized: ?[]u8 = null;
    defer if (resized) |r| gpa.free(r);
    var pixels = rgb.pixels;
    if (size[0] != rgb.width or size[1] != rgb.height) {
        resized = try picture.resample.resize(gpa, .torch, .of(rgb.pixels, rgb.width, rgb.height), size[0], size[1]);
        pixels = resized.?;
    }
    const gh: u32 = @intCast(cells(size[1]));
    const gw: u32 = @intCast(cells(size[0]));
    const out = try patchify(gpa, pixels, size[0], size[1]);
    return .{ .pixels = out, .gh = gh, .gw = gw, .tokens = gh * gw, .hash = identity.withGrid(bytes_hash, .{ gh, gw }) };
}

/// Image bytes (PNG, JPEG, WebP) to tower input on the HTTP thread, at most `max_tokens` tokens.
pub fn prepare(io: std.Io, gpa: std.mem.Allocator, bytes: []const u8, max_tokens: u32) !Prepared {
    if (max_tokens == 0) return error.NoImageBudget;
    var rgb = try base.decode(io, gpa, bytes, picture.effectiveLimits());
    defer rgb.deinit(gpa);
    return fromRgb(gpa, rgb, identity.ofBytes(0x1c2d, bytes), max_tokens);
}

test "vision_image cells and fit avoid overflow on zero and extreme dimensions" {
    try std.testing.expectEqual(@as(usize, 0), cells(0));
    try std.testing.expectEqual(@as(usize, (std.math.maxInt(usize) - 1) / cell + 1), cells(std.math.maxInt(usize)));
    try std.testing.expectEqual([2]usize{ 0, 0 }, fit(0, 100, 16));
    try std.testing.expectEqual([2]usize{ 0, 0 }, fit(100, 0, 16));
    const shrunk = fit(1 << 40, 1 << 40, 16);
    try std.testing.expect(shrunk[0] >= 1 and shrunk[1] >= 1);
    try std.testing.expect(cells(shrunk[0]) * cells(shrunk[1]) <= 16);
}
