//! An image's bytes to Step-5's tower inputs as vLLM dd944845777b's Step3-VL processor makes them: crops, overview.
const std = @import("std");
const picture = @import("../../core/picture/picture.zig");
const resample = picture.resample;

pub const Error = picture.Error || error{TooManyTokens};
/// The words for a decoder the server lacks (libjpeg-turbo for JPEG).
pub const decoderProblem = picture.decoderProblem;

/// The processor's constants: sides, tokens a piece, the CLIP mean and std, the longest side kept, and token ids.
pub const overview = 728;
pub const crop = 504;
pub const patch = 14;
pub const patch_width = 3 * patch * patch; // a patch's values: channel, row, column (conv1's weight order)
pub const overview_tokens = 169; // 52 x 52 patches, twice downsampled by 2
pub const crop_tokens = 81; // 36 x 36
const max_side = 3024;
const mean = [3]f32{ 0.48145466, 0.4578275, 0.40821073 };
const std_dev = [3]f32{ 0.26862954, 0.26130258, 0.27577711 };
/// One tower input (engine_api.Piece's fields): patches, grid, rows, and the tokens around its rows.
pub const Piece = struct { pixels: []f32, gh: u32, gw: u32, tokens: u32, before: []const u32 = &.{}, after: []const u32 = &.{} };
/// An image as tower inputs (engine_api.PreparedImage's fields): its rows in all, a content hash, its pieces.
pub const Prepared = struct { tokens: u32, hash: u64, pieces: []const Piece };
pub const Ids = struct { im_start: u32 = 128000, im_patch: u32 = 128001, im_end: u32 = 128002, patch_start: u32 = 128003, patch_newline: u32 = 128004, patch_end: u32 = 128005 };

/// The crops' window (ImagePatcher.determine_window_size): 0 for none.
pub fn window(long: u32, short: u32) u32 {
    const r = @as(f64, @floatFromInt(long)) / @as(f64, @floatFromInt(short));
    if (long < 728) return if (r > 1.5) short else 0;
    return if (r > 4) @min(short, crop) else crop;
}

/// get_image_size_for_crop: each side to a whole number of windows when it passes one by more than 0.2 of a window.
pub fn cropSize(side: u32, win: u32) u32 {
    const ratio = @as(f64, @floatFromInt(side)) / @as(f64, @floatFromInt(win));
    if (ratio < 1) return side;
    const whole: u32 = side / win;
    const n = if (ratio - @as(f64, @floatFromInt(whole)) > 0.2) whole + 1 else whole;
    return win * n;
}

/// slide_window's window count along one side.
fn startCount(side: u32, win: u32) u32 {
    return if (side <= win) 1 else @intFromFloat(@ceil(@as(f64, @floatFromInt(side - win)) / @as(f64, @floatFromInt(win)) + 1));
}

/// slide_window's starts along one side (windows a step apart, the last moved back inside).
fn starts(gpa: std.mem.Allocator, side: u32, win: u32) Error![]u32 {
    const n = startCount(side, win);
    const out = try gpa.alloc(u32, n);
    for (out, 0..) |*s, i| s.* = @intCast(i * win);
    if (n > 1 and out[n - 1] + win > side) out[n - 1] = side - win;
    return out;
}

/// What `prepare` makes of a decoded image's size: padding, the scaled sides, the crop window and grid, and tokens.
pub const Plan = struct { pad: bool, w: u32, h: u32, win: u32, cw: u32 = 0, ch: u32 = 0, crops: u64 = 0, tokens: u64 };

/// The plan from the size alone, so the token budget is checked before any padding, resizing or crop is allocated.
pub fn plan(width: u32, height: u32) Plan {
    var w = width;
    var h = height;
    const ratio = @as(f64, @floatFromInt(w)) / @as(f64, @floatFromInt(h));
    const pad = @min(w, h) < 32 and (ratio > 4 or ratio < 0.25);
    if (pad) {
        w = @max(w, h);
        h = w;
    }
    if (@max(w, h) > max_side) { // int(side * scale), as Python truncates
        const s = @as(f64, max_side) / @as(f64, @floatFromInt(@max(w, h)));
        w = @intFromFloat(@as(f64, @floatFromInt(w)) * s);
        h = @intFromFloat(@as(f64, @floatFromInt(h)) * s);
    }
    var p: Plan = .{ .pad = pad, .w = w, .h = h, .win = window(@max(w, h), @min(w, h)), .tokens = overview_tokens };
    if (p.win > 0) {
        p.cw = cropSize(w, p.win);
        p.ch = cropSize(h, p.win);
        p.crops = @as(u64, startCount(p.cw, p.win)) * startCount(p.ch, p.win);
        p.tokens += p.crops * crop_tokens;
    }
    return p;
}

/// The image's bytes to its pieces (crops in row order, then the overview) with the tokens around each.
pub fn prepare(io: std.Io, gpa: std.mem.Allocator, bytes: []const u8, ids: Ids, max_tokens: u32) Error!Prepared {
    var src = try picture.decode(io, gpa, bytes);
    defer src.deinit(gpa);
    var w: u32 = @intCast(src.width);
    var h: u32 = @intCast(src.height);
    const want = plan(w, h);
    if (want.tokens > max_tokens) return error.TooManyTokens;
    var base = src;
    var padded: ?picture.Rgb = null;
    defer if (padded) |*p| p.deinit(gpa);
    if (want.pad) { // square_pad: black, the image at the top left
        const side = @max(w, h);
        const px = try gpa.alloc(u8, @as(usize, side) * side * 3);
        @memset(px, 0);
        for (0..h) |y| @memcpy(px[y * side * 3 ..][0 .. w * 3], src.pixels[y * w * 3 ..][0 .. w * 3]);
        padded = .{ .width = side, .height = side, .pixels = px };
        base = padded.?;
        w = side;
        h = side;
    }
    w = want.w;
    h = want.h;
    var scaled = try bilinear(gpa, base, w, h);
    defer scaled.deinit(gpa);
    var pieces: std.ArrayList(Piece) = .empty;
    const win = want.win;
    if (win > 0) {
        const cw = want.cw;
        const ch = want.ch;
        var grid = if (cw != w or ch != h) try bilinear(gpa, scaled, cw, ch) else scaled;
        defer if (cw != w or ch != h) grid.deinit(gpa);
        const xs = try starts(gpa, cw, win);
        defer gpa.free(xs);
        const ys = try starts(gpa, ch, win);
        defer gpa.free(ys);
        for (ys, 0..) |y0, r| for (xs, 0..) |x0, c| {
            var cut = try cropRgb(gpa, grid, x0, y0, win);
            defer cut.deinit(gpa);
            const last_of_row = c + 1 == xs.len and r + 1 < ys.len;
            try pieces.append(gpa, .{
                .pixels = try patches(gpa, cut, crop),
                .gh = crop / patch,
                .gw = crop / patch,
                .tokens = crop_tokens,
                .before = try gpa.dupe(u32, &.{ids.patch_start}),
                .after = try gpa.dupe(u32, if (last_of_row) &.{ ids.patch_end, ids.patch_newline } else &.{ids.patch_end}),
            });
        };
    }
    try pieces.append(gpa, .{
        .pixels = try patches(gpa, scaled, overview),
        .gh = overview / patch,
        .gw = overview / patch,
        .tokens = overview_tokens,
        .before = try gpa.dupe(u32, &.{ids.im_start}),
        .after = try gpa.dupe(u32, &.{ids.im_end}),
    });
    var tokens: u32 = 0;
    for (pieces.items) |p| tokens += p.tokens;
    std.debug.assert(tokens == want.tokens);
    const id = picture.identity.withGrid(picture.identity.ofBytes(0x5735, bytes), .{ tokens, @intCast(pieces.items.len) });
    return .{ .tokens = tokens, .hash = id, .pieces = pieces.items };
}

/// Image.resize((w, h), BILINEAR).
fn bilinear(gpa: std.mem.Allocator, src: picture.Rgb, w: u32, h: u32) Error!picture.Rgb {
    const px = try resample.resizeWith(gpa, .pillow, .bilinear, .of(src.pixels, src.width, src.height), w, h);
    return .{ .width = w, .height = h, .pixels = px };
}

/// PIL's crop: a side x side window at (x0, y0), black past the image.
fn cropRgb(gpa: std.mem.Allocator, src: picture.Rgb, x0: u32, y0: u32, side: u32) Error!picture.Rgb {
    const px = try gpa.alloc(u8, @as(usize, side) * side * 3);
    @memset(px, 0);
    for (0..side) |y| {
        if (y0 + y >= src.height) break;
        const n = @min(side, src.width -| x0);
        @memcpy(px[y * side * 3 ..][0 .. n * 3], src.pixels[((y0 + y) * src.width + x0) * 3 ..][0 .. n * 3]);
    }
    return .{ .width = side, .height = side, .pixels = px };
}

/// ToTensor, Normalize(mean, std), then Resize((side, side), bilinear, antialias) on the floats, as patches.
fn patches(gpa: std.mem.Allocator, src: picture.Rgb, side: u32) Error![]f32 {
    const n = src.width * src.height;
    const plane = try gpa.alloc(f32, n * 3);
    defer gpa.free(plane);
    const lut = picture.normalize.table(.unfused, 1.0 / 255.0, mean, std_dev); // x / 255 in f32: unfused's bits
    for (0..n) |i| for (0..3) |c| {
        plane[c * n + i] = lut[c][src.pixels[i * 3 + c]];
    };
    const out = try resizeFloat(gpa, plane, @intCast(src.width), @intCast(src.height), side);
    defer gpa.free(out);
    const g = side / patch;
    const p = try gpa.alloc(f32, @as(usize, g) * g * patch_width);
    for (0..g) |py| for (0..g) |px_| for (0..3) |c| for (0..patch) |y| for (0..patch) |x| {
        p[((py * g + px_) * 3 + c) * patch * patch + y * patch + x] = out[(c * side + py * patch + y) * side + px_ * patch + x];
    };
    return p;
}

/// torch's antialiased bilinear resize of 3 float planes to side x side: PIL's weights, unrounded, width then height.
fn resizeFloat(gpa: std.mem.Allocator, plane: []const f32, w: u32, h: u32, side: u32) Error![]f32 {
    var fw = try resample.Weights.init(gpa, .bilinear, w, side);
    defer fw.deinit(gpa);
    var fh = try resample.Weights.init(gpa, .bilinear, h, side);
    defer fh.deinit(gpa);
    const mid = try gpa.alloc(f32, @as(usize, side) * h * 3);
    defer gpa.free(mid);
    for (0..3) |c| for (0..h) |y| for (0..side) |xx| {
        var s: f64 = 0;
        const x0, const k = fw.at(xx);
        for (k, 0..) |wt, j| s += wt * plane[(c * h + y) * w + x0 + j];
        mid[(c * h + y) * side + xx] = @floatCast(s);
    };
    const out = try gpa.alloc(f32, @as(usize, side) * side * 3);
    for (0..3) |c| for (0..side) |yy| for (0..side) |x| {
        var s: f64 = 0;
        const y0, const k = fh.at(yy);
        for (k, 0..) |wt, j| s += wt * mid[(c * h + y0 + j) * side + x];
        out[(c * side + yy) * side + x] = @floatCast(s);
    };
    return out;
}

test "the patcher's windows and crop sizes" {
    try std.testing.expectEqual(@as(u32, 0), window(700, 600));
    try std.testing.expectEqual(@as(u32, 300), window(700, 300));
    try std.testing.expectEqual(@as(u32, 504), window(1600, 900));
    try std.testing.expectEqual(@as(u32, 200), window(3000, 200));
    try std.testing.expectEqual(@as(u32, 1512), cropSize(1600, 504)); // 3.17 windows: 3
    try std.testing.expectEqual(@as(u32, 1008), cropSize(900, 504)); // 1.79: 2
    try std.testing.expectEqual(@as(u32, 400), cropSize(400, 504));
}

test "step5 host: an image's token budget is refused from its size, before any crop is allocated" {
    const a = std.testing.allocator;
    const wide = plan(8192, 32);
    try std.testing.expect(!wide.pad and wide.win == 11 and wide.crops > 250 and wide.tokens > 20000);
    const png = try picture.test_png.solid(a, 8192, 32);
    defer a.free(png);
    var counting = std.testing.FailingAllocator.init(a, .{});
    try std.testing.expectError(error.TooManyTokens, prepare(std.testing.io, counting.allocator(), png, .{}, 16384));
    // the decoded 8192 x 32 RGB image and the decoder's scratch; the crops alone would take about 0.8 GiB
    try std.testing.expect(counting.allocated_bytes < 8 << 20);
}

test "step5 host: the size plan counts the tokens prepare makes" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const sizes = [_][2]u32{ .{ 600, 500 }, .{ 700, 300 }, .{ 1600, 900 }, .{ 20, 200 }, .{ 900, 150 } };
    for (sizes) |s| {
        const got = try prepare(std.testing.io, a, try picture.test_png.solid(a, s[0], s[1]), .{}, std.math.maxInt(u32));
        try std.testing.expectEqual(plan(s[0], s[1]).tokens, got.tokens);
    }
    try std.testing.expectEqual(@as(u64, overview_tokens + 6 * crop_tokens), plan(1600, 900).tokens);
}
