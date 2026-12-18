//! Host checks of Inkling 2 Mini's CUDA image framing: tiles against the 40-pixel grid, padding, prompt markers.
const std = @import("std");
const t = std.testing;
const image = @import("image.zig");
const vc = @import("cuda_vision_contract.zig");
const vt = @import("cuda_vision_tiles.zig");
const picture = @import("core").picture;

const plan: vc.Plan = .{ .image_tokens = 1 << 20, .max_images = 4, .text_hidden = 2304, .patch_rows = 1 << 22, .pixel_bytes = 0, .row_bytes = 0 };

test "Inkling 2 CUDA tiles: token tiles cover the picture once, in raster order, inside their cells" {
    var rng = std.Random.DefaultPrng.init(0x7448);
    const ws = [_]u32{ 1, 39, 40, 41, 79, 80, 81, 1, 640 };
    const hs = [_]u32{ 1, 40, 41, 39, 81, 80, 1, 640, 1 };
    for (0..400) |trial| {
        const w = if (trial < ws.len) ws[trial] else rng.random().intRangeAtMost(u32, 1, 700);
        const h = if (trial < hs.len) hs[trial] else rng.random().intRangeAtMost(u32, 1, 700);
        const g = try vc.gridFor(plan, w, h);
        try t.expectEqual(image.tokensFor(w, h), g.tokens());
        var area: u64 = 0;
        for (0..g.tokens()) |i| {
            const r = try vt.tile(g, w, h, @intCast(i));
            try t.expectEqual(@as(u32, @intCast(i % g.cols)) * image.side, r.x0);
            try t.expectEqual(@as(u32, @intCast(i / g.cols)) * image.side, r.y0);
            try t.expect(r.x0 < r.x1 and r.x1 <= w and r.x1 - r.x0 <= image.side);
            try t.expect(r.y0 < r.y1 and r.y1 <= h and r.y1 - r.y0 <= image.side);
            area += r.area();
        }
        try t.expectEqual(@as(u64, w) * h, area);
        try t.expectError(error.Inkling2VisionTile, vt.tile(g, w, h, g.tokens()));
    }
    const g = try vc.gridFor(plan, 81, 41);
    try t.expectEqual(vt.Tile{ .x0 = 80, .y0 = 40, .x1 = 81, .y1 = 41 }, try vt.tile(g, 81, 41, 5));
    try t.expectError(error.Inkling2VisionGrid, vt.tile(g, 80, 41, 0));
    try t.expectError(error.Inkling2VisionGrid, vt.tile(g, 81, 40, 0));
    try t.expectError(error.Inkling2VisionGrid, vt.tile(g, 0, 41, 0));
    try t.expectError(error.Inkling2VisionGrid, vt.tile(.{ .rows = 3, .cols = 2 }, 81, 41, 0));
}

test "Inkling 2 CUDA tiles: native patches tile their token's cell in merge order; padding patches are null" {
    for ([_][2]u32{ .{ 1, 1 }, .{ 20, 20 }, .{ 21, 19 }, .{ 59, 101 }, .{ 120, 40 }, .{ 333, 77 } }) |wh| {
        const w, const h = wh;
        const g = try vc.gridFor(plan, w, h);
        var area: u64 = 0;
        var empty: u64 = 0;
        for (0..@as(u64, g.tokens()) * vc.patches_per_token) |i| {
            const cell = try vt.tile(g, w, h, @intCast(i / vc.patches_per_token));
            const at = image.place(@intCast(i), g.cols);
            const p = try vt.patchTile(g, w, h, i) orelse {
                try t.expect(at[1] * image.patch >= w or at[0] * image.patch >= h);
                empty += 1;
                continue;
            };
            try t.expect(p.x0 >= cell.x0 and p.x1 <= cell.x1 and p.y0 >= cell.y0 and p.y1 <= cell.y1);
            try t.expectEqual(at[1] * image.patch, p.x0);
            try t.expectEqual(at[0] * image.patch, p.y0);
            area += p.area();
        }
        try t.expectEqual(@as(u64, w) * h, area);
        const live = @as(u64, (w + image.patch - 1) / image.patch) * ((h + image.patch - 1) / image.patch);
        try t.expectEqual(@as(u64, g.tokens()) * vc.patches_per_token - live, empty);
        try t.expectError(error.Inkling2VisionTile, vt.patchTile(g, w, h, @as(u64, g.tokens()) * vc.patches_per_token));
    }
    const g = try vc.gridFor(plan, 21, 19);
    try t.expectEqual(vt.Tile{ .x0 = 20, .y0 = 0, .x1 = 21, .y1 = 19 }, (try vt.patchTile(g, 21, 19, 1)).?);
    try t.expectEqual(@as(?vt.Tile, null), try vt.patchTile(g, 21, 19, 2));
}

test "Inkling 2 CUDA tiles: the 256 samples and the pad value are exact; nothing near them passes" {
    for (0..256) |v| {
        const x = (@as(f32, @floatFromInt(v)) - 127.5) / 127.5;
        try t.expect(vt.isSample(x));
        try t.expect(!vt.isSample(std.math.nextAfter(f32, x, 2)));
        try t.expect(!vt.isSample(std.math.nextAfter(f32, x, -2)));
    }
    try t.expect(!vt.isSample(vt.pad_value));
    try t.expect(!vt.isSample(std.math.nan(f32)));
    try t.expect(!vt.isSample(std.math.inf(f32)));
    try t.expect(!vt.isSample(0));
    const one = [_]u8{ 0, 0, 0 };
    var p = try image.patches(t.allocator, .{ .width = 1, .height = 1, .pixels = @constCast(&one) });
    defer p.deinit(t.allocator);
    try t.expectEqual(@as(u32, @bitCast(vt.pad_value)), @as(u32, @bitCast(p.pixels[p.pixels.len - 1])));
}

fn rgb(rng: std.Random, w: u32, h: u32) !picture.Rgb {
    const px = try t.allocator.alloc(u8, @as(usize, w) * h * 3);
    rng.bytes(px);
    return .{ .width = w, .height = h, .pixels = px };
}

test "Inkling 2 CUDA tiles: image.patches output passes; wrong grids, lengths, pads and samples refuse" {
    var rng = std.Random.DefaultPrng.init(0x11e5);
    for ([_][2]u32{ .{ 1, 1 }, .{ 40, 40 }, .{ 41, 3 }, .{ 7, 95 }, .{ 130, 81 } }) |wh| {
        const w, const h = wh;
        var img = try rgb(rng.random(), w, h);
        defer img.deinit(t.allocator);
        var p = try image.patches(t.allocator, img);
        defer p.deinit(t.allocator);
        try vt.checkPixels(p, w, h);
        if (p.rows != p.cols) try t.expectError(error.Inkling2VisionGrid, vt.checkPixels(.{ .pixels = p.pixels, .rows = p.cols, .cols = p.rows }, w, h));
        try t.expectError(error.Inkling2VisionGrid, vt.checkPixels(.{ .pixels = p.pixels[1..], .rows = p.rows, .cols = p.cols }, w, h));
        try t.expectError(error.Inkling2VisionGrid, vt.checkPixels(p, w + 40, h));
        const last = p.pixels.len - 1;
        const keep = p.pixels[last];
        p.pixels[last] = if (w % image.side == 0 and h % image.side == 0) vt.pad_value else 0.0039215684;
        try t.expectError(error.Inkling2VisionPixels, vt.checkPixels(p, w, h));
        p.pixels[last] = keep;
        const first = p.pixels[0];
        p.pixels[0] = vt.pad_value;
        try t.expectError(error.Inkling2VisionPixels, vt.checkPixels(p, w, h));
        p.pixels[0] = std.math.nextAfter(f32, first, 2);
        try t.expectError(error.Inkling2VisionPixels, vt.checkPixels(p, w, h));
        p.pixels[0] = first;
        try vt.checkPixels(p, w, h);
    }
}

fn tokenId(a: std.mem.Allocator, content: []const u8) !u32 {
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, @embedFile("fixtures/mini_tokenizer.json"), .{});
    for (doc.object.get("added_tokens").?.array.items) |tok| {
        if (std.mem.eql(u8, tok.object.get("content").?.string, content)) return @intCast(tok.object.get("id").?.integer);
    }
    return error.NoToken;
}

test "Inkling 2 CUDA framing: the release markers are the tokenizer's and the template's" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const f: vt.Frame = .{};
    try t.expectEqual(try tokenId(arena.allocator(), image.image_marker), f.open);
    try t.expectEqual(try tokenId(arena.allocator(), "<|end_message|>"), f.close);
    try t.expectEqual(try tokenId(arena.allocator(), "<|unused_200054|>"), f.placeholder);
    const template = @embedFile("fixtures/release_chat_template.jinja");
    try t.expect(std.mem.indexOf(u8, template, "<|content_image|><|unused_200054|><|end_message|>") != null);
}

test "Inkling 2 CUDA framing: framed runs match the pictures in order; stray, open and unmatched runs refuse" {
    const f: vt.Frame = .{};
    const o = f.open;
    const p = f.placeholder;
    const c = f.close;
    try t.expectEqual(@as(u64, 0), try vt.framed(&.{ 1, c, 2 }, f, &.{}));
    try t.expectEqual(@as(u64, 5), try vt.framed(&.{ 7, o, p, p, p, c, 9, o, p, p, c }, f, &.{ 3, 2 }));
    try t.expectError(error.Inkling2VisionPlacement, vt.framed(&.{ 7, o, p, p, p, c, 9, o, p, p, c }, f, &.{ 2, 3 }));
    try t.expectError(error.Inkling2VisionImages, vt.framed(&.{ 7, o, p, p, p, c }, f, &.{ 3, 2 }));
    try t.expectError(error.Inkling2VisionImages, vt.framed(&.{ o, p, c, o, p, c }, f, &.{1}));
    try t.expectError(error.Inkling2VisionFrame, vt.framed(&.{ 7, p, p, c }, f, &.{2}));
    try t.expectError(error.Inkling2VisionFrame, vt.framed(&.{ o, p, p, 4, c }, f, &.{2}));
    try t.expectError(error.Inkling2VisionFrame, vt.framed(&.{ o, p, p }, f, &.{2}));
    try t.expectError(error.Inkling2VisionFrame, vt.framed(&.{ o, c }, f, &.{0}));
    try t.expectError(error.Inkling2VisionFrame, vt.framed(&.{ o, p, c, p }, f, &.{1}));
    try t.expectError(error.Inkling2VisionFrame, vt.framed(&.{o}, f, &.{}));
    try t.expectError(error.Inkling2VisionFrame, vt.framed(&.{ 1, 2 }, .{ .open = 5, .placeholder = 5, .close = 6 }, &.{}));
}

test "Inkling 2 CUDA framing: each refusal has its own words, and the contract's errors keep theirs" {
    for ([_]anyerror{ error.Inkling2VisionTile, error.Inkling2VisionPixels, error.Inkling2VisionFrame }, 0..) |e, i| {
        const words = vt.problem(e).?;
        try t.expect(std.mem.indexOf(u8, words, "Inkling 2") != null);
        for ([_]anyerror{ error.Inkling2VisionTile, error.Inkling2VisionPixels, error.Inkling2VisionFrame }, 0..) |other, j| {
            if (i != j) try t.expect(!std.mem.eql(u8, words, vt.problem(other).?));
        }
    }
    try t.expectEqualStrings(vc.problem(error.Inkling2VisionGrid).?, vt.problem(error.Inkling2VisionGrid).?);
    try t.expectEqual(@as(?[]const u8, null), vt.problem(error.OutOfMemory));
}
