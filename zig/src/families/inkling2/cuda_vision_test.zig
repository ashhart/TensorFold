//! Host unit tests for Inkling 2 Mini CUDA vision admission, span planning, and splice validation.
const std = @import("std");
const lanes = @import("lanes");
const config = @import("config.zig");
const image = @import("image.zig");
const loop = @import("loop.zig");
const round = @import("loop_round.zig");
const vc = @import("cuda_vision_contract.zig");
const cv = @import("cuda_vision.zig");

const t = std.testing;

fn miniConfig(a: std.mem.Allocator) !config.Config {
    var why: config.Why = .{};
    return config.parse(a, @import("config_test.zig").mini, &why);
}

test "CUDA vision span planning skips images inside restored prefix and preserves straddling spans" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const c = try miniConfig(arena.allocator());
    const plan = (try vc.admit(&c, .{ .image_tokens = 16, .max_images = 4 })).?;
    var px4: [4 * vc.token_pixels]f32 = @splat(0);
    var px6: [6 * vc.token_pixels]f32 = @splat(0);
    const imgs = [_]lanes.stream.Image{
        .{ .pixels = &px4, .gh = 2, .gw = 2, .at = 2, .tokens = 4, .hash = 1 },
        .{ .pixels = &px6, .gh = 2, .gw = 3, .at = 10, .tokens = 6, .hash = 2 },
    };

    const fresh = try cv.planSpans(plan, &imgs, 20, 0, t.allocator);
    defer t.allocator.free(fresh.spans);
    try t.expectEqual(@as(u32, 10), fresh.total_tokens);
    try t.expectEqual(@as(usize, 2), fresh.spans.len);
    try t.expectEqual(@as(u32, 0), fresh.spans[0].row);
    try t.expectEqual(@as(u32, 4), fresh.spans[1].row);

    const resumed_after = try cv.planSpans(plan, &imgs, 20, 6, t.allocator);
    defer t.allocator.free(resumed_after.spans);
    try t.expectEqual(@as(u32, 6), resumed_after.total_tokens);
    try t.expectEqual(@as(usize, 1), resumed_after.spans.len);
    try t.expectEqual(@as(u32, 10), resumed_after.spans[0].at);
    try t.expectEqual(@as(u32, 0), resumed_after.spans[0].row);

    const resumed_mid = try cv.planSpans(plan, &imgs, 20, 12, t.allocator);
    defer t.allocator.free(resumed_mid.spans);
    try t.expectEqual(@as(u32, 6), resumed_mid.total_tokens);
    try t.expectEqual(@as(usize, 1), resumed_mid.spans.len);
    try t.expectEqual(@as(u32, 10), resumed_mid.spans[0].at);

    const resumed_all = try cv.planSpans(plan, &imgs, 20, 16, t.allocator);
    defer if (resumed_all.spans.len > 0) t.allocator.free(resumed_all.spans);
    try t.expectEqual(@as(u32, 0), resumed_all.total_tokens);
    try t.expectEqual(@as(usize, 0), resumed_all.spans.len);
}

test "CUDA vision span planning refuses invalid grid, overlap, and budget overflow" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const c = try miniConfig(arena.allocator());
    const plan = (try vc.admit(&c, .{ .image_tokens = 8, .max_images = 2 })).?;
    var px4: [4 * vc.token_pixels]f32 = @splat(0);
    var px6: [6 * vc.token_pixels]f32 = @splat(0);

    const bad_grid = [_]lanes.stream.Image{.{ .pixels = &px4, .gh = 2, .gw = 3, .at = 0, .tokens = 4, .hash = 1 }};
    try t.expectError(error.Inkling2VisionGrid, cv.planSpans(plan, &bad_grid, 10, 0, t.allocator));

    const over_budget = [_]lanes.stream.Image{
        .{ .pixels = &px4, .gh = 2, .gw = 2, .at = 0, .tokens = 4, .hash = 1 },
        .{ .pixels = &px6, .gh = 2, .gw = 3, .at = 4, .tokens = 6, .hash = 2 },
    };
    try t.expectError(error.Inkling2VisionTooLarge, cv.planSpans(plan, &over_budget, 12, 0, t.allocator));

    const overlap = [_]lanes.stream.Image{
        .{ .pixels = &px4, .gh = 2, .gw = 2, .at = 2, .tokens = 4, .hash = 1 },
        .{ .pixels = &px4, .gh = 2, .gw = 2, .at = 5, .tokens = 4, .hash = 2 },
    };
    try t.expectError(error.Inkling2VisionPlacement, cv.planSpans(plan, &overlap, 12, 0, t.allocator));
}

test "CUDA vision placeholder check accepts image tokens and refuses mismatched tokens" {
    const tok = image.image_token;
    const spans = [_]@import("vision.zig").Span{.{ .at = 3, .n = 3, .row = 0 }};
    const ok_chunk = [_]u32{ 10, tok, tok, tok, 11 };
    try round.validateImagePlaceholders(&ok_chunk, 2, &spans, tok);

    const bad_chunk = [_]u32{ 10, tok, 42, tok, 11 };
    try t.expectError(error.Inkling2VisionPlacement, round.validateImagePlaceholders(&bad_chunk, 2, &spans, tok));
}

test "CUDA vision load admission accepts Mini tower and refuses text-only checkpoints" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var c = try miniConfig(arena.allocator());
    try loop.validateLoad(&c, 1, true);
    c.has_vision = false;
    try t.expectError(error.Inkling2VisionTextOnly, loop.validateLoad(&c, 1, true));
}

test "CUDA vision admission bytes scale with the requested image-token budget" {
    const native = @import("cuda_native.zig");
    const vis = @import("vision.zig");
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = @import("config_test.zig").mini });
    const hdr =
        \\{"model.visual.cls":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}
    ;
    var file: [8 + hdr.len + 4]u8 = @splat(0);
    std.mem.writeInt(u64, file[0..8], hdr.len, .little);
    @memcpy(file[8..][0..hdr.len], hdr);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "vision.safetensors", .data = &file });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(dir);
    const small = try native.visionBytes(a, t.io, dir, 0, 1, 1024);
    const large = try native.visionBytes(a, t.io, dir, 0, 1, 4096);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const c = try miniConfig(arena.allocator());
    try t.expectEqual(vis.scratchBytes(c.vision, 4096) - vis.scratchBytes(c.vision, 1024), large - small);
    try t.expect(large > small);
}

test {
    _ = @import("cuda_vision_lifecycle_test.zig");
}
