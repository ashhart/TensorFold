//! Host checks of the Inkling 2 Mini CUDA image contract: budget, grid and placement bounds, refusal order, isolation.
const std = @import("std");
const t = std.testing;
const config = @import("config.zig");
const image = @import("image.zig");
const vc = @import("cuda_vision_contract.zig");
const fixtures = @import("config_test.zig");

fn mini() !config.Config {
    var why: config.Why = .{};
    return config.parse(t.allocator, fixtures.mini, &why);
}

const budget: vc.Request = .{ .image_tokens = 1024, .max_images = 4 };

test "Inkling 2 CUDA vision: no request admits nothing, whatever the checkpoint" {
    var c = try mini();
    try t.expectEqual(@as(?vc.Plan, null), try vc.admit(&c, null));
    c.has_vision = false;
    c.vision.hidden = 7;
    try t.expectEqual(@as(?vc.Plan, null), try vc.admit(&c, null));
}

test "Inkling 2 CUDA vision: Mini's released tower is the CUDA tower, and a full budget's sizes are exact" {
    const c = try mini();
    try t.expect(c.has_vision);
    const p = (try vc.admit(&c, budget)).?;
    try t.expectEqual(@as(u32, 1024), p.image_tokens);
    try t.expectEqual(@as(u32, 4), p.max_images);
    try t.expectEqual(@as(u32, 2304), p.text_hidden);
    try t.expectEqual(@as(u32, 4096), p.patch_rows);
    try t.expectEqual(@as(u64, 1024 * 40 * 40 * 3 * 4), p.pixel_bytes);
    try t.expectEqual(@as(u64, 1024 * 2304 * 2), p.row_bytes);
}

test "Inkling 2 CUDA vision: refusals come in order, tower before layout before budget before pictures" {
    var c = try mini();
    const bad: vc.Request = .{ .image_tokens = 0, .max_images = 0 };
    c.vision.hidden = 512;
    c.has_vision = false;
    try t.expectError(error.Inkling2VisionTextOnly, vc.admit(&c, bad));
    c.has_vision = true;
    try t.expectError(error.Inkling2VisionLayout, vc.admit(&c, bad));
    c.vision.hidden = vc.tower.width;
    try t.expectError(error.Inkling2VisionTokens, vc.admit(&c, bad));
    try t.expectError(error.Inkling2VisionImages, vc.admit(&c, .{ .image_tokens = 8, .max_images = 0 }));
    try t.expectError(error.Inkling2VisionImages, vc.admit(&c, .{ .image_tokens = 8, .max_images = 9 }));
    try t.expect((try vc.admit(&c, .{ .image_tokens = 8, .max_images = 8 })) != null);
}

test "Inkling 2 CUDA vision: every vision_config field the kernels fix is checked on its own" {
    const base = try mini();
    const Edit = *const fn (*config.Config) void;
    const edits = [_]Edit{
        struct {
            fn f(c: *config.Config) void {
                c.vision.heads = 8;
            }
        }.f,
        struct {
            fn f(c: *config.Config) void {
                c.vision.layers = 24;
            }
        }.f,
        struct {
            fn f(c: *config.Config) void {
                c.vision.mlp_ratio = 2;
            }
        }.f,
        struct {
            fn f(c: *config.Config) void {
                c.vision.patch = 16;
            }
        }.f,
        struct {
            fn f(c: *config.Config) void {
                c.vision.merge = 1;
            }
        }.f,
        struct {
            fn f(c: *config.Config) void {
                c.vision.grid = 64;
            }
        }.f,
        struct {
            fn f(c: *config.Config) void {
                c.vision.proj_hidden = 0;
            }
        }.f,
        struct {
            fn f(c: *config.Config) void {
                c.vision.text_hidden = 4608;
            }
        }.f,
    };
    for (edits) |edit| {
        var c = base;
        edit(&c);
        try t.expectError(error.Inkling2VisionLayout, vc.admit(&c, budget));
        try t.expect(vc.problem(error.Inkling2VisionLayout) != null);
    }
}

test "Inkling 2 CUDA vision: the largest budget is admitted, one more token is refused, and nothing overflows" {
    const c = try mini();
    const top = (try vc.admit(&c, .{ .image_tokens = vc.max_image_tokens, .max_images = 1 })).?;
    try t.expect(@as(u64, top.patch_rows) <= std.math.maxInt(i32));
    try t.expectEqual(@as(u64, vc.max_image_tokens) * 2304 * 2, top.row_bytes);
    try t.expectError(error.Inkling2VisionTooLarge, vc.admit(&c, .{ .image_tokens = vc.max_image_tokens + 1, .max_images = 1 }));
    try t.expectError(error.Inkling2VisionTooLarge, vc.admit(&c, .{ .image_tokens = std.math.maxInt(u32), .max_images = 1 }));
}

test "Inkling 2 CUDA vision: picture grids agree with the processor's token count and stop at the budget" {
    const c = try mini();
    const p = (try vc.admit(&c, budget)).?;
    try t.expectError(error.Inkling2VisionGrid, vc.gridFor(p, 0, 40));
    try t.expectError(error.Inkling2VisionGrid, vc.gridFor(p, 40, 0));
    try t.expectEqual(vc.Grid{ .rows = 1, .cols = 1 }, try vc.gridFor(p, 1, 1));
    try t.expectEqual(vc.Grid{ .rows = 32, .cols = 32 }, try vc.gridFor(p, 1280, 1280));
    try t.expectError(error.Inkling2VisionTooLarge, vc.gridFor(p, 1281, 1280));
    try t.expectError(error.Inkling2VisionTooLarge, vc.gridFor(p, std.math.maxInt(usize), std.math.maxInt(usize)));
    try t.expectError(error.Inkling2VisionTooLarge, vc.gridFor(p, std.math.maxInt(usize), 1));
    var prng = std.Random.DefaultPrng.init(0x7448);
    const r = prng.random();
    for (0..20000) |_| {
        const w = r.intRangeAtMost(usize, 1, 4000);
        const h = r.intRangeAtMost(usize, 1, 4000);
        const want = image.tokensFor(w, h);
        if (vc.gridFor(p, w, h)) |g| {
            try t.expectEqual(want, g.tokens());
            try t.expect(want <= p.image_tokens);
        } else |err| {
            try t.expectEqual(error.Inkling2VisionTooLarge, err);
            try t.expect(want > p.image_tokens);
        }
    }
}

test "Inkling 2 CUDA vision: a prepared picture's grid, tokens and pixels must agree" {
    const c = try mini();
    const p = (try vc.admit(&c, budget)).?;
    try vc.picture(p, 2, 3, 6, 6 * vc.token_pixels);
    try t.expectError(error.Inkling2VisionGrid, vc.picture(p, 0, 3, 0, 0));
    try t.expectError(error.Inkling2VisionGrid, vc.picture(p, 2, 3, 5, 5 * vc.token_pixels));
    try t.expectError(error.Inkling2VisionGrid, vc.picture(p, 2, 3, 6, 6 * vc.token_pixels - 1));
    try t.expectError(error.Inkling2VisionTooLarge, vc.picture(p, 32, 33, 1056, 1056 * vc.token_pixels));
    // A grid whose product wraps u32 is refused, never taken as its wrapped token count.
    try t.expectError(error.Inkling2VisionGrid, vc.picture(p, 65536, 65537, 65536, 65536 * vc.token_pixels));
    try t.expectError(error.Inkling2VisionGrid, vc.picture(p, std.math.maxInt(u32), std.math.maxInt(u32), 1, vc.token_pixels));
}

test "Inkling 2 CUDA vision: pictures sit inside the prompt in order, without overlap, within count and budget" {
    const c = try mini();
    const p = (try vc.admit(&c, .{ .image_tokens = 16, .max_images = 2 })).?;
    try t.expectEqual(@as(u64, 10), try vc.placement(p, &.{ .{ .at = 1, .tokens = 4 }, .{ .at = 5, .tokens = 6 } }, 12));
    try t.expectEqual(@as(u64, 0), try vc.placement(p, &.{}, 0));
    try t.expectError(error.Inkling2VisionPlacement, vc.placement(p, &.{ .{ .at = 1, .tokens = 4 }, .{ .at = 4, .tokens = 2 } }, 12));
    try t.expectError(error.Inkling2VisionPlacement, vc.placement(p, &.{.{ .at = 9, .tokens = 4 }}, 12));
    try t.expectError(error.Inkling2VisionPlacement, vc.placement(p, &.{.{ .at = 13, .tokens = 1 }}, 12));
    try t.expectError(error.Inkling2VisionPlacement, vc.placement(p, &.{.{ .at = 2, .tokens = 0 }}, 12));
    try t.expectError(error.Inkling2VisionPlacement, vc.placement(p, &.{.{ .at = std.math.maxInt(u64), .tokens = 2 }}, std.math.maxInt(u64)));
    try t.expectError(error.Inkling2VisionImages, vc.placement(p, &.{ .{ .at = 0, .tokens = 1 }, .{ .at = 1, .tokens = 1 }, .{ .at = 2, .tokens = 1 } }, 12));
    try t.expectError(error.Inkling2VisionTooLarge, vc.placement(p, &.{ .{ .at = 0, .tokens = 9 }, .{ .at = 9, .tokens = 8 } }, 40));
}

test "Inkling 2 CUDA vision: the contract's tower is vision.zig's, and Mini's CUDA open still refuses images first" {
    const tower_src = @embedFile("vision.zig");
    const tw = vc.tower;
    inline for (.{ .{ "width", tw.width }, .{ "heads", tw.heads }, .{ "depth", tw.depth }, .{ "mlp_inter", tw.width * tw.mlp_ratio } }) |f| {
        const line = std.fmt.comptimePrint("pub const {s} = {d};", .{ f[0], f[1] });
        try t.expect(std.mem.indexOf(u8, tower_src, line) != null);
    }
    const open_src = @embedFile("cuda_native.zig");
    const refuse = std.mem.indexOf(u8, open_src, "if (o.vision != null) return error.Inkling2LoopTextOnly;") orelse return error.MissingRefusal;
    const read = std.mem.indexOf(u8, open_src, "readFileAlloc(") orelse return error.MissingRead;
    try t.expect(refuse < read);
    try t.expect(std.mem.indexOf(u8, open_src, "cuda_vision_contract") == null);
    try t.expect(std.mem.indexOf(u8, open_src, "try ck.skip(\"model.visual.\");") != null);
}
