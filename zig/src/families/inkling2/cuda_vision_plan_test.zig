//! Host checks of Inkling 2 Mini's CUDA image tower plan: buffer sizes, alignment, step bounds and projector rows.
const std = @import("std");
const t = std.testing;
const config = @import("config.zig");
const image = @import("image.zig");
const fixtures = @import("config_test.zig");
const vc = @import("cuda_vision_contract.zig");
const vt = @import("cuda_vision_tiles.zig");
const vp = @import("cuda_vision_plan.zig");

fn mini() !config.Config {
    var why: config.Why = .{};
    return config.parse(t.allocator, fixtures.mini, &why);
}

fn arenaFor(c: *const config.Config, tokens: u32) !vp.Arena {
    const plan = (try vc.admit(c, .{ .image_tokens = tokens, .max_images = 1 })).?;
    return vp.Arena.init(plan, c.vision);
}

test "Inkling 2 CUDA vision plan: Mini's 1024-token arena has each buffer's exact bytes, 256-byte aligned, in order" {
    const c = try mini();
    const a = try arenaFor(&c, 1024);
    try t.expectEqual(@as(u64, 4096), a.patches);
    try t.expectEqual(@as(u64, 4097), a.seq);
    const want = [_]struct { vp.Buf, u64 }{
        .{ .px, 4096 * 1200 * 2 }, .{ .x, 4097 * 2048 },       .{ .xn, 4097 * 2048 },  .{ .att, 4097 * 2048 },
        .{ .y, 4097 * 2048 },      .{ .qkv, 4097 * 6144 },     .{ .mid, 4097 * 8192 }, .{ .acc, 4097 * 16384 },
        .{ .taps, 4096 * 16 },     .{ .wts, 4096 * 16 },       .{ .cs, 4097 * 128 },   .{ .sn, 4097 * 128 },
        .{ .p1, 1024 * 4096 * 2 }, .{ .out, 1024 * 2304 * 2 },
    };
    var end: u64 = 0;
    for (want) |w| {
        const r = a.at(w[0]);
        try t.expectEqual(w[1], r.bytes);
        try t.expectEqual(@as(u64, 0), r.offset % vp.align_bytes);
        try t.expect(r.offset >= end and r.offset < end + vp.align_bytes);
        end = r.offset + r.bytes;
    }
    try t.expectEqual(std.mem.alignForward(u64, end, vp.align_bytes), a.bytes);
    try t.expectEqual(@as(u64, 183_540_224), a.bytes);
}

test "Inkling 2 CUDA vision plan: patch rows hold half the admitted pixel bytes, out holds the admitted decoder rows" {
    const c = try mini();
    for ([_]u32{ 1, 2, 3, 17, 255, 1024, 4096 }) |tokens| {
        const plan = (try vc.admit(&c, .{ .image_tokens = tokens, .max_images = 1 })).?;
        const a = try vp.Arena.init(plan, c.vision);
        try t.expectEqual(plan.pixel_bytes / 2, a.at(.px).bytes);
        try t.expectEqual(plan.row_bytes, a.at(.out).bytes);
        try t.expectEqual(@as(u64, plan.patch_rows) + 1, a.seq);
        var steps: [vp.max_steps]vp.Step = undefined;
        for ([_]u32{ 1, (tokens + 1) / 2, tokens }) |n| try vp.check(&a, try vp.steps(&a, n, &steps));
    }
}

test "Inkling 2 CUDA vision plan: the arena mirrors vision.Tower's allocations and scratchBytes' row formula" {
    const src = @embedFile("vision.zig");
    const lines = [_][]const u8{
        "t.px = try t.alloc(P * image.patch_width * 2);",
        "inline for (.{ \"x\", \"xn\", \"att\", \"y\" }) |f| @field(t, f) = try t.alloc(R * width * 2);",
        "t.qkv = try t.alloc(R * 3 * width * 2);",
        "t.mid = try t.alloc(R * mlp_inter * 2);",
        "t.acc = try t.alloc(R * mlp_inter * 4);",
        "t.taps = try t.alloc(P * 4 * 4);",
        "t.wts = try t.alloc(P * 4 * 4);",
        "t.cs = try t.alloc(R * image.pairs * 4);",
        "t.sn = try t.alloc(R * image.pairs * 4);",
        "t.p1 = try t.alloc(@as(usize, max_tokens) * t.proj_inter * 2);",
        "const P: usize = @as(usize, max_tokens) * image.merge * image.merge;\n        const R = P + 1;",
        "const row_bytes: u64 = image.patch_width * 2 + 4 * width * 2 + 3 * width * 2 + mlp_inter * 2 + mlp_inter * 4 + 4 * 4 + 4 * 4 + 2 * image.pairs * 4;",
        "return rows * row_bytes + @as(u64, tokens) * v.proj_hidden * 2 + (32 << 20);",
    };
    for (lines) |l| try t.expectEqual(@as(usize, 1), std.mem.count(u8, src, l));
    const c = try mini();
    for ([_]u32{ 1, 64, 1024 }) |tokens| {
        const a = try arenaFor(&c, tokens);
        var sum: u64 = 0;
        for (std.enums.values(vp.Buf)) |b| sum += if (b == .out) 0 else a.at(b).bytes;
        const row: u64 = image.patch_width * 2 + 4 * 1024 * 2 + 3 * 1024 * 2 + 4096 * 2 + 4096 * 4 + 16 + 16 + 2 * image.pairs * 4;
        const scratch = (a.seq * row + @as(u64, tokens) * c.vision.proj_hidden * 2) + (32 << 20);
        try t.expectEqual(scratch - (32 << 20) - (image.patch_width * 2 + 16 + 16), sum);
    }
}

test "Inkling 2 CUDA vision plan: every step of an encode stays in its buffer, and a step one row long is refused" {
    const c = try mini();
    const a = try arenaFor(&c, 64);
    var steps: [vp.max_steps]vp.Step = undefined;
    const list = try vp.steps(&a, 64, &steps);
    try t.expectEqual(@as(usize, vp.max_steps), list.len);
    try vp.check(&a, list);
    var tight: usize = 0;
    var touched: [std.enums.values(vp.Buf).len]bool = @splat(false);
    for (list, 0..) |s, i| for (s.reads ++ s.writes, 0..) |maybe, j| {
        const x = maybe orelse continue;
        touched[@backingInt(x.buf)] = true;
        var bad: [vp.max_steps]vp.Step = steps;
        if (j < 3) {
            bad[i].reads[j].?.rows += 1;
        } else bad[i].writes[j - 3].?.rows += 1;
        const fits = x.at + (x.rows + 1) * x.row <= a.at(x.buf).bytes;
        if (fits) continue;
        try t.expectError(error.Inkling2VisionScratch, vp.check(&a, bad[0..list.len]));
        tight += 1;
    };
    try t.expectEqual(@as(usize, 37), tight);
    for (touched) |hit| try t.expect(hit);
    var full: [vp.max_steps]vp.Step = steps;
    full[13].reads[0].?.at += 2;
    try t.expectError(error.Inkling2VisionScratch, vp.check(&a, &full));
    var wide: [vp.max_steps]vp.Step = steps;
    wide[1].launches[0].?.x = vp.max_grid_x + 1;
    try t.expectError(error.Inkling2VisionLaunch, vp.check(&a, &wide));
    try t.expectError(error.Inkling2VisionTooLarge, vp.steps(&a, 65, &steps));
    try t.expectError(error.Inkling2VisionTokens, vp.steps(&a, 0, &steps));
}

test "Inkling 2 CUDA vision plan: the projector reads x exactly from the class row's end to the arena's last row" {
    const c = try mini();
    const a = try arenaFor(&c, 64);
    var steps: [vp.max_steps]vp.Step = undefined;
    const proj = (try vp.steps(&a, 64, &steps))[13];
    try t.expectEqualStrings("proj_in", proj.what);
    const x = proj.reads[0].?;
    try t.expectEqual(a.at(.x).bytes, x.at + x.rows * x.row);
    try t.expectEqual(@as(u64, 2048), x.at);
    const last = try a.projectorRow(63);
    try t.expectEqual(a.at(.x).bytes, last.offset + last.bytes);
    try t.expectError(error.Inkling2VisionTooLarge, a.projectorRow(64));
}

test "Inkling 2 CUDA vision plan: a token's projector row is its own four patches, inside its 40-pixel tile" {
    const c = try mini();
    var rng = std.Random.DefaultPrng.init(0x7e1e);
    for (0..60) |_| {
        const w = rng.random().intRangeAtMost(u32, 1, 400);
        const h = rng.random().intRangeAtMost(u32, 1, 400);
        const plan = (try vc.admit(&c, .{ .image_tokens = 128, .max_images = 1 })).?;
        const g = try vc.gridFor(plan, w, h);
        const a = try vp.Arena.init(plan, c.vision);
        for (0..g.tokens()) |tk| {
            const token: u32 = @intCast(tk);
            const r = try a.projectorRow(token);
            try t.expectEqual(@as(u64, 0), (r.offset / 2048 - 1) % vc.patches_per_token);
            const tile = try vt.tile(g, w, h, token);
            for (0..vc.patches_per_token) |k| {
                const patch = (r.offset / 2048 - 1) + k;
                const pt = (try vt.patchTile(g, w, h, patch)) orelse continue;
                try t.expect(pt.x0 >= tile.x0 and pt.x1 <= tile.x1 and pt.y0 >= tile.y0 and pt.y1 <= tile.y1);
            }
            try t.expect((try vt.patchTile(g, w, h, (r.offset / 2048 - 1))) != null);
        }
    }
}

test "Inkling 2 CUDA vision plan: refusals are the contract's, and the largest budget's arena sizes without overflow" {
    var c = try mini();
    const plan = (try vc.admit(&c, .{ .image_tokens = 8, .max_images = 1 })).?;
    var v = c.vision;
    v.heads = 8;
    try t.expectError(error.Inkling2VisionLayout, vp.Arena.init(plan, v));
    var zero = plan;
    zero.image_tokens = 0;
    try t.expectError(error.Inkling2VisionTokens, vp.Arena.init(zero, c.vision));
    var lying = plan;
    lying.patch_rows += 1;
    try t.expectError(error.Inkling2VisionTooLarge, vp.Arena.init(lying, c.vision));
    const big = (try vc.admit(&c, .{ .image_tokens = vc.max_image_tokens, .max_images = 1 })).?;
    const a = try vp.Arena.init(big, c.vision);
    try t.expect(a.seq <= std.math.maxInt(i32));
    try t.expectEqual(@as(u64, 2_147_483_645) * 16384, a.at(.acc).bytes);
    try t.expectEqualStrings("an Inkling 2 CUDA image tower step reaches past its scratch buffer", vp.problem(error.Inkling2VisionScratch).?);
    try t.expectEqualStrings(vc.problem(error.Inkling2VisionGrid).?, vp.problem(error.Inkling2VisionGrid).?);
    try t.expect(vp.problem(error.OutOfMemory) == null);
}
