//! NaN router rows: the CPU reference and the emitted shaders on any host, the shaders' picks on a Vulkan device.
const std = @import("std");
const gpu = @import("gpu.zig");
const kergo = @import("kernels_ergo.zig");
const kink2 = @import("kernels_inkling2.zig");
const ergo = @import("ergo.zig");
const score = @import("router_score.zig");
const t = std.testing;

const nan = std.math.nan(f32);
const top_k = 8;
const max_experts = 256;
const Router = enum { ergo, ink2 };

fn build(router: Router) ![]u32 {
    return switch (router) {
        .ergo => kergo.spvErgoSigmoidTopkRouter(t.allocator),
        .ink2 => kink2.buildInk2RouterTopK(t.allocator),
    };
}

test "router reference: a NaN score sorts last and a NaN row keeps NaN weights" {
    var ids: [2]u32 = undefined;
    var weights: [2]f32 = undefined;
    ergo.sigmoidTopkRouterRef(&.{ nan, 1, 2, 0 }, &.{ 0, 0, 0, 0 }, 1.0, &ids, &weights);
    try t.expectEqualSlices(u32, &.{ 2, 1 }, &ids);
    for (weights) |w| try t.expect(std.math.isFinite(w));
    ergo.sigmoidTopkRouterRef(&.{ nan, nan, nan, nan }, &.{ 0, 0, 0, 0 }, 1.0, &ids, &weights);
    try t.expectEqualSlices(u32, &.{ 0, 1 }, &ids);
    for (weights) |w| try t.expect(std.math.isNan(w));
}

test "router shaders each hold the NaN sort key" {
    for (std.enums.values(Router)) |router| {
        const words = try build(router);
        defer t.allocator.free(words);
        try t.expect(std.mem.findScalar(u32, words, @bitCast(score.nan_key)) != null);
    }
}

fn picked(router: Router, scores: []const f32, out: *[top_k]u32) void {
    var used: [max_experts]bool = @splat(false);
    for (out) |*id| {
        var best: ?usize = null;
        for (scores, 0..) |v, e| {
            if (!used[e] and (best == null or v > scores[best.?])) best = e;
        }
        used[best.?] = true;
        id.* = @intCast(best.?);
    }
    if (router == .ink2) std.mem.sort(u32, out, {}, std.sort.asc(u32));
}

fn route(ctx: *gpu.Context, router: Router, logits: []const f32, bias: []const f32, ids: *[top_k]u32, weights: *[top_k]f32) !void {
    const words = try build(router);
    defer t.allocator.free(words);
    const pipeline = try ctx.createPipeline(words, @tagName(router), false);
    defer ctx.destroyPipeline(pipeline);
    const in = try ctx.allocHostBuffer(logits.len * 8);
    defer ctx.freeBuffer(in);
    const out = try ctx.allocHostBuffer(top_k * 8);
    defer ctx.freeBuffer(out);
    @memcpy(in.slice(f32, logits.len), logits);
    @memcpy(in.slice(f32, logits.len * 2)[logits.len..], bias);
    @memset(out.slice(u32, top_k * 2), 0xDEADBEEF);
    const n: u32 = @intCast(logits.len);
    var cmd = ctx.beginCommandBuffer();
    var enc = cmd.beginCompute();
    enc.setPipeline(pipeline);
    enc.setBuffer(in, 0, 0);
    enc.setBuffer(in, logits.len * 4, 1);
    enc.setBuffer(out, 0, 2);
    enc.setBuffer(out, top_k * 4, 3);
    switch (router) {
        .ergo => enc.setValue(kergo.ErgoRouterParams{ .num_experts = n, .top_k = top_k, .rows = 1 }, 4),
        .ink2 => enc.setU32Pair(1, 0, 4),
    }
    enc.dispatchGroups(1, 1, 1);
    enc.end();
    try cmd.commit();
    try ctx.waitIdle();
    @memcpy(ids, out.slice(u32, top_k));
    @memcpy(weights, out.slice(f32, top_k * 2)[top_k..]);
}

test "router shaders: a NaN expert never displaces a number and a NaN row keeps NaN weights" {
    if (@import("os.zig").getEnv("VULKAN_TF_TEST_ROUTERS") == null) return error.SkipZigTest;
    var ctx = try gpu.Context.init(t.allocator, null);
    defer ctx.deinit();
    var prng = std.Random.DefaultPrng.init(11377);
    const rand = prng.random();
    for (std.enums.values(Router)) |router| {
        const n: usize = if (router == .ink2) kink2.NUM_EXPERTS else max_experts;
        for (0..12) |round| {
            var logits: [max_experts]f32 = undefined;
            const bias: [max_experts]f32 = @splat(0);
            // Steps of 1/64 keep every score apart after the sigmoid, so logits order as scores do.
            for (logits[0..n], 0..) |*l, e| l.* = @as(f32, @floatFromInt(e)) / 64.0 - 2.0;
            rand.shuffle(f32, logits[0..n]);
            // Round 0 has no NaN, round 1 only NaNs, and the rest one to four of them.
            if (round == 1) @memset(logits[0..n], nan);
            if (round > 1) for (0..1 + round % 4) |_| {
                logits[rand.uintLessThan(usize, n)] = nan;
            };
            var scores: [max_experts]f32 = undefined;
            for (scores[0..n], logits[0..n]) |*s, l| s.* = score.routerScore(l);
            var want: [top_k]u32 = undefined;
            picked(router, scores[0..n], &want);
            var ids: [top_k]u32 = undefined;
            var weights: [top_k]f32 = undefined;
            try route(&ctx, router, logits[0..n], bias[0..n], &ids, &weights);
            errdefer std.debug.print("{s} round {d}: weights {any}\n", .{ @tagName(router), round, weights });
            try t.expectEqualSlices(u32, &want, &ids);
            for (weights) |w| try t.expectEqual(round == 1, std.math.isNan(w));
        }
    }
}
