//! Host checks of Inkling 2 Mini's CUDA image tower launches: every grid and narrow kernel index an encode forms.
const std = @import("std");
const t = std.testing;
const config = @import("config.zig");
const fixtures = @import("config_test.zig");
const vc = @import("cuda_vision_contract.zig");
const vp = @import("cuda_vision_plan.zig");

fn mini() !config.Config {
    var why: config.Why = .{};
    return config.parse(t.allocator, fixtures.mini, &why);
}

fn arenaWith(c: *const config.Config, v: config.Vision, tokens: u32) !vp.Arena {
    const plan = (try vc.admit(c, .{ .image_tokens = tokens, .max_images = 1 })).?;
    return vp.Arena.init(plan, v);
}

fn encode(a: *const vp.Arena, tokens: u32) !void {
    var steps: [vp.max_steps]vp.Step = undefined;
    return vp.check(a, try vp.steps(a, tokens, &steps));
}

test "Inkling 2 CUDA vision launches: the largest admitted budget sizes its arena, and its encode is refused" {
    const c = try mini();
    const a = try arenaWith(&c, c.vision, vc.max_image_tokens);
    try t.expectEqual(@as(u64, 2_147_483_645), a.seq);
    try t.expect(a.bytes > a.at(.acc).bytes);
    try t.expectError(error.Inkling2VisionLaunch, encode(&a, vc.max_image_tokens));
    try t.expectEqualStrings("an Inkling 2 CUDA image tower launch exceeds CUDA's grid or its kernel's 32-bit indices", vp.problem(error.Inkling2VisionLaunch).?);
}

test "Inkling 2 CUDA vision launches: rotary table indices pass at 16,777,215 tokens and refuse 16,777,216" {
    const c = try mini();
    const a = try arenaWith(&c, c.vision, 16_777_216);
    try encode(&a, 16_777_215);
    try t.expectError(error.Inkling2VisionLaunch, encode(&a, 16_777_216));
    const fits = try arenaWith(&c, c.vision, 16_777_215);
    try encode(&fits, 16_777_215);
}

test "Inkling 2 CUDA vision launches: the projector GELU grid follows the projection width at 256 tokens" {
    const c = try mini();
    var v = c.vision;
    v.proj_hidden = std.math.maxInt(i32);
    try encode(&try arenaWith(&c, v, 256), 256);
    v.proj_hidden = @as(u32, std.math.maxInt(i32)) + 1;
    try t.expectError(error.Inkling2VisionLaunch, encode(&try arenaWith(&c, v, 256), 256));
    v.proj_hidden = std.math.maxInt(u32);
    try encode(&try arenaWith(&c, v, 127), 127);
    try t.expectError(error.Inkling2VisionLaunch, encode(&try arenaWith(&c, v, 128), 128));
}

/// A step's launches by kernel, with its name; null when the step has no such launch.
fn find(list: []const vp.Step, what: []const u8, k: vp.Kernel) ?vp.Launch {
    for (list) |s| if (std.mem.eql(u8, s.what, what)) for (s.launches) |l| {
        if (l != null and l.?.kernel == k) return l.?;
    };
    return null;
}

test "Inkling 2 CUDA vision launches: Mini's 1024 tokens give each launch's grid and narrow index by hand" {
    const c = try mini();
    const a = try arenaWith(&c, c.vision, 1024);
    var steps: [vp.max_steps]vp.Step = undefined;
    const list = try vp.steps(&a, 1024, &steps);
    const want = [_]struct { []const u8, vp.Kernel, u64, u64, u64 }{
        .{ "embed", .embed, 4097, 1, 16383 },          .{ "ln_pre", .layer_norm, 4097, 1, 1024 },
        .{ "ln_1", .layer_norm, 4097, 1, 1024 },       .{ "qkv", .bias, 4097, 12, 3072 },
        .{ "rope", .rope, 4097, 1, 131_103 },          .{ "attention", .attention, 33, 16, 4223 },
        .{ "out_proj", .bias, 4097, 4, 1024 },         .{ "ls_1", .pointwise_gamma, 16388, 1, 1024 },
        .{ "ln_2", .layer_norm, 4097, 1, 1024 },       .{ "fc1", .pointwise, 65552, 1, 0 },
        .{ "fc1", .bias_act, 4097, 16, 4096 },         .{ "fc2", .bias, 4097, 4, 1024 },
        .{ "ls_2", .pointwise_gamma, 16388, 1, 1024 }, .{ "gelu", .pointwise, 16384, 1, 0 },
    };
    var n: usize = 0;
    for (list) |s| for (s.launches) |l| {
        n += @intFromBool(l != null);
    };
    try t.expectEqual(want.len, n);
    for (want) |w| {
        const l = find(list, w[0], w[1]) orelse return error.TestExpectedLaunch;
        try t.expectEqual(w[2], l.x);
        try t.expectEqual(w[3], l.y);
        try t.expectEqual(w[4], l.index);
        try t.expect(vp.launchable(l));
    }
    for ([_][]const u8{ "patch embedding", "proj_in", "proj_out" }) |gemm| {
        for (list) |s| if (std.mem.eql(u8, s.what, gemm)) try t.expect(s.launches[0] == null and s.launches[1] == null);
    }
}

test "Inkling 2 CUDA vision launches: at the largest budget the reviewed grids are exact and exactly seven refuse" {
    const c = try mini();
    const a = try arenaWith(&c, c.vision, vc.max_image_tokens);
    var steps: [vp.max_steps]vp.Step = undefined;
    const list = try vp.steps(&a, vc.max_image_tokens, &steps);
    try t.expectEqual(@as(u64, 8_589_934_576), find(list, "gelu", .pointwise).?.x);
    try t.expectEqual(@as(u64, 8_589_934_580), find(list, "ls_1", .pointwise_gamma).?.x);
    try t.expectEqual(@as(u64, 8_589_934_580), find(list, "ls_2", .pointwise_gamma).?.x);
    try t.expectEqual(@as(u64, 34_359_738_320), find(list, "fc1", .pointwise).?.x);
    try t.expectEqual(@as(u64, 68_719_476_639), find(list, "rope", .rope).?.index);
    try t.expectEqual(@as(u64, 8_589_934_575), find(list, "embed", .embed).?.index);
    try t.expectEqual(@as(u64, 2_147_483_708), find(list, "attention", .attention).?.index);
    try t.expectEqual(@as(u64, 16_777_216), find(list, "attention", .attention).?.x);
    var refused: [7][]const u8 = undefined;
    var n: usize = 0;
    for (list) |s| for (s.launches) |l| if (l != null and !vp.launchable(l.?)) {
        if (n < refused.len) refused[n] = s.what;
        n += 1;
    };
    try t.expectEqual(refused.len, n);
    const names = [_][]const u8{ "embed", "rope", "attention", "ls_1", "fc1", "ls_2", "gelu" };
    for (names, refused) |w, got| try t.expectEqualStrings(w, got);
}

test "Inkling 2 CUDA vision launches: each kernel's bound sits between the last passing and first refused budget" {
    const c = try mini();
    const a = try arenaWith(&c, c.vision, vc.max_image_tokens);
    const edges = [_]struct { []const u8, vp.Kernel, u32 }{
        .{ "rope", .rope, 16_777_215 },
        .{ "fc1", .pointwise, 33_554_431 },
        .{ "ls_1", .pointwise_gamma, 134_217_727 },
        .{ "ls_2", .pointwise_gamma, 134_217_727 },
        .{ "gelu", .pointwise, 134_217_727 },
        .{ "embed", .embed, 134_217_728 },
        .{ "attention", .attention, 536_870_895 },
    };
    var steps: [vp.max_steps]vp.Step = undefined;
    for (edges) |e| {
        try t.expect(vp.launchable(find(try vp.steps(&a, e[2], &steps), e[0], e[1]).?));
        try t.expect(!vp.launchable(find(try vp.steps(&a, e[2] + 1, &steps), e[0], e[1]).?));
    }
    for ([_]vp.Kernel{ .layer_norm, .bias, .bias_act }) |k| for (try vp.steps(&a, vc.max_image_tokens, &steps)) |s| {
        for (s.launches) |l| if (l != null and l.?.kernel == k) try t.expect(vp.launchable(l.?));
    };
}

test "Inkling 2 CUDA vision launches: check refuses each grid and index limit alone, first and second launch" {
    const c = try mini();
    const a = try arenaWith(&c, c.vision, 64);
    var steps: [vp.max_steps]vp.Step = undefined;
    const list = try vp.steps(&a, 64, &steps);
    try vp.check(&a, list);
    const Plant = struct { step: usize, slot: usize, x: u64, y: u64, index: u64, ok: bool };
    const plants = [_]Plant{
        .{ .step = 1, .slot = 0, .x = vp.max_grid_x, .y = 1, .index = 0, .ok = true },
        .{ .step = 1, .slot = 0, .x = vp.max_grid_x + 1, .y = 1, .index = 0, .ok = false },
        .{ .step = 1, .slot = 0, .x = 0, .y = 1, .index = 0, .ok = false },
        .{ .step = 6, .slot = 0, .x = 1, .y = vp.max_grid_y, .index = vp.max_index, .ok = true },
        .{ .step = 6, .slot = 0, .x = 1, .y = vp.max_grid_y + 1, .index = 0, .ok = false },
        .{ .step = 6, .slot = 0, .x = 1, .y = 0, .index = 0, .ok = false },
        .{ .step = 5, .slot = 0, .x = 1, .y = 1, .index = vp.max_index + 1, .ok = false },
        .{ .step = 10, .slot = 1, .x = 1, .y = vp.max_grid_y + 1, .index = 0, .ok = false },
        .{ .step = 10, .slot = 1, .x = 1, .y = 1, .index = vp.max_index + 1, .ok = false },
    };
    try t.expectEqualStrings("fc1", list[10].what);
    for (plants) |p| {
        var bad: [vp.max_steps]vp.Step = steps;
        const l = &bad[p.step].launches[p.slot].?;
        l.x = p.x;
        l.y = p.y;
        l.index = p.index;
        if (p.ok) try vp.check(&a, bad[0..list.len]) else try t.expectError(error.Inkling2VisionLaunch, vp.check(&a, bad[0..list.len]));
    }
}

test "Inkling 2 CUDA vision launches: the model's arithmetic is the tower's launch sites and kernels' int indices" {
    const anchors = [_]struct { []const u8, []const u8, usize }{
        .{ @embedFile("vision.zig"), "try go(t.k.embed, s, .{ .x = @intCast(R) }, 256, 0, &a);", 1 },
        .{ @embedFile("vision.zig"), "try go(t.k.rope, s, .{ .x = @intCast(R) }, 256, 0, &a);", 1 },
        .{ @embedFile("vision.zig"), "try go(", 2 },
        .{ @embedFile("vision.zig"), ", R, width, t.eps);", 3 },
        .{ @embedFile("vision.zig"), "try t.vk.", 6 },
        .{ @embedFile("vision.zig"), "try t.vk.pointwiseGamma(s, t.y, t.x, t.x, R * width, .none, ", 2 },
        .{ @embedFile("vision.zig"), "try t.vk.pointwise(s, t.p1, null, t.p1, T * t.proj_inter, .gelu);", 1 },
        .{ @embedFile("vision.zig"), "try vit.linear(&t.g, &t.vk, s, t.acc, ", 3 },
        .{ @embedFile("vision.zig"), "t.mid, R, mlp_inter, width, null, t.mid, .gelu);", 1 },
        .{ @embedFile("vision.zig"), "try t.fa.full(s, t.qkv, t.att, R, heads, head_dim, ", 1 },
        .{ @embedFile("vision.zig"), "try t.g.run(", 3 },
        .{ @embedFile("ink2v_vision_cu"), "constexpr int kThreads = 256;", 1 },
        .{ @embedFile("ink2v_vision_cu"), "const int r = blockIdx.x;", 2 },
        .{ @embedFile("ink2v_vision_cu"), "taps[p * 4 + t]", 1 },
        .{ @embedFile("ink2v_vision_cu"), "cs[r * kPairs + j], s = sn[r * kPairs + j]", 1 },
        .{ @embedFile("ink2v_vit_cu"), "constexpr int NT = 256;", 1 },
        .{ @embedFile("ink2v_vit_cu"), "const int c = blockIdx.y * NT + threadIdx.x;", 2 },
        .{ @embedFile("ink2v_vit_cu"), "const int64_t at = static_cast<int64_t>(blockIdx.x) * NT + threadIdx.x;", 3 },
        .{ @embedFile("ink2v_vit_norm"), "const int64_t at = static_cast<int64_t>(blockIdx.x) * D;", 1 },
        .{ @embedFile("ink2v_attn_cu"), "wrow = (blockIdx.x * WARPS + warp) * 16, last = W - 1, tiles = (W + BN - 1) / BN;", 1 },
        .{ @embedFile("ink2v_attn_cuh"), "constexpr int BN = 64", 1 },
        .{ @embedFile("ink2v_vit_zig"), "try go(k.pointwise_fn, s, blocks(count, threads), 1, &a);", 1 },
        .{ @embedFile("ink2v_vit_zig"), "try go(k.pointwise_gamma_fn, s, blocks(count, threads), 1, &a);", 1 },
        .{ @embedFile("ink2v_vit_zig"), "try go(k.bias_fn, s, rows, blocks(n, threads), &a);", 1 },
        .{ @embedFile("ink2v_vit_zig"), "try go(k.bias_act_fn, s, rows, blocks(n, threads), &a);", 1 },
        .{ @embedFile("ink2v_vit_zig"), ".grid = .{ .x = @intCast(x), .y = @intCast(y), .z = 1 }", 1 },
        .{ @embedFile("ink2v_vit_zig"), ".{ .dim = 64, .warps = 8 },", 1 },
        .{ @embedFile("ink2v_abi_zig"), "pub const Dim3 = extern struct { x: c_uint = 1, y: c_uint = 1, z: c_uint = 1 };", 1 },
    };
    for (anchors) |x| try t.expectEqual(x[2], std.mem.count(u8, x[0], x[1]));
}
