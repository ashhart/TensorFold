//! Inkling 2's HIP expert launches without a GPU: the grids, blocks and arguments a mock runtime records, and refusals.
const std = @import("std");
const hip = @import("hip");
const family = @import("inkling2_family");
const config = family.config;
const plan = family.plan;
const names = family.names;
const k = @import("hip_experts.zig");
const t = std.testing;

const Mock = struct {
    var grids: [8][3]u32 = undefined;
    var blocks: [8]u32 = undefined;
    var which: [8]usize = undefined;
    /// Each launch's int arguments: gate/up (k, n, topk, experts), down (k, n, experts), combine (n, topk, experts).
    var ints: [8][4]c_int = undefined;
    var count: usize = 0;
    fn launch(f: hip.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: hip.abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) hip.abi.Result {
        grids[count] = .{ gx, gy, gz };
        blocks[count] = bx;
        which[count] = @intFromPtr(f);
        const at: [2]usize = switch (which[count]) { // the first int argument and how many follow (fun ids in moe)
            2 => .{ 7, 4 },
            3 => .{ 5, 4 },
            4 => .{ 7, 3 },
            5 => .{ 5, 3 },
            6 => .{ 4, 3 },
            else => .{ 0, 0 },
        };
        ints[count] = @splat(-1);
        for (0..at[1]) |i| ints[count][i] = @as(*const c_int, @ptrCast(@alignCast(params.?[at[0] + i].?))).*;
        count += 1;
        return 0;
    }
};

fn fun(r: *const hip.Runtime, i: usize) hip.Function {
    return .{ .r = r, .handle = @ptrFromInt(i) };
}

fn mocked(r: *const hip.Runtime) k.Kernels {
    var kern: k.Kernels = undefined;
    kern.mod = .{ .r = r, .handle = null };
    kern.act_factors = fun(r, 1);
    return kern;
}

test "inkling2 experts hip: the factor proof covers all 65,536 bf16 inputs in 256 blocks of 256, and refuses none" {
    var r: hip.Runtime = undefined;
    r.api.hipModuleLaunchKernel = Mock.launch;
    const kern = mocked(&r);
    const s: hip.Stream = .{ .r = &r, .handle = @ptrFromInt(32) };
    Mock.count = 0;
    try k.actFactors(&kern, s, 0, 0, 0, k.factor_inputs, false);
    try k.actFactors(&kern, s, 0, 0, 0, 257, true);
    try t.expectError(error.Inkling2ExpertsShape, k.actFactors(&kern, s, 0, 0, 0, 0, false));
    try t.expectEqual(@as(usize, 2), Mock.count);
    try t.expectEqual([3]u32{ 256, 1, 1 }, Mock.grids[0]);
    try t.expectEqual([3]u32{ 2, 1, 1 }, Mock.grids[1]);
    try t.expectEqual([2]u32{ 256, 256 }, Mock.blocks[0..2].*);
    try t.expectEqual([2]usize{ 1, 1 }, Mock.which[0..2].*);
}

fn moe(r: *const hip.Runtime) k.Kernels {
    var kern = mocked(r);
    kern.nvfp4_down = fun(r, 4);
    kern.mxfp8_down = fun(r, 5);
    kern.nvfp4_gu = fun(r, 2);
    kern.mxfp8_gu = fun(r, 3);
    kern.combine = fun(r, 6);
    return kern;
}

const nv: k.Weights = .{ .format = .nvfp4, .codes = 0x1000, .scales = 0x2000, .amax = 0x3000, .den = 0x4000 };
const mx: k.Weights = .{ .format = .mxfp8, .codes = 0x1000, .scales = 0x2000 };
const E = error.Inkling2ExpertsShape;

fn stream(r: *hip.Runtime) hip.Stream {
    r.api.hipModuleLaunchKernel = Mock.launch;
    Mock.count = 0;
    return .{ .r = r, .handle = @ptrFromInt(32) };
}

test "inkling2 experts hip: down launches 256 threads a block of 64 outputs and route, over each route's activations" {
    var r: hip.Runtime = undefined;
    const s = stream(&r);
    const kern = moe(&r);
    try k.down(&kern, s, nv, 0, 0, 0, k.mini.down(2));
    try k.down(&kern, s, mx, 0, 0, 0, .{ .rows = 1, .n = 1, .k = 32, .topk = k.mini.topk, .experts = k.mini.experts });
    try t.expectEqual(@as(usize, 2), Mock.count);
    try t.expectEqual([2]usize{ 4, 5 }, Mock.which[0..2].*);
    try t.expectEqual([3]u32{ 36, 16, 1 }, Mock.grids[0]);
    try t.expectEqual([3]u32{ 1, 8, 1 }, Mock.grids[1]);
    try t.expectEqual([2]u32{ 256, 256 }, Mock.blocks[0..2].*);
    try t.expectEqual([4]c_int{ 1152, 2304, 128, -1 }, Mock.ints[0]);
}

test "inkling2 experts hip: down refuses reductions past 2,304 or off the format's group, misaligned codes, empty calls" {
    var r: hip.Runtime = undefined;
    const s = stream(&r);
    const kern = moe(&r);
    const m = k.mini.down(1);
    try t.expectError(error.UnsupportedExpertWidth, k.down(&kern, s, nv, 0, 0, 0, with(m, .k, k.max_k + 32)));
    try t.expectError(E, k.down(&kern, s, nv, 0, 0, 0, with(m, .k, 24))); // not whole 16-input groups
    try t.expectError(E, k.down(&kern, s, mx, 0, 0, 0, with(m, .k, 48))); // not whole 32-input groups
    try t.expectError(E, k.down(&kern, s, mx, 0, 0, 0, with(m, .rows, 0)));
    try t.expectError(E, k.down(&kern, s, mx, 0, 0, 0, with(m, .n, 0)));
    try t.expectError(E, k.down(&kern, s, mx, 0, 0, 0, with(m, .rows, 8192))); // 65,536 routes
    var odd = mx;
    odd.codes += 8; // MXFP8 rows load 16 bytes at a time
    try t.expectError(error.Inkling2ExpertsAlign, k.down(&kern, s, odd, 0, 0, 0, m));
    var odd_nv = nv;
    odd_nv.codes += 4; // NVFP4 rows load 8 bytes at a time
    try t.expectError(error.Inkling2ExpertsAlign, k.down(&kern, s, odd_nv, 0, 0, 0, m));
    var bare = nv;
    bare.amax = 0; // NVFP4 needs its amax and denominator
    try t.expectError(E, k.down(&kern, s, bare, 0, 0, 0, m));
    try t.expectEqual(@as(usize, 0), Mock.count);
    odd_nv.codes += 4; // eight bytes in: aligned again
    try k.down(&kern, s, odd_nv, 0, 0, 0, m);
    try t.expectEqual(@as(usize, 1), Mock.count);
}

test "inkling2 experts hip: gate/up and down refuse activations off 16 bytes, which a lane loads eight at a time" {
    var r: hip.Runtime = undefined;
    const s = stream(&r);
    const kern = moe(&r);
    for ([_]u64{ 2, 8 }) |x| for ([_]k.Weights{ nv, mx }) |w| {
        try t.expectError(error.Inkling2ExpertsAlign, k.gateUp(&kern, s, w, x, 0, 0, k.mini.gateUp(1)));
        try t.expectError(error.Inkling2ExpertsAlign, k.down(&kern, s, w, x, 0, 0, k.mini.down(1)));
    };
    try t.expectEqual(@as(usize, 0), Mock.count);
    try k.gateUp(&kern, s, nv, 0x10, 0, 0, k.mini.gateUp(1));
    try k.down(&kern, s, mx, 0x30, 0, 0, k.mini.down(1));
    try t.expectEqual(@as(usize, 2), Mock.count);
}

test "inkling2 experts hip: a control's launch runs its planted-order kernel on the served kernel's grid and block" {
    var r: hip.Runtime = undefined;
    const s = stream(&r);
    var kern = moe(&r);
    for (&kern.controls, 0..) |*set, p| for (set, 0..) |*f, o| {
        f.* = fun(&r, 100 + 10 * p + o);
    };
    try k.gateUpAs(&kern, s, .serial, nv, 0, 0, 0, k.mini.gateUp(1));
    try k.gateUpAs(&kern, s, .unfused, mx, 0, 0, 0, k.mini.gateUp(1));
    try k.downAs(&kern, s, .w32, nv, 0, 0, 0, k.tiny_mini.down(2));
    try k.downAs(&kern, s, .right_join, mx, 0, 0, 0, k.tiny_mini.down(2));
    try k.gateUpAs(&kern, s, .served, nv, 0, 0, 0, k.mini.gateUp(1));
    try t.expectEqual(@as(usize, 5), Mock.count);
    try t.expectEqual([5]usize{ 100, 115, 121, 134, 2 }, Mock.which[0..5].*);
    for ([_]usize{ 0, 1, 4 }) |i| try t.expectEqual([3]u32{ 18, 8, 1 }, Mock.grids[i]);
    for ([_]usize{ 2, 3 }) |i| try t.expectEqual([3]u32{ 4, 8, 1 }, Mock.grids[i]);
    for (Mock.blocks[0..5]) |b| try t.expectEqual(@as(u32, 256), b);
    try t.expectError(error.UnsupportedExpertWidth, k.downAs(&kern, s, .quarters, nv, 0, 0, 0, with(k.mini.down(1), .k, k.max_k + 32)));
    try t.expectEqual(@as(usize, 5), Mock.count);
}

test "inkling2 experts hip: gate/up launches 256 threads a block of 64 outputs and route, as down does" {
    var r: hip.Runtime = undefined;
    const s = stream(&r);
    const kern = moe(&r);
    try k.gateUp(&kern, s, nv, 0, 0, 0, k.mini.gateUp(1));
    try k.gateUp(&kern, s, mx, 0, 0, 0, .{ .rows = 3, .n = 65, .k = 64, .topk = k.mini.topk, .experts = k.mini.experts });
    try t.expectEqual(@as(usize, 2), Mock.count);
    try t.expectEqual([2]usize{ 2, 3 }, Mock.which[0..2].*);
    try t.expectEqual([3]u32{ 18, 8, 1 }, Mock.grids[0]);
    try t.expectEqual([3]u32{ 2, 24, 1 }, Mock.grids[1]);
    try t.expectEqual([2]u32{ 256, 256 }, Mock.blocks[0..2].*);
    try t.expectEqual([4]c_int{ 2304, 1152, 8, 128 }, Mock.ints[0]);
}

test "inkling2 experts hip: gate/up refuses what down refuses, before any launch" {
    var r: hip.Runtime = undefined;
    const s = stream(&r);
    const kern = moe(&r);
    const m = k.mini.gateUp(1);
    try t.expectError(error.UnsupportedExpertWidth, k.gateUp(&kern, s, nv, 0, 0, 0, with(m, .k, k.max_k + 32)));
    try t.expectError(E, k.gateUp(&kern, s, nv, 0, 0, 0, with(m, .k, 24)));
    try t.expectError(E, k.gateUp(&kern, s, mx, 0, 0, 0, with(m, .n, 0)));
    try t.expectError(E, k.gateUp(&kern, s, mx, 0, 0, 0, with(m, .rows, 8192))); // 65,536 routes
    var odd = mx;
    odd.codes += 8;
    try t.expectError(error.Inkling2ExpertsAlign, k.gateUp(&kern, s, odd, 0, 0, 0, m));
    var bare = nv;
    bare.den = 0;
    try t.expectError(E, k.gateUp(&kern, s, bare, 0, 0, 0, m));
    try t.expectEqual(@as(usize, 0), Mock.count);
}

test "inkling2 experts hip: the combine launches a block a 64 outputs and token, and refuses no slots or more than 16" {
    var r: hip.Runtime = undefined;
    const s = stream(&r);
    const kern = moe(&r);
    const m = k.mini.combine(1);
    try t.expectError(error.UnsupportedExpertTopk, k.combine(&kern, s, 0, 0, 0, 0, with(m, .topk, k.max_topk + 1)));
    try t.expectError(E, k.combine(&kern, s, 0, 0, 0, 0, with(m, .topk, 0)));
    try t.expectError(E, k.combine(&kern, s, 0, 0, 0, 0, with(m, .rows, 65536)));
    try t.expectEqual(@as(usize, 0), Mock.count);
    try k.combine(&kern, s, 0, 0, 0, 0, k.mini.combine(2048));
    try t.expectEqual(@as(usize, 1), Mock.count);
    try t.expectEqual(@as(usize, 6), Mock.which[0]);
    try t.expectEqual([3]u32{ 36, 2048, 1 }, Mock.grids[0]);
    try t.expectEqual(@as(u32, 64), Mock.blocks[0]);
    try t.expectEqual([4]c_int{ 2304, 8, 128, -1 }, Mock.ints[0]);
}

/// `c` with one field set: a call just outside, or just at, a bound.
fn with(c: k.Call, comptime field: std.meta.FieldEnum(k.Call), v: u32) k.Call {
    var x = c;
    @field(x, @tagName(field)) = v;
    return x;
}

test "inkling2 experts hip: tiny-inkling2-mini's launches carry its widths, 4 routes a token and 16 experts" {
    var r: hip.Runtime = undefined;
    const s = stream(&r);
    const kern = moe(&r);
    const g = k.tiny_mini;
    try k.gateUp(&kern, s, nv, 0, 0, 0, g.gateUp(3));
    try k.gateUp(&kern, s, mx, 0, 0, 0, g.gateUp(3));
    try k.down(&kern, s, nv, 0, 0, 0, g.down(3));
    try k.down(&kern, s, mx, 0, 0, 0, g.down(3));
    try k.combine(&kern, s, 0, 0, 0, 0, g.combine(3));
    try t.expectEqual(@as(usize, 5), Mock.count);
    try t.expectEqual([5]usize{ 2, 3, 4, 5, 6 }, Mock.which[0..5].*);
    for (Mock.grids[0..4]) |grid| try t.expectEqual([3]u32{ 4, 12, 1 }, grid); // 256 outputs in 4 blocks, 12 routes
    try t.expectEqual([3]u32{ 4, 3, 1 }, Mock.grids[4]);
    for (Mock.ints[0..2]) |a| try t.expectEqual([4]c_int{ 256, 256, 4, 16 }, a);
    for (Mock.ints[2..4]) |a| try t.expectEqual([4]c_int{ 256, 256, 16, -1 }, a);
    try t.expectEqual([4]c_int{ 256, 4, 16, -1 }, Mock.ints[4]);
}

test "inkling2 experts hip: each launch refuses by name a reduction or output past 2,304, top-k past 16, experts past i32" {
    var r: hip.Runtime = undefined;
    const s = stream(&r);
    const kern = moe(&r);
    const gu = k.mini.gateUp(1);
    const dn = k.mini.down(1);
    const cb = k.mini.combine(1);
    const big = k.max_experts + 1;
    for ([_]k.Weights{ nv, mx }) |w| {
        try t.expectError(error.UnsupportedExpertWidth, k.gateUp(&kern, s, w, 0, 0, 0, with(gu, .k, k.max_k + 32)));
        try t.expectError(error.UnsupportedExpertWidth, k.gateUp(&kern, s, w, 0, 0, 0, with(gu, .n, k.max_k + 1)));
        try t.expectError(error.UnsupportedExpertTopk, k.gateUp(&kern, s, w, 0, 0, 0, with(gu, .topk, k.max_topk + 1)));
        try t.expectError(error.UnsupportedExpertCount, k.gateUp(&kern, s, w, 0, 0, 0, with(gu, .experts, big)));
        try t.expectError(error.UnsupportedExpertWidth, k.down(&kern, s, w, 0, 0, 0, with(dn, .k, k.max_k + 32)));
        try t.expectError(error.UnsupportedExpertWidth, k.down(&kern, s, w, 0, 0, 0, with(dn, .n, k.max_k + 1)));
        try t.expectError(error.UnsupportedExpertTopk, k.down(&kern, s, w, 0, 0, 0, with(dn, .topk, k.max_topk + 1)));
        try t.expectError(error.UnsupportedExpertCount, k.down(&kern, s, w, 0, 0, 0, with(dn, .experts, big)));
    }
    try t.expectError(error.UnsupportedExpertWidth, k.combine(&kern, s, 0, 0, 0, 0, with(cb, .n, k.max_k + 1)));
    try t.expectError(error.UnsupportedExpertCount, k.combine(&kern, s, 0, 0, 0, 0, with(cb, .experts, big)));
    try t.expectEqual(@as(usize, 0), Mock.count);
    // each bound itself is served
    try k.gateUp(&kern, s, nv, 0, 0, 0, with(with(with(gu, .n, k.max_k), .topk, k.max_topk), .experts, k.max_experts));
    try k.down(&kern, s, mx, 0, 0, 0, with(with(dn, .k, k.max_k), .topk, k.max_topk));
    try k.combine(&kern, s, 0, 0, 0, 0, with(with(cb, .n, k.max_k), .topk, k.max_topk));
    try t.expectEqual(@as(usize, 3), Mock.count);
    try t.expectEqual([4]c_int{ 2304, 2304, 16, std.math.maxInt(i32) }, Mock.ints[0]);
}

fn parse(json: []const u8) !config.Text {
    var why: config.Why = .{};
    return (try config.parse(t.allocator, json, &why)).text;
}

/// Each layer's expert format from a folded model header, as names.precisions reads the w13 tensors.
fn formats(header: []const u8, tag: []const u8, layers: comptime_int) ![layers]k.Format {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const entries = try family.names_test.unfold(arena.allocator(), header, tag);
    var prec: [layers]plan.Precision = undefined;
    try names.precisions(entries, layers, &prec);
    var out: [layers]k.Format = undefined;
    var why: config.Why = .{};
    for (prec, &out, 0..) |p, *f, i| f.* = try k.layerFormat(p, @intCast(i), &why);
    return out;
}

test "inkling2 experts hip: Mini's config and header give hidden 2,304, width 1,152, 128 experts, top-8, NVFP4 to layer 19" {
    const text = try parse(@embedFile("fixtures/mini_config.json"));
    var why: config.Why = .{};
    try t.expectEqual(k.mini, try k.geometry(&text, &why));
    try t.expectEqual(@as(usize, 0), why.len);
    const f = try formats(@embedFile("fixtures/mini_model_header.txt"), "inkling2-mini-model", 24);
    for (f, 0..) |x, i| try t.expectEqual(if (i < 20) k.Format.nvfp4 else k.Format.mxfp8, x);
}

test "inkling2 experts hip: tiny-inkling2-mini's config and header give 256 by 256, 16 experts, top-4, NVFP4 to layer 13" {
    const text = try parse(@embedFile("fixtures/tiny_mini_config.json"));
    var why: config.Why = .{};
    const g = try k.geometry(&text, &why);
    try t.expectEqual(k.tiny_mini, g);
    try t.expectEqual(@as(usize, 0), why.len);
    try t.expectEqual(k.Call{ .rows = 2, .n = 256, .k = 256, .topk = 4, .experts = 16 }, g.gateUp(2));
    try t.expectEqual(k.Call{ .rows = 2, .n = 256, .k = 256, .topk = 4, .experts = 16 }, g.down(2));
    try t.expectEqual(k.Call{ .rows = 2, .n = 256, .k = 0, .topk = 4, .experts = 16 }, g.combine(2));
    const f = try formats(@embedFile("fixtures/tiny_mini_model_header.txt"), "inkling2-tiny-mini-model", 18);
    for (f, 0..) |x, i| try t.expectEqual(if (i < 14) k.Format.nvfp4 else k.Format.mxfp8, x);
}

test "inkling2 experts hip: hidden_size or intermediate_size past 2,304 is refused by name, naming it and the bound" {
    const mini = try parse(@embedFile("fixtures/mini_config.json"));
    for ([_][2]u32{ .{ 2336, 1152 }, .{ 4096, 1152 }, .{ 2304, 2336 } }) |w| {
        var text = mini;
        text.hidden = w[0];
        text.expert_inter = w[1];
        var why: config.Why = .{};
        try t.expectError(error.UnsupportedExpertWidth, k.geometry(&text, &why));
        var want: [128]u8 = undefined;
        const which = if (w[0] > k.max_k) "hidden_size" else "intermediate_size";
        const msg = try std.fmt.bufPrint(&want, "{s} {d} is past 2304, the widest reduction and output the HIP expert kernels take", .{ which, @max(w[0], w[1]) });
        try t.expectEqualStrings(msg, why.text());
    }
    var text = mini;
    text.expert_inter = k.max_k; // the bound itself is served
    var why: config.Why = .{};
    try t.expectEqual(@as(u32, k.max_k), (try k.geometry(&text, &why)).width);
}

test "inkling2 experts hip: num_experts_per_tok past 16 and n_routed_experts past i32 are refused by name" {
    const mini = try parse(@embedFile("fixtures/mini_config.json"));
    var text = mini;
    text.topk = k.max_topk + 1;
    var why: config.Why = .{};
    try t.expectError(error.UnsupportedExpertTopk, k.geometry(&text, &why));
    try t.expectEqualStrings("num_experts_per_tok 17 is past 16, the most routes a token the HIP expert kernels take", why.text());
    text.topk = k.max_topk;
    try t.expectEqual(@as(u32, k.max_topk), (try k.geometry(&text, &why)).topk);
    text = mini;
    text.experts = k.max_experts + 1;
    try t.expectError(error.UnsupportedExpertCount, k.geometry(&text, &why));
    try t.expectEqualStrings("n_routed_experts 2147483648 is past 2147483647, the HIP expert kernels' 32-bit signed expert ids", why.text());
}

test "inkling2 experts hip: a softcap other than the activation's 4 and 25 is refused by name, naming both" {
    const mini = try parse(@embedFile("fixtures/mini_config.json"));
    var text = mini;
    text.gate_cap = 5;
    var why: config.Why = .{};
    try t.expectError(error.UnsupportedExpertSoftcap, k.geometry(&text, &why));
    try t.expectEqualStrings("mlp_gate_softcap 5 is not 4, the softcap the HIP experts' activation is built with", why.text());
    text = mini;
    text.up_cap = 30;
    try t.expectError(error.UnsupportedExpertSoftcap, k.geometry(&text, &why));
    try t.expectEqualStrings("mlp_up_softcap 30 is not 25, the softcap the HIP experts' activation is built with", why.text());
}

test "inkling2 experts hip: a layer whose experts are EXL3, TFQ3 or TFQ5 is refused by name" {
    var why: config.Why = .{};
    try t.expectError(error.UnsupportedExpertFormat, k.layerFormat(.exl3, 7, &why));
    try t.expectEqualStrings("layer 7's experts are exl3: the HIP expert kernels read NVFP4 and MXFP8 only", why.text());
    try t.expectError(error.UnsupportedExpertFormat, k.layerFormat(.tfq3, 0, &why));
    try t.expectEqualStrings("layer 0's experts are tfq3: the HIP expert kernels read NVFP4 and MXFP8 only", why.text());
    try t.expectError(error.UnsupportedExpertFormat, k.layerFormat(.tfq5, 5, &why));
    try t.expectEqualStrings("layer 5's experts are tfq5: the HIP expert kernels read NVFP4 and MXFP8 only", why.text());
    try t.expectEqual(k.Format.nvfp4, try k.layerFormat(.nvfp4, 0, &why));
    try t.expectEqual(k.Format.mxfp8, try k.layerFormat(.mxfp8, 23, &why));
}
