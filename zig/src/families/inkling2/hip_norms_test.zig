//! Inkling 2's HIP norm and residual launches without a GPU: geometry, grids, arguments and refusals.
const std = @import("std");
const hip = @import("hip");
const config = @import("inkling2_family").config;
const k = @import("hip_norms.zig");
const t = std.testing;

const Mock = struct {
    /// The byte size of each argument of the next launches, in order.
    var sizes: []const usize = &.{};
    var grids: [32][3]u32 = undefined;
    var blocks: [32]u32 = undefined;
    var which: [32]usize = undefined;
    var args: [32][6][@sizeOf(k.Args)]u8 = undefined;
    var count: usize = 0;
    fn launch(f: hip.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: hip.abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) hip.abi.Result {
        const p = params.?;
        grids[count] = .{ gx, gy, gz };
        blocks[count] = bx;
        which[count] = @intFromPtr(f);
        for (&args[count]) |*a| a.* = @splat(0);
        for (sizes, 0..) |n, i| {
            const at: [*]const u8 = @ptrCast(p[i].?);
            @memcpy(args[count][i][0..n], at[0..n]);
        }
        count += 1;
        return 0;
    }

    fn int(launch_at: usize, arg: usize) u64 {
        return std.mem.readInt(u64, args[launch_at][arg][0..8], .little);
    }

    fn mixArgs(launch_at: usize) k.Args {
        return std.mem.bytesToValue(k.Args, args[launch_at][0][0..@sizeOf(k.Args)]);
    }
};

const embed_args = [_]usize{ 8, 8, 8, 8, 4, 4 };
const mix_args = [_]usize{@sizeOf(k.Args)};

fn mocked(r: *hip.Runtime, sizes: []const usize) k.Kernels {
    r.api.hipModuleLaunchKernel = Mock.launch;
    Mock.count = 0;
    Mock.sizes = sizes;
    var kern: k.Kernels = undefined;
    kern.mod = .{ .r = r, .handle = null };
    for (&kern.fns, 0..) |*f, i| f.* = .{ .r = r, .handle = @ptrFromInt(10 + i) };
    return kern;
}

fn stream(r: *const hip.Runtime) hip.Stream {
    return .{ .r = r, .handle = @ptrFromInt(32) };
}

fn parsed(comptime path: []const u8) !config.Text {
    var why: config.Why = .{};
    return (try config.parse(t.allocator, @embedFile(path), &why)).text;
}

fn has(why: *const config.Why, part: []const u8) !void {
    if (std.mem.indexOf(u8, why.text(), part) == null) {
        std.debug.print("\"{s}\" is not in \"{s}\"\n", .{ part, why.text() });
        return error.TestExpectedEqual;
    }
}

const eps: f32 = @floatCast(@as(f64, 1e-6));

test "inkling2 norms hip: Mini's config gives hidden 2,304, rms_norm_eps 1e-6 and residuals of up to 4 blocks and the partial" {
    const text = try parsed("fixtures/mini_config.json");
    var why: config.Why = .{};
    const want: k.Geometry = .{ .hidden = 2304, .eps = eps, .sources = 5 };
    try t.expectEqual(want, try k.geometry(&text, &why));
}

test "inkling2 norms hip: tiny-inkling2-mini's config gives hidden 256, rms_norm_eps 1e-6 and residuals of up to 3 blocks and the partial" {
    const text = try parsed("fixtures/tiny_mini_config.json");
    var why: config.Why = .{};
    const want: k.Geometry = .{ .hidden = 256, .eps = eps, .sources = 4 };
    try t.expectEqual(want, try k.geometry(&text, &why));
}

test "inkling2 norms hip: the geometry follows the config's rms_norm_eps, its block size and any hidden size of whole 256s" {
    const base = @embedFile("fixtures/tiny_mini_config.json");
    const json = try std.mem.replaceOwned(u8, t.allocator, base, "\"rms_norm_eps\": 1e-06", "\"rms_norm_eps\": 0.25");
    defer t.allocator.free(json);
    var why: config.Why = .{};
    var text = (try config.parse(t.allocator, json, &why)).text;
    try t.expectEqual(@as(f32, 0.25), (try k.geometry(&text, &why)).eps);
    text.block = 3; // 18 layers in blocks of 3: six completed blocks
    const want: k.Geometry = .{ .hidden = 256, .eps = 0.25, .sources = 7 };
    try t.expectEqual(want, try k.geometry(&text, &why));
    text.hidden = 512;
    try t.expectEqual(@as(u32, 512), (try k.geometry(&text, &why)).hidden);
}

test "inkling2 norms hip: a hidden size that is not a multiple of 256 is refused by name, naming the field, its value and the step" {
    var text = try parsed("fixtures/mini_config.json");
    text.hidden = 2336; // a multiple of 32, which config.zig takes
    var why: config.Why = .{};
    try t.expectError(error.UnsupportedNormsHidden, k.geometry(&text, &why));
    try has(&why, "hidden_size 2336 ");
    try has(&why, "not a multiple of 256");
    try has(&why, "HIP-RMS-W32");
}

test "inkling2 norms hip: a zero block size or more than eight completed blocks is refused by name" {
    var text = try parsed("fixtures/mini_config.json");
    var why: config.Why = .{};
    text.block = 0;
    try t.expectError(error.UnsupportedNormsSources, k.geometry(&text, &why));
    try has(&why, "block size 0");
    text.block = 2; // 24 layers in blocks of 2: twelve completed blocks, past max_blocks (8)
    try t.expectError(error.UnsupportedNormsSources, k.geometry(&text, &why));
    try has(&why, "12 completed blocks");
}

test "inkling2 norms hip: HIP-RETRIEVE-W32's scale is binary32(1 / sqrt(hidden)): 1/48 for Mini, 1/16 for tiny-inkling2-mini" {
    try t.expectEqual(@as(f32, @floatCast(@as(f64, 1.0) / 48.0)), k.queryScale(2304));
    try t.expectEqual(@as(f32, 1.0 / 16.0), k.queryScale(256));
    try t.expectEqual(@as(f32, @floatCast(1 / @sqrt(@as(f64, 512)))), k.queryScale(512));
}

test "inkling2 norms hip: the group's launches are each kernel's served symbol, then its controls, 22 in all" {
    try t.expectEqual(@as(usize, 22), k.names.len);
    try t.expectEqualStrings("tf_ink2_embed", k.names[0]);
    try t.expectEqualStrings("tf_ink2_embed_ctl_serial_rho", k.names[1]);
    try t.expectEqualStrings("tf_ink2_ar", k.names[4]);
    try t.expectEqualStrings("tf_ink2_ar_ctl_eps_fixed", k.names[13]);
    try t.expectEqualStrings("tf_ink2_mix", k.names[14]);
    try t.expectEqualStrings("tf_ink2_mix_ctl_no_norm", k.names[20]);
    try t.expectEqual(@as(?usize, 14), k.index(.mix, .served));
    try t.expectEqual(@as(?usize, null), k.index(.embed, .serial_dot));
    try t.expectEqual(@as(?usize, null), k.index(.ar, .no_norm));
}

fn embedCall() k.Embed {
    return .{ .ids = 0x1000, .table = 0x10000, .weight = 0x20000, .out = 0x30000, .rows = 1, .hidden = 2304, .eps = eps };
}

test "inkling2 norms hip: an embedding launches a block of 256 a row with its ids, table, weight, out, hidden and eps" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &embed_args);
    const s = stream(&r);
    try k.embed(&kern, s, embedCall());
    var big = embedCall();
    big.rows = k.max_rows;
    big.hidden = 256;
    big.eps = 0.25;
    try k.embed(&kern, s, big);
    try t.expectEqual(@as(usize, 2), Mock.count);
    try t.expectEqual([3]u32{ 1, 1, 1 }, Mock.grids[0]);
    try t.expectEqual([3]u32{ 2048, 1, 1 }, Mock.grids[1]);
    for (Mock.blocks[0..2]) |b| try t.expectEqual(@as(u32, k.threads), b);
    for ([_]u64{ 0x1000, 0x10000, 0x20000, 0x30000 }, 0..) |v, i| try t.expectEqual(v, Mock.int(0, i));
    try t.expectEqual(@as(u64, 2304), Mock.int(0, 4) & 0xffffffff);
    try t.expectEqual(@as(u64, @as(u32, @bitCast(eps))), Mock.int(0, 5) & 0xffffffff);
    try t.expectEqual(@as(u64, 256), Mock.int(1, 4) & 0xffffffff);
    try t.expectEqual(@as(u64, @as(u32, @bitCast(@as(f32, 0.25)))), Mock.int(1, 5) & 0xffffffff);
    try t.expectEqual(@as(usize, 10), Mock.which[0]);
}

test "inkling2 norms hip: an embedding of no rows or past 2,048, or without its buffers, is refused by shape, a width off 256 by name" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &embed_args);
    const s = stream(&r);
    var bad: [6]k.Embed = @splat(embedCall());
    bad[0].rows = 0;
    bad[1].rows = k.max_rows + 1;
    bad[2].ids = 0;
    bad[3].table = 0;
    bad[4].weight = 0;
    bad[5].out = 0;
    for (bad) |x| try t.expectError(error.Inkling2NormsShape, k.embed(&kern, s, x));
    for ([_]u32{ 0, 2336, 128 }) |h| {
        var x = embedCall();
        x.hidden = h;
        try t.expectError(error.UnsupportedNormsHidden, k.embed(&kern, s, x));
    }
    try t.expectEqual(@as(usize, 0), Mock.count);
}

test "inkling2 norms hip: an embedding's ids off 4 bytes, or its table, weight or out off 16, are refused by alignment" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &embed_args);
    const s = stream(&r);
    inline for ([_][]const u8{ "ids", "table", "weight", "out" }, [_]u64{ 2, 8, 8, 8 }) |name, off| {
        var x = embedCall();
        @field(x, name) += off;
        try t.expectError(error.Inkling2NormsAlign, k.embed(&kern, s, x));
    }
    try t.expectEqual(@as(usize, 0), Mock.count);
    var ok = embedCall();
    ok.ids += 4;
    try k.embed(&kern, s, ok);
    try t.expectEqual(@as(usize, 1), Mock.count);
}

const four_blocks = [_]u64{ 0x10000, 0x20000, 0x30000, 0x40000 };

/// Mini's global layer's attention residual: four blocks and the bf16 partial against its three queries.
fn globalCall() k.Mix {
    return .{ .blocks = &four_blocks, .partial = 0x50000, .partial_bf16 = true, .query = 0x60000, .norms = .{ 0x70000, 0x71000, 0x72000 }, .out = 0x80000, .nq = 3, .rows = 1, .hidden = 2304, .eps = eps };
}

test "inkling2 norms hip: a residual launches a block of 256 a row with its sources, queries, norms, eps and the query scale" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &mix_args);
    const s = stream(&r);
    try k.ar(&kern, s, globalCall());
    try k.mix(&kern, s, globalCall());
    var mlp = globalCall();
    mlp.blocks = four_blocks[0..1];
    mlp.partial_bf16 = false;
    mlp.nq = 1;
    mlp.rows = k.max_rows;
    mlp.hidden = 256;
    mlp.eps = 0.25;
    try k.mix(&kern, s, mlp);
    try t.expectEqual(@as(usize, 3), Mock.count);
    try t.expectEqual([3]u32{ 1, 1, 1 }, Mock.grids[0]);
    try t.expectEqual([3]u32{ 2048, 1, 1 }, Mock.grids[2]);
    for (Mock.blocks[0..3]) |b| try t.expectEqual(@as(u32, k.threads), b);
    try t.expectEqual(@as(usize, 10 + 4), Mock.which[0]);
    try t.expectEqual(@as(usize, 10 + 14), Mock.which[1]);
    const g = Mock.mixArgs(0);
    try t.expectEqualSlices(u64, &four_blocks, g.blocks[0..4]);
    for (g.blocks[4..]) |b| try t.expectEqual(@as(u64, 0), b); // unused blocks are zero
    try t.expectEqual(@as(u64, 0x50000), g.partial);
    try t.expectEqual(@as(u64, 0x60000), g.query);
    try t.expectEqual([3]u64{ 0, 0, 0 }, g.norms); // the raw residual reads no norm
    try t.expectEqual([3]u64{ 0x70000, 0x71000, 0x72000 }, Mock.mixArgs(1).norms);
    try t.expectEqual(@as(u64, 0x80000), g.out);
    try t.expectEqual([5]i32{ 4, 1, 3, 1, 2304 }, [5]i32{ g.n_blocks, g.partial_bf16, g.nq, g.rows, g.hidden });
    try t.expectEqual(eps, g.eps);
    try t.expectEqual(k.queryScale(2304), g.scale);
    const m = Mock.mixArgs(2);
    try t.expectEqual([5]i32{ 1, 0, 1, 2048, 256 }, [5]i32{ m.n_blocks, m.partial_bf16, m.nq, m.rows, m.hidden });
    try t.expectEqual(@as(f32, 0.25), m.eps);
    try t.expectEqual(@as(f32, 1.0 / 16.0), m.scale);
}

test "inkling2 norms hip: a mix with query 0 norms the partial alone: one query, no blocks, its first norm" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &mix_args);
    const s = stream(&r);
    var x = globalCall();
    x.blocks = &.{};
    x.query = 0;
    x.nq = 1;
    x.norms = .{ 0x70000, 0, 0 };
    try k.mix(&kern, s, x);
    try t.expectEqual(@as(usize, 1), Mock.count);
    const g = Mock.mixArgs(0);
    try t.expectEqual(@as(u64, 0), g.query);
    try t.expectEqual([3]i32{ 0, 1, 1 }, [3]i32{ g.n_blocks, g.nq, g.rows });
    var with_blocks = x;
    with_blocks.blocks = four_blocks[0..1]; // query 0 reads the partial alone
    try t.expectError(error.Inkling2NormsShape, k.mix(&kern, s, with_blocks));
    var three = x;
    three.nq = 3;
    try t.expectError(error.Inkling2NormsShape, k.mix(&kern, s, three));
    try t.expectError(error.Inkling2NormsShape, k.ar(&kern, s, x)); // the raw residual needs its queries
    try t.expectEqual(@as(usize, 1), Mock.count);
}

test "inkling2 norms hip: a residual of more than 8 blocks is refused by name, and no query or more than 3 by name" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &mix_args);
    const s = stream(&r);
    const nine: [9]u64 = @splat(0x10000);
    var x = globalCall();
    x.blocks = &nine;
    try t.expectError(error.UnsupportedNormsSources, k.ar(&kern, s, x));
    try t.expectError(error.UnsupportedNormsSources, k.mix(&kern, s, x));
    for ([_]u32{ 0, 4 }) |nq| {
        var y = globalCall();
        y.nq = nq;
        try t.expectError(error.UnsupportedNormsQueries, k.ar(&kern, s, y));
        try t.expectError(error.UnsupportedNormsQueries, k.mix(&kern, s, y));
    }
    try t.expectEqual(@as(usize, 0), Mock.count);
    x.blocks = nine[0..8];
    try k.ar(&kern, s, x);
    try t.expectEqual(@as(usize, 1), Mock.count);
    try t.expectEqual(@as(i32, 8), Mock.mixArgs(0).n_blocks);
}

test "inkling2 norms hip: a residual of no rows or past 2,048, or without a source, query, norm or out, is refused by shape" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &mix_args);
    const s = stream(&r);
    const holed = [_]u64{ 0x10000, 0, 0x30000 };
    var bad: [6]k.Mix = @splat(globalCall());
    bad[0].rows = 0;
    bad[1].rows = k.max_rows + 1;
    bad[2].partial = 0;
    bad[3].out = 0;
    bad[4].blocks = &holed;
    bad[5].query = 0;
    for (bad) |x| {
        try t.expectError(error.Inkling2NormsShape, k.ar(&kern, s, x));
        try t.expectError(error.Inkling2NormsShape, k.mix(&kern, s, x));
    }
    var no_norm = globalCall();
    no_norm.norms[2] = 0; // the third query's norm
    try t.expectError(error.Inkling2NormsShape, k.mix(&kern, s, no_norm));
    try k.ar(&kern, s, no_norm); // the raw residual reads no norm
    for ([_]u32{ 0, 2336 }) |h| {
        var x = globalCall();
        x.hidden = h;
        try t.expectError(error.UnsupportedNormsHidden, k.ar(&kern, s, x));
        try t.expectError(error.UnsupportedNormsHidden, k.mix(&kern, s, x));
    }
    try t.expectEqual(@as(usize, 1), Mock.count);
}

test "inkling2 norms hip: a residual's block, partial, query, norm or out off 16 bytes is refused by alignment" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &mix_args);
    const s = stream(&r);
    const off_block = [_]u64{ 0x10000, 0x20008 };
    var x = globalCall();
    x.blocks = &off_block;
    try t.expectError(error.Inkling2NormsAlign, k.ar(&kern, s, x));
    inline for ([_][]const u8{ "partial", "query", "out" }) |name| {
        var y = globalCall();
        @field(y, name) += 4;
        try t.expectError(error.Inkling2NormsAlign, k.ar(&kern, s, y));
        try t.expectError(error.Inkling2NormsAlign, k.mix(&kern, s, y));
    }
    var z = globalCall();
    z.norms[1] += 8;
    try t.expectError(error.Inkling2NormsAlign, k.mix(&kern, s, z));
    try t.expectEqual(@as(usize, 0), Mock.count);
}

test "inkling2 norms hip: each control launches its own kernel, and a control a kernel is not built with is refused" {
    var r: hip.Runtime = undefined;
    var kern = mocked(&r, &embed_args);
    const s = stream(&r);
    for (k.plants(.embed)) |p| try k.embedAs(&kern, s, p, embedCall());
    try t.expectEqual(@as(usize, 4), Mock.count);
    for (Mock.which[0..4], 0..) |f, i| try t.expectEqual(10 + i, f);
    try t.expectError(error.Inkling2NormsControl, k.embedAs(&kern, s, .fused_shares, embedCall()));
    kern = mocked(&r, &mix_args);
    for (k.plants(.ar)) |p| try k.arAs(&kern, s, p, globalCall());
    for (k.plants(.mix)) |p| try k.mixAs(&kern, s, p, globalCall());
    try t.expectEqual(@as(usize, 18), Mock.count);
    for (Mock.which[0..18], 4..) |f, i| try t.expectEqual(10 + i, f);
    try t.expectError(error.Inkling2NormsControl, k.arAs(&kern, s, .no_norm, globalCall()));
    try t.expectError(error.Inkling2NormsControl, k.mixAs(&kern, s, .expf, globalCall()));
    try t.expectEqual(@as(usize, 18), Mock.count);
}

test "inkling2 norms hip: its kernel group is appended after tfq6, so every group before it keeps its index" {
    const before = [_][]const u8{ "ops", "act", "attention", "gated_delta", "prefill", "decode", "plan", "affine_tiles", "affine_dot2", "flashnext", "mamba", "glm_ocr", "joint_schema", "lighton_ocr", "qwen_vision", "draft", "exl3", "plan_rows", "inkling2", "dsv41", "inkling2_loop", "inkling2_experts", "inkling2_dense", "inkling2_logits", "inkling2_conv", "tfq6" };
    for (before, 0..) |name, i| try t.expectEqualStrings(name, @tagName(@as(hip.kernels.Group, @fromBackingInt(@intCast(i)))));
    try t.expectEqual(before.len, @as(usize, @backingInt(hip.kernels.Group.inkling2_norms)));
    try t.expect(@backingInt(hip.kernels.Group.inkling2_norms) < hip.kernels.group_count);
}
