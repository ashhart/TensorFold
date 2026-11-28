//! Inkling 2's HIP dense launches without a GPU: the geometry from each config, the grids, the segments, the refusals.
const std = @import("std");
const hip = @import("hip");
const config = @import("inkling2_family").config;
const k = @import("hip_dense.zig");
const t = std.testing;

const Mock = struct {
    var grids: [8][3]u32 = undefined;
    var blocks: [8]u32 = undefined;
    var which: [8]usize = undefined;
    var segs: [8][k.max_segments]k.Segment = undefined;
    var ints: [8][3]c_int = undefined;
    var count: usize = 0;
    fn launch(f: hip.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: hip.abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) hip.abi.Result {
        const p = params.?;
        grids[count] = .{ gx, gy, gz };
        blocks[count] = bx;
        which[count] = @intFromPtr(f);
        segs[count] = @as(*align(1) const [k.max_segments]k.Segment, @ptrCast(p[0].?)).*;
        for (&ints[count], 1..) |*v, i| v.* = @as(*align(1) const c_int, @ptrCast(p[i].?)).*;
        count += 1;
        return 0;
    }
};

fn mocked(r: *hip.Runtime) k.Kernels {
    r.api.hipModuleLaunchKernel = Mock.launch;
    Mock.count = 0;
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

test "inkling2 dense hip: Mini's config gives q 3,072, k and v 1,024, rel 384, sink 24 and taps 32 over hidden 2,304" {
    const text = try parsed("fixtures/mini_config.json");
    var why: config.Why = .{};
    const g = try k.geometry(&text, &why);
    try t.expectEqual(@as(u32, 2304), g.hidden);
    const local = g.attention(false);
    try t.expectEqual(k.Geometry.Attention{ .q = 3072, .kv = 1024, .rel = 384, .sink = 24, .taps = 0 }, local);
    try t.expectEqual(k.Geometry.Attention{ .q = 3072, .kv = 1024, .rel = 384, .sink = 24, .taps = 32 }, g.attention(true));
    try t.expectEqual(@as(u32, 3072), g.woDepth(false));
    try t.expectEqual(@as(u32, 3072), g.woDepth(true));
    try t.expectEqual(@as(u32, 128), g.experts);
}

test "inkling2 dense hip: tiny-inkling2-mini's config gives q 512, k and v 256, rel 64, sink 4 and taps 8 over hidden 256" {
    const text = try parsed("fixtures/tiny_mini_config.json");
    var why: config.Why = .{};
    const g = try k.geometry(&text, &why);
    try t.expectEqual(@as(u32, 256), g.hidden);
    try t.expectEqual(k.Geometry.Attention{ .q = 512, .kv = 256, .rel = 64, .sink = 4, .taps = 0 }, g.attention(false));
    try t.expectEqual(k.Geometry.Attention{ .q = 512, .kv = 256, .rel = 64, .sink = 4, .taps = 8 }, g.attention(true));
    try t.expectEqual(@as(u32, 512), g.woDepth(true));
    try t.expectEqual(@as(u32, 16), g.experts);
}

test "inkling2 dense hip: a hidden size that is not a multiple of 128 is refused by name, naming it" {
    var text = try parsed("fixtures/mini_config.json");
    for ([_]u32{ 2300, 2240, 100, 4100 }) |hidden| {
        text.hidden = hidden;
        var why: config.Why = .{};
        try t.expectError(error.UnsupportedDenseDepth, k.geometry(&text, &why));
        var want: [32]u8 = undefined;
        try t.expect(std.mem.indexOf(u8, why.text(), try std.fmt.bufPrint(&want, "hidden_size {d} ", .{hidden})) != null);
        try t.expect(std.mem.indexOf(u8, why.text(), "multiple of 128") != null);
    }
    for ([_]u32{ 2176, 128, 2560 }) |hidden| { // any multiple of 128 is served: the depth is a launch argument
        text.hidden = hidden;
        var why: config.Why = .{};
        try t.expectEqual(hidden, (try k.geometry(&text, &why)).hidden);
    }
}

test "inkling2 dense hip: a wo depth that is not a multiple of 128 is refused by name, naming the heads field and the depth" {
    // config.zig refuses a head_dim other than 128, so only a narrower head could make one; the launcher still reads it
    const cases = [_]struct { global: bool, q: u32, field: []const u8, depth: []const u8 }{
        .{ .global = false, .q = 3, .field = "swa_num_attention_heads 3 x head_dim 64", .depth = "= 192" },
        .{ .global = true, .q = 5, .field = "num_attention_heads 5 x head_dim 64", .depth = "= 320" },
    };
    for (cases) |c| {
        var text = try parsed("fixtures/mini_config.json");
        if (c.global) text.global = .{ .q = c.q, .kv = 1, .dim = 64 } else text.local = .{ .q = c.q, .kv = 1, .dim = 64 };
        var why: config.Why = .{};
        try t.expectError(error.UnsupportedDenseDepth, k.geometry(&text, &why));
        try t.expect(std.mem.indexOf(u8, why.text(), c.field) != null);
        try t.expect(std.mem.indexOf(u8, why.text(), c.depth) != null);
        try t.expect(std.mem.indexOf(u8, why.text(), "wo's depth") != null);
    }
}

/// Mini's global-layer attention call: q, k, v, rel, gate, sink, then k's and v's taps, 8,664 columns.
fn miniAttention() [8]k.Segment {
    const w = [8]u32{ 3072, 1024, 1024, 384, 3072, 24, 32, 32 };
    var s: [8]k.Segment = undefined;
    for (&s, w, 0..) |*x, n, i| x.* = .of(0x10000 * (i + 1), 0x20000000 + 0x1000000 * i, 0x40000000 + 0x100000 * i, n, .bf16);
    return s;
}

test "inkling2 dense hip: a call launches its columns over blocks and its rows in groups of 16, every segment in the arguments" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r);
    const s = stream(&r);
    const segs = miniAttention();
    try k.dense(&kern, s, .{ .segments = &segs, .rows = 1, .k = 2304 });
    try k.dense(&kern, s, .{ .segments = &segs, .rows = 17, .k = 2304 });
    try k.dense(&kern, s, .{ .segments = &segs, .rows = k.max_rows, .k = 2304 });
    const wo = [1]k.Segment{.of(0x1000, 0x2000, 0x3000, 2304, .bf16)};
    try k.dense(&kern, s, .{ .segments = &wo, .rows = 16, .k = 3072 });
    const router = [1]k.Segment{.of(0x1000, 0x2000, 0x3000, 128, .f32)};
    try k.dense(&kern, s, .{ .segments = &router, .rows = 4, .k = 2304 });
    try t.expectEqual(@as(usize, 5), Mock.count);
    // 64 columns a block: 8,664 in 136 blocks, wo's 2,304 in 36, the router's 128 in 2
    try t.expectEqual([3]u32{ 136, 1, 1 }, Mock.grids[0]);
    try t.expectEqual([3]u32{ 136, 2, 1 }, Mock.grids[1]);
    try t.expectEqual([3]u32{ 136, 128, 1 }, Mock.grids[2]);
    try t.expectEqual([3]u32{ 36, 1, 1 }, Mock.grids[3]);
    try t.expectEqual([3]u32{ 2, 1, 1 }, Mock.grids[4]);
    for (Mock.blocks[0..5]) |b| try t.expectEqual(@as(u32, k.threads), b);
    try t.expectEqual(segs, Mock.segs[1]);
    try t.expectEqual([3]c_int{ 8, 17, 2304 }, Mock.ints[1]);
    try t.expectEqual(wo[0], Mock.segs[3][0]);
    for (Mock.segs[3][1..]) |x| try t.expectEqual(std.mem.zeroes(k.Segment), x);
    try t.expectEqual([3]c_int{ 1, 4, 2304 }, Mock.ints[4]);
    try t.expectEqual(@as(u32, 1), Mock.segs[4][0].out_f32);
}

test "inkling2 dense hip: each control launches its own kernel, the served one first" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r);
    const s = stream(&r);
    const segs = miniAttention();
    for (std.enums.values(k.Plant)) |p| try k.denseAs(&kern, s, p, .{ .segments = &segs, .rows = 4, .k = 2304 });
    const n = std.enums.values(k.Plant).len;
    try t.expectEqual(n, Mock.count);
    for (Mock.which[0..n], 0..) |f, i| try t.expectEqual(10 + i, f);
}

test "inkling2 dense hip: a call with no rows or more than 2,048, no or more than 8 segments, or a segment of no columns is refused" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r);
    const s = stream(&r);
    const segs = miniAttention();
    var nine: [9]k.Segment = @splat(segs[0]);
    for ([_]u32{ 0, k.max_rows + 1 }) |rows| try t.expectError(error.Inkling2DenseShape, k.dense(&kern, s, .{ .segments = &segs, .rows = rows, .k = 2304 }));
    try t.expectError(error.Inkling2DenseShape, k.dense(&kern, s, .{ .segments = segs[0..0], .rows = 1, .k = 2304 }));
    try t.expectError(error.Inkling2DenseShape, k.dense(&kern, s, .{ .segments = &nine, .rows = 1, .k = 2304 }));
    var empty = segs;
    empty[5].n = 0;
    try t.expectError(error.Inkling2DenseShape, k.dense(&kern, s, .{ .segments = &empty, .rows = 1, .k = 2304 }));
    try t.expectEqual(@as(usize, 0), Mock.count);
}

test "inkling2 dense hip: a launch depth of 0 or not a multiple of 128 is refused by name; any multiple runs" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r);
    const s = stream(&r);
    const segs = miniAttention();
    for ([_]u32{ 0, 300, 2304 + 64, 127 }) |depth| try t.expectError(error.UnsupportedDenseDepth, k.dense(&kern, s, .{ .segments = &segs, .rows = 1, .k = depth }));
    try t.expectEqual(@as(usize, 0), Mock.count);
    try k.dense(&kern, s, .{ .segments = &segs, .rows = 1, .k = 2304 + 128 });
    try t.expectEqual(@as(usize, 1), Mock.count);
}

test "inkling2 dense hip: an x, w or out base off a 16-byte boundary is refused, in any segment" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r);
    const s = stream(&r);
    inline for (.{ "x", "w", "out" }) |field| for ([_]usize{ 0, 7 }) |at| {
        var segs = miniAttention();
        @field(segs[at], field) += 8; // x and w load 16 bytes at a time
        try t.expectError(error.Inkling2DenseAlign, k.dense(&kern, s, .{ .segments = &segs, .rows = 1, .k = 2304 }));
    };
    try t.expectEqual(@as(usize, 0), Mock.count);
}

test "inkling2 dense hip: its kernel group is appended last, so every group before it keeps its index" {
    const before = [_][]const u8{ "ops", "act", "attention", "gated_delta", "prefill", "decode", "plan", "affine_tiles", "affine_dot2", "flashnext", "mamba", "glm_ocr", "joint_schema", "lighton_ocr", "qwen_vision", "draft", "exl3", "plan_rows", "inkling2", "dsv41", "inkling2_loop", "inkling2_experts" };
    for (before, 0..) |name, i| try t.expectEqualStrings(name, @tagName(@as(hip.kernels.Group, @fromBackingInt(@intCast(i)))));
    try t.expectEqual(before.len, @as(usize, @backingInt(hip.kernels.Group.inkling2_dense)));
    try t.expect(@backingInt(hip.kernels.Group.inkling2_dense) < hip.kernels.group_count);
}
