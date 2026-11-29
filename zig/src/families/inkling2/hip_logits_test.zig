//! Inkling 2's HIP logits launches without a GPU: each config's geometry, the grids, the arguments, the refusals.
const std = @import("std");
const hip = @import("hip");
const config = @import("inkling2_dense_hip").config;
const k = @import("hip_logits.zig");
const t = std.testing;

const Mock = struct {
    /// The byte size of each argument of the next launches, in order.
    var sizes: []const usize = &.{};
    var grids: [16][3]u32 = undefined;
    var blocks: [16]u32 = undefined;
    var which: [16]usize = undefined;
    var args: [16][8]u64 = undefined;
    var count: usize = 0;
    fn launch(f: hip.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: hip.abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) hip.abi.Result {
        const p = params.?;
        grids[count] = .{ gx, gy, gz };
        blocks[count] = bx;
        which[count] = @intFromPtr(f);
        args[count] = @splat(0);
        for (sizes, 0..) |n, i| {
            const at: [*]const u8 = @ptrCast(p[i].?);
            var v: [8]u8 = @splat(0);
            @memcpy(v[0..n], at[0..n]);
            args[count][i] = std.mem.readInt(u64, &v, .little);
        }
        count += 1;
        return 0;
    }
};

const logits_args = [_]usize{ 8, 8, 8, 4, 4, 4, 4 };
const pick_args = [_]usize{ 8, 4, 4, 4, 8, 8 };
const rows_args = [_]usize{ 8, 4, 4, 8, 4, 4, 4 };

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

test "inkling2 logits hip: Mini's config gives an unembed of 200,058 real columns over hidden 2,304, capped at 30" {
    const text = try parsed("fixtures/mini_config.json");
    var why: config.Why = .{};
    try t.expectEqual(k.Geometry{ .hidden = 2304, .vocab = 201024, .unpadded = 200058, .cap = 30 }, try k.geometry(&text, &why));
}

test "inkling2 logits hip: tiny-inkling2-mini's config gives 200,058 real columns over hidden 256, capped at 30" {
    const text = try parsed("fixtures/tiny_mini_config.json");
    var why: config.Why = .{};
    try t.expectEqual(k.Geometry{ .hidden = 256, .vocab = 201024, .unpadded = 200058, .cap = 30 }, try k.geometry(&text, &why));
}

test "inkling2 logits hip: a cap that is NaN, infinite, zero or negative is refused by name, naming the field and its value" {
    var text = try parsed("fixtures/tiny_mini_config.json");
    const caps = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), 0, -0.0, -30 };
    const said = [_][]const u8{ "softcapping nan ", "softcapping inf ", "softcapping -inf ", "softcapping 0 ", "softcapping -0 ", "softcapping -30 " };
    for (caps, said) |cap, part| {
        text.logit_cap = cap;
        var why: config.Why = .{};
        try t.expectError(error.UnsupportedLogitsCap, k.geometry(&text, &why));
        try has(&why, "final_logit_softcapping ");
        try has(&why, part);
        try has(&why, "HIP-SOFTCAP-Z");
    }
    for ([_]f32{ 1, 50, 0x1p-140 }) |cap| { // any positive finite cap is served, a subnormal one included
        text.logit_cap = cap;
        var why: config.Why = .{};
        try t.expectEqual(cap, (try k.geometry(&text, &why)).cap);
    }
}

test "inkling2 logits hip: a hidden size that is not a multiple of 128 is refused by the dense projections' depth refusal" {
    var text = try parsed("fixtures/mini_config.json");
    for ([_]u32{ 2300, 100 }) |hidden| {
        text.hidden = hidden;
        var why: config.Why = .{};
        try t.expectError(error.UnsupportedDenseDepth, k.geometry(&text, &why));
        var want: [32]u8 = undefined;
        try has(&why, try std.fmt.bufPrint(&want, "hidden_size {d} ", .{hidden}));
        try has(&why, "multiple of 128");
    }
}

test "inkling2 logits hip: config.zig already refuses an unpadded_vocab_size past vocab_size, by name" {
    const base = @embedFile("fixtures/tiny_mini_config.json");
    const from = "\"unpadded_vocab_size\": 200058";
    const at = std.mem.indexOf(u8, base, from).?;
    const json = try std.mem.concat(t.allocator, u8, &.{ base[0..at], "\"unpadded_vocab_size\": 201025", base[at + from.len ..] });
    defer t.allocator.free(json);
    var why: config.Why = .{};
    try t.expectError(error.Layout, config.parse(t.allocator, json, &why));
    try t.expectEqualStrings("unpadded_vocab_size 201025 is past vocab_size 201024", why.text());
}

test "inkling2 logits hip: an unembed launches 64 columns a block and 16 rows a group, x moved past head0's rows" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &logits_args);
    const s = stream(&r);
    const c: k.Call = .{ .x = 0x10000, .rows = 1, .w = 0x2000000, .n = 200058, .k = 2304, .cap = 30, .out = 0x8000000 };
    try k.logits(&kern, s, c);
    var at = c;
    at.head0 = 3;
    at.rows = 16;
    try k.logits(&kern, s, at);
    at.rows = 17;
    try k.logits(&kern, s, at);
    at.rows = k.max_rows;
    at.k = 256;
    try k.logits(&kern, s, at);
    try t.expectEqual(@as(usize, 4), Mock.count);
    // 200,058 columns in 3,126 blocks, the last one 58 columns wide
    try t.expectEqual([3]u32{ 3126, 1, 1 }, Mock.grids[0]);
    try t.expectEqual([3]u32{ 3126, 1, 1 }, Mock.grids[1]);
    try t.expectEqual([3]u32{ 3126, 2, 1 }, Mock.grids[2]);
    try t.expectEqual([3]u32{ 3126, 8, 1 }, Mock.grids[3]);
    for (Mock.blocks[0..4]) |b| try t.expectEqual(@as(u32, k.threads), b);
    try t.expectEqual([8]u64{ 0x10000, 0x2000000, 0x8000000, 200058, 1, 2304, @as(u32, @bitCast(@as(f32, 30))), 0 }, Mock.args[0]);
    try t.expectEqual(@as(u64, 0x10000 + 3 * 2304 * 2), Mock.args[1][0]);
    try t.expectEqual(@as(u64, 17), Mock.args[2][4]);
    try t.expectEqual(@as(u64, 0x10000 + 3 * 256 * 2), Mock.args[3][0]);
    try t.expectEqual(@as(u64, 256), Mock.args[3][5]);
}

test "inkling2 logits hip: each control launches its own kernel: the unembed's 0 to 4, the pick's 5 to 7, the rows' 8 and 9" {
    var r: hip.Runtime = undefined;
    var kern = mocked(&r, &logits_args);
    const s = stream(&r);
    const c: k.Call = .{ .x = 0x10000, .rows = 4, .w = 0x2000000, .n = 300, .k = 256, .cap = 30, .out = 0x8000000 };
    for (std.enums.values(k.Plant)) |p| try k.logitsAs(&kern, s, p, c);
    try t.expectEqual(@as(usize, 5), Mock.count);
    for (Mock.which[0..5], 0..) |f, i| try t.expectEqual(10 + i, f);
    kern = mocked(&r, &pick_args);
    const p: k.Pick = .{ .x = 0x10000, .stride = 300, .n = 300, .rows = 4, .val = 0x20000, .id = 0x30000 };
    for (std.enums.values(k.PickPlant)) |w| try k.top1As(&kern, s, w, p);
    try t.expectEqual(@as(usize, 3), Mock.count);
    for (Mock.which[0..3], 5..) |f, i| try t.expectEqual(10 + i, f);
    kern = mocked(&r, &rows_args);
    const b: k.Bf16Rows = .{ .x = 0x10000, .stride = 300, .n = 300, .rows = 4, .out = 0x20000, .out_stride = 320, .width = 320 };
    for (std.enums.values(k.RowsPlant)) |w| try k.tobfAs(&kern, s, w, b);
    try t.expectEqual(@as(usize, 2), Mock.count);
    for (Mock.which[0..2], 8..) |f, i| try t.expectEqual(10 + i, f);
}

test "inkling2 logits hip: an unembed with no rows or more than 128, or no columns, is refused by shape" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &logits_args);
    const s = stream(&r);
    const c: k.Call = .{ .x = 0x10000, .rows = 1, .w = 0x2000000, .n = 200058, .k = 2304, .cap = 30, .out = 0x8000000 };
    for ([_]u32{ 0, k.max_rows + 1 }) |rows| {
        var x = c;
        x.rows = rows;
        try t.expectError(error.Inkling2LogitsShape, k.logits(&kern, s, x));
    }
    var x = c;
    x.n = 0;
    try t.expectError(error.Inkling2LogitsShape, k.logits(&kern, s, x));
    try t.expectEqual(@as(usize, 0), Mock.count);
}

test "inkling2 logits hip: an unembed depth of 0 or not a multiple of 128 is refused as the dense projections refuse it" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &logits_args);
    const s = stream(&r);
    for ([_]u32{ 0, 127, 300, 2304 + 64 }) |depth| {
        const c: k.Call = .{ .x = 0x10000, .rows = 1, .w = 0x2000000, .n = 200058, .k = depth, .cap = 30, .out = 0x8000000 };
        try t.expectError(error.UnsupportedDenseDepth, k.logits(&kern, s, c));
    }
    try t.expectEqual(@as(usize, 0), Mock.count);
}

test "inkling2 logits hip: an unembed cap that is NaN, infinite, zero or negative is refused at launch too" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &logits_args);
    const s = stream(&r);
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), 0, -0.0, -1 }) |cap| {
        const c: k.Call = .{ .x = 0x10000, .rows = 1, .w = 0x2000000, .n = 200058, .k = 2304, .cap = cap, .out = 0x8000000 };
        try t.expectError(error.UnsupportedLogitsCap, k.logits(&kern, s, c));
    }
    try t.expectEqual(@as(usize, 0), Mock.count);
}

test "inkling2 logits hip: an unembed x or w base off 16 bytes, or an out base off 4, is refused" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &logits_args);
    const s = stream(&r);
    const c: k.Call = .{ .x = 0x10000, .rows = 1, .w = 0x2000000, .n = 200058, .k = 2304, .cap = 30, .out = 0x8000000 };
    for ([_][2]u64{ .{ 0, 8 }, .{ 1, 8 }, .{ 2, 2 } }) |bad| {
        var x = c;
        switch (bad[0]) {
            0 => x.x += bad[1],
            1 => x.w += bad[1],
            else => x.out += bad[1],
        }
        try t.expectError(error.Inkling2LogitsAlign, k.logits(&kern, s, x));
    }
    var ok = c;
    ok.out += 4; // f32 stores need only 4 bytes
    try k.logits(&kern, s, ok);
    try t.expectEqual(@as(usize, 1), Mock.count);
}

test "inkling2 logits hip: a greedy pick launches one 1,024-thread block a row with its stride, columns and base" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &pick_args);
    const s = stream(&r);
    try k.top1(&kern, s, .{ .x = 0x10000, .stride = 200058, .n = 200058, .rows = 1, .val = 0x20000, .id = 0x30000 });
    try k.top1(&kern, s, .{ .x = 0x10000, .stride = 200122, .n = 200058, .rows = k.max_rows, .base = 5, .val = 0x20000, .id = 0x30000 });
    try t.expectEqual(@as(usize, 2), Mock.count);
    try t.expectEqual([3]u32{ 1, 1, 1 }, Mock.grids[0]);
    try t.expectEqual([3]u32{ 128, 1, 1 }, Mock.grids[1]);
    for (Mock.blocks[0..2]) |b| try t.expectEqual(@as(u32, k.pick_threads), b);
    try t.expectEqual([8]u64{ 0x10000, 200058, 200058, 0, 0x20000, 0x30000, 0, 0 }, Mock.args[0]);
    try t.expectEqual([8]u64{ 0x10000, 200122, 200058, 5, 0x20000, 0x30000, 0, 0 }, Mock.args[1]);
}

test "inkling2 logits hip: a greedy pick with no rows or past 128, no columns or more than its stride, or ids past i32, is refused" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &pick_args);
    const s = stream(&r);
    const p: k.Pick = .{ .x = 0x10000, .stride = 200058, .n = 200058, .rows = 1, .val = 0x20000, .id = 0x30000 };
    var bad = [_]k.Pick{ p, p, p, p, p };
    bad[0].rows = 0;
    bad[1].rows = k.max_rows + 1;
    bad[2].n = 0;
    bad[3].stride = 200057;
    bad[4].base = std.math.maxInt(i32) - 200056; // its last column's id would be past i32
    for (bad) |x| try t.expectError(error.Inkling2LogitsShape, k.top1(&kern, s, x));
    for ([_]u2{ 0, 1, 2 }) |field| {
        var x = p;
        switch (field) {
            0 => x.x += 2,
            1 => x.val += 2,
            else => x.id += 2,
        }
        try t.expectError(error.Inkling2LogitsAlign, k.top1(&kern, s, x));
    }
    try t.expectEqual(@as(usize, 0), Mock.count);
    var last = p;
    last.base = std.math.maxInt(i32) - 200057; // its last column's id is i32's largest
    try k.top1(&kern, s, last);
    try t.expectEqual(@as(usize, 1), Mock.count);
}

test "inkling2 logits hip: bf16 rows launch 256 columns of their width a block and a row a grid line" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &rows_args);
    const s = stream(&r);
    try k.tobf(&kern, s, .{ .x = 0x10000, .stride = 200058, .n = 200058, .rows = 1, .out = 0x20000, .out_stride = 200058, .width = 200058 });
    try k.tobf(&kern, s, .{ .x = 0x10000, .stride = 200058, .n = 200058, .rows = 16, .out = 0x20000, .out_stride = 201040, .col0 = 16, .width = 201024 });
    try t.expectEqual(@as(usize, 2), Mock.count);
    try t.expectEqual([3]u32{ 782, 1, 1 }, Mock.grids[0]);
    try t.expectEqual([3]u32{ 786, 16, 1 }, Mock.grids[1]);
    for (Mock.blocks[0..2]) |b| try t.expectEqual(@as(u32, k.bf16_threads), b);
    try t.expectEqual([8]u64{ 0x10000, 200058, 200058, 0x20000, 200058, 0, 200058, 0 }, Mock.args[0]);
    try t.expectEqual([8]u64{ 0x10000, 200058, 200058, 0x20000, 201040, 16, 201024, 0 }, Mock.args[1]);
}

test "inkling2 logits hip: bf16 rows with no rows or past 128, no width, more columns than the width or stride, or past the out row, are refused" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &rows_args);
    const s = stream(&r);
    const b: k.Bf16Rows = .{ .x = 0x10000, .stride = 200058, .n = 200058, .rows = 1, .out = 0x20000, .out_stride = 201024, .width = 201024 };
    var bad = [_]k.Bf16Rows{ b, b, b, b, b, b };
    bad[0].rows = 0;
    bad[1].rows = k.max_rows + 1;
    bad[2].width = 0;
    bad[2].n = 0;
    bad[3].n = 201025;
    bad[4].stride = 200057;
    bad[5].col0 = 1;
    for (bad) |x| try t.expectError(error.Inkling2LogitsShape, k.tobf(&kern, s, x));
    var x = b;
    x.x += 2;
    try t.expectError(error.Inkling2LogitsAlign, k.tobf(&kern, s, x));
    x = b;
    x.out += 1;
    try t.expectError(error.Inkling2LogitsAlign, k.tobf(&kern, s, x));
    try t.expectEqual(@as(usize, 0), Mock.count);
    x = b;
    x.n = 0; // a row of padding alone is served
    try k.tobf(&kern, s, x);
    try t.expectEqual(@as(usize, 1), Mock.count);
}

test "inkling2 logits hip: its kernel group is appended after the dense projections', so every group before it keeps its index" {
    const before = [_][]const u8{ "ops", "act", "attention", "gated_delta", "prefill", "decode", "plan", "affine_tiles", "affine_dot2", "flashnext", "mamba", "glm_ocr", "joint_schema", "lighton_ocr", "qwen_vision", "draft", "exl3", "plan_rows", "inkling2", "dsv41", "inkling2_loop", "inkling2_experts", "inkling2_dense" };
    for (before, 0..) |name, i| try t.expectEqualStrings(name, @tagName(@as(hip.kernels.Group, @fromBackingInt(@intCast(i)))));
    try t.expectEqual(before.len, @as(usize, @backingInt(hip.kernels.Group.inkling2_logits)));
    try t.expect(@backingInt(hip.kernels.Group.inkling2_logits) < hip.kernels.group_count);
}
