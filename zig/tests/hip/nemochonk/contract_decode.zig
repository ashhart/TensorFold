//! Verify every decode width, including repeated experts across all five 32-pair ballots.
const std = @import("std");
const nc = @import("nemochonk_ops");
const abi = nc.abi;
const Grid = abi.Grid;
const Check = @import("differential.zig").Check;
const rows = abi.log_rows;

fn dots(d: *Check, comptime op: nc.Kernel, k: u32, remap: bool) !void {
    const cols = 67;
    const stride = 80;
    const size = if (op == .nc_dense_bf16) 2 else 4;
    const f = stride * size;
    const r = d.rig;
    var ids: [cols]u32 = undefined;
    for (&ids, 0..) |*id, n| id.* = @intCast(2 * (cols - n));
    const lut = if (remap) try d.input(&ids) else 0;
    const x = try d.weights((k + 8) * rows);
    const w = try d.weights(k * if (remap) @as(u32, cols * 2 + 1) else cols);
    const y = try r.scratch(f * rows);
    const single = try r.scratch(f * rows);
    const a: abi.DenseArgs = .{
        .K = k,
        .N = cols,
        .x_stride = k + 8,
        .y_stride = stride,
        .rows = 1,
        .clamp_scale = if (op == .nc_dense_bf16 and k == 3072) 16 else 0,
    };
    for (0..rows) |i| {
        const src = x + i * a.x_stride * 2;
        const dst = single + i * f;
        const args: nc.Signature(op) = if (op == .nc_lm_head) .{ src, w, lut, dst, a } else .{ src, w, dst, a };
        try d.ops.run(op, r.s, Grid.dense(a, false), args);
    }
    const reference = try d.snapshot(single, f * rows);
    try d.different(single + f, reference[0..f]);
    const reset: [f * rows]u8 = @splat(0);
    for (2..rows + 1) |n| {
        var b = a;
        b.rows = @intCast(n);
        try r.put(y, &reset);
        const args: nc.Signature(op) = if (op == .nc_lm_head) .{ x, w, lut, y, b } else .{ x, w, y, b };
        try d.ops.run(op, r.s, Grid.dense(b, false), args);
        try d.equal(y, reference[0 .. n * f]);
        if (n != rows) try d.equal(y + n * f, reset[n * f ..]);
    }
}

// The wide 128-column panel and two independent 64-column edge runs use the same ordered WMMA chain.
fn densePanel(d: *Check) !void {
    const k = 3072;
    const cols = 128;
    const n = 144;
    const size = n * cols * 2;
    const x = try d.weights(n * k);
    const w = try d.weights(cols * k);
    const y = try d.rig.scratch(size);
    var a: abi.DenseArgs = .{ .K = k, .N = cols / 2, .rows = n, .x_stride = k, .y_stride = cols };
    for (0..2) |i| {
        try d.ops.run(.nc_dense_bf16_wmma, d.rig.s, Grid.dense(a, true), .{
            x, w + i * k * cols, y + i * cols, a,
        });
    }
    const edge = try d.snapshot(y, size);
    try d.rig.put(y, &@as([size]u8, @splat(0xa5)));
    a.N = cols;
    try d.ops.run(.nc_dense_bf16_wmma, d.rig.s, Grid.dense(a, true), .{ x, w, y, a });
    try d.equal(y, edge);
}

pub fn dense(d: *Check) !void {
    for ([_]u32{ 768, 1536, 3072, 4096, 6144, 9216, 773 }) |k| try dots(d, .nc_dense_bf16, k, false);
    try dots(d, .nc_dense_f32, 3072, false);
    try dots(d, .nc_lm_head, 3072, false);
    try dots(d, .nc_lm_head, 3072, true);
    try densePanel(d);
}

const act_bytes = 10 * 4096 * 2;
const out_bytes = 10 * 768 * 2;

fn project(d: *Check, table: u64, ids: u64, x: u64, act: u64, out: u64, n: u32) !void {
    const s = d.rig.s;
    try d.ops.run(.nc_xp_w1, s, Grid.xp(.w1, n, false), .{ x, table, ids, act, abi.XpArgs.w1(n) });
    try d.ops.run(.nc_xp_w2, s, Grid.xp(.w2, n, false), .{ act, table, ids, out, abi.XpArgs.w2(n) });
}

// Expert 3 aliases expert 0 in the test table. Distinct indices force two unpaired 16-row panels.
fn expertPanels(d: *Check, table: u64, act: u64, out: u64) !void {
    const r = d.rig;
    const n = 4;
    const x = try d.weights(n * 10 * 768);
    const count = try d.input(&[_]u32{3});
    var first: []const u8 = undefined;
    var second: []const u8 = undefined;
    for ([_]u32{ 3, 0 }) |other| {
        const tiles = try d.input(&[_]abi.XpTile{
            .{ .expert = 0, .start = 0, .count = 16 },
            .{ .expert = other, .start = 16, .count = 16 },
            .{ .expert = 4, .start = 32, .count = 8 },
        });
        try d.ops.run(.nc_xp_w1_wmma, r.s, Grid.xp(.w1, n, true), .{ x, table, tiles, count, act, abi.XpArgs.w1(n) });
        try d.ops.run(.nc_xp_w2_wmma, r.s, Grid.xp(.w2, n, true), .{ act, table, tiles, count, out, abi.XpArgs.w2(n) });
        if (other != 0) {
            first = try d.snapshot(act, n * act_bytes);
            second = try d.snapshot(out, n * out_bytes);
            const reset = try d.a.alloc(u8, n * act_bytes);
            @memset(reset, 0xa5);
            try r.put(act, reset);
            try r.put(out, reset[0 .. n * out_bytes]);
        } else {
            try d.equal(act, first);
            try d.equal(out, second);
        }
    }
}

pub fn experts(d: *Check) !void {
    const r = d.rig;
    const len = 768 * 4096;
    const codes = try d.a.alloc(u8, len / 2);
    const scales = try d.a.alloc(u8, len / 32);
    var table: [512]abi.ExpertPtrs = undefined;
    for (table[0..3]) |*item| {
        d.rand.bytes(codes);
        for (scales) |*s| s.* = d.rand.intRangeAtMost(u8, 118, 126);
        const w1p = try d.input(codes);
        const w1s = try d.input(scales);
        d.rand.bytes(codes);
        for (scales) |*s| s.* = d.rand.intRangeAtMost(u8, 119, 127);
        item.* = .{ .w1p = w1p, .w1s = w1s, .w2p = try d.input(codes), .w2s = try d.input(scales) };
    }
    for (table[3..], 3..) |*item, i| item.* = table[i % 3];
    const experts_at = try d.input(&table);
    var routes: [rows * 10]u32 = undefined;
    for (&routes, 0..) |*id, i| {
        // Four hot slots with different repetition counts, a rotating set and unique cold picks.
        const row = i / 10;
        const rank = i % 10;
        id.* = @intCast(switch (rank) {
            0 => 511,
            1...3 => if (row % (1 + rank) != 0) rank else i + 20,
            4...6 => 4 + (rank + row) % 12,
            else => i + 20,
        });
    }
    const ids = try d.input(&routes);
    const x = try d.weights(rows * 768);
    const act = try r.scratch(rows * act_bytes);
    const out = try r.scratch(rows * out_bytes);
    for (0..rows) |i| try project(d, experts_at, ids + i * 40, x + i * 1536, act + i * act_bytes, out + i * out_bytes, 1);
    const up = try d.snapshot(act, rows * act_bytes);
    const down = try d.snapshot(out, rows * out_bytes);
    try d.different(act + act_bytes, up[0..act_bytes]);
    try d.different(out + out_bytes, down[0..out_bytes]);
    const reset = try d.a.alloc(u8, rows * act_bytes);
    @memset(reset, 0xa5);
    for (2..rows + 1) |n| {
        try r.put(act, reset);
        try r.put(out, reset[0 .. rows * out_bytes]);
        try project(d, experts_at, ids, x, act, out, @intCast(n));
        try d.equal(act, up[0 .. n * act_bytes]);
        try d.equal(out, down[0 .. n * out_bytes]);
        if (n == rows) continue;
        try d.equal(act + n * act_bytes, reset[n * act_bytes ..]);
        try d.equal(out + n * out_bytes, reset[n * out_bytes .. rows * out_bytes]);
    }
    try expertPanels(d, experts_at, act, out);
}
