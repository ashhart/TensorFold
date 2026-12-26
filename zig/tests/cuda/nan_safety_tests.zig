//! Exceptional rows through tf_moe_topk and tf_route_topk to 1024 experts, and the TFQ clamps under fast math.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const rowValue = @import("route_rows_exceptional_tests.zig").value;
const clamps_image align(16) = @embedFile("fatbin_contract_tfq_clamps").*;

const inf = std.math.inf(f32);

/// The selectors' rule one expert at a time: larger first, ties to the lower id, `row.len` when no expert wins.
fn serial(row: []f32, picks: []i32, values: []f32) void {
    for (picks, values) |*pick, *best| {
        best.* = -inf;
        pick.* = @intCast(row.len);
        for (row, 0..) |v, i| if (v > best.* or (v == best.* and i < pick.*)) {
            best.* = v;
            pick.* = @intCast(i);
        };
        if (pick.* < row.len) row[@intCast(pick.*)] = -inf;
    }
}

const Selector = enum { moe, block };

/// One row of each exceptional kind through a selector: exact picks, and weights within a bf16 step of the rule's.
fn select(gpu: check.Gpu, s: cuda.Stream, moe: cuda.moe.Fns, route: *const cuda.route_rows.RouteRows, which: Selector, ne: usize, k: usize) !void {
    const rows = 7;
    const slots = k + 1;
    const a = gpu.gpa;
    const logits = try a.alloc(f32, rows * (ne + 1));
    defer a.free(logits);
    for (0..rows) |kind| {
        for (0..ne) |i| logits[kind * (ne + 1) + i] = rowValue(kind, i);
        logits[kind * (ne + 1) + ne] = 1;
    }
    var l = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(logits));
    defer l.free();
    var p = try cuda.DeviceBuffer.alloc(gpu.d, rows * slots * 4);
    defer p.free();
    var w = try cuda.DeviceBuffer.alloc(gpu.d, rows * slots * 4);
    defer w.free();
    switch (which) {
        .moe => try moe.pick(s, l.ptr, p.ptr, w.ptr, rows, ne, k, 0),
        .block => try route.topkOn(.block, s, l.ptr, ne + 1, ne, k, p.ptr, w.ptr, slots, rows, true),
    }
    try s.synchronize();
    const picks = try a.alloc(i32, rows * slots);
    defer a.free(picks);
    const wts = try a.alloc(f32, rows * slots);
    defer a.free(wts);
    try p.download(0, std.mem.sliceAsBytes(picks));
    try w.download(0, std.mem.sliceAsBytes(wts));
    var want: [cuda.route_rows.most_picks]i32 = undefined;
    var values: [cuda.route_rows.most_picks]f32 = undefined;
    for (0..rows) |kind| {
        serial(logits[kind * (ne + 1) ..][0..ne], want[0..k], values[0..k]);
        const top = values[0];
        var total: f32 = 0;
        for (values[0..k]) |*v| {
            v.* = @exp(v.* - top);
            total += v.*;
        }
        for (0..k) |j| {
            const pick = picks[kind * slots + j];
            const got = wts[kind * slots + j];
            const weight = values[j] / total;
            try check.expect(pick == want[j], "{t} top-k, {d} experts, row kind {d}, slot {d}: expert {d}, the rule picks {d}", .{ which, ne, kind, j, pick, want[j] });
            const near = if (std.math.isNan(weight)) std.math.isNan(got) else @abs(got - weight) <= weight / 128;
            try check.expect(near, "{t} top-k, {d} experts, row kind {d}, slot {d}: weight {d}, the rule gives {d}", .{ which, ne, kind, j, got, weight });
            if (kind == 1) try check.expect(pick == @as(i32, @intCast(ne)) and std.math.isNan(got), "{t} top-k, all-NaN row of {d}: expert {d}, weight {d}", .{ which, ne, pick, got });
        }
        try check.expect(picks[kind * slots + k] == @as(i32, @intCast(ne)), "{t} top-k, {d} experts: the shared slot names expert {d}", .{ which, ne, picks[kind * slots + k] });
    }
}

/// Every pair of edge inputs: NaN in gives NaN out, and any other result keeps the bits of the old clamps.
fn clamps(gpu: check.Gpu, s: cuda.Stream) !void {
    const edges = [_]u32{
        // NaNs of both signs, quiet and signalling
        0x7fc00000, 0xffc00000, 0x7f800001, 0xff800001,
        // zeros, subnormals (0x00400000 and 0x00010000 are exact in bf16) and the least normal
        0x00000000, 0x80000000, 0x00000001, 0x80000001,
        0x00010000, 0x80010000, 0x00400000, 0x80400000,
        0x007fffff, 0x807fffff, 0x00800000, 0x80800000,
        // below, at and above the limit, 7
        0x3f000000, 0xbf000000, 0x40dfffff, 0xc0dfffff,
        0x40e00000, 0xc0e00000, 0x40e00001, 0xc0e00001,
        0x41600000, 0xc1600000, 0x7f7fffff, 0xff7fffff,
        0x7f800000, 0xff800000,
    };
    const n = edges.len * edges.len;
    var gates: [n]u32 = undefined;
    var ups: [n]u32 = undefined;
    for (0..n) |i| {
        gates[i] = edges[i / edges.len];
        ups[i] = edges[i % edges.len];
    }
    var mod = try cuda.Module.load(gpu.d, &clamps_image);
    defer mod.unload();
    var g = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.asBytes(&gates));
    defer g.free();
    var u = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.asBytes(&ups));
    defer u.free();
    var out = try cuda.DeviceBuffer.alloc(gpu.d, n * 9 * 4);
    defer out.free();
    var args: cuda.Args = .{};
    args.add(g.ptr);
    args.add(u.ptr);
    args.add(out.ptr);
    args.add(@as(f32, 7));
    args.add(@as(u32, 0));
    args.add(@as(i32, n));
    try cuda.launch.launch(try mod.function("tf_ctl_tfq_clamps"), .{ .grid = .{ .x = (n + 31) / 32 }, .block = .{ .x = 32 } }, s, &args);
    try s.synchronize();
    var got: [n][9]f32 = undefined;
    try out.download(0, std.mem.asBytes(&got));
    var hidden: usize = 0; // NaN inputs the old clamps turned into a number
    for (got, gates, ups) |o, gate, up| {
        const nan = std.math.isNan(@as(f32, @bitCast(gate))) or std.math.isNan(@as(f32, @bitCast(up)));
        for ([_][]const u8{ "tfq3_glu", "tfq5m_activate", "tfq6_activate" }, 0..) |name, j| {
            const now: u32 = @bitCast(o[j]);
            const old: u32 = @bitCast(o[j + 3]);
            const same = now == old or (std.math.isNan(o[j]) and std.math.isNan(o[j + 3]));
            try check.expect(if (nan) std.math.isNan(o[j]) else same, "{s}(0x{x:0>8}, 0x{x:0>8}): 0x{x:0>8}, the old clamps gave 0x{x:0>8}", .{ name, gate, up, now, old });
            if (nan and !std.math.isNan(o[j + 3])) hidden += 1;
        }
        // the opt-in copy (TF_GLM_TFQ3_GROUPED_MOE): mode 0 has tfq3_glu's bits, NaN too; 7 is exact in bf16
        try check.expect(@as(u32, @bitCast(o[6])) == @as(u32, @bitCast(o[0])), "tfq3_opt_glu(0x{x:0>8}, 0x{x:0>8}): 0x{x:0>8}, tfq3_glu gave 0x{x:0>8}", .{ gate, up, @as(u32, @bitCast(o[6])), @as(u32, @bitCast(o[0])) });
        const now: u32 = @bitCast(o[7]);
        const old: u32 = @bitCast(o[8]);
        const same = now == old or (std.math.isNan(o[7]) and std.math.isNan(o[8]));
        try check.expect(if (nan) std.math.isNan(o[7]) else same, "tfq3_opt_glu mode 2(0x{x:0>8}, 0x{x:0>8}): 0x{x:0>8}, the old clamps gave 0x{x:0>8}", .{ gate, up, now, old });
        if (nan and !std.math.isNan(o[8])) hidden += 1;
    }
    try check.expect(hidden > 0, "the old clamps hid no NaN: the control is dead", .{});
    check.pass("TFQ3/5/6 and opt-in TFQ3 clamps with --use_fast_math: {d} edge pairs, NaN stays NaN ({d} hidden before), every other bit unchanged", .{ n, hidden });
}

pub fn run(gpu: check.Gpu) !void {
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var mod = try cuda.Module.load(gpu.d, cuda.kernels.moe);
    defer mod.unload();
    const moe = try cuda.moe.Fns.resolve(mod);
    var route = try cuda.route_rows.RouteRows.load(gpu.d);
    defer route.unload();
    for ([_]usize{ 31, 32, 33, 255, 256 }) |ne| for ([_]usize{ 1, 8, 31 }) |k| try select(gpu, s, moe, &route, .moe, ne, k);
    for ([_]usize{ 128, 512, 513, 1023, 1024 }) |ne| for ([_]usize{ 1, 8, 128 }) |k| try select(gpu, s, moe, &route, .block, ne, k);
    check.pass("tf_moe_topk to 256 experts and tf_route_topk to 1024: exceptional rows pick by the serial rule, all-NaN gives NE", .{});
    try clamps(gpu, s);
    try @import("glm_swiglu_nan_tests.zig").run(gpu, s);
}
