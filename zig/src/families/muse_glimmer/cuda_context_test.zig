//! Exercise real DFlash-2 context encoding and Q4 launch wrappers at surviving-ring boundaries.
const std = @import("std");
const cuda = @import("cuda");
const dflash = @import("cuda_dflash2.zig");
const kernels = @import("cuda_kernels.zig");
const q4 = @import("cuda_q4_kernels.zig");
const plan = @import("cuda_prefill_plan.zig");
const probe = @import("cuda_context_probe_test.zig");
const Probe = probe.Probe;
const t = std.testing;

test "DFlash context: real projection dispatch and surviving bytes match the original chunk policy" {
    var p: Probe = .{};
    p.init();
    var ops: kernels.Ops = undefined;
    ops.rmsnorm = p.function(.norm);
    var helpers: q4.Q4Ops = undefined;
    helpers.gemm_mma_m64 = p.function(.gemm_m64);
    helpers.gemm_mma_bn64 = p.function(.gemm);
    helpers.splitk_reduce = p.function(.reduce);
    helpers.qkvg_m64 = p.function(.qkvg_m64);
    helpers.qkvg_mma = p.function(.qkvg);
    helpers.qkvg_splitk_reduce = p.function(.qkvg_reduce);
    var dr: dflash.Drafter = undefined;
    dr.base_ops = &ops;
    dr.q4_ops = &helpers;
    dr.df_ops.qk_norm_rope_kv = p.function(.ring);
    dr.c = .{ .hidden = Probe.hidden, .ntaps = 1, .n_heads = 1, .n_kv = 1 };
    dr.taps_buf = Probe.taps_base;
    dr.ctx_raw = 10;
    dr.ctx = 20;
    dr.k_tmp = 30;
    dr.v_tmp = 40;
    dr.q = 50;
    dr.hidden_norm = 60;
    dr.splitk_buf = 70;
    dr.fc = .{ .q4 = .{} };
    var layers: [1]std.meta.Elem(@FieldType(dflash.Drafter, "layers")) = undefined;
    layers[0].k_proj = .{ .q4 = .{} };
    layers[0].v_proj = .{ .q4 = .{} };
    layers[0].q_norm = 80;
    layers[0].k_norm = 90;
    dr.layers = &layers;
    var kc = [_]u64{100};
    var vc = [_]u64{110};
    dr.kc = &kc;
    dr.vc = &vc;
    dr.ring_size = Probe.chunk;
    dr.ctx_graphs = .{};
    defer {
        dr.ctx_graphs.deinit();
        t.expectEqual(@as(usize, 0), p.live_graphs) catch @panic("context graph leaked");
    }
    const stream: cuda.Stream = .{ .d = &p.drv, .handle = null };
    var saw_single_tail = false;
    for ([_]u64{ 1, 15, 16, 17, 4096, 4097, 8176, 8191, 8192, 16385, 131071, 131072 }) |total| {
        for ([_]u64{ 0, 73 }) |start_pos| {
            var at = start_pos;
            const end = start_pos + total;
            while (at < end) {
                const rows: u32 = @intCast(@min(Probe.chunk, end - at));
                defer at += rows;
                const window = plan.dflash2PrefillTapWindow(end, at, rows, Probe.chunk, false);
                if (window.tail_rows == 0) continue;
                for (p.positions[0..rows], 0..) |*pos, r| pos.* = @intCast(at + r);
                p.nsel = 0;
                // Baseline enters the real public offset encoder, including its small-row graph cache.
                try dr.encodeContextUpdateAt(stream, 1, 0, rows, @intFromPtr(&p.positions));
                const baseline_selection = p.selections;
                const baseline_nsel = p.nsel;
                const raw = p.raw;
                const norm = p.norm;
                const keys = p.keys;
                const values = p.values;
                const ring_k = p.ring_k;
                const ring_v = p.ring_v;
                p.nsel = 0;
                @memset(&p.ring_k, 0);
                @memset(&p.ring_v, 0);
                try dr.encodeContextPrefillAt(stream, 1, window.row_off, window.tail_rows, rows, @intFromPtr(&p.positions));
                try t.expectEqual(baseline_nsel, p.nsel);
                for (baseline_selection[0..baseline_nsel], p.selections[0..p.nsel]) |before, after| {
                    try t.expectEqual(before.id, after.id);
                    try t.expectEqual(before.splits, after.splits);
                    try t.expectEqual(rows, before.rows);
                    try t.expectEqual(window.tail_rows, after.rows);
                }
                const off = window.row_off;
                const n = window.tail_rows;
                try t.expectEqualSlices(u16, raw[off..][0..n], p.raw[0..n]);
                try t.expectEqualSlices(u16, norm[off..][0..n], p.norm[0..n]);
                try t.expectEqualSlices(u16, keys[off..][0..n], p.keys[0..n]);
                try t.expectEqualSlices(u16, values[off..][0..n], p.values[0..n]);
                for (p.positions[off..][0..n]) |pos| {
                    const ix = Probe.chunk + @as(usize, @intCast(pos)) % Probe.chunk;
                    try t.expectEqual(ring_k[ix], p.ring_k[ix]);
                    try t.expectEqual(ring_v[ix], p.ring_v[ix]);
                }
                for (p.ring_k[0..Probe.chunk]) |v| try t.expectEqual(@as(u16, 0), v);
                if (total == 8191 and off == 4095) {
                    saw_single_tail = true;
                    try t.expectEqual(@as(u32, 1), n);
                    try t.expectEqual(probe.Id.gemm_m64, p.selections[0].id);
                    try t.expectEqual(probe.Id.qkvg_m64, p.selections[2].id);
                    // The old suffix-only API reproduces the reduction drift on these same input rows.
                    p.nsel = 0;
                    try dr.encodeContextUpdateAt(stream, 1, off, n, @intFromPtr(&p.positions));
                    try t.expectEqual(@as(u32, 4), p.selections[0].splits);
                    try t.expect(raw[off] != p.raw[0]);
                }
                @memset(&p.ring_k, 0);
                @memset(&p.ring_v, 0);
            }
        }
    }
    try t.expect(saw_single_tail);
    try t.expectEqual(@as(u16, 0x3380), @import("cuda_ref.zig").f32ToBf16(Probe.dot(1, 1)));
    try t.expectEqual(@as(u16, 0x3400), @import("cuda_ref.zig").f32ToBf16(Probe.dot(1, 4)));
    try t.expectError(error.BadWindow, dr.encodeContextPrefillAt(stream, 1, 4, 2, 5, @intFromPtr(&p.positions)));
}

var lt_probe: *Probe = undefined;
var lt_heuristic: @FieldType(cuda.cublaslt.Api, "cublasLtMatmulAlgoGetHeuristic") = undefined;
var lt_plans: usize = 0;

/// Real cuBLASLt fails algorithm selection inside stream capture; the fake does the same.
fn heuristicOutsideCapture(
    h: cuda.cublaslt.Handle,
    d: cuda.cublaslt.MatmulDesc,
    a: cuda.cublaslt.Layout,
    b: cuda.cublaslt.Layout,
    c: cuda.cublaslt.Layout,
    o: cuda.cublaslt.Layout,
    p: cuda.cublaslt.Preference,
    n: c_int,
    out: [*]cuda.cublaslt.Heuristic,
    found: *c_int,
) callconv(.c) cuda.cublaslt.Status {
    if (lt_probe.capturing) return 14;
    lt_plans += 1;
    return lt_heuristic(h, d, a, b, c, o, p, n, out, found);
}

fn matmulNoop(
    _: cuda.cublaslt.Handle,
    _: cuda.cublaslt.MatmulDesc,
    _: ?*const anyopaque,
    _: cuda.abi.DevicePtr,
    _: cuda.cublaslt.Layout,
    _: cuda.abi.DevicePtr,
    _: cuda.cublaslt.Layout,
    _: ?*const anyopaque,
    _: cuda.abi.DevicePtr,
    _: cuda.cublaslt.Layout,
    _: cuda.abi.DevicePtr,
    _: cuda.cublaslt.Layout,
    _: ?*const cuda.cublaslt.Algo,
    _: cuda.abi.DevicePtr,
    _: usize,
    _: cuda.abi.Stream,
) callconv(.c) cuda.cublaslt.Status {
    return 0;
}

test "DFlash context: a BF16 projection plans before the small-row update is captured" {
    try captureWithPlans(0, false);
}

test "DFlash context: a nearly full plan cache keeps every BF16 plan the capture needs" {
    try captureWithPlans(@import("cuda_linear.zig").max_cached_plans - 1, true);
}

/// `fill` other shapes are cached first; `kv_bf16` adds a second shape to make before capture.
fn captureWithPlans(fill: u32, kv_bf16: bool) !void {
    lt_plans = 0;
    var p: Probe = .{};
    p.init();
    p.raw = @splat(0);
    lt_probe = &p;
    const fake = try @import("cuda_fake_lt_test.zig").FakeCublas.init(t.allocator);
    defer fake.deinit();
    lt_heuristic = fake.lib.api.cublasLtMatmulAlgoGetHeuristic;
    fake.lib.api.cublasLtMatmulAlgoGetHeuristic = heuristicOutsideCapture;
    fake.lib.api.cublasLtMatmul = matmulNoop;
    var lin: @import("cuda_linear.zig").LinearRunner = .{
        .gpa = t.allocator,
        .lt = &fake.lib,
        .handle = try cuda.cublaslt.createHandle(&fake.lib),
        .dtype = .bf16,
        .workspace = .{ .d = &p.drv, .ptr = 0x200000, .len = 4096, .borrowed = true },
    };
    defer {
        var it = lin.plans.valueIterator();
        while (it.next()) |g| g.deinit();
        lin.plans.deinit(t.allocator);
        _ = fake.lib.api.cublasLtDestroy(lin.handle);
    }
    var ops: kernels.Ops = undefined;
    ops.rmsnorm = p.function(.norm);
    var helpers: q4.Q4Ops = undefined;
    helpers.qkvg_m64 = p.function(.qkvg_m64);
    helpers.qkvg_mma = p.function(.qkvg);
    helpers.qkvg_splitk_reduce = p.function(.qkvg_reduce);
    var dr: dflash.Drafter = undefined;
    dr.base_ops = &ops;
    dr.q4_ops = &helpers;
    dr.lin = &lin;
    dr.df_ops.qk_norm_rope_kv = p.function(.ring);
    dr.c = .{ .hidden = Probe.hidden, .ntaps = 1, .n_heads = 1, .n_kv = 1 };
    dr.taps_buf = Probe.taps_base;
    dr.ctx_raw = 10;
    dr.ctx = 20;
    dr.k_tmp = 30;
    dr.v_tmp = 40;
    dr.q = 50;
    dr.hidden_norm = 60;
    dr.splitk_buf = 70;
    dr.fc = .{ .bf16 = 0x300000 };
    var layers: [1]std.meta.Elem(@FieldType(dflash.Drafter, "layers")) = undefined;
    layers[0].k_proj = if (kv_bf16) .{ .bf16 = 0x310000 } else .{ .q4 = .{} };
    layers[0].v_proj = if (kv_bf16) .{ .bf16 = 0x320000 } else .{ .q4 = .{} };
    layers[0].q_norm = 80;
    layers[0].k_norm = 90;
    dr.layers = &layers;
    var kc = [_]u64{100};
    var vc = [_]u64{110};
    dr.kc = &kc;
    dr.vc = &vc;
    dr.ring_size = Probe.chunk;
    dr.ctx_graphs = .{};
    defer {
        dr.ctx_graphs.deinit();
        t.expectEqual(@as(usize, 0), p.live_graphs) catch @panic("context graph leaked");
    }
    const stream: cuda.Stream = .{ .d = &p.drv, .handle = null };
    for (0..fill) |i| try lin.prepare(&.{.{ .rows = 100 + @as(u32, @intCast(i)), .out_dim = 8, .in_dim = 8, .out_f32 = false }});
    for (p.positions[0..4], 0..) |*pos, r| pos.* = @intCast(r);
    for (0..2) |_| {
        p.nsel = 0;
        try dr.encodeContextUpdateAt(stream, 1, 0, 4, @intFromPtr(&p.positions));
        // Each call writes the ring once: the first through the new graph, the second as its replay.
        try t.expectEqual(probe.Id.ring, p.selections[p.nsel - 1].id);
    }
    try t.expectEqual(@as(usize, fill) + @as(usize, if (kv_bf16) 2 else 1), lt_plans);
    try t.expectEqual(@as(u64, 1), dr.ctx_graphs.captures);
    try t.expectEqual(@as(u64, 1), dr.ctx_graphs.replays);
}
