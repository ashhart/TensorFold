//! Replays the other kernels' extension calls: attention, top-k, mHC, router, prefill dense GEMM and L2 prefetch.

const std = @import("std");
const cuda = @import("cuda");
const ops = @import("kernels_ops.zig");
const replay = @import("kernels_replay.zig");

const Call = replay.Call;
const Tensor = replay.Tensor;
const Arg = replay.Arg;
const Kw = replay.Kw;
const numel = replay.numel;
const dim = replay.dim;
const is = replay.is;

/// The bindings' `tp<T>(t)`: an empty tensor is nullptr.
fn tp(t: Tensor) u64 {
    return if (numel(t) == 0) 0 else t.ptr;
}

fn stride0(t: Tensor) i64 {
    return if (numel(t) == 0 or t.stride.len == 0) 0 else t.stride[0];
}

// tf_dsv41_attn_cuda_v1 (csa2/attn_cuda.cpp): attn and topk as dsv41_attn_run_cuda / dsv41_topk_run_cuda fill Args
pub fn attnExt(o: ops.Ops, func: []const u8, args: []const Arg, kwargs: []const Kw) !bool {
    if (is(func, "attn")) {
        const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "q", "cv", "csc", "tok", "cnt", "sv", "ssc", "lo", "hi", "pos", "sl", "pt", "sink", "cs", "po", "pm", "pl", "out", "ticket", "ring", "psh", "pts", "kw", "split", "qrope" } };
        const q = try c.tensor(0);
        const cv = try c.tensor(1);
        const csc = try c.tensor(2);
        const tok = try c.tensor(3);
        const sv = try c.tensor(5);
        const ssc = try c.tensor(6);
        const hi = try c.tensor(8);
        const sl = try c.tensor(10);
        const cs = try c.tensor(13);
        const a: ops.attn.Args = .{
            .q = tp(q),
            .has_comp = @intFromBool(numel(cv) != 0),
            .cv = tp(cv),
            .csc = tp(csc),
            .cvs = stride0(cv),
            .css = stride0(csc),
            .tok = tp(tok),
            .ts = stride0(tok),
            .cnt = tp(try c.tensor(4)),
            .sv = tp(sv),
            .ssc = tp(ssc),
            .svs = sv.stride[0],
            .sss = ssc.stride[0],
            .lo = tp(try c.tensor(7)),
            .hi = tp(hi),
            .pos = (try c.tensor(9)).ptr,
            .sl = tp(sl),
            .pt = tp(try c.tensor(11)),
            .pts = try c.int(21),
            .psh = @intCast(try c.int(20)),
            .sink = tp(try c.tensor(12)),
            .cs = tp(cs),
            .csst = cs.stride[0],
            .po = tp(try c.tensor(14)),
            .pm = tp(try c.tensor(15)),
            .pl = tp(try c.tensor(16)),
            .out = tp(try c.tensor(17)),
            .ticket = tp(try c.tensor(18)),
            .R = @intCast(try dim(q, 0)),
            .H = @intCast(try dim(q, 1)),
            .ring = @intCast(try c.int(19)),
        };
        const split: u32 = if (try c.opt(23)) |v| switch (v) {
            .int => |x| @intCast(x),
            else => return error.WrongArgument,
        } else 0; // captures before R1 have no split: today's launch
        var b = a;
        const qrope: i64 = if (try c.opt(24)) |v| switch (v) {
            .int => |n| n,
            else => return error.WrongArgument,
        } else 0;
        b.qrope = @intFromBool(qrope != 0 and split > 0);
        try o.attention(b, try c.u(22), numel(sl) > 0, numel(hi) > 0, split);
        return true;
    }
    if (is(func, "topk")) return topkCall(o, args, kwargs, false);
    return false;
}

/// tf_dsv41_attn_cuda_v1.topk, or with `bounded` tf_dsv41_topk_b_v1.topk (TF_DSV41_INDEX_BOUND, same arguments)
pub fn topkCall(o: ops.Ops, args: []const Arg, kwargs: []const Kw, bounded: bool) !bool {
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "s0", "c0", "o0", "n0", "nk0", "k0", "m0", "e0", "s1", "c1", "o1", "n1", "nk1", "k1", "m1", "e1", "jobs", "pos", "ratio", "bs", "R", "CL" } };
    const jobs = try c.usz(16);
    const pos = try c.tensor(17);
    var a: ops.topk.Args = .{ .job = undefined, .pos = pos.ptr, .pos64 = @intFromBool(pos.dtype == .i64), .ratio = @intCast(try c.int(18)), .bs = @intCast(try c.int(19)) };
    a.job[0] = try topkJob(c, 0);
    a.job[1] = if (jobs > 1) try topkJob(c, 8) else a.job[0];
    const e0 = try c.usz(7);
    const ept = if (jobs > 1) @max(e0, try c.usz(15)) else e0;
    if (bounded) try o.topKB(a, jobs, try c.usz(20), try c.usz(21), ept) else try o.topK(a, jobs, try c.usz(20), try c.usz(21), ept);
    return true;
}

fn topkJob(c: Call, at: usize) !ops.topk.Job {
    const sc = try c.tensor(at);
    const cand = try c.tensor(at + 1);
    const out = try c.tensor(at + 2);
    return .{ .s = sc.ptr, .ss = sc.stride[0], .cand = tp(cand), .cs = stride0(cand), .out = out.ptr, .os = out.stride[0], .cnt = tp(try c.tensor(at + 3)), .nk = @intCast(try c.int(at + 4)), .k = @intCast(try c.int(at + 5)), .mode = @intCast(try c.int(at + 6)), .ept = @intCast(try c.int(at + 7)) };
}

// tf_dsv41_mhc_cuda_v1.run (mhc_cuda.cpp / dsv41_mhc_run_cuda)
pub fn mhcRun(o: ops.Ops, args: []const Arg, kwargs: []const Kw) !bool {
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "x", "xout", "g", "post", "comb", "pre", "fn", "base", "scale", "part", "c", "tap", "nw", "out", "opre", "opost", "ocomb", "cnt", "R", "mode", "eps", "hc_eps", "post_alpha", "iters", "spin", "defer" } };
    const x = try c.tensor(0);
    const g = try c.tensor(2);
    const f = try c.tensor(6);
    const tap = try c.tensor(11);
    const nw = try c.tensor(12);
    const a: ops.mhc.Args = .{
        .x = tp(x),
        .xs = x.stride[0],
        .xout = tp(try c.tensor(1)),
        .g = tp(g),
        .gr = stride0(g),
        .world = if (numel(g) != 0) @intCast(try dim(g, 0)) else 1,
        .gbf16 = @intFromBool(g.dtype == .bf16),
        .post = tp(try c.tensor(3)),
        .comb = tp(try c.tensor(4)),
        .pre = tp(try c.tensor(5)),
        .@"fn" = tp(f),
        .base = tp(try c.tensor(7)),
        .scale = tp(try c.tensor(8)),
        .part = tp(try c.tensor(9)),
        .c = tp(try c.tensor(10)),
        .tap = tp(tap),
        .ts = stride0(tap),
        .nw = nw.ptr,
        .nwbf16 = @intFromBool(nw.dtype == .bf16),
        .out = tp(try c.tensor(13)),
        .opre = tp(try c.tensor(14)),
        .opost = tp(try c.tensor(15)),
        .ocomb = tp(try c.tensor(16)),
        .cnt = tp(try c.tensor(17)),
        .R = @intCast(try c.int(18)),
        .eps = @floatCast(try c.float(20)),
        .hc_eps = @floatCast(try c.float(21)),
        .post_alpha = @floatCast(try c.float(22)),
        .iters = @intCast(try c.int(23)),
    };
    // R1: spin < 0 (or no spin: a capture before R1) is today's finish; defer only with the tail
    var b = a;
    b.spin = if (try c.opt(24)) |v| switch (v) {
        .int => |n| n,
        else => return error.WrongArgument,
    } else -1;
    b.@"defer" = @intFromBool(b.spin >= 0 and (if (try c.opt(25)) |v| switch (v) {
        .int => |n| n != 0,
        .boolean => |t| t,
        else => return error.WrongArgument,
    } else false));
    try o.mhcBoundary(b, try c.u(19), numel(f) != 0 and f.dtype == .f32);
    return true;
}

// tf_dsv41_mhc_cuda_v1.coef (R1: dsv41_mhc_coef_cuda): a deferred boundary's coefficients
pub fn mhcCoef(o: ops.Ops, args: []const Arg, kwargs: []const Kw) !bool {
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "part", "base", "scale", "opre", "opost", "ocomb", "R", "eps", "hc_eps", "post_alpha", "iters" } };
    const a: ops.mhc.Args = .{
        .part = try c.ptr(0),
        .base = try c.ptr(1),
        .scale = try c.ptr(2),
        .opre = try c.ptr(3),
        .opost = try c.ptr(4),
        .ocomb = try c.ptr(5),
        .R = @intCast(try c.int(6)),
        .eps = @floatCast(try c.float(7)),
        .hc_eps = @floatCast(try c.float(8)),
        .post_alpha = @floatCast(try c.float(9)),
        .iters = @intCast(try c.int(10)),
    };
    try o.mhcCoef(a);
    return true;
}

// tf_dsv41_mhc_pf_v1.run (mhc_pf.cpp / dsv41_mhc_pf_run_cuda)
pub fn mhcPfRun(o: ops.Ops, args: []const Arg, kwargs: []const Kw) !bool {
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "x", "xout", "g", "post", "comb", "pre", "fn", "part", "c", "tap", "R", "mode" } };
    const x = try c.tensor(0);
    const g = try c.tensor(2);
    const f = try c.tensor(6);
    const tap = try c.tensor(9);
    const a: ops.mhc_pf.Args = .{
        .x = tp(x),
        .xs = x.stride[0],
        .xout = tp(try c.tensor(1)),
        .g = tp(g),
        .gr = stride0(g),
        .world = if (numel(g) != 0) @intCast(try dim(g, 0)) else 1,
        .gbf16 = @intFromBool(g.dtype == .bf16),
        .post = tp(try c.tensor(3)),
        .comb = tp(try c.tensor(4)),
        .pre = tp(try c.tensor(5)),
        .@"fn" = f.ptr,
        .part = tp(try c.tensor(7)),
        .c = tp(try c.tensor(8)),
        .tap = tp(tap),
        .ts = stride0(tap),
        .R = @intCast(try c.int(10)),
    };
    try o.mhcSite(a, try c.u(11), f.dtype == .f32, numel(tap) > 0);
    return true;
}

/// route's `prune` (R1c): a list of 7 floats, absent or empty = off.
fn pruneArg(c: Call, i: usize) !ops.rg.Prune {
    const l = (try c.opt(i)) orelse return .{};
    const items = switch (l) {
        .list => |x| x,
        else => return error.WrongArgument,
    };
    var v: [7]f64 = undefined;
    if (items.len != 0 and items.len != 7) return error.WrongArgument;
    for (items, 0..) |it, j| v[j] = switch (it) {
        .float => |f| f,
        .int => |n| @floatFromInt(n),
        else => return error.WrongArgument,
    };
    return ops.rg.pruneOf(v[0..items.len]);
}

// tf_dsv41_router_gemv_v2.route (router_gemv.cpp / dsv41_rg_route_cuda)
pub fn route(o: ops.Ops, args: []const Arg, kwargs: []const Kw) !bool {
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "X", "W", "B", "pick", "wts", "LG", "cnt", "K", "slots", "scale", "rt", "nw", "ew", "select", "kit", "gid", "gcnt", "gmem", "GE", "group", "prune", "eps" } };
    const x = try c.tensor(0);
    const w = try c.tensor(1);
    const lg = try c.tensor(5);
    const cnt = try c.tensor(6);
    const group = try c.boolean(19, false);
    const gmem = try c.tensor(17);
    if (try dim(x, 1) != ops.rg.D or try dim(w, 1) != ops.rg.D) return error.WrongArgument;
    const a: ops.rg.Args = .{
        .x = x.ptr,
        .xs = x.stride[0],
        .w = w.ptr,
        .bias = try c.ptr(2),
        .pick = try c.ptr(3),
        .wts = try c.ptr(4),
        .lg = lg.ptr,
        .cnt = cnt.ptr,
        .R = @intCast(try dim(x, 0)),
        .E = @intCast(try dim(w, 0)),
        .K = @intCast(try c.int(7)),
        .slots = @intCast(try c.int(8)),
        .select = @intFromBool(try c.boolean(13, false)),
        .scale = @floatCast(try c.float(9)),
        .kit = @intFromBool(try c.boolean(14, false)),
        .group = @intFromBool(group),
        .gid = if (group) try c.ptr(15) else 0,
        .gcnt = if (group) try c.ptr(16) else 0,
        .gmem = if (group) gmem.ptr else 0,
        .GE = @intCast(try c.int(18)),
        .maxm = if (group) @intCast(try dim(gmem, 1)) else 0,
        .prune = try pruneArg(c, 20),
        .eps = if (try c.opt(21)) |_| @floatCast(try c.float(21)) else 0,
    };
    if (args.len == 23) {
        try @import("kernels_non_bos_guard.zig").launch(o, a, try c.ptr(22), try c.u(10), try c.u(11), try c.u(12), @intCast(numel(lg)), @intCast(numel(cnt)));
        return true;
    }
    try o.route(a, try c.u(10), try c.u(11), try c.u(12), @intCast(numel(lg)), @intCast(numel(cnt)));
    return true;
}

// tf_dsv41_pfdense_v1 (pfdense.cpp)
pub fn pfdenseExt(o: ops.Ops, experts: cuda.qlinear.block.experts.Ops, func: []const u8, args: []const Arg, kwargs: []const Kw) !bool {
    if (is(func, "gemm")) {
        const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "xh", "T", "stride_k", "stride_nb", "svh", "bias", "out", "K2", "lanes", "cfg", "group", "routed", "weights", "part" } };
        const xh = try c.tensor(0);
        const T = try c.tensor(1);
        const out = try c.tensor(6);
        const ot: ops.pfd.OutType = switch (out.dtype) {
            .f32 => .f32,
            .bf16 => .bf16,
            .f16 => .f16,
            else => return error.WrongArgument,
        };
        const a: ops.pfd.Args = .{ .xh = xh.ptr, .T = T.ptr, .stride_k = try c.int(2), .stride_nb = try c.int(3), .svh = try c.ptr(4), .bias = try c.ptrOrNull(5), .out = out.ptr, .o_stride = out.stride[0], .M = @intCast(try dim(xh, 0)), .K = @intCast(try dim(xh, 1)), .N = @intCast(try dim(out, 1)), .group = @intCast(try c.int(10)), .out_type = @backingInt(ot) };
        const k2 = try c.u(7);
        const lanes = try c.boolean(8, false);
        const cfg = try c.usz(9);
        const words: usize = @intCast(numel(T));
        const combine = try w2Inputs(c, a, lanes);
        if (combine) |x| {
            try ops.pfd.check(a, k2, lanes, cfg, words);
            if (cfg == 0 and (k2 == 10 or k2 == 12) and x.usable(@intCast(a.M))) {
                if (o.f.pfd_w2[(k2 - 10) / 2]) |fun| {
                    var fused = a;
                    fused.out = x.part;
                    fused.out_type = @backingInt(ops.pfd.OutType.bf16);
                    var params: cuda.Args = .{};
                    params.add(fused);
                    params.add(x.routed);
                    params.add(x.weights);
                    const rows: usize = @intCast(a.M);
                    try o.go(fun, .{ ((rows + 127) / 128) * 40, 1, 1 }, 256, ops.pfd.smem(0, k2), null, &params);
                    return true;
                }
            }
        }
        try o.pfdGemm(a, k2, lanes, cfg, words);
        if (combine) |x| try experts.combineAdd(x.routed, x.weights, a.out, x.part, @intCast(a.M), 5120, 6);
        return true;
    }
    if (is(func, "dequant")) {
        const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "T", "W", "stride_k", "stride_nb", "K2", "lanes" } };
        const w = try c.tensor(1);
        try o.pfdDequant(try c.ptr(0), try c.int(2), try c.int(3), w.ptr, try dim(w, 0), try dim(w, 1), try c.u(4), try c.boolean(5, false));
        return true;
    }
    return false;
}

// tf_dsv41_l2pace_v1.paced / tf_dsv41_l2pf_v1.segments: L2 prefetch only (no outputs; replayed for timing parity)
pub fn paced(o: ops.Ops, args: []const Arg, kwargs: []const Kw) !bool {
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "table", "ctas", "chunk", "ns_per_piece", "delay_ns" } };
    const t = try c.tensor(0);
    const n = try dim(t, 0);
    if (n == 0) return true;
    try o.l2Paced(t.ptr, n, try c.usz(1), try c.u(2), @intCast(try c.int(3)), @intCast(try c.int(4)));
    return true;
}

pub fn segments(o: ops.Ops, args: []const Arg, kwargs: []const Kw) !bool {
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "table", "grid", "threads", "chunk", "bulk" } };
    const t = try c.tensor(0);
    const n = try dim(t, 0);
    if (n == 0) return true;
    try o.l2Segments(t.ptr, n, try c.usz(1), try c.usz(2), try c.u(3), try c.boolean(4, false));
    return true;
}

/// tf_dsv41_glue_v1.engram_fuse_dec: native CUDA Engram _fuse_dec epilogue.
pub fn engramFuseDec(o: ops.Ops, args: []const Arg, kwargs: []const Kw) !bool {
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "x", "x_stride", "kv", "kv_stride", "qk", "keep", "gate", "eps", "clamp", "sqrt_d", "D", "has_keep", "has_gate" } };
    const x = try c.tensor(0);
    const kv = try c.tensor(2);
    const qk = try c.tensor(4);
    if (x.dtype != .bf16 or kv.dtype != .bf16 or qk.dtype != .f32) return error.WrongArgument;
    const has_keep = try c.boolean(11, false);
    const has_gate = try c.boolean(12, false);
    if (has_keep and (try c.tensor(5)).dtype != .f32) return error.WrongArgument;
    if (has_gate and (try c.tensor(6)).dtype != .f32) return error.WrongArgument;
    try @import("kernels_glue_ops.zig").engramFuseDec(
        o,
        x.ptr,
        try c.int(1),
        kv.ptr,
        try c.int(3),
        qk.ptr,
        if (has_keep) try c.ptr(5) else 0,
        if (has_gate) try c.ptr(6) else 0,
        try dim(x, 0),
        try c.usz(10),
        @floatCast(try c.float(7)),
        @floatCast(try c.float(8)),
        @floatCast(try c.float(9)),
        has_keep,
        has_gate,
    );
    return true;
}

pub const W2Combine = struct {
    routed: u64,
    weights: u64,
    part: u64,

    // The kernel loads float2 from routed, and writes part while it still reads routed and weights.
    pub fn usable(x: W2Combine, rows: usize) bool {
        if (x.routed % 16 != 0 or x.weights % 4 != 0 or x.part % 4 != 0) return false;
        const end = x.part + rows * 5120 * 2;
        return (end <= x.routed or x.routed + rows * 5120 * 6 * 4 <= x.part) and
            (end <= x.weights or x.weights + rows * 6 * 4 <= x.part);
    }
};

test "shared W2 declines unaligned or overlapping views" {
    var x: W2Combine = .{ .routed = 0x10000000, .weights = 0x30000000, .part = 0x40000000 };
    try std.testing.expect(x.usable(2048));
    x.part = x.routed + 2048 * 5120 * 6 * 4;
    try std.testing.expect(x.usable(2048));
    x.part -= 4;
    try std.testing.expect(!x.usable(2048));
    x.part = x.weights - 4;
    try std.testing.expect(!x.usable(128));
    x.part = 0x40000002;
    try std.testing.expect(!x.usable(128));
    x.part = 0x40000000;
    x.routed += 4;
    try std.testing.expect(!x.usable(128));
}
fn w2Matrix(t: Tensor, dtype: replay.DType, rows: i64, cols: i64) bool {
    return t.ptr != 0 and t.dtype == dtype and std.mem.eql(i64, t.shape, &.{ rows, cols }) and
        std.mem.eql(i64, t.stride, &.{ cols, 1 });
}

fn w2Inputs(c: Call, a: ops.pfd.Args, lanes: bool) !?W2Combine {
    if (try c.opt(11) == null) return null;
    const y = try c.tensor(11);
    const w = try c.tensor(12);
    const part = try c.tensor(13);
    if (lanes or a.M < 128 or a.M > 2048 or a.K != 1152 or a.N != 5120 or a.o_stride != a.N or
        !w2Matrix(try c.tensor(6), .f32, a.M, a.N) or !w2Matrix(y, .f32, a.M * 6, a.N) or
        !w2Matrix(w, .f32, a.M, 6) or !w2Matrix(part, .bf16, a.M, a.N)) return error.WrongArgument;
    return .{ .routed = y.ptr, .weights = w.ptr, .part = part.ptr };
}

test "shared W2 replay only takes contiguous FP32 routed views and BF16 output" {
    var args: [14]Arg = @splat(.none);
    args[6] = .{ .tensor = .{ .dtype = .f32, .ptr = 1, .shape = &.{ 128, 5120 }, .stride = &.{ 5120, 1 } } };
    args[11] = .{ .tensor = .{ .dtype = .f32, .ptr = 2, .shape = &.{ 768, 5120 }, .stride = &.{ 5120, 1 } } };
    args[12] = .{ .tensor = .{ .dtype = .f32, .ptr = 3, .shape = &.{ 128, 6 }, .stride = &.{ 6, 1 } } };
    args[13] = .{ .tensor = .{ .dtype = .bf16, .ptr = 4, .shape = &.{ 128, 5120 }, .stride = &.{ 5120, 1 } } };
    const a: ops.pfd.Args = .{ .M = 128, .K = 1152, .N = 5120, .o_stride = 5120 };
    var c: Call = .{ .args = args[0..11], .kwargs = &.{}, .names = &.{} };
    try std.testing.expect(try w2Inputs(c, a, false) == null);
    c.args = &args;
    const x = (try w2Inputs(c, a, false)).?;
    try std.testing.expect(x.routed == 2 and x.weights == 3 and x.part == 4);
    try std.testing.expectError(error.WrongArgument, w2Inputs(c, a, true));
    args[11].tensor.dtype = .bf16;
    try std.testing.expectError(error.WrongArgument, w2Inputs(c, a, false));
    args[11].tensor.dtype = .f32;
    args[12].tensor.stride = &.{ 7, 1 };
    try std.testing.expectError(error.WrongArgument, w2Inputs(c, a, false));
}

const FakeLaunches = struct {
    const Launch = struct { kernel: usize, x: c_uint, threads: c_uint, shared: c_uint, gemm: ops.pfd.Args = .{}, ptrs: [3]u64 = @splat(0) };
    var seen: [4]Launch = undefined;
    var n: usize = 0;

    fn value(comptime T: type, args: ?[*]?*anyopaque, i: usize) T {
        return @as(*const T, @ptrCast(@alignCast(args.?[i].?))).*;
    }

    // Kernels: 2 the plain projection, 3 the combined W2, 4 combine_add.
    fn launch(f: cuda.abi.Function, x: c_uint, _: c_uint, _: c_uint, bx: c_uint, _: c_uint, _: c_uint, shared: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        const kernel = @intFromPtr(f.?);
        seen[n] = .{ .kernel = kernel, .x = x, .threads = bx, .shared = shared };
        if (kernel == 2 or kernel == 3) {
            seen[n].gemm = value(ops.pfd.Args, args, 0);
        }
        if (kernel == 3) for (seen[n].ptrs[0..2], 1..) |*p, i| {
            p.* = value(u64, args, i);
        };
        if (kernel == 4) for (&seen[n].ptrs, 0..) |*p, i| {
            p.* = value(u64, args, i);
        };
        n += 1;
        return 0;
    }
};

test "shared W2 launches: 11 arguments keep the projection alone, 14 take the combined kernel or both original ones" {
    const t = std.testing;
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = FakeLaunches.launch;
    var f: ops.Functions = undefined;
    f.pfd[1][0][0] = .{ .d = &d, .handle = @ptrFromInt(2) };
    var ef: cuda.qlinear.block.experts.Functions = undefined;
    ef.combine_add = .{ .d = &d, .handle = @ptrFromInt(4) };
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    const o: ops.Ops = .{ .f = &f, .s = s };
    const M = 256;
    const args = [14]Arg{
        .{ .tensor = .{ .dtype = .f16, .ptr = 0x200_0000, .shape = &.{ M, 1152 }, .stride = &.{ 1152, 1 } } },
        .{ .tensor = .{ .dtype = .i32, .ptr = 0x300_0000, .shape = &.{921600}, .stride = &.{1} } },
        .{ .int = 12800 },
        .{ .int = 320 },
        .{ .tensor = .{ .dtype = .f16, .ptr = 0x400_0000, .shape = &.{5120}, .stride = &.{1} } },
        .none,
        .{ .tensor = .{ .dtype = .f32, .ptr = 0x500_0000, .shape = &.{ M, 5120 }, .stride = &.{ 5120, 1 } } },
        .{ .int = 10 },
        .{ .boolean = false },
        .{ .int = 0 },
        .{ .int = 8 },
        .{ .tensor = .{ .dtype = .f32, .ptr = 0x1000_0000, .shape = &.{ M * 6, 5120 }, .stride = &.{ 5120, 1 } } },
        .{ .tensor = .{ .dtype = .f32, .ptr = 0x700_0000, .shape = &.{ M, 6 }, .stride = &.{ 6, 1 } } },
        .{ .tensor = .{ .dtype = .bf16, .ptr = 0x800_0000, .shape = &.{ M, 5120 }, .stride = &.{ 5120, 1 } } },
    };
    const experts: cuda.qlinear.block.experts.Ops = .{ .f = &ef, .s = s, .sms = 48 };
    const seen = &FakeLaunches.seen;
    for ([_]?cuda.Function{ null, .{ .d = &d, .handle = @ptrFromInt(3) } }) |w2| {
        f.pfd_w2 = .{ w2, w2 };
        FakeLaunches.n = 0;
        try t.expect(try pfdenseExt(o, experts, "gemm", args[0..11], &.{}));
        try t.expectEqual(@as(usize, 1), FakeLaunches.n);
        const want: ops.pfd.Args = .{ .xh = 0x200_0000, .T = 0x300_0000, .stride_k = 12800, .stride_nb = 320, .svh = 0x400_0000, .bias = 0, .out = 0x500_0000, .o_stride = 5120, .M = M, .K = 1152, .N = 5120, .group = 8, .out_type = @backingInt(ops.pfd.OutType.f32) };
        try t.expectEqual(FakeLaunches.Launch{ .kernel = 2, .x = 80, .threads = 256, .shared = ops.pfd.smem(0, 10), .gemm = want, .ptrs = .{ 0, 0, 0 } }, seen[0]);
        const alone = seen[0];

        FakeLaunches.n = 0;
        try t.expect(try pfdenseExt(o, experts, "gemm", &args, &.{}));
        if (w2 == null) {
            try t.expectEqual(@as(usize, 2), FakeLaunches.n);
            try t.expectEqual(alone, seen[0]);
            try t.expectEqual(@as(usize, 4), seen[1].kernel);
            try t.expectEqual([3]u64{ 0x1000_0000, 0x700_0000, 0x500_0000 }, seen[1].ptrs);
        } else {
            try t.expectEqual(@as(usize, 1), FakeLaunches.n);
            var both = want;
            both.out = 0x800_0000;
            both.out_type = @backingInt(ops.pfd.OutType.bf16);
            try t.expectEqual(FakeLaunches.Launch{ .kernel = 3, .x = 80, .threads = 256, .shared = ops.pfd.smem(0, 10), .gemm = both, .ptrs = .{ 0x1000_0000, 0x700_0000, 0 } }, seen[0]);
        }
    }
}
