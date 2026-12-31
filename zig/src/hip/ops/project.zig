//! The products on a projection of any format, dispatched on its tag; `affine*` are the MLX affine path behind them.
const std = @import("std");

const t = @import("types.zig");
const quant = @import("core").quant;
const launches = @import("../launches.zig");
const affine_launch = @import("../launches/affine.zig");
pub const DenseTile = @import("../launches/dense.zig").Tile;
const registry = @import("core").registry;
const Ops = @import("ops.zig").Ops;
const counting = @import("../launches/util.zig").counting;
const exl3 = @import("exl3.zig");
const nvfp4 = @import("nvfp4.zig");
const Error = t.Error;
const Tensor = t.Tensor;
const Affine = t.Affine;
const Projection = quant.Projection;
const mlx = quant.mlx;
const p = t.p;
const f = t.f;
const i = t.i;
const int = t.int;

/// The MLX matrix of a projection as the MLX launches take it.
fn affineOf(proj: Projection, h: mlx.Matrix) Affine {
    const tables: t.Kind = switch (h.tables) {
        .f32 => .f32,
        .bf16 => .bf16,
        .f16 => .f16,
    };
    return .{ .words = h.words, .scale = h.scale, .bias = h.bias, .tables = tables, .n = proj.n, .k = proj.k, .bits = h.bits, .group = h.group, .partial = proj.partial, .packed_w12 = h.packed_w12 };
}

/// matmul(x, proj) for a projection of any format: fp32 when `f32_out`, else x's kind (the MLX rules of `affine`).
pub fn project(o: Ops, x: Tensor, proj: Projection, m: usize, f32_out: bool) Error!Tensor {
    if (proj.nvfp4) |h| return nvfp4.project(o, x, proj, h, m, f32_out);
    if (proj.fp8) |h| return fp8Project(o, x, proj, h, m, f32_out);
    if (proj.exl3) |h| return exl3.project(o, x, proj, h, m, f32_out);
    switch (proj.handle orelse {
        return error.BadShape;
    }) {
        .mlx => |h| return affine(o, x, affineOf(proj, h), m, f32_out),
        .dense => |h| switch (h.dtype) {
            .f32 => {
                if (f32_out or m == 0 or x.kind == .f32) {
                    return error.BadShape;
                }
                const out: Tensor = .{ .ptr = try o.arena.take(m * proj.n * x.kind.size()), .kind = x.kind };
                try denseRows(o, x, h.weight, out, m, proj.n, proj.k);
                return out;
            },
            .bf16 => {
                if (m == 0 or x.kind != .bf16) {
                    return error.BadShape;
                }
                const kind: t.Kind = if (f32_out) .f32 else .bf16;
                const out: Tensor = .{ .ptr = try o.arena.take(m * proj.n * kind.size()), .kind = kind };
                try denseGemm(o, o.l.dense.serve, x, h.weight, out, m, proj.n, proj.k);
                return out;
            },
            // an EXL3 checkpoint's unquantized linears, kept in the fp16 they are stored in
            .f16 => return exl3.plain(o, x, proj, h.weight, m, f32_out),
            else => {
                return error.BadShape;
            },
        },
        .bf16 => |h| {
            if (f32_out or m == 0 or x.kind != .bf16) return error.BadShape;
            const out: Tensor = .{ .ptr = try o.arena.take(m * proj.n * 2), .kind = .bf16 };
            // the counting stream sizes the arena: no product runs on its addresses
            if (o.stream == counting) return out;
            if (o.draft_bf16 and launches.draft.bf16GemmFits(o.l, x.ptr, h.weight, out.ptr, m, proj.n, proj.k)) {
                try launches.draft.bf16Gemm(o.l, x.ptr, h.weight, out.ptr, m, proj.n, proj.k, o.stream);
                return out;
            }
            const b = o.blas orelse return error.BadShape;
            if (b.stream.handle != o.stream) return error.BadShape;
            b.project(x.ptr, h.weight, out.ptr, m, proj.n, proj.k) catch |err| return if (err == error.Invalid) error.BadShape else error.HipFailed;
            return out;
        },
    }
}

/// matmul(x, proj) directly into caller-provided `out` (m, proj.n); returns false when unsupported.
pub fn projectInto(o: Ops, x: Tensor, proj: Projection, m: usize, out: Tensor) Error!bool {
    if (proj.nvfp4 != null or proj.fp8 != null or proj.exl3 != null) return false;
    switch (proj.handle orelse return error.BadShape) {
        .mlx => |h| {
            if (m == 0 or x.kind != .bf16 or out.kind != .bf16) return false;
            const w = affineOf(proj, h);
            try w.check();
            const fs = wmma12(o, x, &.{w}, m) orelse return false;
            const pk: c_int = if (w.packed_w12) 3 else w.tables.table();
            try fs.go(o.l.r, .{ .x = x.ptr, .words = w.words, .scale = .{ .p = w.scale, .kind = pk }, .bias = .{ .p = w.bias, .kind = pk }, .out = 0, .m = int(m), .n = int(w.n), .k = int(w.k), .bits = w.bits, .group = w.group, .fp16 = 0, .out16 = out.ptr }, .{}, o.stream);
            return true;
        },
        .bf16 => |h| {
            if (m == 0 or x.kind != .bf16 or out.kind != .bf16) return error.BadShape;
            if (o.stream == counting) return true;
            if (o.draft_bf16 and launches.draft.bf16GemmFits(o.l, x.ptr, h.weight, out.ptr, m, proj.n, proj.k)) {
                try launches.draft.bf16Gemm(o.l, x.ptr, h.weight, out.ptr, m, proj.n, proj.k, o.stream);
                return true;
            }
            const b = o.blas orelse return error.BadShape;
            if (b.stream.handle != o.stream) return error.BadShape;
            b.project(x.ptr, h.weight, out.ptr, m, proj.n, proj.k) catch |err| return if (err == error.Invalid) error.BadShape else error.HipFailed;
            return true;
        },
        .dense => return false,
    }
}

/// silu(gate) x up into `act` (m, n / 2) from an interleaved gate/up BF16 projection (n, k), in the WMMA epilogue.
pub fn projectSilu(o: Ops, x: Tensor, proj: Projection, m: usize, act: Tensor) Error!void {
    const h = switch (proj.handle orelse return error.BadShape) {
        .dense => |d| d,
        .mlx, .bf16 => return error.BadShape,
    };
    if (h.dtype != .bf16 or m == 0 or x.kind != .bf16 or act.kind != .bf16) return error.BadShape;
    if (o.l.dense.siluRefusal(x.ptr, h.weight, act.ptr, int(m), int(proj.n), int(proj.k)) != null) return error.BadShape;
    try o.l.dense.gemmSilu(o.l.r, x.ptr, h.weight, act.ptr, int(m), int(proj.n), int(proj.k), o.stream);
}

/// Up to four products of the same `m` rows in one launch; false, nothing launched, when no grouped tile takes them.
pub fn projectGroup(o: Ops, x: Tensor, ps: []const Projection, m: usize, outs: []Tensor) Error!bool {
    if (ps.len >= 2 and ps[0].nvfp4 != null) return nvfp4.group(o, x, ps, m, outs);
    var ws: [4]Affine = undefined;
    if (ps.len > ws.len) return false;
    // a decoded projection without records (unpacked NVFP4, FP8) has no grouped tile
    for (ps, ws[0..ps.len]) |pr, *w| switch (pr.handle orelse return false) {
        .mlx => |h| w.* = affineOf(pr, h),
        .dense, .bf16 => return false,
    };
    return affineGroup(o, x, ws[0..ps.len], m, outs);
}

/// Fused NVFP4 gate and up with silu(gate) * up in the WMMA epilogue, BF16 out; null when unsupported.
pub const projectSwiglu = nvfp4.swiglu;

/// The routed gate and up with the activation as the epilogue; null when the format or the tile does not take it.
pub fn projectRoutedAct(o: Ops, x: Tensor, proj: Projection, items: u64, count: usize, members: u64, pairs: usize, x_div: usize, rows: usize, limit: f32) Error!?Tensor {
    switch (proj.handle orelse return null) {
        .mlx => |h| return affineRoutedAct(o, x, affineOf(proj, h), items, count, members, pairs, x_div, rows, limit),
        .dense, .bf16 => return null,
    }
}

/// `project` (fp32) then tf_nemo_relu2 into `out`, in one launch; false where another tile takes the product.
pub fn projectRelu2(o: Ops, x: Tensor, proj: Projection, m: usize, out: Tensor) Error!bool {
    const h = switch (proj.handle orelse return false) {
        .mlx => |h| h,
        .dense, .bf16 => return false,
    };
    const w = affineOf(proj, h);
    try w.check();
    if (o.prefill or !o.fused() or m == 0 or x.kind == .f32 or out.kind != x.kind) return false;
    const fp16 = x.kind == .f16;
    if ((fp16 and o.bf16) or (!fp16 and !o.bf16)) return false;
    const tile = o.l.affine.choose(.project, .decode, shapeOf(o, x, w, m)) orelse return false;
    if (tile.family != .stream) return false;
    const kind = w.tables.table();
    try o.l.affine.relu2Go(o.l.r, .{
        .x = x.ptr,
        .words = w.words,
        .scale = .{ .p = w.scale, .kind = kind },
        .bias = .{ .p = w.bias, .kind = kind },
        .out = 0,
        .m = int(m),
        .n = int(w.n),
        .k = int(w.k),
        .bits = w.bits,
        .group = w.group,
        .fp16 = @intFromBool(fp16),
        .out16 = out.ptr,
    }, 1, o.stream);
    return true;
}

/// `projectRouted` then tf_nemo_relu2 into `out` (pairs, N), in one launch; false where another tile takes it.
pub fn projectRoutedRelu2(
    o: Ops,
    x: Tensor,
    proj: Projection,
    items: u64,
    count: usize,
    members: u64,
    x_div: usize,
    rows: usize,
    out: Tensor,
) Error!bool {
    const h = switch (proj.handle orelse return false) {
        .mlx => |h| h,
        .dense, .bf16 => return false,
    };
    const w = affineOf(proj, h);
    try w.check();
    if (o.prefill or !o.fused() or x.kind == .f32 or out.kind != x.kind) return false;
    return o.l.affine.routedRelu2(o.l.r, .{
        .x = x.ptr,
        .words = w.words,
        .scale = .{ .p = w.scale, .kind = w.tables.table() },
        .bias = .{ .p = w.bias, .kind = w.tables.table() },
        .out = 0,
        .m = int(rows),
        .n = int(w.n),
        .k = int(w.k),
        .bits = w.bits,
        .group = w.group,
        .fp16 = @intFromBool(x.kind == .f16),
        .route = .{ .items = items, .members = members, .x_div = int(x_div) },
        .out16 = out.ptr,
    }, int(count), o.stream);
}

/// `projectRoutedRelu2` into `out` and `projectRelu2` of `plain` into `plain_out` in one launch; false where it can't.
pub fn projectRoutedPlainRelu2(
    o: Ops,
    x: Tensor,
    routed: Projection,
    items: u64,
    count: usize,
    members: u64,
    x_div: usize,
    rows: usize,
    out: Tensor,
    plain: Projection,
    plain_out: Tensor,
) Error!bool {
    const ha = switch (routed.handle orelse return false) {
        .mlx => |h| h,
        .dense, .bf16 => return false,
    };
    const hb = switch (plain.handle orelse return false) {
        .mlx => |h| h,
        .dense, .bf16 => return false,
    };
    const wa = affineOf(routed, ha);
    const wb = affineOf(plain, hb);
    try wa.check();
    try wb.check();
    if (o.prefill or !o.window or !o.fused() or x.kind == .f32) return false;
    if (out.kind != x.kind or plain_out.kind != x.kind) return false;
    if (rows != 1) return false;
    const fp16 = x.kind == .f16;
    if ((fp16 and o.bf16) or (!fp16 and !o.bf16)) return false;
    const a: affine_launch.Arg = .{
        .x = x.ptr,
        .words = wa.words,
        .scale = .{ .p = wa.scale, .kind = wa.tables.table() },
        .bias = .{ .p = wa.bias, .kind = wa.tables.table() },
        .out = 0,
        .m = 1,
        .n = int(wa.n),
        .k = int(wa.k),
        .bits = wa.bits,
        .group = wa.group,
        .fp16 = @intFromBool(fp16),
        .route = .{ .items = items, .members = members, .x_div = int(x_div) },
        .out16 = out.ptr,
    };
    const b: affine_launch.Arg = .{
        .x = x.ptr,
        .words = wb.words,
        .scale = .{ .p = wb.scale, .kind = wb.tables.table() },
        .bias = .{ .p = wb.bias, .kind = wb.tables.table() },
        .out = 0,
        .m = 1,
        .n = int(wb.n),
        .k = int(wb.k),
        .bits = wb.bits,
        .group = wb.group,
        .fp16 = @intFromBool(fp16),
        .out16 = plain_out.ptr,
    };
    return @import("../launches/affine_pair.zig").relu2PairGo(&o.l.affine, o.l.r, a, b, int(count), o.stream);
}

/// matmul_routed on a stack of experts: the plan's first `live` items (the rest are empty) in one launch; out fp32.
pub fn projectRouted(o: Ops, x: Tensor, proj: Projection, items: u64, count: usize, members: u64, pairs: usize, x_div: usize, rows: usize, expert_rows: usize, live: usize) Error!u64 {
    if (proj.nvfp4) |h| return nvfp4.routed(o, x, proj, h, items, count, members, pairs, x_div, rows);
    switch (proj.handle orelse return error.BadShape) {
        .mlx => |h| return affineRouted(o, x, affineOf(proj, h), items, count, members, pairs, x_div, rows, expert_rows, live),
        .dense, .bf16 => return error.BadShape,
    }
}

/// gather_rows: `n` embedding rows of a table of any format with a row gather, by device ids, dequantized into `out`.
pub fn embedRows(o: Ops, table: Projection, ids: u64, n: usize, out: Tensor) Error!void {
    if (table.nvfp4) |h| {
        if (h.codes == 0 or h.scale == 0 or h.globals != 0 or table.k % 16 != 0) return error.BadShape;
        const kind: t.Kind = switch (h.tables) {
            .f32 => .f32,
            .bf16 => .bf16,
            .f16 => .f16,
        };
        return o.l.tf_embed_nvfp4(p(h.codes), p(h.scale), @backingInt(kind), h.global, @ptrFromInt(ids), int(n), int(table.k), p(out.ptr), @backingInt(out.kind), o.stream);
    }
    switch (table.handle orelse return error.BadShape) {
        .mlx => |h| return embedAffine(o, affineOf(table, h), ids, n, out),
        .dense => |h| try o.l.tf_embed_dense(p(h.weight), @backingInt(try kindOf(h.dtype)), @ptrFromInt(ids), int(n), int(table.k), p(out.ptr), @backingInt(out.kind), o.stream),
        .bf16 => |h| try o.l.tf_embed_dense(p(h.weight), @backingInt(t.Kind.bf16), @ptrFromInt(ids), int(n), int(table.k), p(out.ptr), @backingInt(out.kind), o.stream),
    }
}

/// The product of `m` rows of x with `w` as the registry sees it; a lane round keeps its decode tile at any row count.
fn shapeOf(o: Ops, x: Tensor, w: Affine, m: usize) registry.Shape {
    return .{
        .m = @intCast(m),
        .n = w.n,
        .k = w.k,
        .bits = w.bits,
        .group = w.group,
        .fp16 = x.kind == .f16,
        .tables = switch (w.tables) {
            .f32 => .f32,
            .bf16 => .bf16,
            .f16 => .f16,
        },
        .x_aligned = x.ptr % 16 == 0,
        .words_aligned = w.words % affine_launch.Kernels.gemmAlign(w.bits) == 0,
        .round = o.window,
    };
}

/// matmul(x, ...) as the Python wrapper runs it on the auto schedule: fp32 (`f32_out`), else the input dtype.
pub fn affine(o: Ops, x: Tensor, w: Affine, m: usize, f32_out: bool) Error!Tensor {
    try w.check();
    if (m == 0) return error.BadShape;
    const fp16 = x.kind == .f16;
    if (x.kind == .f32 or (fp16 and o.bf16) or (!fp16 and !o.bf16)) return error.BadShape;
    const n: usize = w.n;
    const kind = w.tables.table();
    var half = false;
    const z = o.l;
    const shape = shapeOf(o, x, w, m);
    if (wmma12(o, x, &.{w}, m)) |fs| {
        const out = try o.arena.take(m * n * @as(usize, if (f32_out) 4 else 2));
        const pk: c_int = if (w.packed_w12) 3 else kind;
        try fs.go(z.r, .{ .x = x.ptr, .words = w.words, .scale = .{ .p = w.scale, .kind = pk }, .bias = .{ .p = w.bias, .kind = pk }, .out = if (f32_out) out else 0, .m = int(m), .n = int(n), .k = int(w.k), .bits = w.bits, .group = w.group, .fp16 = 0, .out16 = if (f32_out) 0 else out }, .{}, o.stream);
        return .{ .ptr = out, .kind = if (f32_out) .f32 else x.kind };
    }
    if (w.packed_w12) return error.BadShape;
    const tile = z.affine.choose(.project, if (o.prefill) .prefill else .decode, shape) orelse return error.BadShape;
    half = !f32_out and tile.roundsAct(shape);
    const out = try o.arena.take(m * n * @as(usize, if (half) 2 else 4));
    {
        const arg: affine_launch.Arg = .{
            .x = x.ptr,
            .words = w.words,
            .scale = .{ .p = w.scale, .kind = kind },
            .bias = .{ .p = w.bias, .kind = kind },
            .out = if (half) 0 else out,
            .m = int(m),
            .n = int(n),
            .k = int(w.k),
            .bits = w.bits,
            .group = w.group,
            .fp16 = @intFromBool(fp16),
            .out16 = if (half) out else 0,
        };
        const c: affine_launch.Call = .{ .r = z.r, .s = o.stream, .arg = arg };
        if (o.prefill) try z.affine.prefillGo(tile, c) else try tile.launch(&z.affine, c);
    }
    if (half) return .{ .ptr = out, .kind = x.kind };
    if (f32_out) return .{ .ptr = out, .kind = .f32 };
    const narrow = try o.arena.take(m * n * 2);
    try o.cast(.{ .ptr = out, .kind = .f32 }, .{ .ptr = narrow, .kind = x.kind }, m * n);
    return .{ .ptr = narrow, .kind = x.kind };
}

/// Up to four products of the same rows in one stream-tile launch, rounded to x's kind; false if unsupported.
pub fn affineGroup(o: Ops, x: Tensor, ws: []const Affine, m: usize, outs: []Tensor) Error!bool {
    const z = o.l;
    if (o.prefill or !o.fused() or ws.len < 2 or ws.len > 4 or m == 0 or x.kind == .f32) return false;
    var widest: u32 = 0;
    for (ws) |w| {
        try w.check();
        if (w.k != ws[0].k or w.bits != ws[0].bits or w.group != ws[0].group or w.tables != ws[0].tables or w.partial or w.packed_w12 != ws[0].packed_w12) return false;
        widest = @max(widest, w.n);
    }
    const kind = ws[0].tables.table();
    var widest_w = ws[0];
    widest_w.n = widest;
    const fast = wmma12(o, x, ws, m);
    if (fast == null and (ws[0].packed_w12 or z.affine.choose(.group, .decode, shapeOf(o, x, widest_w, m)) == null)) return false;
    var sides: [4]affine_launch.Side = undefined;
    for (ws, outs[0..ws.len], sides[0..ws.len]) |w, *out, *side| {
        out.* = .{ .ptr = try o.arena.take(m * w.n * 2), .kind = x.kind };
        side.* = .{ .words = w.words, .scale = w.scale, .bias = w.bias, .n = int(w.n), .out = out.ptr };
    }
    const arg: affine_launch.Arg = .{
        .x = x.ptr,
        .words = 0,
        .scale = .{ .p = 0, .kind = kind },
        .bias = .{ .p = 0, .kind = kind },
        .out = 0,
        .m = int(m),
        .n = int(widest),
        .k = int(ws[0].k),
        .bits = int(ws[0].bits),
        .group = int(ws[0].group),
        .fp16 = @intFromBool(x.kind == .f16),
    };
    if (fast) |fs| {
        var group: affine_launch.StreamSides = .{ .count = @intCast(ws.len), .out_half = 1 };
        for (sides[0..ws.len], 0..) |side, at| {
            group.words[at] = side.words;
            group.scale[at] = side.scale;
            group.bias[at] = side.bias;
            group.out[at] = side.out;
            group.n[at] = side.n;
        }
        var arg_w = arg;
        if (ws[0].packed_w12) {
            arg_w.scale.kind = 3;
            arg_w.bias.kind = 3;
        }
        try fs.go(z.r, arg_w, group, o.stream);
        return true;
    }
    try z.affine.groupRun(z.r, arg, sides[0..ws.len], true, o.stream);
    return true;
}

/// Opt-in gfx12 WMMA tile where it takes every product of `ws` over `m` rows outside lane rounds and prompts.
pub fn wmma12(o: Ops, x: Tensor, ws: []const Affine, m: usize) ?*const @import("../launches/affine_wmma12.zig").Functions {
    const fs = if (o.l.affine.wmma12) |*fs| fs else return null;
    if (o.prefill or o.window or !o.draftFused() or x.kind != .bf16 or x.ptr % 16 != 0) return null;
    for (ws) |w| {
        if (w.partial or w.tables == .f32 or w.words % 16 != 0) return null;
        if (!@import("../launches/affine_wmma12.zig").takes(m, w.k, w.bits, w.group, o.draft)) return null;
    }
    return fs;
}

/// Routed gate and up in one launch, silu(gate) * up as epilogue into x's kind; null when the tile cannot.
pub fn affineRoutedAct(o: Ops, x: Tensor, w: Affine, items: u64, count: usize, members: u64, pairs: usize, x_div: usize, rows: usize, limit: f32) Error!?Tensor {
    const z = o.l;
    if (o.prefill or !o.fused() or x.kind == .f32 or w.n % 2 != 0) return null;
    try w.check();
    const kind = w.tables.table();
    var shape = shapeOf(o, x, w, rows);
    shape.pairs = true;
    if (z.affine.choose(.routed_act, .decode, shape) == null) return null;
    const out = try o.arena.take(pairs * (w.n / 2) * 2);
    const arg: affine_launch.Arg = .{
        .x = x.ptr,
        .words = w.words,
        .scale = .{ .p = w.scale, .kind = kind },
        .bias = .{ .p = w.bias, .kind = kind },
        .out = 0,
        .m = int(rows),
        .n = int(w.n),
        .k = int(w.k),
        .bits = int(w.bits),
        .group = int(w.group),
        .fp16 = @intFromBool(x.kind == .f16),
        .route = .{ .items = items, .members = members, .x_div = int(x_div) },
        .out16 = out,
    };
    if (!try z.affine.pairRun(z.r, arg, limit, int(count), o.stream)) return null;
    return .{ .ptr = out, .kind = x.kind };
}

/// matmul_routed: every item (expert, first, count) in one launch over stacked weights; out (pairs, N) fp32.
pub fn affineRouted(o: Ops, x: Tensor, w: Affine, items: u64, count: usize, members: u64, pairs: usize, x_div: usize, rows: usize, expert_rows: usize, live: usize) Error!u64 {
    try w.check();
    const out = try o.arena.of(f32, pairs * w.n);
    if (o.prefill) {
        // a routed prompt without its plan's average rows an expert can't choose its tile: refuse it by name
        if (expert_rows == 0) return error.BadShape;
        const z = o.l;
        const kind = w.tables.table();
        try z.affine.prefillLaunch(z.r, .{ .x = x.ptr, .words = w.words, .scale = .{ .p = w.scale, .kind = kind }, .bias = .{ .p = w.bias, .kind = kind }, .out = out, .m = int(rows), .n = int(w.n), .k = int(w.k), .bits = int(w.bits), .group = int(w.group), .fp16 = @intFromBool(x.kind == .f16), .route = .{ .items = items, .members = members, .x_div = int(x_div) } }, o.stream, int(count), int(pairs), int(expert_rows), int(live));
        return out;
    }
    try o.l.tf_affine_routed(p(x.ptr), p(w.words), p(w.scale), p(w.bias), w.tables.table(), p(out), i(items), int(count), i(members), int(x_div), int(rows), int(w.n), int(w.k), w.bits, w.group, @intFromBool(x.kind == .f16), o.stream);
    return out;
}

test "a routed prompt without its average rows per expert refuses, instead of guessing the 64-row tile" {
    var arena = @import("../arena.zig").Arena.counting();
    const o: Ops = .{ .l = undefined, .bf16 = true, .stream = null, .arena = &arena, .prefill = true };
    const x = Tensor{ .ptr = 0, .kind = .bf16 };
    const w = Affine{ .words = 0, .scale = 0, .bias = 0, .tables = .bf16, .n = 1024, .k = 2048, .bits = 4, .group = 64 };
    try std.testing.expectError(error.BadShape, affineRouted(o, x, w, 1, 8, 1, 8, 1, 128, 0, 8));
}

/// The MLX affine gather: `n` embedding rows of width `table.k` by device ids, dequantized into `out`.
pub fn embedAffine(o: Ops, table: Affine, ids: u64, n: usize, out: Tensor) Error!void {
    try table.check();
    try o.l.tf_embed_rows(p(table.words), p(table.scale), p(table.bias), @backingInt(table.tables), @ptrFromInt(ids), int(n), table.bits, table.group, int(table.k), p(out.ptr), @backingInt(out.kind), o.stream);
}

/// x (rows, k) of x's kind times fp32 weights (n, k), out (rows, n) in x's kind: an unquantized draft projection.
pub fn denseRows(o: Ops, x: Tensor, w: u64, out: Tensor, rows: usize, n: usize, k: usize) Error!void {
    try o.l.tf_dense_rows(p(x.ptr), @backingInt(x.kind), f(w), p(out.ptr), int(rows), int(n), int(k), o.stream);
}

/// x (rows, k) BF16 times BF16 weights [n, k] on `tile`: `out` fp32, or BF16 rounded once.
pub fn denseGemm(o: Ops, tile: DenseTile, x: Tensor, w: u64, out: Tensor, rows: usize, n: usize, k: usize) Error!void {
    if (x.kind != .bf16 or out.kind == .f16) {
        return error.BadShape;
    }
    const wide = out.kind == .f32;
    if (o.l.dense.refusal(tile, x.ptr, w, int(rows), int(n), int(k)) != null) {
        return error.BadShape;
    }
    try o.l.dense.gemm(o.l.r, tile, x.ptr, w, if (wide) out.ptr else 0, if (wide) 0 else out.ptr, int(rows), int(n), int(k), o.stream);
}

/// The kernels' element kind of a dense weight's dtype.
fn kindOf(dtype: quant.DType) Error!t.Kind {
    return switch (dtype) {
        .f32 => .f32,
        .bf16 => .bf16,
        .f16 => .f16,
        else => error.BadShape,
    };
}

/// An FP8 product: the checkpoint's E4M3 codes as stored, decoded in flight and scaled once in f32.
fn fp8Project(o: Ops, x: Tensor, proj: Projection, h: quant.fp8.Matrix, m: usize, f32_out: bool) Error!Tensor {
    if (m == 0 or x.kind != .bf16 or !o.bf16) {
        return error.BadShape;
    }
    const wide: Tensor = .{ .ptr = try o.arena.take(m * proj.n * 4), .kind = .f32 };
    if (o.stream == counting) return .{ .ptr = try o.arena.take(m * proj.n * (if (f32_out) 4 else x.kind.size())), .kind = if (f32_out) .f32 else x.kind };
    const launched = @import("../launches/fp8.zig");
    const w: launched.Weight = .{
        .x = x.ptr,
        .codes = h.codes,
        .scale = h.scale,
        .out = wide.ptr,
        .m = int(m),
        .n = int(proj.n),
        .k = int(proj.k),
    };
    launched.Kernels.gemmGo(&o.l.fp8, o.l.r, w, o.stream) catch |err|
        return if (err == error.Invalid) error.BadShape else error.HipFailed;
    if (f32_out) return wide;
    const narrow: Tensor = .{ .ptr = try o.arena.take(m * proj.n * x.kind.size()), .kind = x.kind };
    try o.cast(wide, narrow, m * proj.n);
    return narrow;
}

test "a grouped product declines both ModelOpt formats; plain NVFP4 refuses stacks and routed validates before counting" {
    var arena = @import("../arena.zig").Arena.counting();
    const o: Ops = .{ .l = undefined, .bf16 = true, .stream = null, .arena = &arena };
    const x = Tensor{ .ptr = 0, .kind = .bf16 };
    const nv: Projection = .{ .n = 1024, .k = 2048, .nvfp4 = .{ .codes = 0, .scale = 0, .tables = .bf16, .global = 1 } };
    const fp: Projection = .{ .n = 1024, .k = 2048, .fp8 = .{ .codes = 0, .scale = 0 } };
    var outs: [4]Tensor = undefined;
    try std.testing.expect(!(try projectGroup(o, x, &.{ nv, fp }, 1, &outs)));
    const stack: Projection = .{ .n = 1024, .k = 2048, .nvfp4 = .{ .codes = 1, .scale = 2, .tables = .bf16, .global = 1, .globals = 3, .split_globals = true, .experts = 4 } };
    try std.testing.expectError(error.BadShape, project(o, x, stack, 1, true));
    try std.testing.expectError(error.BadShape, nvfp4.routed(o, x, stack, stack.nvfp4.?, 1, 1, 1, 1, 0, 1));
    const no_exp: Projection = .{ .n = 1024, .k = 2048, .nvfp4 = .{ .codes = 1, .scale = 2, .tables = .bf16, .global = 1, .globals = 3, .split_globals = true, .experts = 0 } };
    try std.testing.expectError(error.BadShape, nvfp4.routed(o, x, no_exp, no_exp.nvfp4.?, 1, 1, 1, 1, 1, 1));
    const odd: Projection = .{ .n = 1025, .k = 2048, .nvfp4 = stack.nvfp4 };
    try std.testing.expectError(error.BadShape, nvfp4.routed(o, x, odd, odd.nvfp4.?, 1, 1, 1, 1, 1, 1));
}

test "non-drafter bf16 projections stay on rocBLAS even when gfx12 draft BF16 tiles fit" {
    const Mock = struct {
        var launches_n: usize = 0;
        fn launch(_: @import("../abi.zig").Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: @import("../abi.zig").Stream, _: [*c]?*anyopaque, _: [*c]?*anyopaque) callconv(.c) @import("../abi.zig").Result {
            launches_n += 1;
            return 0;
        }
    };
    var rt: @import("../runtime.zig").Runtime = undefined;
    rt.api.hipModuleLaunchKernel = Mock.launch;
    var launcher: launches.Launcher = undefined;
    launcher.r = &rt;
    launcher.dense.wmma12 = true;
    launcher.draft.bf16_gemm_16x16_wk8 = .{ .r = &rt, .handle = @ptrFromInt(0x100) };

    var arena = @import("../arena.zig").Arena.counting();
    const x: Tensor = .{ .ptr = 0x1000, .kind = .bf16 };
    const dst: Tensor = .{ .ptr = 0x4000, .kind = .bf16 };
    const bf16_proj: Projection = .{ .n = 256, .k = 256, .handle = .{ .bf16 = .{ .weight = 0x2000 } } };

    Mock.launches_n = 0;
    const non_draft: Ops = .{ .l = &launcher, .bf16 = true, .stream = null, .arena = &arena };
    try std.testing.expectError(error.BadShape, project(non_draft, x, bf16_proj, 16, false));
    try std.testing.expectError(error.BadShape, projectInto(non_draft, x, bf16_proj, 16, dst));
    try std.testing.expectEqual(@as(usize, 0), Mock.launches_n);

    const draft_ops: Ops = .{ .l = &launcher, .bf16 = true, .stream = null, .arena = &arena, .draft_bf16 = true };
    _ = try project(draft_ops, x, bf16_proj, 16, false);
    try std.testing.expect(try projectInto(draft_ops, x, bf16_proj, 16, dst));
    try std.testing.expectEqual(@as(usize, 2), Mock.launches_n);
}
