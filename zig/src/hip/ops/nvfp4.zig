//! ModelOpt NVFP4 products: unpacked GEMM, packed WMMA records, grouped projections, SwiGLU and routed experts.
const t = @import("types.zig");
const quant = @import("core").quant;
const Ops = @import("ops.zig").Ops;
const counting = @import("../launches/util.zig").counting;
const Error = t.Error;
const Tensor = t.Tensor;
const Projection = quant.Projection;
const Matrix = quant.nvfp4.Matrix;
const int = t.int;

/// An NVFP4 product: the checkpoint's codes and group scales as stored, e2m1 decoded in flight by one kernel.
pub fn project(o: Ops, x: Tensor, proj: Projection, h: Matrix, m: usize, f32_out: bool) Error!Tensor {
    if (m == 0 or x.kind != .bf16 or !o.bf16 or h.globals != 0) return error.BadShape;
    if (proj.n == 0 or proj.k == 0 or proj.k % 32 != 0) return error.BadShape;
    if (h.records != 0) return records(o, x, proj, h, m, f32_out);
    const wide: Tensor = .{ .ptr = try o.arena.take(m * proj.n * 4), .kind = .f32 };
    // the counting stream sizes the arena: no product runs on its addresses, and its kind is the one stored
    if (o.stream == counting) return .{ .ptr = try o.arena.take(m * proj.n * (if (f32_out) 4 else x.kind.size())), .kind = if (f32_out) .f32 else x.kind };
    const launched = @import("../launches/nvfp4.zig");
    const w: launched.Weight = .{
        .x = x.ptr,
        .words = h.codes,
        .scale = .{ .p = h.scale, .kind = @backingInt(h.tables) },
        .out = wide.ptr,
        .m = int(m),
        .n = int(proj.n),
        .k = int(proj.k),
        .global = h.global,
    };
    // one product for every row count, so a row's bits do not depend on how many rows its round carries
    launched.Kernels.gemmGo(&o.l.nvfp4, o.l.r, w, o.stream) catch |err|
        return if (err == error.Invalid) error.BadShape else error.HipFailed;
    if (f32_out) return wide;
    const narrow: Tensor = .{ .ptr = try o.arena.take(m * proj.n * x.kind.size()), .kind = x.kind };
    try o.cast(wide, narrow, m * proj.n);
    return narrow;
}

/// A records projection through hip.nvfp4_wmma (strictly lossless W4A16).
fn records(o: Ops, x: Tensor, proj: Projection, h: Matrix, m: usize, f32_out: bool) Error!Tensor {
    const kind: t.Kind = if (f32_out) .f32 else .bf16;
    const out: Tensor = .{ .ptr = try o.arena.take(m * proj.n * kind.size()), .kind = kind };
    const wm = @import("../launches/nvfp4_wmma.zig");
    const part: wm.Part = .{ .pack = h.records, .out = out.ptr, .global = h.global, .n = proj.n, .ldo = proj.n };
    o.l.nvfp4_wmma.go(o.l.r, x.ptr, proj.k, m, proj.k, &.{part}, if (f32_out) .f32 else .bf16, o.stream) catch |err|
        return if (err == error.Invalid) error.BadShape else error.HipFailed;
    return out;
}

/// Up to four NVFP4 records projections sharing `x` in one WMMA launch, BF16 out; false when unsupported.
pub fn group(o: Ops, x: Tensor, ps: []const Projection, m: usize, outs: []Tensor) Error!bool {
    const wm = @import("../launches/nvfp4_wmma.zig");
    if (ps.len < 2 or ps.len > wm.most_parts or outs.len < ps.len or m == 0 or x.kind != .bf16 or !o.bf16 or o.prefill) return false;
    const k = ps[0].k;
    for (ps) |pr| {
        const h = pr.nvfp4 orelse return false;
        if (h.records == 0 or h.globals != 0 or pr.k != k or !wm.fits(pr.n, k)) return false;
    }
    if (!o.fused() or !o.l.nvfp4_wmma.wmma12) return false;
    var parts: [wm.most_parts]wm.Part = undefined;
    for (ps, outs[0..ps.len], parts[0..ps.len]) |pr, *out, *part| {
        const h = pr.nvfp4.?;
        out.* = .{ .ptr = try o.arena.take(m * pr.n * 2), .kind = .bf16 };
        part.* = .{ .pack = h.records, .out = out.ptr, .global = h.global, .n = pr.n, .ldo = pr.n };
    }
    o.l.nvfp4_wmma.go(o.l.r, x.ptr, k, m, k, parts[0..ps.len], .bf16, o.stream) catch |err|
        return if (err == error.Invalid) error.BadShape else error.HipFailed;
    return true;
}

/// Fused NVFP4 gate and up with silu(gate) * up in the WMMA epilogue, BF16 out; null when unsupported.
pub fn swiglu(o: Ops, x: Tensor, gate: Projection, up: Projection, m: usize) Error!?Tensor {
    const wm = @import("../launches/nvfp4_wmma.zig");
    if (m == 0 or x.kind != .bf16 or !o.bf16 or o.prefill) return null;
    const hg = gate.nvfp4 orelse return null;
    const hu = up.nvfp4 orelse return null;
    if (hg.records == 0 or hu.records == 0 or hg.globals != 0 or hu.globals != 0) return null;
    if (gate.n != up.n or gate.k != up.k or !wm.fits(gate.n, gate.k)) return null;
    if (!o.fused() or !o.l.nvfp4_wmma.wmma12) return null;
    const out: Tensor = .{ .ptr = try o.arena.take(m * gate.n * 2), .kind = .bf16 };
    const parts = [_]wm.Part{
        .{ .pack = hg.records, .out = out.ptr, .global = hg.global, .n = gate.n, .ldo = gate.n },
        .{ .pack = hu.records, .out = out.ptr, .global = hu.global, .n = up.n, .ldo = up.n },
    };
    o.l.nvfp4_wmma.go(o.l.r, x.ptr, gate.k, m, gate.k, &parts, .swiglu, o.stream) catch |err|
        return if (err == error.Invalid) error.BadShape else error.HipFailed;
    return out;
}

/// Routed NVFP4 experts over hip.moe (items, members); out (pairs, N) fp32.
pub fn routed(o: Ops, x: Tensor, proj: Projection, h: Matrix, items: u64, count: usize, members: u64, pairs: usize, x_div: usize, rows: usize) Error!u64 {
    if (pairs == 0 or count == 0 or rows == 0 or x_div == 0 or x.kind != .bf16 or !o.bf16 or
        proj.n == 0 or proj.k == 0 or proj.k % 32 != 0 or h.globals == 0 or h.experts == 0 or (h.split_globals and proj.n % 2 != 0))
    {
        return error.BadShape;
    }
    const out = try o.arena.of(f32, pairs * proj.n);
    if (o.stream == counting) return out;
    const launched = @import("../launches/nvfp4.zig");
    const arg: launched.Routed = .{
        .x = x.ptr,
        .words = h.codes,
        .scale = .{ .p = h.scale, .kind = @backingInt(h.tables) },
        .globals = h.globals,
        .out = out,
        .items = items,
        .members = members,
        .x_div = int(x_div),
        .m = int(rows),
        .n = int(proj.n),
        .k = int(proj.k),
        .split_globals = @intFromBool(h.split_globals),
        .experts = int(h.experts),
    };
    launched.Kernels.routedGo(&o.l.nvfp4, o.l.r, arg, int(count), o.stream) catch |err|
        return if (err == error.Invalid) error.BadShape else error.HipFailed;
    return out;
}
