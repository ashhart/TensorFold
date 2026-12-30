//! FITQ file-tile storage and dispatch contract; payload validation precedes every buffer allocation.
const std = @import("std");
const fitq = @import("fitq");
pub const format = fitq;
pub const oracle = @import("fitq_oracle.zig");
pub const v2 = if (@hasDecl(fitq, "metal_v2")) fitq.metal_v2 else struct {};
pub const v2_moe = if (@hasDecl(fitq, "metal_v2_moe")) fitq.metal_v2_moe else struct {};
pub const alignment: u64 = 256;
pub const threads: u32 = 128;
pub const language: usize = (3 << 16) | 2;
pub const Args = extern struct {
    n: u32,
    k: u32,
    code: u32,
    rot_in: u32,
    rot_out: u32,
    experts: u32,
    tokens: u32,
    topk: u32,
    unit: f32,
};
pub const RotArgs = extern struct { count: u32, after: u32 };
pub const Entry = struct { symbol: []const u8, tg_bytes: u32, buffers: u8 };
pub const entries = [_]Entry{
    .{ .symbol = "tf_metal_fitq_dequant", .tg_bytes = 0, .buffers = 5 },
    .{ .symbol = "tf_metal_fitq_rot_128", .tg_bytes = 512, .buffers = 4 },
    .{ .symbol = "tf_metal_fitq_rot_256", .tg_bytes = 1024, .buffers = 4 },
    .{ .symbol = "tf_metal_fitq_rot_512", .tg_bytes = 2048, .buffers = 4 },
    .{ .symbol = "tf_metal_fitq_gemv_bf16", .tg_bytes = 4096, .buffers = 7 },
    .{ .symbol = "tf_metal_fitq_moe_gemv_bf16", .tg_bytes = 4096, .buffers = 8 },
};
pub const Span = struct { offset: u64, bytes: u64 };
pub const Layout = struct { payload: Span, scales: Span, sign_in: Span, sign_out: Span, bytes: u64 };
pub const Plan = struct { args: Args, layout: Layout };
pub const Dispatch = struct {
    args: Args,
    groups: [3]u32,
    input_bytes: u64,
    output_bytes: u64,
    route_bytes: u64,
};
pub const Dequant = struct {
    args: Args,
    groups: [3]u32,
    elements: u64,
    code_bytes: u64,
    weight_bytes: u64,

    pub fn checkOutputs(d: Dequant, code_bytes: u64, weight_bytes: u64) !void {
        if (code_bytes < d.code_bytes or weight_bytes < d.weight_bytes) return error.ShortOutput;
    }
};

fn add(a: u64, b: u64) !u64 {
    return std.math.add(u64, a, b) catch error.Overflow;
}

fn mul(a: u64, b: u64) !u64 {
    return std.math.mul(u64, a, b) catch error.Overflow;
}

fn aligned(n: u64) !u64 {
    return (try add(n, alignment - 1)) & ~(alignment - 1);
}

fn span(cursor: *u64, n: u64) !Span {
    const at = try aligned(cursor.*);
    cursor.* = try add(at, n);
    return .{ .offset = at, .bytes = n };
}

pub fn rotation(b: usize, n: usize) bool {
    return (b == 1 or b == 128 or b == 256 or b == 512) and n != 0 and n % b == 0;
}

pub fn signBytes(n: u64) u64 {
    return ((n + 31) / 32) * 4;
}

fn signs(bytes: []const u8, n: usize, b: usize) !void {
    if (bytes.len != (if (b == 1) 0 else signBytes(n))) return error.BadSigns;
    if (b != 1 and n % 32 != 0) {
        const last = std.mem.readInt(u32, bytes[bytes.len - 4 ..][0..4], .little);
        if (last >> @as(u5, @intCast(n % 32)) != 0) return error.BadSigns;
    }
}

/// Plans uniform expert matrices without repacking; callers supply signs resolved by the checked file index.
pub fn record(r: *const fitq.Record, si: []const u8, experts: u32) !Plan {
    if (r.isFitq2()) return error.UnsupportedFitqVersion;
    if (r.kind != .@"packed" and r.kind != .plain8) return error.UnsupportedKind;
    if (r.rank != 2 or experts == 0) return error.BadShape;
    const n = std.math.cast(u32, r.shape[0]) orelse return error.BadShape;
    const k = std.math.cast(u32, r.shape[1]) orelse return error.BadShape;
    if (n == 0 or k == 0 or n % 16 != 0 or k % 16 != 0) return error.BadShape;
    if (!rotation(r.rot_in, k) or !rotation(r.rot_out, n)) return error.BadRotation;
    if ((r.sign_in != null) != (r.rot_in != 1)) return error.BadSigns;
    try signs(si, k, r.rot_in);
    try signs(r.parts.out_signs, n, r.rot_out);
    const code: u32 = if (r.kind == .plain8) 7 else if (r.code) |c| @backingInt(c) else return error.BadCode;
    if (r.kind == .plain8 and r.code != null) return error.BadCode;
    const unit: f32 = if (code == 7) 1 else @floatCast(r.unit);
    if (code != 7 and (!(unit > 0) or !std.math.isFinite(unit) or @as(f64, unit) != r.unit))
        return error.BadUnit;
    const elems = try mul(n, k);
    const payload = if (code == 7) elems else try mul(elems / 256, @as(u64, r.code.?.spec().W) * 4);
    const data = if (code == 7) r.parts.u8 else r.parts.streams;
    if (data.len != payload or r.parts.s_row.len != @as(u64, n) * 2) return error.BadPartSize;
    for (0..n) |i| {
        const h = std.mem.readInt(u16, r.parts.s_row[i * 2 ..][0..2], .little);
        if (h & 0x7FFF == 0 or h & 0x7C00 == 0x7C00) return error.BadScale;
    }
    const args = Args{
        .n = n,
        .k = k,
        .code = code,
        .rot_in = @intCast(r.rot_in),
        .rot_out = @intCast(r.rot_out),
        .experts = experts,
        .tokens = 1,
        .topk = 1,
        .unit = unit,
    };
    return .{ .args = args, .layout = try storage(args) };
}

/// A checked geometry can be budgeted without mapping or materializing the checkpoint payload.
pub fn storage(a: Args) !Layout {
    if (a.n == 0 or a.k == 0 or a.n % 16 != 0 or a.k % 16 != 0 or a.experts == 0) return error.BadShape;
    if (a.code > 7) return error.BadCode;
    if (!rotation(a.rot_in, a.k) or !rotation(a.rot_out, a.n)) return error.BadRotation;
    const words = [_]u64{ 16, 20, 24, 28, 32, 40, 48, 64 };
    const elems = try mul(a.n, a.k);
    const payload = try mul(elems / 256, words[a.code] * 4);
    var cursor: u64 = 0;
    const data = try span(&cursor, try mul(payload, a.experts));
    const scales = try span(&cursor, try mul(@as(u64, a.n) * 2, a.experts));
    const si = try span(&cursor, if (a.rot_in == 1) 0 else try mul(signBytes(a.k), a.experts));
    const so = try span(&cursor, if (a.rot_out == 1) 0 else try mul(signBytes(a.n), a.experts));
    return .{ .payload = data, .scales = scales, .sign_in = si, .sign_out = so, .bytes = try aligned(cursor) };
}

/// Expanded U8 codes and FP32 weights need separate checked extents even when compressed storage fits.
pub fn dequantize(a: Args) !Dequant {
    _ = try storage(a);
    const elements = try mul(try mul(a.experts, a.n), a.k);
    return .{
        .args = a,
        .groups = .{ (a.k - 1) / threads + 1, a.n, a.experts },
        .elements = elements,
        .code_bytes = try mul(elements, @sizeOf(u8)),
        .weight_bytes = try mul(elements, @sizeOf(f32)),
    };
}

pub fn batch(records_in: []const fitq.Record, signs_in: []const []const u8) !Plan {
    if (records_in.len == 0 or records_in.len != signs_in.len) return error.BadShape;
    var plan = try record(&records_in[0], signs_in[0], 1);
    for (records_in[1..], signs_in[1..]) |*r, si| {
        if (!sameExpert(plan, try record(r, si, 1))) return error.MixedExperts;
    }
    plan.args.experts = std.math.cast(u32, records_in.len) orelse return error.BadShape;
    plan.layout = try storage(plan.args);
    return plan;
}

/// The checked reader verifies FITQ 1.0 constants, hashes, extents and sign references before this adapter.
pub fn fromFile(file: *const fitq.File, name: []const u8) !Plan {
    const r = file.record(name) orelse return error.MissingRecord;
    const si = if (r.sign_in) |s| (file.record(s) orelse return error.BadSigns).parts.bits else &.{};
    return record(r, si, 1);
}

pub fn sameExpert(a: Plan, b: Plan) bool {
    var x = a.args;
    var y = b.args;
    x.experts = 1;
    y.experts = 1;
    return std.meta.eql(x, y);
}

/// Grids are [output rotation blocks, tokens, route slots]; each slot writes its own unweighted BF16 row.
pub fn dispatch(p: Plan, tokens: u32, topk: u32, routes: ?[]const u32) !Dispatch {
    if (tokens == 0 or topk == 0) return error.BadDispatch;
    if (routes) |ids| {
        if (ids.len != try mul(tokens, topk)) return error.BadRoutes;
        for (ids) |id| if (id >= p.args.experts and id != std.math.maxInt(u32)) return error.BadRoutes;
    } else if (topk != 1 or p.args.experts != 1) return error.BadRoutes;
    var args = p.args;
    args.tokens = tokens;
    args.topk = topk;
    const rows = try mul(tokens, topk);
    return .{ .args = args, .groups = .{ args.n / args.rot_out, tokens, topk }, .input_bytes = try mul(try mul(tokens, args.k), 2), .output_bytes = try mul(try mul(rows, args.n), 2), .route_bytes = if (routes != null) try mul(rows, 4) else 0 };
}

pub const Budget = struct {
    weights: u64,
    kv: u64 = 0,
    activations: u64 = 0,
    runtime: u64 = 0,
    reserve: u64 = 0,

    pub fn total(b: Budget) !u64 {
        return add(try add(try add(try add(b.weights, b.kv), b.activations), b.runtime), b.reserve);
    }

    pub fn admit(b: Budget, physical: u64, recommended: u64) !u64 {
        const used = try b.total();
        if (used > @min(physical, recommended)) return error.ResidencyBudget;
        return used;
    }
};

/// Sum resident buffers, counting a shared allocation once at its owning layer.
pub fn resident(plans: []const Plan) !u64 {
    var total: u64 = 0;
    for (plans) |p| total = try add(total, p.layout.bytes);
    return total;
}
