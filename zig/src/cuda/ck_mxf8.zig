//! Opt-in sm_12x MXFP8 prompt kernels and the NVFP4 SwiGLU prompt-up (ck_experts image); no default path calls them.
const std = @import("std");
const abi = @import("abi.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const ck = @import("ck.zig");
const grouped = @import("grouped.zig");

const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;
const Plan = grouped.Plan;
const Layer = ck.Layer;

/// Bytes an MXFP8 row quantization of `rows` rows of `k` inputs takes: e4m3 codes, then a UE8M0 scale a 32.
pub fn rowsBytes(rows: usize, k: usize) usize {
    return rows * k + rows * (k / 32);
}

/// Bytes a packed MXFP4 expert tensor takes: packed e2m1 words, then per-32 UE8M0 scales.
pub fn mxf4PackedBytes(count: usize, n: usize, k: usize) [2]usize {
    return .{ count * n * k / 2, count * n * (k / 32) };
}

/// Bytes a packed MXFP8 dense projection takes: e4m3 codes [npad, k], then per-32 UE8M0 scales.
pub fn mxf8PackedBytes(npad: usize, k: usize) [2]usize {
    return .{ npad * k, npad * (k / 32) };
}

/// Column groups covering `n` output columns at width `cg_cols` (a multiple of 128).
pub fn colGroupCount(n: usize, cg_cols: usize) usize {
    return (n + cg_cols - 1) / cg_cols;
}

/// 128-column CTA tiles across all column groups of `tf_ck_mxf8_down_fused_prompt`.
pub fn colGroupTiles(n: usize, cg_cols: usize) usize {
    var total: usize = 0;
    var col: usize = 0;
    while (col < n) : (col += cg_cols) total += ((@min(cg_cols, n - col) / 64) + 1) / 2;
    return total;
}

/// Scratch bytes of `tf_ck_mxf8_down_fused_prompt`'s column-group-major FP32 `dout`.
pub fn colGroupDoutBytes(pairs: usize, n: usize, cg_cols: usize) usize {
    return colGroupCount(n, cg_cols) * pairs * cg_cols * 4;
}

/// Host mirror of `mma4::act_quant_mxf8_scale`: UE8M0 byte 2^ceil(log2(max(amax, 1e-4) / 448)), 255 if not finite.
pub fn scaleByte(amax: f32) u8 {
    if (!(amax >= 0.0) or amax > std.math.floatMax(f32)) return 255;
    const x: f32 = (if (amax > 1e-4) amax else @as(f32, 1e-4)) / 448.0;
    const u: u32 = @bitCast(x);
    const biased: u32 = ((u >> 23) & 0xFF) + @intFromBool((u & 0x7FFFFF) != 0);
    return @intCast(@min(biased, 254));
}

/// Host mirror of `mma4::ue8m0_inv_scale`: 2^(127 - sf) exactly, 2^-127 at 254, NaN at 255.
pub fn invScale(sf: u8) f32 {
    if (sf >= 254) return if (sf == 254) std.math.ldexp(@as(f32, 1.0), -127) else std.math.nan(f32);
    return @bitCast((@as(u32, 254) - sf) << 23);
}

/// The value a UE8M0 byte stands for: 2^(sf - 127), NaN at 255.
pub fn scaleValue(sf: u8) f32 {
    if (sf == 255) return std.math.nan(f32);
    return std.math.ldexp(@as(f32, 1.0), @as(i32, sf) - 127);
}

/// Host mirror of `mma4::e2m1x4_to_breg`: nibble i of `packed4` into bits [5:2] of byte i.
pub fn e2m1x4ToBreg(packed4: u16) u32 {
    const v: u32 = packed4;
    return ((v & 0x000F) << 2) | ((v & 0x0F00) << 10) | ((v & 0x00F0) << 6) | ((v & 0xF000) << 14);
}

/// Dynamic shared bytes of `tf_ck_mxf8_128`: two 128x128x64 MXFP8 stages, within the 48 KB needing no opt-in.
pub const lane_smem: u32 = 2 * (128 * 64 + 128 * 2 + 128 * 64 + 128 * 2);

comptime {
    if (lane_smem > 48 * 1024) @compileError("tf_ck_mxf8_128 would need a dynamic shared-memory opt-in");
}

/// One fused output segment of `tf_ck_mxf8_128` (1 to 3 segments share one quantized input).
pub const Seg = struct { w: u64 = 0, ws: u64 = 0, out: u64 = 0, n: usize = 0, ld: usize = 0, alpha: f32 = 1.0 };

/// Each entry point, its argument count and its threads: the Zig side of the source contract the host test checks.
pub const Entry = struct { name: [:0]const u8, args: usize, threads: u32 };
pub const entries = [_]Entry{
    .{ .name = "tf_ck4_up_swiglu_nvfp4_prompt", .args = 15, .threads = 256 },
    .{ .name = "tf_ck_mxf8_quant", .args = 6, .threads = 128 },
    .{ .name = "tf_ck_mxf8_128", .args = 24, .threads = 256 },
    .{ .name = "tf_ck_mxf8_up_swiglu_prompt", .args = 15, .threads = 256 },
    .{ .name = "tf_ck_mxf8_down_prompt", .args = 16, .threads = 256 },
    .{ .name = "tf_ck_mxf8_down_fused_prompt", .args = 19, .threads = 256 },
};

fn int(v: usize) error{UnexpectedTensor}!i32 {
    return std.math.cast(i32, v) orelse error.UnexpectedTensor;
}

fn mulAdd(base: u64, a: usize, b: usize) error{UnexpectedTensor}!u64 {
    const prod = std.math.mul(u64, a, b) catch return error.UnexpectedTensor;
    return std.math.add(u64, base, prod) catch error.UnexpectedTensor;
}

fn gridOf(v: usize) error{UnexpectedTensor}!u32 {
    return std.math.cast(u32, v) orelse error.UnexpectedTensor;
}

/// A layer the prompt kernels take: whole 64-wide blocks both ways, every count an i32.
fn layerShape(l: Layer) error{UnexpectedTensor}!void {
    if (l.width == 0 or l.dims == 0 or l.width % 64 != 0 or l.dims % 64 != 0) return error.UnexpectedTensor;
    _ = try int(l.width);
    _ = try int(l.dims);
}

fn limitOk(limit: f32) error{UnexpectedTensor}!void {
    if (!(limit >= 0.0) or limit > std.math.floatMax(f32)) return error.UnexpectedTensor;
}

/// The opt-in kernels, each null until `resolve` finds it; launches refuse with MissingSymbol rather than fall back.
pub const Kernels = struct {
    swiglu_nvfp4: ?Function = null,
    swiglu_nvfp4_resident: usize = 0,
    quant: ?Function = null,
    lane: ?Function = null,
    up: ?Function = null,
    up_resident: usize = 0,
    down: ?Function = null,
    down_resident: usize = 0,
    down_fused: ?Function = null,
    pdl: bool = false,

    fn find(m: Module, name: [:0]const u8) ?Function {
        var f: abi.Function = null;
        if (m.d.api.cuModuleGetFunction(&f, m.handle, name.ptr) != abi.success) return null;
        return .{ .d = m.d, .handle = f };
    }

    fn resident(f: ?Function, sms: usize) usize {
        const g = f orelse return 0;
        return @as(usize, @max(1, g.occupancy(256, 0) catch 1)) * sms;
    }

    /// Look up the kernels in the ck_experts image; the MXFP8 mmas exist only on sm_12x, so other majors get none.
    pub fn resolve(experts: Module, capability_major: u32, sms: usize) Kernels {
        var k: Kernels = .{};
        k.swiglu_nvfp4 = find(experts, "tf_ck4_up_swiglu_nvfp4_prompt");
        k.swiglu_nvfp4_resident = resident(k.swiglu_nvfp4, sms);
        if (capability_major != 12) return k;
        k.quant = find(experts, "tf_ck_mxf8_quant");
        k.lane = find(experts, "tf_ck_mxf8_128");
        k.up = find(experts, "tf_ck_mxf8_up_swiglu_prompt");
        k.up_resident = resident(k.up, sms);
        k.down = find(experts, "tf_ck_mxf8_down_prompt");
        k.down_resident = resident(k.down, sms);
        k.down_fused = find(experts, "tf_ck_mxf8_down_fused_prompt");
        return k;
    }

    fn go(k: Kernels, f: Function, s: Stream, grid: usize, threads: u32, shared: u32, a: *launch_.Args) !void {
        try launch_.launch(f, .{ .grid = .{ .x = try gridOf(grid), .y = 1, .z = 1 }, .block = .{ .x = threads }, .shared = shared, .pdl = k.pdl }, s, a);
    }

    /// NVFP4 prompt up with a SwiGLU epilogue over interleaved gate/up weights, re-quantized to NVFP4 rows at `out`.
    pub fn promptUpSwiglu(k: Kernels, s: Stream, l: Layer, rows: u64, nrows: usize, slots: usize, p: Plan, pairs: usize, out: u64, items: usize, limit: f32) !void {
        const f = k.swiglu_nvfp4 orelse return error.MissingSymbol;
        try layerShape(l);
        try limitOk(limit);
        const grid = @min(std.math.mul(usize, items, l.width / 64) catch return error.UnexpectedTensor, k.swiglu_nvfp4_resident);
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(rows);
        a.add(try mulAdd(rows, nrows, l.dims / 2));
        a.add(try int(slots));
        for ([_]u64{ l.up, l.up_s, l.up_alpha }) |v| a.add(v);
        a.add(try int(l.dims));
        a.add(try int(l.width));
        for ([_]u64{ p.items, p.counts, p.members, out, try mulAdd(out, pairs, l.width / 2) }) |v| a.add(v);
        a.add(ck.inverse(l.down_act));
        a.add(limit);
        try k.go(f, s, grid, 256, 0, &a);
    }

    /// BF16 [m, k] (stride `ldx`, 16-byte rows) to e4m3 codes [m, k] at `out`, then per-32 UE8M0 scales [m, k / 32].
    pub fn quantize(k: Kernels, s: Stream, x: u64, ldx: usize, m: usize, kk: usize, out: u64) !void {
        const f = k.quant orelse return error.MissingSymbol;
        if (m == 0 or kk == 0 or kk % 32 != 0 or ldx < kk or ldx % 8 != 0 or x % 16 != 0 or out % 16 != 0) return error.UnexpectedTensor;
        const lanes = std.math.mul(usize, m, kk / 8) catch return error.UnexpectedTensor;
        var a: launch_.Args = .{};
        a.add(x);
        for ([_]usize{ ldx, m, kk }) |v| a.add(try int(v));
        a.add(out);
        a.add(try mulAdd(out, m, kk));
        try k.go(f, s, (lanes + 127) / 128, 128, 0, &a);
    }

    /// 128x128 block-scaled MXFP8 x MXFP8 dense GEMM over 1 to 3 weight segments sharing the quantized `x`.
    pub fn lane128(k: Kernels, s: Stream, x: u64, m: usize, kk: usize, segs: []const Seg, out_f32: bool) !void {
        const f = k.lane orelse return error.MissingSymbol;
        if (segs.len < 1 or segs.len > 3 or m == 0 or kk == 0 or kk % 64 != 0) return error.UnexpectedTensor;
        var pad: [3]Seg = .{ .{}, .{}, .{} };
        var tiles: usize = 0;
        for (segs, 0..) |seg, i| {
            if (seg.n == 0 or (seg.ld != 0 and seg.ld < seg.n)) return error.UnexpectedTensor;
            pad[i] = seg;
            tiles += (seg.n + 127) / 128;
        }
        const rows_t = (m + 127) / 128;
        const group = @max(1, @min(rows_t, (12 << 20) / (128 * kk)));
        var a: launch_.Args = .{};
        a.add(x);
        a.add(try mulAdd(x, m, kk));
        for (pad) |seg| {
            for ([_]u64{ seg.w, seg.ws, seg.out }) |v| a.add(v);
            a.add(try int(seg.n));
            a.add(try int(if (seg.ld != 0) seg.ld else seg.n));
            a.add(seg.alpha);
        }
        for ([_]usize{ m, kk, group }) |v| a.add(try int(v));
        a.add(@as(i32, @intFromBool(out_f32)));
        try k.go(f, s, std.math.mul(usize, rows_t, tiles) catch return error.UnexpectedTensor, 256, lane_smem, &a);
    }

    /// MXFP8 acts x MXFP4 interleaved gate+up to SwiGLU (times an optional routing weight), re-quantized to MXFP8.
    pub fn promptUp(k: Kernels, s: Stream, l: Layer, rows: u64, nrows: usize, slots: usize, weights: u64, p: Plan, pairs: usize, out: u64, items: usize, limit: f32) !void {
        const f = k.up orelse return error.MissingSymbol;
        try layerShape(l);
        try limitOk(limit);
        const grid = @min(std.math.mul(usize, items, l.width / 64) catch return error.UnexpectedTensor, k.up_resident);
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(rows);
        a.add(try mulAdd(rows, nrows, l.dims));
        a.add(try int(slots));
        for ([_]u64{ l.up, l.up_s, l.up_alpha, weights }) |v| a.add(v);
        a.add(try int(l.dims));
        a.add(try int(l.width));
        for ([_]u64{ p.items, p.counts, p.members, out, try mulAdd(out, pairs, l.width) }) |v| a.add(v);
        a.add(limit);
        try k.go(f, s, grid, 256, 0, &a);
    }

    /// MXFP8 intermediate x MXFP4 down to BF16 or FP32 over columns [col0, col0 + cols), rows `out_ld` apart.
    pub fn promptDown(k: Kernels, s: Stream, l: Layer, rows: u64, nrows: usize, p: Plan, col0: usize, cols: usize, out_ld: usize, out_f32: bool, out: u64, items: usize) !void {
        const f = k.down orelse return error.MissingSymbol;
        try layerShape(l);
        if (col0 % 64 != 0 or cols == 0 or cols % 64 != 0 or col0 > l.dims or cols > l.dims - col0 or out_ld < cols) return error.UnexpectedTensor;
        const grid = @min(std.math.mul(usize, items, ((cols / 64) + 1) / 2) catch return error.UnexpectedTensor, k.down_resident);
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(rows);
        a.add(try mulAdd(rows, nrows, l.width));
        a.add(@as(i32, 0));
        for ([_]u64{ l.down, l.down_s, l.down_alpha }) |v| a.add(v);
        for ([_]usize{ l.width, l.dims, col0, cols, out_ld }) |v| a.add(try int(v));
        a.add(@as(i32, @intFromBool(out_f32)));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        try k.go(f, s, grid, 256, 0, &a);
    }

    /// Column-block-major MXFP8 x MXFP4 down, then the ascending-expert combine in L2 over `cg_cols`-wide groups.
    pub fn promptDownFused(k: Kernels, s: Stream, l: Layer, rows: u64, nrows: usize, cg_cols: usize, tokens: usize, topk: usize, picks: u64, weights: u64, p: Plan, dout: u64, cg_done: u64, out_f32: bool, out: u64, items: usize) !void {
        const f = k.down_fused orelse return error.MissingSymbol;
        try layerShape(l);
        if (cg_cols == 0 or cg_cols % 128 != 0 or topk == 0) return error.UnexpectedTensor;
        const grid = std.math.mul(usize, items, colGroupTiles(l.dims, cg_cols)) catch return error.UnexpectedTensor;
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(rows);
        a.add(try mulAdd(rows, nrows, l.width));
        for ([_]u64{ l.down, l.down_s, l.down_alpha }) |v| a.add(v);
        for ([_]usize{ l.width, l.dims, cg_cols, tokens, topk }) |v| a.add(try int(v));
        for ([_]u64{ picks, weights, p.items, p.counts, p.members, dout, cg_done, out }) |v| a.add(v);
        a.add(@as(i32, @intFromBool(out_f32)));
        try k.go(f, s, grid, 256, 0, &a);
    }
};
