//! Muse Glimmer's lossless NVFP4 W4A16 prompt GEMMs on gfx12 (muse_glimmer/nvfp4_prefill.hip).

const std = @import("std");
const abi = @import("../abi.zig");
const runtime = @import("../runtime.zig");
const hl = @import("../launch.zig");
const caps = @import("../caps.zig");
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");

pub const Error = runtime.Error;

/// nvfp4_prefill_common.hpp's Seg: one projection, columns [n0, n0 + n) of the launch's.
pub const Seg = extern struct {
    /// Codes (n, k/2), or the projection's records.
    w: u64,
    /// Group scales (n, k/16) e4m3; unused with records.
    s: u64 = 0,
    /// (m, ldy) bf16, or fp32 when `Args.y_f32`.
    y: u64,
    s2: f32,
    ldy: c_int,
    n0: c_int,
    n: c_int,
};

/// nvfp4_prefill_common.hpp's Args.
pub const Args = extern struct {
    /// (m, ldx) bf16.
    x: u64,
    seg: [4]Seg,
    ldx: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    nseg: c_int,
    y_f32: c_int = 0,
    rec: c_int = 0,
    pad: c_int = 0,
};

comptime {
    std.debug.assert(@sizeOf(Seg) == 40);
    std.debug.assert(@sizeOf(Args) == 200);
}

/// Output columns and rows a block, and its threads.
pub const block_n: c_int = 128;
pub const block_m: c_int = 256;
pub const threads: c_int = 256;
/// Tall block for launches of `tall_from` rows or more in whole blocks: identical bytes, fewer unpacks.
pub const tall_m: c_int = 512;
pub const tall_threads: c_int = 512;
pub const tall_from: c_int = 4096;
/// K a staged step; the decode lane's records hold 256 K a column tile.
pub const k_step: c_int = 64;
pub const k_record: c_int = 256;

/// Which epilogue and tile height a lossless launch runs.
pub const Mode = struct { pair: bool = false, tall: bool = false };

/// Default modes below `tall_from` rows.
pub const gemm_mode: Mode = .{};
pub const swiglu_mode: Mode = .{ .pair = true };

/// Whether one packed records segment's 32-bit scale and code byte offsets stay within u32.
pub fn recordsSegmentFits(n: c_int, k: c_int) bool {
    if (n < 0 or k < 1) return false;
    const rec_bytes = (@as(u64, @intCast(n)) / 16) * (@as(u64, @intCast(k)) / @as(u64, @intCast(k_record))) * 2304;
    return rec_bytes <= std.math.maxInt(u32);
}

/// Whether the tall records kernel's 32-bit byte offsets stay within u32 for `a`.
pub fn tallFits(a: Args) bool {
    if (a.m < 1 or a.ldx < 1 or a.k < 1 or a.nseg < 1 or a.nseg > 4) return false;
    const x_bytes = @as(u64, @intCast(a.m)) * @as(u64, @intCast(a.ldx)) * 2;
    if (x_bytes > std.math.maxInt(u32)) return false;
    if (a.rec == 0) return true;
    for (a.seg[0..@intCast(a.nseg)]) |s| {
        if (!recordsSegmentFits(s.n, a.k)) return false;
    }
    return true;
}

/// The mode of a launch of `a`; falls back to 256-row blocks when tall's 32-bit byte offsets would wrap.
pub fn exactMode(pair: bool, a: Args) Mode {
    return .{ .pair = pair, .tall = a.m >= tall_from and @rem(a.m, tall_m) == 0 and tallFits(a) };
}

/// The symbol a mode launches, which `Kernels.load` resolves it from.
pub fn symbol(mode: Mode) [:0]const u8 {
    if (mode.tall) return if (mode.pair) "tf_mg_pre_swiglu_bf16_tall" else "tf_mg_pre_gemm_bf16_tall";
    return if (mode.pair) "tf_mg_pre_swiglu_bf16" else "tf_mg_pre_gemm_bf16";
}

/// Why a launch is refused, by name.
pub const Refusal = error{
    NotGfx12,
    RowsBelowOne,
    ColumnsNotTiles,
    KNotSteps,
    RecordsKNot256,
    SegmentCount,
    SegmentNotTiles,
    SegmentsNotContiguous,
    SegmentWeights,
    SegmentScales,
    SegmentOutput,
    PairNotGateAndUp,
    PairOutputNotBf16,
    ActivationAddress,
    ActivationStride,
    RecordsOffsetOverflow,
    TallOffsetOverflow,
};

/// Every rule of the kernel's shapes, addresses and strides, before a launch.
pub fn validate(a: Args, mode: Mode) Refusal!void {
    if (a.m < 1) return error.RowsBelowOne;
    if (a.n < block_n or @rem(a.n, block_n) != 0) return error.ColumnsNotTiles;
    if (a.k < k_step or @rem(a.k, k_step) != 0) return error.KNotSteps;
    if (a.rec != 0 and @rem(a.k, k_record) != 0) return error.RecordsKNot256;
    if (a.nseg < 1 or a.nseg > 4) return error.SegmentCount;
    if (a.x == 0 or a.x % 16 != 0) return error.ActivationAddress;
    if (a.ldx < a.k or @rem(a.ldx, 8) != 0) return error.ActivationStride;
    const out_align: c_int = if (a.y_f32 != 0) 4 else 8;
    if (mode.pair) {
        const half = @divTrunc(a.n, 2);
        const gate = a.seg[0];
        const up = a.seg[1];
        if (a.nseg != 2 or gate.n != half or up.n != half or gate.n0 != 0 or up.n0 != 0) return error.PairNotGateAndUp;
        if (a.y_f32 != 0) return error.PairOutputNotBf16;
        for ([_]Seg{ gate, up }) |s| {
            if (s.w == 0 or s.w % 16 != 0) return error.SegmentWeights;
            if (a.rec == 0 and (s.s == 0 or s.s % 2 != 0)) return error.SegmentScales;
        }
        if (gate.y == 0 or gate.y % 16 != 0 or gate.ldy < half or @rem(gate.ldy, out_align) != 0) return error.SegmentOutput;
        if (mode.tall and !tallFits(a)) return error.TallOffsetOverflow;
        return;
    }
    var n0: c_int = 0;
    for (a.seg[0..@intCast(a.nseg)]) |s| {
        if (s.n < block_n or @rem(s.n, block_n) != 0) return error.SegmentNotTiles;
        if (s.n0 != n0) return error.SegmentsNotContiguous;
        if (s.w == 0 or s.w % 16 != 0) return error.SegmentWeights;
        if (a.rec == 0 and (s.s == 0 or s.s % 2 != 0)) return error.SegmentScales;
        if (s.y == 0 or s.y % 16 != 0 or s.ldy < s.n or @rem(s.ldy, out_align) != 0) return error.SegmentOutput;
        n0 = std.math.add(c_int, n0, s.n) catch return error.SegmentsNotContiguous;
    }
    if (n0 != a.n) return error.SegmentsNotContiguous;
    if (a.rec != 0) for (a.seg[0..@intCast(a.nseg)]) |s| {
        if (!recordsSegmentFits(s.n, a.k)) return error.RecordsOffsetOverflow;
    };
    if (mode.tall and !tallFits(a)) return error.TallOffsetOverflow;
}

/// The launch's grid: a block a 128 columns by 256 rows, or 512 rows for tall mode.
pub fn grid(a: Args, mode: Mode) hl.Dim3 {
    const rows = if (mode.tall) tall_m else block_m;
    return .{ .x = @intCast(@divTrunc(a.n, block_n)), .y = @intCast(@divTrunc(a.m - 1, rows) + 1) };
}

pub const Kernels = struct {
    gemm_bf16: Function,
    swiglu_bf16: Function,
    gemm_tall: Function,
    swiglu_tall: Function,
    /// Built for a gfx12 chip; elsewhere every symbol traps and each launch is refused.
    gfx12: bool,

    /// `mod` is the mg_prefill group's module, built for `arch`.
    pub fn load(mod: Module, arch: []const u8) Error!Kernels {
        const chip = caps.Caps.of(arch) orelse return error.Invalid;
        return .{
            .gemm_bf16 = try mod.function(symbol(gemm_mode)),
            .swiglu_bf16 = try mod.function(symbol(swiglu_mode)),
            .gemm_tall = try mod.function(symbol(.{ .tall = true })),
            .swiglu_tall = try mod.function(symbol(.{ .pair = true, .tall = true })),
            .gfx12 = chip.matrix == .wmma12,
        };
    }

    /// The function `symbol(mode)` loaded as.
    pub fn function(k: *const Kernels, mode: Mode) Function {
        if (mode.tall) return if (mode.pair) k.swiglu_tall else k.gemm_tall;
        return if (mode.pair) k.swiglu_bf16 else k.gemm_bf16;
    }

    /// Up to four projections of the rows, each into its own `Seg.y`.
    pub fn gemm(k: *const Kernels, r: *const runtime.Runtime, a: Args, s: abi.Stream) (Refusal || Error)!void {
        const mode = exactMode(false, a);
        return k.with(r, k.function(mode), a, mode, s);
    }

    /// SwiGLU of seg[0] (gate) and seg[1] (up), `n` their columns together, bf16 out into seg[0].y.
    pub fn swiglu(k: *const Kernels, r: *const runtime.Runtime, a: Args, s: abi.Stream) (Refusal || Error)!void {
        const mode = exactMode(true, a);
        return k.with(r, k.function(mode), a, mode, s);
    }

    /// `f` (a served symbol, or a contract control built on the same tile) at the launch's geometry, after its rules.
    pub fn with(k: *const Kernels, r: *const runtime.Runtime, f: Function, a: Args, mode: Mode, s: abi.Stream) (Refusal || Error)!void {
        if (!k.gfx12) return error.NotGfx12;
        try validate(a, mode);
        var args: hl.Args = .{};
        try args.add(a);
        const block = if (mode.tall) tall_threads else threads;
        try go(r, f, grid(a, mode), .{ .x = @intCast(block) }, s, &args);
    }

    /// Launches on `s`; the counting stream runs nothing.
    fn go(r: *const runtime.Runtime, f: Function, g: hl.Dim3, b: hl.Dim3, s: abi.Stream, args: *hl.Args) Error!void {
        if (s == util.counting) return;
        try hl.launch(f, .{ .grid = g, .block = b }, .{ .r = r, .handle = s }, args);
    }
};

fn testArgs(n: []const c_int, m: c_int, k: c_int) Args {
    var a: Args = .{ .x = 16, .seg = undefined, .ldx = k, .m = m, .n = 0, .k = k, .nseg = @intCast(n.len) };
    for (&a.seg, 0..) |*s, i| {
        const w = if (i < n.len) n[i] else 0;
        s.* = .{ .w = 16, .s = 16, .y = 16, .s2 = 1, .ldy = w, .n0 = if (i < n.len) a.n else 0, .n = w };
        a.n += w;
    }
    return a;
}

test "mg_prefill refuses each invalid shape by name" {
    const v = validate;
    try v(testArgs(&.{ 4096, 256, 256, 4096 }, 8192, 6656), .{});
    try v(testArgs(&.{19968}, 1, 19968), .{});
    var a = testArgs(&.{ 128, 256 }, 300, 320);
    a.rec = 1;
    try std.testing.expectError(error.RecordsKNot256, v(a, .{}));
    a.k = 768;
    a.ldx = 768;
    try v(a, .{});
    try std.testing.expectError(error.RowsBelowOne, v(testArgs(&.{128}, 0, 256), .{}));
    try std.testing.expectError(error.KNotSteps, v(testArgs(&.{128}, 1, 48), .{}));
    try std.testing.expectError(error.SegmentNotTiles, v(testArgs(&.{ 64, 192 }, 1, 256), .{}));
    var bad = testArgs(&.{128}, 1, 256);
    bad.nseg = 5;
    try std.testing.expectError(error.SegmentCount, v(bad, .{}));
    bad = testArgs(&.{ 128, 128 }, 1, 256);
    bad.seg[1].n0 = 0;
    try std.testing.expectError(error.SegmentsNotContiguous, v(bad, .{}));
    bad = testArgs(&.{ 128, 128 }, 1, 256);
    bad.n = 384;
    try std.testing.expectError(error.ColumnsNotTiles, v(testArgs(&.{}, 1, 256), .{}));
    try std.testing.expectError(error.SegmentsNotContiguous, v(bad, .{}));
    bad = testArgs(&.{128}, 1, 256);
    bad.ldx = 260;
    try std.testing.expectError(error.ActivationStride, v(bad, .{}));
    bad = testArgs(&.{128}, 1, 256);
    bad.x = 0;
    try std.testing.expectError(error.ActivationAddress, v(bad, .{}));
    bad.x = 8;
    try std.testing.expectError(error.ActivationAddress, v(bad, .{}));
    bad = testArgs(&.{128}, 1, 256);
    bad.seg[0].w = 0;
    try std.testing.expectError(error.SegmentWeights, v(bad, .{}));
    bad.seg[0].w = 8;
    try std.testing.expectError(error.SegmentWeights, v(bad, .{}));
    bad = testArgs(&.{128}, 1, 256);
    bad.seg[0].s = 0;
    try std.testing.expectError(error.SegmentScales, v(bad, .{}));
    bad.seg[0].s = 1;
    try std.testing.expectError(error.SegmentScales, v(bad, .{}));
    bad.rec = 1;
    bad.seg[0].s = 0;
    try v(bad, .{});
    bad = testArgs(&.{128}, 1, 256);
    bad.seg[0].y = 8;
    try std.testing.expectError(error.SegmentOutput, v(bad, .{}));
    bad = testArgs(&.{128}, 1, 256);
    bad.seg[0].ldy = 132;
    try std.testing.expectError(error.SegmentOutput, v(bad, .{}));
    bad.y_f32 = 1;
    try v(bad, .{});
    bad.seg[0].ldy = 130;
    try std.testing.expectError(error.SegmentOutput, v(bad, .{}));
}

test "mg_prefill's SwiGLU takes gate and up of equal width, bf16 out" {
    var a = testArgs(&.{ 19968, 19968 }, 8192, 6656);
    for (&a.seg) |*s| s.n0 = 0;
    try validate(a, .{ .pair = true });
    try std.testing.expectEqual(hl.Dim3{ .x = 312, .y = 32 }, grid(a, .{ .pair = true }));
    try std.testing.expectEqual(hl.Dim3{ .x = 312, .y = 16 }, grid(a, exactMode(true, a)));
    a.y_f32 = 1;
    try std.testing.expectError(error.PairOutputNotBf16, validate(a, .{ .pair = true }));
    a.y_f32 = 0;
    a.seg[1].n = 128;
    try std.testing.expectError(error.PairNotGateAndUp, validate(a, .{ .pair = true }));
}

test "mg_prefill's grid is a block a 128 columns by 256 rows" {
    const a = testArgs(&.{ 4096, 256, 256, 4096 }, 8191, 6656);
    try std.testing.expectEqual(hl.Dim3{ .x = 68, .y = 32 }, grid(a, .{}));
}

test "mg_prefill's tall block takes whole 512-row launches from 4096 rows within u32 byte offsets" {
    for ([_]c_int{ 1, 512, 3584, 4095, 4097, 4352 }) |m| try std.testing.expect(!exactMode(false, testArgs(&.{128}, m, 256)).tall);
    for ([_]c_int{ 4096, 4608, 8192 }) |m| try std.testing.expect(exactMode(true, testArgs(&.{ 128, 128 }, m, 256)).tall);
    const a = testArgs(&.{128}, 4096, 256);
    try validate(a, .{ .tall = true });
    // 131072 * 19968 * 2 = 5.23 GiB > maxInt(u32): tall falls back to 256-row blocks and explicit tall is refused
    var huge = testArgs(&.{128}, 131072, 19968);
    huge.rec = 1;
    try std.testing.expect(!exactMode(false, huge).tall);
    try validate(huge, exactMode(false, huge));
    try std.testing.expectError(error.TallOffsetOverflow, validate(huge, .{ .tall = true }));
}

test "mg_prefill refuses non-paired records segments past 4 GiB at the exact tile boundary" {
    // k = 32768: 1820 tiles of 128 cols = 4,293,918,720 B <= maxInt(u32); 1821 tiles (233088 cols) = 4,296,278,016 B
    var fits = testArgs(&.{232960}, 4096, 32768);
    fits.rec = 1;
    try std.testing.expect(recordsSegmentFits(232960, 32768));
    try std.testing.expect(!recordsSegmentFits(233088, 32768));
    try std.testing.expect(exactMode(false, fits).tall);
    try validate(fits, .{});
    try validate(fits, .{ .tall = true });

    // two segments each within 4 GiB stay valid because each segment indexes from its own s.w base
    var split = testArgs(&.{ 232960, 232960 }, 256, 32768);
    split.rec = 1;
    try validate(split, .{});

    // 233088 and 262144 cols exceed u32 scale byte offsets: both regular and tall non-paired records are refused
    for ([_]c_int{ 233088, 262144 }) |cols| {
        var over = testArgs(&.{cols}, 4096, 32768);
        over.rec = 1;
        try std.testing.expect(!exactMode(false, over).tall);
        try std.testing.expectError(error.RecordsOffsetOverflow, validate(over, .{}));
        try std.testing.expectError(error.RecordsOffsetOverflow, validate(over, exactMode(false, over)));
        try std.testing.expectError(error.RecordsOffsetOverflow, validate(over, .{ .tall = true }));
        // native checkpoint layout uses 64-bit offsets and stays admitted
        over.rec = 0;
        try validate(over, .{});
    }

    // a second segment past 4 GiB is also refused, as is a single 128-col tile past the exact u32 k boundary
    var second_over = testArgs(&.{ 128, 233088 }, 256, 32768);
    second_over.rec = 1;
    try std.testing.expectError(error.RecordsOffsetOverflow, validate(second_over, .{}));
    var k_fits = testArgs(&.{128}, 1, 59652096);
    k_fits.rec = 1;
    try validate(k_fits, .{});
    var k_over = testArgs(&.{128}, 1, 59652352);
    k_over.rec = 1;
    try std.testing.expectError(error.RecordsOffsetOverflow, validate(k_over, .{}));

    // paired SwiGLU records use 64-bit scale bases in regular mode (tall falls back to regular)
    var pair_over = testArgs(&.{ 262144, 262144 }, 4096, 32768);
    pair_over.rec = 1;
    for (&pair_over.seg) |*s| s.n0 = 0;
    try std.testing.expect(!exactMode(true, pair_over).tall);
    try validate(pair_over, exactMode(true, pair_over));
    try std.testing.expectError(error.TallOffsetOverflow, validate(pair_over, .{ .pair = true, .tall = true }));
}

test "mg_prefill's symbols and function selection agree field for field" {
    const tall_a = testArgs(&.{128}, tall_from, 256);
    const tall_pair = testArgs(&.{ 128, 128 }, tall_from, 256);
    try std.testing.expectEqualStrings("tf_mg_pre_gemm_bf16", symbol(gemm_mode));
    try std.testing.expectEqualStrings("tf_mg_pre_swiglu_bf16", symbol(swiglu_mode));
    try std.testing.expectEqualStrings("tf_mg_pre_gemm_bf16_tall", symbol(exactMode(false, tall_a)));
    try std.testing.expectEqualStrings("tf_mg_pre_swiglu_bf16_tall", symbol(exactMode(true, tall_pair)));
    var k: Kernels = undefined;
    k.gemm_bf16.handle = @ptrFromInt(1);
    k.swiglu_bf16.handle = @ptrFromInt(2);
    k.gemm_tall.handle = @ptrFromInt(3);
    k.swiglu_tall.handle = @ptrFromInt(4);
    try std.testing.expectEqual(k.gemm_bf16.handle, k.function(gemm_mode).handle);
    try std.testing.expectEqual(k.swiglu_bf16.handle, k.function(swiglu_mode).handle);
    try std.testing.expectEqual(k.gemm_tall.handle, k.function(exactMode(false, tall_a)).handle);
    try std.testing.expectEqual(k.swiglu_tall.handle, k.function(exactMode(true, tall_pair)).handle);
}
