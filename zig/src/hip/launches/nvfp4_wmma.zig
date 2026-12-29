//! ModelOpt NVFP4 W4A16 decode and verify rows on gfx12 WMMA over load-time records (quant/nvfp4_wmma.hpp).

const std = @import("std");
const abi = @import("../abi.zig");
const runtime = @import("../runtime.zig");
const hl = @import("../launch.zig");
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");

const Error = runtime.Error;

/// K a record covers and its bytes: 2048 of codes, 256 of E4M3 scales.
pub const block: usize = 256;
pub const record: usize = 2304;
/// Projections one launch may group.
pub const most_parts: usize = 4;
/// Waves a workgroup (quant/nvfp4_wmma.hpp's kNv4LdsWaves), and r16's (kNv4R16Waves).
const waves: u32 = 8;
const r16_waves: u32 = 4;

/// What the launch stores: f32, BF16, or BF16 silu(part 0) * part 1 into part 0's out (gate | up, equal shapes).
pub const Epi = enum(c_int) { f32 = 0, bf16 = 1, swiglu = 2 };

/// quant/nvfp4_wmma.hpp's Nv4Member.
pub const Member = extern struct { pack: u64, out: u64, global: f32, n: c_int, ldo: c_int, tiles: c_int };

/// quant/nvfp4_wmma.hpp's Nv4Wmma.
pub const Args = extern struct {
    x: u64,
    ldx: c_int,
    m: c_int,
    k: c_int,
    members: c_int,
    epi: c_int,
    tiles: c_int,
    pad: c_int = 0,
    mem: [most_parts]Member,
};

comptime {
    std.debug.assert(@sizeOf(Member) == 32);
    std.debug.assert(@sizeOf(Args) == 168);
}

/// One projection of a launch: its records, out (m, ldo) in the epi's type, global scale and columns.
pub const Part = struct { pack: u64, out: u64, global: f32, n: usize, ldo: usize };

/// The records' bytes for an (n, k) projection: n * k * 9 / 16, the checkpoint's own count.
pub fn packBytes(n: usize, k: usize) usize {
    return n / 16 * (k / block) * record;
}

/// Whether (n, k) fits the records: 16-column tiles, 256-deep blocks, both within c_int.
pub fn fits(n: usize, k: usize) bool {
    return n > 0 and k > 0 and n % 32 == 0 and k % block == 0 and n <= std.math.maxInt(c_int) and k <= std.math.maxInt(c_int);
}

/// The kernel a launch takes: r16/r32/r48/r64 LDS A-in-LDS to 64 rows, then DTVB1 128-row slices past 64.
pub const Kind = enum { r16, r32, r32_w4, r32_pair, r48, r64, d128, d128_pair };

pub fn choose(m: usize, epi: Epi, tiles: usize) Kind {
    if (m <= 16) return .r16;
    if (m <= 32) return if (epi == .swiglu) .r32_pair else if (tiles <= 384) .r32_w4 else .r32;
    if (m <= 48) return .r48;
    if (m <= 64) return .r64;
    return if (epi == .swiglu) .d128_pair else .d128;
}

/// Checked grid width for `tf_nv4_pack`: 32 threads per (16-col tile, 256-K block), 256 threads per block.
pub fn packGrid(n: usize, kdim: usize) Error!u32 {
    if (!fits(n, kdim)) return error.Invalid;
    const nt = std.math.mul(u64, n / 16, kdim / block) catch return error.Invalid;
    const lanes = std.math.mul(u64, nt, 32) catch return error.Invalid;
    return std.math.cast(u32, ceilDiv64(lanes, 256)) orelse error.Invalid;
}

/// Checked 1D grid extent for a served decode/wide launch, rejecting u32 overflow cleanly.
pub fn gridSize(kind: Kind, epi: Epi, m: usize, tiles: u32) Error!u32 {
    if (m == 0 or tiles == 0) return error.Invalid;
    const g: u64 = switch (kind) {
        .r16, .r32, .r32_w4, .r48, .r64 => blk: {
            const w: u64 = if (kind == .r16 or kind == .r32_w4) r16_waves else waves;
            break :blk ceilDiv64(tiles, if (epi == .swiglu) w / 2 else w);
        },
        .r32_pair => ceilDiv64(tiles, waves),
        .d128 => std.math.mul(u64, ceilDiv64(tiles, waves), ceilDiv64(m, 128)) catch return error.Invalid,
        .d128_pair => std.math.mul(u64, ceilDiv64(tiles, r16_waves), ceilDiv64(m, 128)) catch return error.Invalid,
    };
    return std.math.cast(u32, g) orelse error.Invalid;
}

pub const Kernels = struct {
    fns: std.EnumArray(Kind, Function),
    pack_fn: Function,
    /// Only gfx12 builds carry the WMMA bodies; elsewhere the symbols trap and `go` refuses.
    wmma12: bool,

    /// `tiles` is dot2_tiles.hip's module.
    pub fn load(tiles: Module, wmma12: bool) Error!Kernels {
        return .{
            .fns = .init(.{
                .r16 = try tiles.function("tf_nv4_r16"),
                .r32 = try tiles.function("tf_nv4_r32"),
                .r32_w4 = try tiles.function("tf_nv4_r32_w4"),
                .r32_pair = try tiles.function("tf_nv4_r32_pair"),
                .r48 = try tiles.function("tf_nv4_r48"),
                .r64 = try tiles.function("tf_nv4_r64"),
                .d128 = try tiles.function("tf_nv4_d128"),
                .d128_pair = try tiles.function("tf_nv4_d128_pair"),
            }),
            .pack_fn = try tiles.function("tf_nv4_pack"),
            .wmma12 = wmma12,
        };
    }

    /// The load-time repack of one projection's checkpoint codes and scales into `dst` (packBytes(n, k) bytes).
    pub fn pack(k: *const Kernels, r: *const runtime.Runtime, codes: u64, scales: u64, dst: u64, n: usize, kdim: usize, s: abi.Stream) Error!void {
        const grid_x = try packGrid(n, kdim);
        if (codes % 16 != 0 or scales % 8 != 0 or dst % 16 != 0) return error.Invalid;
        const n_i = std.math.cast(c_int, n) orelse return error.Invalid;
        const k_i = std.math.cast(c_int, kdim) orelse return error.Invalid;
        var la: hl.Args = .{};
        try la.add(codes);
        try la.add(scales);
        try la.add(dst);
        try la.add(n_i);
        try la.add(k_i);
        try go_(r, k.pack_fn, .{ .x = grid_x }, .{ .x = 256 }, s, &la);
    }

    /// out = x . W^T * global for every part, x BF16 (m, ldx); a row's bits never depend on m or the grouping.
    pub fn go(k: *const Kernels, r: *const runtime.Runtime, x: u64, ldx: usize, m: usize, kdim: usize, parts: []const Part, epi: Epi, s: abi.Stream) Error!void {
        if (!k.wmma12) return error.Invalid;
        const base = try args(x, ldx, m, kdim, parts, epi);
        const a = try retile(base, parts, epi, 16);
        const tiles = std.math.cast(u32, a.tiles) orelse return error.Invalid;
        const kind = choose(m, epi, tiles);
        const grid = try gridSize(kind, epi, m, tiles);
        var la: hl.Args = .{};
        try la.add(a);
        // r16 and r32_w4 run 4 waves (128 threads); r32, r32_pair and DTVB1 wide kernels run 8 waves (256 threads)
        const w: u32 = if (kind == .r16 or kind == .r32_w4) r16_waves else waves;
        try go_(r, k.fns.get(kind), .{ .x = grid }, .{ .x = w * 32 }, s, &la);
    }

    fn go_(r: *const runtime.Runtime, f: Function, grid: hl.Dim3, blk: hl.Dim3, s: abi.Stream, a: *hl.Args) Error!void {
        if (s == util.counting) return;
        try hl.launch(f, .{ .grid = grid, .block = blk }, .{ .r = r, .handle = s }, a);
    }
};

/// The launch's arguments before tiling, every refusal and integer conversion checked here.
pub fn args(x: u64, ldx: usize, m: usize, kdim: usize, parts: []const Part, epi: Epi) Error!Args {
    const m_i = std.math.cast(c_int, m) orelse return error.Invalid;
    const k_i = std.math.cast(c_int, kdim) orelse return error.Invalid;
    const ldx_i = std.math.cast(c_int, ldx) orelse return error.Invalid;
    if (m_i <= 0 or parts.len == 0 or parts.len > most_parts or ldx < kdim or x % 16 != 0 or ldx % 8 != 0) return error.Invalid;
    if (epi == .swiglu and (parts.len != 2 or parts[0].n != parts[1].n)) return error.Invalid;
    var a: Args = .{
        .x = x,
        .ldx = ldx_i,
        .m = m_i,
        .k = k_i,
        .members = @intCast(parts.len),
        .epi = @backingInt(epi),
        .tiles = 0,
        .mem = undefined,
    };
    for (&a.mem) |*mem| mem.* = .{ .pack = 0, .out = 0, .global = 0, .n = 0, .ldo = 0, .tiles = 0 };
    for (parts, 0..) |p, i| {
        if (!fits(p.n, kdim) or p.ldo < p.n or p.pack % 16 != 0) return error.Invalid;
        const n_i = std.math.cast(c_int, p.n) orelse return error.Invalid;
        const ldo_i = std.math.cast(c_int, p.ldo) orelse return error.Invalid;
        a.mem[i] = .{ .pack = p.pack, .out = p.out, .global = p.global, .n = n_i, .ldo = ldo_i, .tiles = 0 };
    }
    return a;
}

fn ceilDiv64(a: u64, b: u64) u64 {
    return if (a == 0) 0 else (a - 1) / b + 1;
}

/// Each member's cumulative tile units of `cols` columns; SwiGLU counts gate's 16-column tiles only.
pub fn retile(a: Args, parts: []const Part, epi: Epi, cols: usize) Error!Args {
    if (cols == 0) return error.Invalid;
    var b = a;
    var total: u64 = 0;
    for (parts, 0..) |p, i| {
        if (epi == .swiglu and i == 1) {
            b.mem[i].tiles = std.math.cast(c_int, total) orelse return error.Invalid;
            continue;
        }
        total = std.math.add(u64, total, p.n / cols) catch return error.Invalid;
        b.mem[i].tiles = std.math.cast(c_int, total) orelse return error.Invalid;
    }
    b.tiles = std.math.cast(c_int, total) orelse return error.Invalid;
    return b;
}

test "the arguments are quant/nvfp4_wmma.hpp's" {
    try std.testing.expectEqual(@as(usize, 168), @sizeOf(Args));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(Args, "k"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(Args, "mem"));
}

test "records keep the checkpoint's byte count" {
    try std.testing.expectEqual(@as(usize, 6656 * 4096 / 2 + 6656 * 4096 / 16), packBytes(6656, 4096));
    try std.testing.expect(!fits(6656, 4000));
    try std.testing.expect(!fits(6640, 4096));
    try std.testing.expect(!fits(@as(usize, std.math.maxInt(c_int)) + 1, 256));
    try std.testing.expect(!fits(256, @as(usize, std.math.maxInt(c_int)) + 1));
}

test "the pick follows the measured table" {
    try std.testing.expectEqual(Kind.r16, choose(16, .swiglu, 1248));
    try std.testing.expectEqual(Kind.r32_w4, choose(32, .bf16, 384));
    try std.testing.expectEqual(Kind.r32, choose(32, .bf16, 416));
    try std.testing.expectEqual(Kind.r32_pair, choose(17, .swiglu, 1248));
    try std.testing.expectEqual(Kind.r48, choose(48, .f32, 416));
    try std.testing.expectEqual(Kind.r48, choose(48, .swiglu, 1248));
    try std.testing.expectEqual(Kind.r64, choose(64, .f32, 416));
    try std.testing.expectEqual(Kind.r64, choose(64, .swiglu, 1248));
    try std.testing.expectEqual(Kind.d128_pair, choose(65, .swiglu, 1248));
    try std.testing.expectEqual(Kind.d128, choose(128, .bf16, 544));
    try std.testing.expectEqual(Kind.d128, choose(129, .f32, 416));
    try std.testing.expectEqual(Kind.d128, choose(128, .f32, 12628));
}

test "refusals and checked conversions" {
    const over: usize = @as(usize, std.math.maxInt(c_int)) + 256;
    const p: Part = .{ .pack = 0, .out = 0, .global = 1, .n = 256, .ldo = 256 };
    try std.testing.expectError(error.Invalid, args(0, 6656, 0, 6656, &.{p}, .f32));
    try std.testing.expectError(error.Invalid, args(0, 6600, 1, 6656, &.{p}, .f32));
    try std.testing.expectError(error.Invalid, args(0, 6656, 1, 6656, &.{p}, .swiglu));
    const q: Part = .{ .pack = 0, .out = 0, .global = 1, .n = 512, .ldo = 512 };
    try std.testing.expectError(error.Invalid, args(0, 6656, 1, 6656, &.{ p, q }, .swiglu));
    // Signed narrowing overflows return error.Invalid instead of panicking in ReleaseSafe
    try std.testing.expectError(error.Invalid, args(0, 6656, over, 6656, &.{p}, .f32));
    try std.testing.expectError(error.Invalid, args(0, over, 1, over, &.{p}, .f32));
    try std.testing.expectError(error.Invalid, args(0, over, 1, 6656, &.{p}, .f32));
    try std.testing.expectError(error.Invalid, args(0, 6656, 1, 6656, &.{.{ .pack = 0, .out = 0, .global = 1, .n = over, .ldo = over }}, .f32));
    try std.testing.expectError(error.Invalid, args(0, 6656, 1, 6656, &.{.{ .pack = 0, .out = 0, .global = 1, .n = 256, .ldo = over }}, .f32));
    // Wide 128-row grid multiplication overflow and packGrid overflow return error.Invalid
    const max_i: usize = std.math.maxInt(c_int);
    try std.testing.expectError(error.Invalid, gridSize(.d128, .f32, max_i, std.math.maxInt(u32)));
    try std.testing.expectError(error.Invalid, gridSize(.d128_pair, .swiglu, max_i, std.math.maxInt(u32)));
    try std.testing.expectError(error.Invalid, packGrid(max_i - 31, max_i - 255));
    try std.testing.expectEqual(@as(u32, 32), try gridSize(.d128, .f32, 256, 128));
    try std.testing.expectEqual(@as(u32, 64), try gridSize(.d128_pair, .swiglu, 256, 128));
}
