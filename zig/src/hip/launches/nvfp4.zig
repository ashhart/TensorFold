//! ModelOpt NVFP4's product kernel: one call for a prompt's rows and a round's, weights decoded in flight.

const std = @import("std");
const abi = @import("../abi.zig");
const runtime = @import("../runtime.zig");
const hl = @import("../launch.zig");
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");

const Error = runtime.Error;
/// ceil(n / by) as a grid extent, using u64 arithmetic so large n near maxInt(i32) cannot overflow.
fn cdiv(n: c_int, by: c_int) c_uint {
    const nu: u64 = @intCast(n);
    const bu: u64 = @intCast(by);
    return @intCast((nu + bu - 1) / bu);
}

/// quant/mlx.hpp's GroupTable: the group scales' address and their kind (0 f32, 1 bf16, 2 f16).
pub const Table = extern struct { p: u64, kind: c_int };

/// quant/plan.hpp's Routing: this format runs one plain (m, n) product.
pub const Routing = extern struct { items: u64 = 0, members: u64 = 0, x_div: c_int = 1, first: c_int = 0 };

/// quant/nvfp4.hpp's Nvfp4: the codes (n, K/8 words), the group table and the one global scale.
pub const Weight = extern struct {
    x: u64,
    words: u64,
    scale: Table,
    out: u64,
    m: c_int,
    n: c_int,
    k: c_int,
    group: c_int = 16,
    global: f32 = 1,
};

/// quant/nvfp4.hpp's Nvfp4Routed: stacked NVFP4 experts dispatched over hip.moe (items, members).
pub const Routed = extern struct {
    x: u64,
    words: u64,
    scale: Table,
    globals: u64,
    out: u64,
    items: u64,
    members: u64,
    x_div: c_int = 1,
    m: c_int,
    n: c_int,
    k: c_int,
    group: c_int = 16,
    split_globals: c_int = 0,
    experts: c_int = 0,
};

/// Four-bit codes, one scale a 16 inputs.
pub const bits: c_int = 4;
pub const group: c_int = 16;

/// Threads a block: the product's one output element a thread.
const threads: c_int = 256;

/// The widest round the column path serves, matching quant/nvfp4_tiles.hpp's tf_nvfp4_col4.
const narrow: c_int = 4;

comptime {
    // quant/nvfp4.hpp's Nvfp4 and Nvfp4Routed ABI sizes
    std.debug.assert(@sizeOf(Table) == 16);
    std.debug.assert(@sizeOf(Weight) == 64);
    std.debug.assert(@sizeOf(Routed) == 96);
}

pub const Kernels = struct {
    gemm: Function,
    col1: Function,
    col2: Function,
    col3: Function,
    col4: Function,
    routed_col1: Function,
    routed_block: Function,

    /// `tiles` is dot2_tiles.hip's module, where every build carries it.
    pub fn load(tiles: Module) Error!Kernels {
        return .{
            .gemm = try tiles.function("tf_nvfp4_gemm"),
            .col1 = try tiles.function("tf_nvfp4_col1"),
            .col2 = try tiles.function("tf_nvfp4_col2"),
            .col3 = try tiles.function("tf_nvfp4_col3"),
            .col4 = try tiles.function("tf_nvfp4_col4"),
            .routed_col1 = try tiles.function("tf_nvfp4_routed_col1"),
            .routed_block = try tiles.function("tf_nvfp4_routed_block"),
        };
    }

    /// Routed NVFP4 product `out` f32 (pairs, n) over `count` planned items.
    pub fn routedGo(k: *const Kernels, r: *const runtime.Runtime, a: Routed, count: c_int, s: abi.Stream) Error!void {
        if (count <= 0 or a.m <= 0 or a.n <= 0 or a.k <= 0 or a.x_div <= 0 or a.experts <= 0 or a.group != group) return error.Invalid;
        if (@rem(a.k, 32) != 0) return error.Invalid;
        if (a.split_globals != 0 and @rem(a.n, 2) != 0) return error.Invalid;
        var args: hl.Args = .{};
        try args.add(a);
        const chunk: c_int = 64;
        if (a.m == 1 and @rem(a.k, chunk) == 0) {
            return go(r, k.routed_col1, .{ .x = cdiv(a.n, threads), .y = @intCast(count) }, .{ .x = @intCast(threads) }, s, &args);
        }
        try go(r, k.routed_block, .{ .x = cdiv(a.n, 64), .y = @intCast(count) }, .{ .x = @intCast(threads) }, s, &args);
    }

    /// The product `out` f32 (m, n): one call for a prompt's rows and a round's.
    pub fn gemmGo(k: *const Kernels, r: *const runtime.Runtime, a: Weight, s: abi.Stream) Error!void {
        if (a.m <= 0 or a.n <= 0 or a.k <= 0 or a.group != group) return error.Invalid;
        if (@rem(a.k, a.group) != 0) return error.Invalid;
        var args: hl.Args = .{};
        try args.add(a);
        // A decode round takes the column path when K is whole chunks and a.m has a variant; else the tile.
        const chunk: c_int = 64;
        if (a.m <= narrow and @rem(a.k, chunk) == 0) {
            const f = switch (a.m) {
                1 => k.col1,
                2 => k.col2,
                3 => k.col3,
                else => k.col4,
            };
            return go(r, f, .{ .x = cdiv(a.n, threads) }, .{ .x = @intCast(threads) }, s, &args);
        }
        // a 64 x 64 block a launch: one an output tile, so a column's weights load once for the block's rows
        try go(r, k.gemm, .{ .x = cdiv(a.n, 64), .y = cdiv(a.m, 64) }, .{ .x = @intCast(threads) }, s, &args);
    }

    /// Launches on `s`; the counting stream runs nothing.
    fn go(r: *const runtime.Runtime, f: Function, grid: hl.Dim3, block: hl.Dim3, s: abi.Stream, args: *hl.Args) Error!void {
        if (s == util.counting) return;
        try hl.launch(f, .{ .grid = grid, .block = block }, .{ .r = r, .handle = s }, args);
    }
};

test "the weight's layout is quant/nvfp4.hpp's" {
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(Weight));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(Table));
}
