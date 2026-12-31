//! EXL3 projections for decode rows: the input rotation and the trellis linear (exl3/exl3.hip), mul1 codebook.

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
fn invalid(what: []const u8) Error {
    return if (@import("builtin").is_test) error.Invalid else util.invalid(what);
}
pub const screen = @import("exl3_head_screen.zig");

/// The trellis widths with a linear (half-bits a weight, 2 to 8 bits), and the waves a block splits K over.
pub const widths = [_]u32{ 4, 6, 8, 10, 12, 16 };
pub const wave_counts = [_]u32{ 4, 8 };

pub const Fns = struct {
    rot_in: Function,
    linear: [widths.len][wave_counts.len]Function,
    linear_list: [widths.len][wave_counts.len]Function,
    linear_grid: [widths.len][wave_counts.len]Function,
    /// The routed forms (a pair a grid row, its expert's tiles), grouped MoE forms, and the fp16 plain linears.
    rot_routed: Function,
    rot_grouped: Function,
    linear_routed: [widths.len]Function,
    linear_grouped: [widths.len]Function,
    plain: Function,
    plain_rows: Function,
    /// Certified-lossless LM-head screen kernels (exl3/head_screen.hpp).
    screen: screen.Fns,

    pub fn load(m: Module) Error!Fns {
        var f: Fns = .{
            .rot_in = try m.function("tf_exl3_rot_in"),
            .linear = undefined,
            .linear_list = undefined,
            .linear_grid = undefined,
            .rot_routed = try m.function("tf_exl3_rot_in_routed"),
            .rot_grouped = try m.function("tf_exl3_rot_in_grouped"),
            .linear_routed = undefined,
            .linear_grouped = undefined,
            .plain = try m.function("tf_exl3_plain"),
            .plain_rows = try m.function("tf_exl3_plain_rows"),
            .screen = try screen.Fns.load(m),
        };
        inline for (widths, 0..) |k2, i| {
            inline for (wave_counts, 0..) |wk, j| {
                f.linear[i][j] = try m.function(std.fmt.comptimePrint("tf_exl3_linear_k{d}_w{d}", .{ k2, wk }));
                f.linear_list[i][j] = try m.function(std.fmt.comptimePrint("tf_exl3_linear_list_k{d}_w{d}", .{ k2, wk }));
                f.linear_grid[i][j] = try m.function(std.fmt.comptimePrint("tf_exl3_linear_grid_k{d}_w{d}", .{ k2, wk }));
            }
            f.linear_routed[i] = try m.function(std.fmt.comptimePrint("tf_exl3_linear_routed_k{d}", .{k2}));
            f.linear_grouped[i] = try m.function(std.fmt.comptimePrint("tf_exl3_linear_grouped_k{d}", .{k2}));
        }
        return f;
    }
};

/// The index of a trellis width in `widths`, null for one without a linear.
pub fn widthIndex(halves: u32) ?usize {
    return std.mem.indexOfScalar(u32, &widths, halves);
}

/// Whole 128-wide blocks of K and N and at least one row, each within the kernels' int arguments.
pub fn fits(rows: usize, k: usize, n: usize) bool {
    const most: usize = std.math.maxInt(c_int);
    if (rows == 0 or k == 0 or n == 0 or rows > most or k > most or n > most) return false;
    return k % 128 == 0 and n % 128 == 0;
}

/// CUDA's dense plan without a K split: 8 waves from 64 column blocks when each wave keeps 8 k tiles, else 4.
pub fn waves(k: usize, n: usize) u32 {
    return if (n / 128 >= 64 and k / 16 / 8 >= 8) 8 else 4;
}

/// The linear's LDS for its waves' sums: 128 floats a wave and row, at most 8 rows.
pub fn sharedBytes(wk: u32, rows: usize) u32 {
    return wk * @as(u32, @intCast(@min(rows, 8))) * 128 * 4;
}

/// xh [rows, k] fp16 = (x * suh) H / sqrt(128) by 128-wide blocks, of x [rows, k] (kind 0 fp32, 1 fp16, 2 bf16).
pub fn rotIn(l: *const Launcher, x: u64, x_kind: c_int, suh: u64, xh: u64, rows: usize, k: usize, s: S) Error!void {
    if (!fits(rows, k, 128) or x_kind < 0 or x_kind > 2) return invalid("exl3 rot_in");
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(suh);
    try a.add(xh);
    try a.add(@as(c_int, @intCast(k)));
    try l.go(l.exl3.rot_in, dim(cdiv(k / 128, 4), rows, 1), dim(128, 1, 1), 0, s, &a);
}

/// A matrix's trellis words: `halves` a weight, tile (kt, nt) at kt stride_k + nt / 8 stride_nb + nt % 8 tile words.
pub const Trellis = struct { words: u64, halves: u32, stride_k: u64, stride_nb: u64 };

/// y [rows, n] (kind 0 fp32, 2 bf16) = (xh @ W) H / sqrt(128) * svh by 128-column blocks, W decoded from `t`.
pub fn linear(
    l: *const Launcher,
    xh: u64,
    t: Trellis,
    svh: u64,
    y: u64,
    y_kind: c_int,
    rows: usize,
    k: usize,
    n: usize,
    s: S,
) Error!void {
    const wi = widthIndex(t.halves) orelse return invalid("exl3 linear width");
    if (!fits(rows, k, n) or (y_kind != 0 and y_kind != 2)) return invalid("exl3 linear");
    const most: u64 = std.math.maxInt(c_longlong);
    if (t.stride_k > most or t.stride_nb > most) return invalid("exl3 linear strides");
    const wk = waves(k, n);
    var a: Args = .{};
    try a.add(xh);
    try a.add(t.words);
    try a.add(@as(c_longlong, @intCast(t.stride_k)));
    try a.add(@as(c_longlong, @intCast(t.stride_nb)));
    try a.add(svh);
    try a.add(y);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(k)));
    try a.add(@as(c_int, @intCast(n)));
    const f = l.exl3.linear[wi][@intFromBool(wk == 8)];
    try l.go(f, dim(n / 128, 1, 1), dim(wk * 32, 1, 1), sharedBytes(wk, rows), s, &a);
}

/// `linear` restricted to the `blocks` 128-column block indices at `list` (entries < 0 or >= n/128 skipped).
pub fn linearList(
    l: *const Launcher,
    xh: u64,
    t: Trellis,
    svh: u64,
    y: u64,
    y_kind: c_int,
    rows: usize,
    k: usize,
    n: usize,
    list: u64,
    blocks: usize,
    s: S,
) Error!void {
    const wi = widthIndex(t.halves) orelse return invalid("exl3 linear list width");
    if (blocks == 0 or !fits(rows, k, n) or (y_kind != 0 and y_kind != 2)) return invalid("exl3 linear list");
    const most: u64 = std.math.maxInt(c_longlong);
    if (t.stride_k > most or t.stride_nb > most) return invalid("exl3 linear list strides");
    const wk = waves(k, n);
    var a: Args = .{};
    try a.add(xh);
    try a.add(t.words);
    try a.add(@as(c_longlong, @intCast(t.stride_k)));
    try a.add(@as(c_longlong, @intCast(t.stride_nb)));
    try a.add(svh);
    try a.add(y);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(k)));
    try a.add(@as(c_int, @intCast(n)));
    try a.add(list);
    const f = l.exl3.linear_list[wi][@intFromBool(wk == 8)];
    try l.go(f, dim(blocks, 1, 1), dim(wk * 32, 1, 1), sharedBytes(wk, rows), s, &a);
}

/// A checkpoint's trellis as stored, [K/16, N/16, tile words]: its strides in 32-bit words.
pub fn stored(words: u64, halves: u32, n: usize) Trellis {
    const tw: u64 = 4 * @as(u64, halves);
    return .{ .words = words, .halves = halves, .stride_k = (n / 16) * tw, .stride_nb = 8 * tw };
}

/// 32-bit words of one expert's stored trellis: the stride between experts of a stack.
pub fn expertWords(halves: u32, k: usize, n: usize) u64 {
    return (k / 16) * (n / 16) * 4 * @as(u64, halves);
}

/// The routed counts the kernels take as int: a pair's input row divisor and the stack's experts, each at least one.
pub fn routedCounts(x_div: usize, experts: usize) bool {
    const most: usize = std.math.maxInt(c_int);
    return x_div > 0 and x_div <= most and experts > 0 and experts <= most;
}

/// The routed linear's byte offsets within long long: the last pair's output row and the last expert's trellis.
pub fn routedSpans(pairs: usize, experts: usize, halves: u32, k: usize, n: usize, y_kind: c_int, y_stride: usize) bool {
    const most: u64 = std.math.maxInt(c_longlong);
    const out = std.math.mul(u64, pairs, y_stride) catch return false;
    const stack = std.math.mul(u64, experts, expertWords(halves, k, n)) catch return false;
    const out_bytes = std.math.mul(u64, out, if (y_kind == 0) 4 else 2) catch return false;
    const stack_bytes = std.math.mul(u64, stack, 4) catch return false;
    return out_bytes <= most and stack_bytes <= most;
}

/// The plain kernel's int indices: a lane's last k plus its step of 32 and the grid's last column stay within int.
pub fn plainFits(rows: usize, n: usize, k: usize) bool {
    const most: usize = std.math.maxInt(c_int) - 32;
    return rows > 0 and n > 0 and k > 0 and rows <= most and n <= most and k <= most;
}

/// A pair's rows a grid row: ids (int32, a pair each; 0 for expert 0 alone) and the stack's expert count.
pub const Route = struct { ids: u64, experts: usize, pairs: usize };

/// rot_in for each pair: input row p / x_div, expert ids[p]'s suh row of [experts, k]; an id past the stack zeros.
pub fn rotInRouted(l: *const Launcher, x: u64, x_kind: c_int, x_div: usize, suh: u64, r: Route, xh: u64, k: usize, s: S) Error!void {
    if (!fits(r.pairs, k, 128) or x_kind < 0 or x_kind > 2 or !routedCounts(x_div, r.experts)) return invalid("exl3 rot_in routed");
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(@as(c_int, @intCast(x_div)));
    try a.add(suh);
    try a.add(r.ids);
    try a.add(@as(c_int, @intCast(r.experts)));
    try a.add(xh);
    try a.add(@as(c_int, @intCast(k)));
    try l.go(l.exl3.rot_routed, dim(cdiv(k / 128, 4), r.pairs, 1), dim(128, 1, 1), 0, s, &a);
}

/// y row p (at p y_stride, kind 0 fp32 or 2 bf16) = the linear of xh row p by expert ids[p] of a stack; past it zeros.
pub fn linearRouted(l: *const Launcher, xh: u64, words: u64, halves: u32, svh: u64, r: Route, y: u64, y_kind: c_int, y_stride: usize, k: usize, n: usize, s: S) Error!void {
    const wi = widthIndex(halves) orelse return invalid("exl3 linear routed width");
    if (!fits(r.pairs, k, n) or (y_kind != 0 and y_kind != 2) or y_stride < n or !routedCounts(1, r.experts)) return invalid("exl3 linear routed");
    if (!routedSpans(r.pairs, r.experts, halves, k, n, y_kind, y_stride)) return invalid("exl3 linear routed spans");
    const t = stored(words, halves, n);
    var a: Args = .{};
    try a.add(xh);
    try a.add(words);
    try a.add(@as(c_longlong, @intCast(expertWords(halves, k, n))));
    try a.add(@as(c_longlong, @intCast(t.stride_k)));
    try a.add(@as(c_longlong, @intCast(t.stride_nb)));
    try a.add(svh);
    try a.add(r.ids);
    try a.add(@as(c_int, @intCast(r.experts)));
    try a.add(y);
    try a.add(y_kind);
    try a.add(@as(c_longlong, @intCast(y_stride)));
    try a.add(@as(c_int, @intCast(k)));
    try a.add(@as(c_int, @intCast(n)));
    try l.go(l.exl3.linear_routed[wi], dim(n / 128, r.pairs, 1), dim(128, 1, 1), sharedBytes(4, 1), s, &a);
}

/// Grid-Y tile count for 2D-grid EXL3 linear: spreads 16-row tiles across CUs when N/128 is narrow.
pub fn gridRowsY(rows: usize, n: usize) usize {
    if (rows <= 16) return 1;
    const nb = n / 128;
    return @min(cdiv(rows, 16), @max(1, cdiv(256, nb)));
}

/// 2D-grid EXL3 linear with strided output rows (0-ULP bit-exact with `linear`, `force_w4` matches `linearRouted`).
pub fn linearGrid(
    l: *const Launcher,
    xh: u64,
    t: Trellis,
    svh: u64,
    y: u64,
    y_kind: c_int,
    y_stride: usize,
    rows: usize,
    k: usize,
    n: usize,
    force_w4: bool,
    s: S,
) Error!void {
    const wi = widthIndex(t.halves) orelse return invalid("exl3 linear grid width");
    if (!fits(rows, k, n) or (y_kind != 0 and y_kind != 2) or y_stride < n) return invalid("exl3 linear grid");
    const most: u64 = std.math.maxInt(c_longlong);
    const out_elems = std.math.mul(u64, rows, y_stride) catch return invalid("exl3 linear grid spans");
    const out_bytes = std.math.mul(u64, out_elems, if (y_kind == 0) 4 else 2) catch return invalid("exl3 linear grid spans");
    if (t.stride_k > most or t.stride_nb > most or out_bytes > most) return invalid("exl3 linear grid strides");
    const wk: u32 = if (force_w4) 4 else waves(k, n);
    const my = gridRowsY(rows, n);
    var a: Args = .{};
    try a.add(xh);
    try a.add(t.words);
    try a.add(@as(c_longlong, @intCast(t.stride_k)));
    try a.add(@as(c_longlong, @intCast(t.stride_nb)));
    try a.add(svh);
    try a.add(y);
    try a.add(y_kind);
    try a.add(@as(c_longlong, @intCast(y_stride)));
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(k)));
    try a.add(@as(c_int, @intCast(n)));
    const f = l.exl3.linear_grid[wi][@intFromBool(wk == 8)];
    try l.go(f, dim(n / 128, my, 1), dim(wk * 32, 1, 1), sharedBytes(wk, rows), s, &a);
}

/// Compacted MoE work-item plan: `count` items of `(expert, start, len)` over `members` (up to `max_rows` <= 16).
pub const GroupPlan = struct { items: u64, members: u64, count: usize, experts: usize, pairs: usize, max_rows: usize };

/// Grouped rot_in over compacted work-items: skips empty/out-of-range items and writes contiguous xh[start..start+len).
pub fn rotInGrouped(l: *const Launcher, x: u64, x_kind: c_int, x_div: usize, suh: u64, g: GroupPlan, xh: u64, k: usize, s: S) Error!void {
    if (g.count == 0 or g.count > @import("../launch.zig").most_yz) return invalid("exl3 rot_in grouped count");
    if (!fits(g.pairs, k, 128) or x_kind < 0 or x_kind > 2 or !routedCounts(x_div, g.experts)) return invalid("exl3 rot_in grouped");
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(@as(c_int, @intCast(x_div)));
    try a.add(suh);
    try a.add(g.items);
    try a.add(g.members);
    try a.add(@as(c_int, @intCast(g.experts)));
    try a.add(xh);
    try a.add(@as(c_int, @intCast(k)));
    try l.go(l.exl3.rot_grouped, dim(cdiv(k / 128, 4), g.count, 1), dim(128, 1, 1), 0, s, &a);
}

/// Grouped routed EXL3 linear (WK=4): reads contiguous xh[start..start+R) and scatters by members.
pub fn linearGrouped(
    l: *const Launcher,
    xh: u64,
    words: u64,
    halves: u32,
    svh: u64,
    g: GroupPlan,
    y: u64,
    y_kind: c_int,
    y_stride: usize,
    k: usize,
    n: usize,
    s: S,
) Error!void {
    const wi = widthIndex(halves) orelse return invalid("exl3 linear grouped width");
    if (g.count == 0 or g.count > @import("../launch.zig").most_yz) return invalid("exl3 linear grouped count");
    if (g.max_rows == 0 or g.max_rows > 16) return invalid("exl3 linear grouped max_rows");
    if (!fits(g.pairs, k, n) or (y_kind != 0 and y_kind != 2) or y_stride < n or !routedCounts(1, g.experts)) {
        return invalid("exl3 linear grouped");
    }
    if (!routedSpans(g.pairs, g.experts, halves, k, n, y_kind, y_stride)) return invalid("exl3 linear grouped spans");
    const t = stored(words, halves, n);
    var a: Args = .{};
    try a.add(xh);
    try a.add(words);
    try a.add(@as(c_longlong, @intCast(expertWords(halves, k, n))));
    try a.add(@as(c_longlong, @intCast(t.stride_k)));
    try a.add(@as(c_longlong, @intCast(t.stride_nb)));
    try a.add(svh);
    try a.add(g.items);
    try a.add(g.members);
    try a.add(@as(c_int, @intCast(g.experts)));
    try a.add(@as(c_int, @intCast(g.max_rows)));
    try a.add(y);
    try a.add(y_kind);
    try a.add(@as(c_longlong, @intCast(y_stride)));
    try a.add(@as(c_int, @intCast(k)));
    try a.add(@as(c_int, @intCast(n)));
    try l.go(l.exl3.linear_grouped[wi], dim(n / 128, g.count, 1), dim(128, 1, 1), sharedBytes(4, g.max_rows), s, &a);
}

/// Multi-row tiled fp16 plain linear (8 rows/CTA, bit-exact with `plain`).
pub fn plainRows(l: *const Launcher, x: u64, x_kind: c_int, w: u64, y: u64, y_kind: c_int, rows: usize, n: usize, k: usize, s: S) Error!void {
    if (!plainFits(rows, n, k)) return invalid("exl3 plain rows");
    if (x_kind < 0 or x_kind > 2 or y_kind < 0 or y_kind > 2) return invalid("exl3 plain rows kinds");
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(w);
    try a.add(y);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(n)));
    try a.add(@as(c_int, @intCast(k)));
    try l.go(l.exl3.plain_rows, dim(cdiv(n, 8), cdiv(rows, 8), 1), dim(256, 1, 1), 0, s, &a);
}

/// y [rows, n] (kind 0 fp32, 1 fp16, 2 bf16) = x [rows, k] . w [n, k], w a checkpoint's fp16 matrix as stored.
pub fn plain(l: *const Launcher, x: u64, x_kind: c_int, w: u64, y: u64, y_kind: c_int, rows: usize, n: usize, k: usize, s: S) Error!void {
    if (!plainFits(rows, n, k)) return invalid("exl3 plain");
    if (x_kind < 0 or x_kind > 2 or y_kind < 0 or y_kind > 2) return invalid("exl3 plain kinds");
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(w);
    try a.add(y);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(n)));
    try a.add(@as(c_int, @intCast(k)));
    try l.go(l.exl3.plain, dim(cdiv(n, 8), rows, 1), dim(256, 1, 1), 0, s, &a);
}

test "exl3 launches: the stored layout's strides and an expert's words" {
    // 4-bit gate of a 2048 -> 512 expert: 8 words a tile row of 128 columns (tile words 32), 128 x 32 tiles
    const t = stored(0, 8, 512);
    try std.testing.expectEqual(@as(u64, 32 * 32), t.stride_k);
    try std.testing.expectEqual(@as(u64, 8 * 32), t.stride_nb);
    try std.testing.expectEqual(@as(u64, 128 * 32 * 32), expertWords(8, 2048, 512));
}

test "exl3 launches: shapes in whole blocks, CUDA's wave counts, and LDS for at most 8 rows" {
    try std.testing.expect(fits(1, 5120, 129280) and fits(128, 512, 128));
    try std.testing.expect(!fits(0, 512, 128) and !fits(1, 640 - 64, 128) and !fits(1, 512, 192) and !fits(1, 0, 128));
    try std.testing.expect(!fits(@as(usize, std.math.maxInt(c_int)) + 1, 512, 128));
    try std.testing.expectEqual(@as(u32, 8), waves(5120, 129280));
    try std.testing.expectEqual(@as(u32, 8), waves(6144, 25600));
    try std.testing.expectEqual(@as(u32, 4), waves(512, 128));
    try std.testing.expectEqual(@as(u32, 4), waves(512, 129280));
    try std.testing.expectEqual(@as(u32, 4), waves(5120, 63 * 128));
    try std.testing.expectEqual(@as(u32, 8), waves(1024, 64 * 128));
    try std.testing.expectEqual(@as(u32, 4), waves(1024 - 128, 64 * 128));
    try std.testing.expectEqual(@as(u32, 4 * 128 * 4), sharedBytes(4, 1));
    try std.testing.expectEqual(@as(u32, 8 * 8 * 128 * 4), sharedBytes(8, 64));
    try std.testing.expectEqual(@as(?usize, 5), widthIndex(16));
    try std.testing.expectEqual(@as(?usize, null), widthIndex(14));
}

test "exl3 launches: routed counts, byte spans and the plain domain stay within the kernels' signed arguments" {
    const int_most: usize = std.math.maxInt(c_int);
    try std.testing.expect(routedCounts(2, 3) and routedCounts(int_most, int_most));
    try std.testing.expect(!routedCounts(0, 3) and !routedCounts(2, 0) and !routedCounts(int_most + 1, 3) and !routedCounts(2, int_most + 1));
    try std.testing.expect(routedSpans(16, 3, 8, 2048, 512, 0, 1024));
    const ll_most: usize = std.math.maxInt(c_longlong);
    try std.testing.expect(routedSpans(1, 1, 8, 128, 128, 2, ll_most / 2));
    try std.testing.expect(!routedSpans(1, 1, 8, 128, 128, 2, ll_most / 2 + 1) and !routedSpans(2, 1, 8, 128, 128, 0, ll_most / 8 + 1));
    try std.testing.expect(!routedSpans(std.math.maxInt(usize), 1, 8, 128, 128, 0, 2));
    try std.testing.expect(!routedSpans(1, int_most, 16, 128 * 1024, 128 * 1024, 0, 128 * 1024));
    try std.testing.expect(plainFits(5, 128, 2048) and plainFits(1, int_most - 32, int_most - 32));
    try std.testing.expect(!plainFits(0, 128, 2048) and !plainFits(1, 128, int_most - 31) and !plainFits(1, int_most - 31, 64));
}

test "exl3 launches: gridRowsY scales across 16-row tiles for narrow N and stays 1 for <= 16 rows" {
    try std.testing.expectEqual(@as(usize, 1), gridRowsY(1, 512));
    try std.testing.expectEqual(@as(usize, 1), gridRowsY(16, 512));
    try std.testing.expectEqual(@as(usize, 2), gridRowsY(17, 512));
    try std.testing.expectEqual(@as(usize, 64), gridRowsY(1024, 512));
    try std.testing.expectEqual(@as(usize, 16), gridRowsY(1024, 2048));
    try std.testing.expectEqual(@as(usize, 8), gridRowsY(1024, 4096));
    try std.testing.expectEqual(@as(usize, 1), gridRowsY(1024, 129280));
}

test "exl3 launches: grouped and grid helpers refuse invalid shapes before launch" {
    const l: Launcher = undefined;
    const t = stored(0, 8, 256);
    try std.testing.expectError(error.Invalid, linearGrid(&l, 0, t, 0, 0, 0, 128, 4, 256, 256, false, null));
    try std.testing.expectError(error.Invalid, linearGrid(&l, 0, stored(0, 14, 256), 0, 0, 0, 256, 4, 256, 256, false, null));
    try std.testing.expectError(error.Invalid, linearGrid(&l, 0, t, 0, 0, 1, 256, 4, 256, 256, false, null));
    const bad_cnt: GroupPlan = .{ .items = 0, .members = 0, .count = 0, .experts = 4, .pairs = 8, .max_rows = 4 };
    try std.testing.expectError(error.Invalid, rotInGrouped(&l, 0, 2, 2, 0, bad_cnt, 0, 256, null));
    try std.testing.expectError(error.Invalid, linearGrouped(&l, 0, 0, 8, 0, bad_cnt, 0, 0, 256, 256, 256, null));
    const bad_r: GroupPlan = .{ .items = 0, .members = 0, .count = 4, .experts = 4, .pairs = 8, .max_rows = 17 };
    try std.testing.expectError(error.Invalid, linearGrouped(&l, 0, 0, 8, 0, bad_r, 0, 0, 256, 256, 256, null));
    try std.testing.expectError(error.Invalid, plainRows(&l, 0, 2, 0, 0, 0, 0, 128, 256, null));
    try std.testing.expectError(error.Invalid, plainRows(&l, 0, 3, 0, 0, 0, 4, 128, 256, null));
}

test {
    _ = screen;
}
