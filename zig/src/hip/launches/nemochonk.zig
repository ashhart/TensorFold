//! NemoChonk's own launches (nemochonk/nemochonk.hip): wide residual, ReLU squared, router, GDP and DSA steps.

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
const invalid = util.invalid;
const exl3 = @import("exl3.zig");

/// The residual streams a row holds, and the most experts and picks the router's block takes.
pub const streams = 3;
pub const most_experts = 1024;
pub const most_picks = 16;
const threads = 256;
/// GDP's Householder steps, key and value widths; DSA's head width, most keys a query, indexer heads and width.
pub const gdp_steps = 3;
pub const gdp_dk = 128;
pub const gdp_dv = 64;
pub const head = 256;
pub const topk = 2048;
pub const index_heads = 4;
pub const index_dim = 128;
const norm_width = 4096;
/// The KV cache's kinds: bf16 as the activations, or e4m3 with an fp32 scale a row.
pub const kv_bf16: c_int = 2;
pub const kv_fp8: c_int = 3;
/// The EXL3 widths (half-bits) with a K-split linear: 5 and 7 bits.
pub const split_widths = [_]u32{ 10, 14 };
/// The EXL3 widths (half-bits) with a routed linear grouped by expert for prompt rows: 3 bits.
pub const grouped_widths = [_]u32{6};
/// The most experts a tier's pair sort counts (its LDS table).
pub const sort_experts = 1024;
/// The EXL3 widths (half-bits) with a matrix-core linear for prompt rows on gfx12: 5 and 7 bits.
pub const wmma_widths = [_]u32{ 10, 14 };
/// The rows a workgroup of the matrix-core linear takes, and the fewest that take it (dot2 is as fast under 32).
pub const wmma_slab = 128;
pub const wmma_rows = 32;
/// The fewest rows of one expert that take the matrix-core grouped linear (dot2 is faster under 5, as fast at 5).
pub const grouped_wide_rows = 6;
/// The K columns the matrix-core grouped linear stages at a time (512 / kGroupedTiles): K is whole chunks.
pub const grouped_chunk = 128;

pub const Fns = struct {
    wide_read: Function,
    wide_write: Function,
    relu2: Function,
    route: Function,
    gdp_prep: Function,
    gdp_out: Function,
    layernorm: Function,
    kv_put: Function,
    index_score: Function,
    select: Function,
    attend: Function,
    /// The K-split EXL3 linear (4 waves, 5 and 7 bits) and its in-order finish.
    linear_split: [split_widths.len]Function,
    finish_split: Function,
    /// The fp16 matrix-vector product for decode rows.
    gemv: Function,
    read_norm: Function,
    /// Prompt rows' routed experts: the pair sort, the sorted rotation, the grouped linear, the gather back.
    sort_pairs: Function,
    rot_in_sorted: Function,
    linear_grouped: [grouped_widths.len]Function,
    gather_rows: Function,
    /// Prompt rows' EXL3 and plain fp16 linears on gfx12's matrix cores; `wmma` where the chip runs them.
    linear_wmma: [wmma_widths.len]Function,
    plain_wmma: Function,
    wmma: bool = false,
    /// The grouped linear on the matrix cores, and the rows of an expert from which it runs (0: dot2 for all).
    linear_grouped_wmma: [grouped_widths.len]Function,
    grouped_wide: usize = 0,

    pub fn load(m: Module) Error!Fns {
        var f: Fns = .{
            .wide_read = try m.function("tf_nc_wide_read"),
            .wide_write = try m.function("tf_nc_wide_write"),
            .relu2 = try m.function("tf_nc_relu2"),
            .route = try m.function("tf_nc_route"),
            .gdp_prep = try m.function("tf_nc_gdp_prep"),
            .gdp_out = try m.function("tf_nc_gdp_out"),
            .layernorm = try m.function("tf_nc_layernorm"),
            .kv_put = try m.function("tf_nc_kv_put"),
            .index_score = try m.function("tf_nc_index_score"),
            .select = try m.function("tf_nc_select"),
            .attend = try m.function("tf_nc_attend"),
            .linear_split = undefined,
            .finish_split = try m.function("tf_nc_finish_split"),
            .gemv = try m.function("tf_nc_gemv"),
            .read_norm = try m.function("tf_nc_read_norm"),
            .sort_pairs = try m.function("tf_nc_sort_pairs"),
            .rot_in_sorted = try m.function("tf_nc_rot_in_sorted"),
            .linear_grouped = undefined,
            .gather_rows = try m.function("tf_nc_gather_rows"),
            .linear_wmma = undefined,
            .plain_wmma = try m.function("tf_nc_plain_wmma"),
            .linear_grouped_wmma = undefined,
        };
        inline for (wmma_widths, 0..) |k2, i| f.linear_wmma[i] = try m.function(std.fmt.comptimePrint("tf_nc_linear_wmma_k{d}", .{k2}));
        inline for (split_widths, 0..) |k2, i| f.linear_split[i] = try m.function(std.fmt.comptimePrint("tf_nc_linear_split_k{d}", .{k2}));
        inline for (grouped_widths, 0..) |k2, i| f.linear_grouped[i] = try m.function(std.fmt.comptimePrint("tf_nc_linear_grouped_k{d}", .{k2}));
        inline for (grouped_widths, 0..) |k2, i| f.linear_grouped_wmma[i] = try m.function(std.fmt.comptimePrint("tf_nc_linear_grouped_wmma_k{d}", .{k2}));
        return f;
    }
};

fn rowsFit(rows: usize, d: usize) bool {
    return rows > 0 and d > 0 and rows <= std.math.maxInt(u16) and d <= std.math.maxInt(c_int);
}

/// out [rows, d] of `kind` (0 fp32, 1 fp16, 2 bf16) = the alpha-weighted sum of streams [rows, 3, d] of `s_kind`.
pub fn wideRead(l: *const Launcher, s: u64, s_kind: c_int, alpha: [streams]f32, out: u64, kind: c_int, rows: usize, d: usize, st: S) Error!void {
    if (!rowsFit(rows, d) or kind < 0 or kind > 2 or s_kind < 0 or s_kind > 2) return invalid("nemochonk wide read");
    var a: Args = .{};
    try a.add(s);
    try a.add(s_kind);
    for (alpha) |v| try a.add(v);
    try a.add(out);
    try a.add(kind);
    try a.add(@as(c_int, @intCast(d)));
    try l.go(l.nemochonk.wide_read, dim(cdiv(d, threads), rows, 1), dim(threads, 1, 1), 0, st, &a);
}

/// streams [rows, 3, d] of `s_kind` = gamma * streams + w * u (u [rows, d] of `kind`); gamma all zero writes w * u.
pub fn wideWrite(l: *const Launcher, s: u64, s_kind: c_int, u: u64, kind: c_int, gamma: [streams]f32, w: [streams]f32, rows: usize, d: usize, st: S) Error!void {
    if (!rowsFit(rows, d) or kind < 0 or kind > 2 or s_kind < 0 or s_kind > 2) return invalid("nemochonk wide write");
    var a: Args = .{};
    try a.add(s);
    try a.add(s_kind);
    try a.add(u);
    try a.add(kind);
    for (gamma) |v| try a.add(v);
    for (w) |v| try a.add(v);
    try a.add(@as(c_int, @intCast(d)));
    try l.go(l.nemochonk.wide_write, dim(cdiv(d, threads), rows, 1), dim(threads, 1, 1), 0, st, &a);
}

/// y [n] of `y_kind` = relu(c tanh(x / c)) squared of x [n] of `x_kind`, in fp32.
pub fn relu2(l: *const Launcher, x: u64, x_kind: c_int, y: u64, y_kind: c_int, n: usize, c: f32, st: S) Error!void {
    if (n == 0 or x_kind < 0 or x_kind > 2 or y_kind < 0 or y_kind > 2 or !(c > 0)) return invalid("nemochonk relu2");
    if (cdiv(n, threads) > std.math.maxInt(c_int)) return invalid("nemochonk relu2");
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(y);
    try a.add(y_kind);
    try a.add(@as(c_longlong, @intCast(n)));
    try a.add(c);
    try l.go(l.nemochonk.relu2, dim(cdiv(n, threads), 1, 1), dim(threads, 1, 1), 0, st, &a);
}

/// pick, wts [rows, k]: each row's k experts by sigmoid(logits) + bias, their scores normed to sum `scale`.
pub fn route(l: *const Launcher, logits: u64, bias: u64, pick: u64, wts: u64, rows: usize, experts: usize, k: usize, scale: f32, st: S) Error!void {
    if (rows == 0 or rows > std.math.maxInt(c_int) or experts == 0 or experts > most_experts or k == 0 or k > most_picks or k > experts) {
        return invalid("nemochonk route");
    }
    var a: Args = .{};
    try a.add(logits);
    try a.add(bias);
    try a.add(pick);
    try a.add(wts);
    try a.add(@as(c_int, @intCast(experts)));
    try a.add(@as(c_int, @intCast(k)));
    try a.add(scale);
    try l.go(l.nemochonk.route, dim(rows, 1, 1), dim(threads, 1, 1), 0, st, &a);
}

fn kindOk(k: c_int) bool {
    return k >= 0 and k <= 2;
}

fn kvOk(k: c_int) bool {
    return k == kv_bf16 or k == kv_fp8;
}

/// Each token's recurrence inputs as 3 sub-steps: q, k [rows * 3, heads, 128], v [.., 64], gate, beta [.., heads].
pub fn gdpPrep(l: *const Launcher, cq: u64, ck: u64, cv: u64, a: u64, b: u64, a_log: u64, dt_bias: u64, q: u64, k: u64, v: u64, gate: u64, beta: u64, rows: usize, heads: usize, kind: c_int, st: S) Error!void {
    if (!rowsFit(rows, heads) or !kindOk(kind)) return invalid("nemochonk gdp prep");
    var x: Args = .{};
    for ([_]u64{ cq, ck, cv, a, b, a_log, dt_bias, q, k, v, gate, beta }) |ptr| try x.add(ptr);
    try x.add(@as(c_int, @intCast(heads)));
    try x.add(kind);
    try l.go(l.nemochonk.gdp_prep, dim(heads, rows, 1), dim(gdp_dk, 1, 1), 0, st, &x);
}

/// out [rows, heads * 64] of `kind`: the last sub-step's y times silu(z), RMS-normed a head, times `norm`.
pub fn gdpOut(l: *const Launcher, y: u64, z: u64, z_kind: c_int, norm: u64, out: u64, kind: c_int, rows: usize, heads: usize, eps: f32, st: S) Error!void {
    if (!rowsFit(rows, heads) or !kindOk(z_kind) or !kindOk(kind)) return invalid("nemochonk gdp out");
    var x: Args = .{};
    try x.add(y);
    try x.add(z);
    try x.add(z_kind);
    try x.add(norm);
    try x.add(out);
    try x.add(kind);
    try x.add(@as(c_int, @intCast(heads)));
    try x.add(eps);
    try l.go(l.nemochonk.gdp_out, dim(heads, rows, 1), dim(gdp_dv, 1, 1), 0, st, &x);
}

/// torch's layer_norm of rows [rows, width] (width <= 4096), weight and bias fp32.
pub fn layerNorm(l: *const Launcher, x: u64, x_kind: c_int, w: u64, b: u64, out: u64, kind: c_int, rows: usize, width: usize, eps: f32, st: S) Error!void {
    if (rows == 0 or rows > std.math.maxInt(c_int) or width == 0 or width > norm_width or !kindOk(x_kind) or !kindOk(kind)) return invalid("nemochonk layernorm");
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(w);
    try a.add(b);
    try a.add(out);
    try a.add(kind);
    try a.add(@as(c_int, @intCast(width)));
    try a.add(eps);
    try l.go(l.nemochonk.layernorm, dim(rows, 1, 1), dim(threads, 1, 1), 0, st, &a);
}

/// Cache rows [pos0, pos0 + rows) of `width` (<= 256) from src [rows, width]; `scale` [capacity] for fp8.
pub fn kvPut(l: *const Launcher, src: u64, src_kind: c_int, cache: u64, scale: u64, kind: c_int, rows: usize, width: usize, pos0: usize, st: S) Error!void {
    if (rows == 0 or rows > std.math.maxInt(c_int) or width == 0 or width > threads or !kindOk(src_kind) or !kvOk(kind)) return invalid("nemochonk kv put");
    var a: Args = .{};
    try a.add(src);
    try a.add(src_kind);
    try a.add(cache);
    try a.add(scale);
    try a.add(kind);
    try a.add(@as(c_int, @intCast(width)));
    try a.add(@as(c_longlong, @intCast(pos0)));
    try l.go(l.nemochonk.kv_put, dim(rows, 1, 1), dim(threads, 1, 1), 0, st, &a);
}

/// scores [rows, kv_len] fp32: the lightning indexer of q [rows, 4 * 128] and w [rows, 4] over the key cache.
pub fn indexScore(l: *const Launcher, q: u64, q_kind: c_int, w: u64, w_kind: c_int, wscale: f32, keys: u64, scale: u64, kind: c_int, scores: u64, rows: usize, kv_len: usize, pos0: usize, st: S) Error!void {
    if (!rowsFit(rows, kv_len) or !kindOk(q_kind) or !kindOk(w_kind) or !kvOk(kind)) return invalid("nemochonk index score");
    var a: Args = .{};
    try a.add(q);
    try a.add(q_kind);
    try a.add(w);
    try a.add(w_kind);
    try a.add(wscale);
    try a.add(keys);
    try a.add(scale);
    try a.add(kind);
    try a.add(scores);
    try a.add(@as(c_int, @intCast(kv_len)));
    try a.add(@as(c_longlong, @intCast(pos0)));
    try l.go(l.nemochonk.index_score, dim(cdiv(kv_len, 8), rows, 1), dim(threads, 1, 1), 0, st, &a);
}

/// list [rows, topk], count [rows]: each row's attended keys in index order (scores only past `topk` keys).
pub fn select(l: *const Launcher, scores: u64, kv_len: usize, list: u64, count: u64, rows: usize, pos0: usize, st: S) Error!void {
    if (!rowsFit(rows, kv_len)) return invalid("nemochonk select");
    var a: Args = .{};
    try a.add(scores);
    try a.add(@as(c_int, @intCast(kv_len)));
    try a.add(list);
    try a.add(count);
    try a.add(@as(c_int, topk));
    try a.add(@as(c_longlong, @intCast(pos0)));
    try l.go(l.nemochonk.select, dim(rows, 1, 1), dim(1024, 1, 1), 0, st, &a);
}

/// Which keys and values `attend` reads: the caches, their fp8 scales, their kind.
pub const Kv = struct { k: u64, k_scale: u64, v: u64, v_scale: u64, kind: c_int };

/// out [rows, heads * 256] of `kind`: each head of q over its row's listed keys and values (one KV head).
pub fn attend(l: *const Launcher, q: u64, q_kind: c_int, kv: Kv, list: u64, count: u64, out: u64, kind: c_int, rows: usize, heads: usize, scale: f32, st: S) Error!void {
    if (!rowsFit(rows, heads) or !kindOk(q_kind) or !kindOk(kind) or !kvOk(kv.kind)) return invalid("nemochonk attend");
    var a: Args = .{};
    try a.add(q);
    try a.add(q_kind);
    try a.add(kv.k);
    try a.add(kv.k_scale);
    try a.add(kv.v);
    try a.add(kv.v_scale);
    try a.add(kv.kind);
    try a.add(list);
    try a.add(count);
    try a.add(@as(c_int, topk));
    try a.add(out);
    try a.add(kind);
    try a.add(@as(c_int, @intCast(heads)));
    try a.add(scale);
    try l.go(l.nemochonk.attend, dim(heads, rows, 1), dim(threads, 1, 1), 0, st, &a);
}

test "nemochonk launches: shapes within the kernels' arguments" {
    try std.testing.expect(rowsFit(1, 3072) and !rowsFit(0, 3072) and !rowsFit(1, 0) and !rowsFit(1 << 16, 3072));
}

/// K slices for an EXL3 linear of `rows` rows at 4 waves: enough blocks for the card, 2+ tiles a wave; 1 for none.
pub fn slices(halves: u32, rows: usize, k: usize, n: usize) usize {
    if (std.mem.indexOfScalar(u32, &split_widths, halves) == null or rows > 8 or !exl3.fits(rows, k, n)) return 1;
    const nb = n / 128;
    const per = k / 16 / 4;
    if (nb >= 64) return 1;
    var best: usize = 1;
    for (2..33) |sk| {
        if (per % sk != 0 or per / sk < 2) continue;
        best = sk;
        if (nb * sk >= 128) break;
    }
    return best;
}

/// part [sk, rows, n] fp32 = raw sums of xh @ W over each of `sk` K slices; `finishSplit` makes y of them.
pub fn linearSplit(l: *const Launcher, xh: u64, t: exl3.Trellis, part: u64, rows: usize, k: usize, n: usize, sk: usize, s: S) Error!void {
    const wi = std.mem.indexOfScalar(u32, &split_widths, t.halves) orelse return invalid("nemochonk linear split width");
    if (!exl3.fits(rows, k, n) or rows > 8 or sk < 2 or (k / 16 / 4) % sk != 0) return invalid("nemochonk linear split");
    const most: u64 = std.math.maxInt(c_longlong);
    if (t.stride_k > most or t.stride_nb > most) return invalid("nemochonk linear split strides");
    var a: Args = .{};
    try a.add(xh);
    try a.add(t.words);
    try a.add(@as(c_longlong, @intCast(t.stride_k)));
    try a.add(@as(c_longlong, @intCast(t.stride_nb)));
    try a.add(part);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(k)));
    try a.add(@as(c_int, @intCast(n)));
    try l.go(l.nemochonk.linear_split[wi], dim(n / 128, sk, 1), dim(128, 1, 1), exl3.sharedBytes(4, rows), s, &a);
}

/// y [rows, n] (kind 0 fp32, 2 bf16) = (sum of part's `sk` slices in order) H / sqrt(128) * svh.
pub fn finishSplit(l: *const Launcher, part: u64, sk: usize, svh: u64, y: u64, y_kind: c_int, rows: usize, n: usize, s: S) Error!void {
    if (!exl3.fits(rows, 128, n) or sk == 0 or (y_kind != 0 and y_kind != 2)) return invalid("nemochonk finish split");
    var a: Args = .{};
    try a.add(part);
    try a.add(@as(c_int, @intCast(sk)));
    try a.add(svh);
    try a.add(y);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(n)));
    try l.go(l.nemochonk.finish_split, dim(cdiv(n / 128, 4), rows, 1), dim(128, 1, 1), 0, s, &a);
}

/// True when `gemv` takes x [rows, k] by an fp16 w [n, k]: decode rows and whole 256-wide K steps.
pub fn gemvFits(rows: usize, n: usize, k: usize) bool {
    return rows > 0 and rows <= 8 and n > 0 and n <= std.math.maxInt(c_int) and k > 0 and k % 256 == 0 and k <= std.math.maxInt(c_int);
}

/// y [rows, n] (kind 0 fp32, 1 fp16, 2 bf16) = x [rows, k] . w [n, k] fp16, fp32 sums.
pub fn gemv(l: *const Launcher, x: u64, x_kind: c_int, w: u64, y: u64, y_kind: c_int, rows: usize, n: usize, k: usize, s: S) Error!void {
    if (!gemvFits(rows, n, k) or x_kind < 0 or x_kind > 2 or y_kind < 0 or y_kind > 2) return invalid("nemochonk gemv");
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(w);
    try a.add(y);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(n)));
    try a.add(@as(c_int, @intCast(k)));
    try l.go(l.nemochonk.gemv, dim(cdiv(n, 8), 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// The widest row `readNorm` takes.
pub const read_norm_width = norm_width;

/// out [rows, d] of `kind` = rms(wideRead(streams, alpha)) * weight (fp32) in one launch, a block a row.
pub fn readNorm(l: *const Launcher, src: u64, s_kind: c_int, alpha: [streams]f32, weight: u64, out: u64, kind: c_int, rows: usize, d: usize, eps: f32, s: S) Error!void {
    if (!rowsFit(rows, d) or d > read_norm_width or kind < 1 or kind > 2 or s_kind < 0 or s_kind > 2) return invalid("nemochonk read norm");
    var a: Args = .{};
    try a.add(src);
    try a.add(s_kind);
    try a.add(alpha[0]);
    try a.add(alpha[1]);
    try a.add(alpha[2]);
    try a.add(weight);
    try a.add(out);
    try a.add(kind);
    try a.add(@as(c_int, @intCast(d)));
    try a.add(eps);
    try l.go(l.nemochonk.read_norm, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// A tier's pairs sorted by expert of `local` [pairs] (-1: another tier): order, slot and offsets [experts + 1], i32.
pub fn sortPairs(l: *const Launcher, local: u64, pairs: usize, experts: usize, order: u64, slot: u64, offsets: u64, s: S) Error!void {
    if (pairs == 0 or pairs > std.math.maxInt(c_int) or experts == 0 or experts > sort_experts) return invalid("nemochonk sort pairs");
    var a: Args = .{};
    try a.add(local);
    try a.add(@as(c_int, @intCast(pairs)));
    try a.add(@as(c_int, @intCast(experts)));
    try a.add(order);
    try a.add(slot);
    try a.add(offsets);
    try l.go(l.nemochonk.sort_pairs, dim(1, 1, 1), dim(1024, 1, 1), 0, s, &a);
}

/// xh [pairs, k] fp16, sorted rows: rot_in by each row's expert suh of x row order[i] / x_div (gather) or row i.
pub fn rotInSorted(l: *const Launcher, x: u64, x_kind: c_int, x_div: usize, gather: bool, suh: u64, local: u64, order: u64, offsets: u64, experts: usize, xh: u64, pairs: usize, k: usize, s: S) Error!void {
    if (!exl3.fits(pairs, k, 128) or x_kind < 0 or x_kind > 2 or !exl3.routedCounts(x_div, experts)) return invalid("nemochonk rot_in sorted");
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(@as(c_int, @intCast(x_div)));
    try a.add(@as(c_int, @intFromBool(gather)));
    try a.add(suh);
    try a.add(local);
    try a.add(order);
    try a.add(offsets);
    try a.add(@as(c_int, @intCast(experts)));
    try a.add(xh);
    try a.add(@as(c_int, @intCast(k)));
    try l.go(l.nemochonk.rot_in_sorted, dim(cdiv(k / 128, 4), pairs, 1), dim(128, 1, 1), 0, s, &a);
}

/// ys [pairs, n] fp32, sorted rows = each expert's rows of xh through its trellis of a stack (EXL3, grouped widths).
pub fn linearGrouped(l: *const Launcher, xh: u64, words: u64, halves: u32, svh: u64, offsets: u64, experts: usize, ys: u64, pairs: usize, k: usize, n: usize, s: S) Error!void {
    const wi = std.mem.indexOfScalar(u32, &grouped_widths, halves) orelse return invalid("nemochonk linear grouped width");
    if (!exl3.fits(pairs, k, n) or !exl3.routedCounts(1, experts) or experts > std.math.maxInt(u16)) return invalid("nemochonk linear grouped");
    if (!exl3.routedSpans(pairs, experts, halves, k, n, 0, n)) return invalid("nemochonk linear grouped spans");
    const t = exl3.stored(words, halves, n);
    var a: Args = .{};
    try a.add(xh);
    try a.add(words);
    try a.add(@as(c_longlong, @intCast(exl3.expertWords(halves, k, n))));
    try a.add(@as(c_longlong, @intCast(t.stride_k)));
    try a.add(@as(c_longlong, @intCast(t.stride_nb)));
    try a.add(svh);
    try a.add(offsets);
    try a.add(ys);
    try a.add(@as(c_int, @intCast(k)));
    try a.add(@as(c_int, @intCast(n)));
    // an expert of `wide` rows or more is the matrix cores'; both kernels take the grid and leave the other's experts
    const wide = if (l.nemochonk.wmma and k % grouped_chunk == 0) l.nemochonk.grouped_wide else 0;
    try a.add(@as(c_int, if (wide == 0) std.math.maxInt(c_int) else @intCast(wide)));
    try l.go(l.nemochonk.linear_grouped[wi], dim(n / 128, experts, 1), dim(128, 1, 1), exl3.sharedBytes(4, 8), s, &a);
    if (wide != 0) try l.go(l.nemochonk.linear_grouped_wmma[wi], dim(n / 128, experts, 1), dim(256, 1, 1), 0, s, &a);
}

/// y [pairs, n] fp32 = ys row slot[p] for each pair, zeros for a pair outside the tier.
pub fn gatherRows(l: *const Launcher, ys: u64, slot: u64, y: u64, pairs: usize, n: usize, s: S) Error!void {
    if (!rowsFit(pairs, n) or n % 4 != 0) return invalid("nemochonk gather rows");
    var a: Args = .{};
    try a.add(ys);
    try a.add(slot);
    try a.add(y);
    try a.add(@as(c_int, @intCast(n)));
    try l.go(l.nemochonk.gather_rows, dim(cdiv(n / 4, 128), pairs, 1), dim(128, 1, 1), 0, s, &a);
}

/// True when this chip's matrix-core linear takes rows of an EXL3 matrix [k, n] of `halves`.
pub fn wmmaFits(l: *const Launcher, halves: u32, rows: usize, k: usize, n: usize) bool {
    return l.nemochonk.wmma and std.mem.indexOfScalar(u32, &wmma_widths, halves) != null and exl3.fits(rows, k, n);
}

/// K slices of the matrix-core linear that fill the card from few column blocks: from the shape, never the rows.
pub fn wmmaSlices(k: usize, n: usize) usize {
    var sk: usize = 1;
    while ((n / 128) * sk < 48 and k % (256 * sk) == 0 and k / (2 * sk) >= 256) sk *= 2;
    return sk;
}

/// part [sk, rows, n] fp32 = raw sums of xh @ W over `sk` K slices, a tile decoded once a row slab; then `finishSplit`.
pub fn linearWmma(l: *const Launcher, xh: u64, t: exl3.Trellis, part: u64, rows: usize, k: usize, n: usize, sk: usize, s: S) Error!void {
    const wi = std.mem.indexOfScalar(u32, &wmma_widths, t.halves) orelse return invalid("nemochonk linear wmma width");
    if (!l.nemochonk.wmma or !exl3.fits(rows, k, n) or sk == 0 or k % (128 * sk) != 0) return invalid("nemochonk linear wmma");
    const most: u64 = std.math.maxInt(c_longlong);
    if (t.stride_k > most or t.stride_nb > most) return invalid("nemochonk linear wmma strides");
    var a: Args = .{};
    try a.add(xh);
    try a.add(t.words);
    try a.add(@as(c_longlong, @intCast(t.stride_k)));
    try a.add(@as(c_longlong, @intCast(t.stride_nb)));
    try a.add(part);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(k)));
    try a.add(@as(c_int, @intCast(n)));
    try l.go(l.nemochonk.linear_wmma[wi], dim(n / 128, cdiv(rows, wmma_slab), sk), dim(256, 1, 1), 0, s, &a);
}

/// True when this chip's matrix-core product takes x [rows, k] (fp16 or bf16) by an fp16 w [n, k]: 16-wide K steps.
pub fn plainWmmaFits(l: *const Launcher, x_kind: c_int, rows: usize, n: usize, k: usize) bool {
    const most: usize = std.math.maxInt(c_int);
    return l.nemochonk.wmma and (x_kind == 1 or x_kind == 2) and rows > 0 and n > 0 and k > 0 and k % 16 == 0 and rows <= most and n <= most and k <= most and cdiv(rows, 16) <= std.math.maxInt(u16);
}

/// y [rows, n] (kind 0 fp32, 1 fp16, 2 bf16) = x [rows, k] . w [n, k] fp16 on the matrix cores, fp32 sums.
pub fn plainWmma(l: *const Launcher, x: u64, x_kind: c_int, w: u64, y: u64, y_kind: c_int, rows: usize, n: usize, k: usize, s: S) Error!void {
    if (!plainWmmaFits(l, x_kind, rows, n, k) or y_kind < 0 or y_kind > 2) return invalid("nemochonk plain wmma");
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(w);
    try a.add(y);
    try a.add(y_kind);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(n)));
    try a.add(@as(c_int, @intCast(k)));
    try l.go(l.nemochonk.plain_wmma, dim(cdiv(cdiv(n, 16), 8), cdiv(rows, 16), 1), dim(256, 1, 1), 0, s, &a);
}

test "nemochonk launches: the matrix-core linear's K slices are whole 128-wide blocks and fill narrow matrices" {
    for ([_][3]usize{ .{ 3072, 9216, 1 }, .{ 3072, 3072, 2 }, .{ 3072, 1536, 4 }, .{ 3072, 768, 8 }, .{ 3072, 256, 8 }, .{ 768, 3072, 2 }, .{ 12288, 3072, 2 }, .{ 128, 128, 1 } }) |c| {
        try std.testing.expectEqual(c[2], wmmaSlices(c[0], c[1]));
        try std.testing.expect(c[0] % (128 * c[2]) == 0);
    }
}
