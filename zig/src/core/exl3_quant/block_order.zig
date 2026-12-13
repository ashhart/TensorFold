//! Format-transparent 128-row Hadamard-block actorder and Cholesky intra-tile diagonal row weights.
const std = @import("std");
const builtin = @import("builtin");
const params = @import("params.zig");

const hadamard_dim: usize = params.hadamard_dim;
const tile_dim: usize = params.tile_dim;

fn workerCount(items: usize) usize {
    if (builtin.single_threaded or items <= 1) return 1;
    const cpus = std.Thread.getCpuCount() catch 1;
    return @min(@min(cpus, 16), items);
}

fn runParallel(n_threads: usize, ctx: anytype, comptime func: fn (@TypeOf(ctx), usize, usize) void) void {
    if (n_threads <= 1) {
        func(ctx, 0, 1);
        return;
    }
    var threads: [16]std.Thread = undefined;
    var spawned: usize = 0;
    for (1..n_threads) |tid| {
        threads[spawned] = std.Thread.spawn(.{}, func, .{ ctx, tid, n_threads }) catch {
            for (tid..n_threads) |rem| func(ctx, rem, n_threads);
            break;
        };
        spawned += 1;
    }
    func(ctx, 0, n_threads);
    for (threads[0..spawned]) |t| t.join();
}

/// Computes 128-row block permutation sorted by ascending block Hessian trace (highest trace quantized first).
pub fn computeBlockPerm(gpa: std.mem.Allocator, h_rot_f64: ?[]const f64, h_rot_f32: ?[]const f32, k: usize) ![]usize {
    if (k == 0 or k % hadamard_dim != 0) return error.InvalidShape;
    const nb = k / hadamard_dim;
    const perm = try gpa.alloc(usize, nb);
    errdefer gpa.free(perm);
    const traces = try gpa.alloc(f64, nb);
    defer gpa.free(traces);

    for (0..nb) |b| {
        perm[b] = b;
        var sum: f64 = 0.0;
        const r0 = b * hadamard_dim;
        for (0..hadamard_dim) |dr| {
            const r = r0 + dr;
            const d: f64 = if (h_rot_f64) |h64| h64[r * k + r] else if (h_rot_f32) |h32| h32[r * k + r] else 1.0;
            if (std.math.isFinite(d) and d > 0.0) sum += d;
        }
        traces[b] = sum;
    }

    const SortCtx = struct { tr: []const f64 };
    std.mem.sort(usize, perm, SortCtx{ .tr = traces }, struct {
        fn lessThan(c: SortCtx, a: usize, b: usize) bool {
            if (c.tr[a] != c.tr[b]) return c.tr[a] < c.tr[b];
            return a < b;
        }
    }.lessThan);
    return perm;
}

/// Returns true if `perm` differs from the identity permutation `0..perm.len`.
pub fn isNonTrivialPerm(perm: []const usize) bool {
    for (perm, 0..) |p, i| if (p != i) return true;
    return false;
}

/// Permutes symmetric [k, k] matrix by 128x128 blocks: dst[128*i.., 128*j..] = src[128*perm[i].., 128*perm[j]..].
pub fn permuteSymmetricBlocks(comptime T: type, src: []const T, dst: []T, perm: []const usize, k: usize) void {
    const nb = perm.len;
    std.debug.assert(k == nb * hadamard_dim and src.len == k * k and dst.len == k * k);
    const Ctx = struct { src: []const T, dst: []T, perm: []const usize, k: usize, nb: usize };
    const nt = if (k >= 512) workerCount(nb) else 1;
    runParallel(nt, Ctx{ .src = src, .dst = dst, .perm = perm, .k = k, .nb = nb }, struct {
        fn run(c: Ctx, tid: usize, n_t: usize) void {
            var bi: usize = tid;
            while (bi < c.nb) : (bi += n_t) {
                const sr0 = c.perm[bi] * hadamard_dim;
                const dr0 = bi * hadamard_dim;
                for (0..hadamard_dim) |dr| {
                    const s_row = c.src[(sr0 + dr) * c.k ..];
                    const d_row = c.dst[(dr0 + dr) * c.k ..];
                    for (0..c.nb) |bj| {
                        const sc0 = c.perm[bj] * hadamard_dim;
                        const dc0 = bj * hadamard_dim;
                        @memcpy(d_row[dc0 .. dc0 + hadamard_dim], s_row[sc0 .. sc0 + hadamard_dim]);
                    }
                }
            }
        }
    }.run);
}

/// Permutes 128-row blocks of row-major [k, n]: dst[128*i..] = src[128*perm[i]..].
pub fn permuteRowBlocks(comptime T: type, src: []const T, dst: []T, perm: []const usize, k: usize, n: usize) void {
    const nb = perm.len;
    std.debug.assert(k == nb * hadamard_dim and src.len == k * n and dst.len == k * n);
    const block_elems = hadamard_dim * n;
    for (0..nb) |bi| {
        const s_off = perm[bi] * block_elems;
        const d_off = bi * block_elems;
        @memcpy(dst[d_off .. d_off + block_elems], src[s_off .. s_off + block_elems]);
    }
}

/// Unpermutes 128-row blocks of row-major [k, n]: dst[128*perm[i]..] = src[128*i..].
pub fn unpermuteRowBlocks(comptime T: type, src: []const T, dst: []T, perm: []const usize, k: usize, n: usize) void {
    const nb = perm.len;
    std.debug.assert(k == nb * hadamard_dim and src.len == k * n and dst.len == k * n);
    const block_elems = hadamard_dim * n;
    for (0..nb) |bi| {
        const s_off = bi * block_elems;
        const d_off = perm[bi] * block_elems;
        @memcpy(dst[d_off .. d_off + block_elems], src[s_off .. s_off + block_elems]);
    }
}

/// Unpermutes 128-row blocks of EXL3 trellis tiles back to original K-block positions.
pub fn unpermuteTrellisBlocks(src: []const i16, dst: []i16, perm: []const usize, tiles_n: usize, tile_words: usize) void {
    const nb = perm.len;
    const block_words = 8 * tiles_n * tile_words;
    std.debug.assert(src.len == nb * block_words and dst.len == nb * block_words);
    for (0..nb) |bi| {
        const s_off = bi * block_words;
        const d_off = perm[bi] * block_words;
        @memcpy(dst[d_off .. d_off + block_words], src[s_off .. s_off + block_words]);
    }
}

/// Extracts per-row normalized intra-tile Hessian weights diag(R_bb^T R_bb) from upper Cholesky factor R.
pub fn extractIntraTileWeights(comptime T: type, r_mat: []const T, out_weights: []f32, k: usize) void {
    std.debug.assert(k % tile_dim == 0 and r_mat.len >= k * k and out_weights.len >= k);
    const n_strips = k / tile_dim;
    for (0..n_strips) |s| {
        const base = s * tile_dim;
        var raw: [tile_dim]f64 = undefined;
        var sum: f64 = 0.0;
        for (0..tile_dim) |r| {
            var acc: f64 = 0.0;
            for (0..r + 1) |i| {
                const v: f64 = @floatCast(r_mat[(base + i) * k + (base + r)]);
                acc += v * v;
            }
            raw[r] = if (std.math.isFinite(acc) and acc > 0.0) acc else 1.0;
            sum += raw[r];
        }
        const mean = sum / @as(f64, tile_dim);
        const inv_mean = if (std.math.isFinite(mean) and mean > 1.0e-30) (1.0 / mean) else 1.0;
        for (0..tile_dim) |r| {
            const norm = std.math.clamp(raw[r] * inv_mean, 0.25, 4.0);
            out_weights[base + r] = @floatCast(norm);
        }
    }
}

/// Extracts mean-normalized diagonal Hessian weights [k] from rotated H_rot for weighted g-scale search.
pub fn extractRowDiagWeights(h_rot_f64: ?[]const f64, h_rot_f32: ?[]const f32, out_diag: []f32, k: usize) void {
    std.debug.assert(out_diag.len >= k);
    var sum: f64 = 0.0;
    for (0..k) |r| {
        const d: f64 = if (h_rot_f64) |h64| h64[r * k + r] else if (h_rot_f32) |h32| h32[r * k + r] else 1.0;
        const pos = if (std.math.isFinite(d) and d > 0.0) d else 0.0;
        out_diag[r] = @floatCast(pos);
        sum += pos;
    }
    const mean = sum / @as(f64, @floatFromInt(@max(k, 1)));
    if (!std.math.isFinite(mean) or mean <= 1.0e-30) {
        @memset(out_diag[0..k], 1.0);
        return;
    }
    const inv_mean: f32 = @floatCast(1.0 / mean);
    for (out_diag[0..k]) |*v| v.* = std.math.clamp(v.* * inv_mean, 0.05, 20.0);
}

test "block_actorder permutes symmetric blocks and round-trips rows and trellis" {
    const gpa = std.testing.allocator;
    const k: usize = 256;
    const n: usize = 128;
    const h = try gpa.alloc(f64, k * k);
    defer gpa.free(h);
    @memset(h, 0.0);
    for (0..128) |i| h[i * k + i] = 10.0;
    for (128..256) |i| h[i * k + i] = 1.0;
    h[0 * k + 128] = 0.5;
    h[128 * k + 0] = 0.5;

    const perm = try computeBlockPerm(gpa, h, null, k);
    defer gpa.free(perm);
    try std.testing.expectEqualSlices(usize, &.{ 1, 0 }, perm);
    try std.testing.expect(isNonTrivialPerm(perm));

    const hp = try gpa.alloc(f64, k * k);
    defer gpa.free(hp);
    permuteSymmetricBlocks(f64, h, hp, perm, k);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), hp[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), hp[128 * k + 128], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), hp[0 * k + 128], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), hp[128 * k + 0], 1e-12);

    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    const wp = try gpa.alloc(f32, k * n);
    defer gpa.free(wp);
    const wr = try gpa.alloc(f32, k * n);
    defer gpa.free(wr);
    for (w, 0..) |*v, idx| v.* = @floatFromInt(idx);
    permuteRowBlocks(f32, w, wp, perm, k, n);
    unpermuteRowBlocks(f32, wp, wr, perm, k, n);
    try std.testing.expectEqualSlices(f32, w, wr);
}

test "extractIntraTileWeights computes normalized diag(R_bb^T R_bb)" {
    const k: usize = 16;
    var r_mat: [k * k]f32 = @splat(0.0);
    for (0..k) |i| r_mat[i * k + i] = if (i < 8) 2.0 else 1.0;
    var w: [k]f32 = undefined;
    extractIntraTileWeights(f32, &r_mat, &w, k);
    try std.testing.expectApproxEqAbs(@as(f32, 1.6), w[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.4), w[15], 1e-5);
}
