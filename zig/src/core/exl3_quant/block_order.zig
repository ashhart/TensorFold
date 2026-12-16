//! Format-transparent 128-row Hadamard-block and 16-row tile-strip actorder + Cholesky intra-tile row weights.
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

/// Computes 16-row tile-strip permutation sorted by ascending strip Hessian trace (highest trace quantized first).
pub fn computeStripPerm(gpa: std.mem.Allocator, h_rot_f64: ?[]const f64, h_rot_f32: ?[]const f32, k: usize) ![]usize {
    if (k == 0 or k % tile_dim != 0) return error.InvalidShape;
    const kk = try std.math.mul(usize, k, k);
    if (h_rot_f64) |h64| if (h64.len != kk) return error.InvalidShape;
    if (h_rot_f32) |h32| if (h32.len != kk) return error.InvalidShape;
    const ns = k / tile_dim;
    const perm = try gpa.alloc(usize, ns);
    errdefer gpa.free(perm);
    const traces = try gpa.alloc(f64, ns);
    defer gpa.free(traces);

    for (0..ns) |s| {
        perm[s] = s;
        var sum: f64 = 0.0;
        const r0 = s * tile_dim;
        for (0..tile_dim) |dr| {
            const r = r0 + dr;
            const d: f64 = if (h_rot_f64) |h64| h64[r * k + r] else if (h_rot_f32) |h32| h32[r * k + r] else 1.0;
            if (std.math.isFinite(d) and d > 0.0) sum += d;
        }
        traces[s] = sum;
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

/// Permutes symmetric [k, k] matrix by 16x16 tile strips: dst[16*i.., 16*j..] = src[16*perm[i].., 16*perm[j]..].
pub fn permuteSymmetricStrips(comptime T: type, src: []const T, dst: []T, perm: []const usize, k: usize) void {
    const ns = perm.len;
    std.debug.assert(k == ns * tile_dim and src.len == k * k and dst.len == k * k);
    const Ctx = struct { src: []const T, dst: []T, perm: []const usize, k: usize, ns: usize };
    const nt = if (k >= 256) workerCount(ns) else 1;
    runParallel(nt, Ctx{ .src = src, .dst = dst, .perm = perm, .k = k, .ns = ns }, struct {
        fn run(c: Ctx, tid: usize, n_t: usize) void {
            var si: usize = tid;
            while (si < c.ns) : (si += n_t) {
                const sr0 = c.perm[si] * tile_dim;
                const dr0 = si * tile_dim;
                for (0..tile_dim) |dr| {
                    const s_row = c.src[(sr0 + dr) * c.k ..];
                    const d_row = c.dst[(dr0 + dr) * c.k ..];
                    for (0..c.ns) |sj| {
                        const sc0 = c.perm[sj] * tile_dim;
                        const dc0 = sj * tile_dim;
                        @memcpy(d_row[dc0 .. dc0 + tile_dim], s_row[sc0 .. sc0 + tile_dim]);
                    }
                }
            }
        }
    }.run);
}

/// Permutes 16-row strips of row-major [k, n]: dst[16*i..] = src[16*perm[i]..].
pub fn permuteRowStrips(comptime T: type, src: []const T, dst: []T, perm: []const usize, k: usize, n: usize) void {
    const ns = perm.len;
    std.debug.assert(k == ns * tile_dim and src.len == k * n and dst.len == k * n);
    const strip_elems = tile_dim * n;
    const Ctx = struct { src: []const T, dst: []T, perm: []const usize, ns: usize, se: usize };
    const nt = if (k * n >= 262144) workerCount(ns) else 1;
    runParallel(nt, Ctx{ .src = src, .dst = dst, .perm = perm, .ns = ns, .se = strip_elems }, struct {
        fn run(c: Ctx, tid: usize, n_t: usize) void {
            const s0 = (tid * c.ns) / n_t;
            const s1 = ((tid + 1) * c.ns) / n_t;
            for (s0..s1) |si| {
                const s_off = c.perm[si] * c.se;
                const d_off = si * c.se;
                @memcpy(c.dst[d_off .. d_off + c.se], c.src[s_off .. s_off + c.se]);
            }
        }
    }.run);
}

/// Unpermutes 16-row strips of row-major [k, n]: dst[16*perm[i]..] = src[16*i..].
pub fn unpermuteRowStrips(comptime T: type, src: []const T, dst: []T, perm: []const usize, k: usize, n: usize) void {
    const ns = perm.len;
    std.debug.assert(k == ns * tile_dim and src.len == k * n and dst.len == k * n);
    const strip_elems = tile_dim * n;
    const Ctx = struct { src: []const T, dst: []T, perm: []const usize, ns: usize, se: usize };
    const nt = if (k * n >= 262144) workerCount(ns) else 1;
    runParallel(nt, Ctx{ .src = src, .dst = dst, .perm = perm, .ns = ns, .se = strip_elems }, struct {
        fn run(c: Ctx, tid: usize, n_t: usize) void {
            const s0 = (tid * c.ns) / n_t;
            const s1 = ((tid + 1) * c.ns) / n_t;
            for (s0..s1) |si| {
                const s_off = si * c.se;
                const d_off = c.perm[si] * c.se;
                @memcpy(c.dst[d_off .. d_off + c.se], c.src[s_off .. s_off + c.se]);
            }
        }
    }.run);
}

/// Unpermutes 16-row strips of EXL3 trellis tiles back to original strip positions.
pub fn unpermuteTrellisStrips(src: []const i16, dst: []i16, perm: []const usize, tiles_n: usize, tile_words: usize) void {
    const ns = perm.len;
    const strip_words = tiles_n * tile_words;
    std.debug.assert(src.len == ns * strip_words and dst.len == ns * strip_words);
    const Ctx = struct { src: []const i16, dst: []i16, perm: []const usize, ns: usize, sw: usize };
    const nt = if (src.len >= 262144) workerCount(ns) else 1;
    runParallel(nt, Ctx{ .src = src, .dst = dst, .perm = perm, .ns = ns, .sw = strip_words }, struct {
        fn run(c: Ctx, tid: usize, n_t: usize) void {
            const s0 = (tid * c.ns) / n_t;
            const s1 = ((tid + 1) * c.ns) / n_t;
            for (s0..s1) |si| {
                const s_off = si * c.sw;
                const d_off = c.perm[si] * c.sw;
                @memcpy(c.dst[d_off .. d_off + c.sw], c.src[s_off .. s_off + c.sw]);
            }
        }
    }.run);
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

test "strip_actorder moves high-energy strip 0 to last slot and round-trips H, rows, and trellis" {
    const gpa = std.testing.allocator;
    const k: usize = 256; // 16 strips across 2 Hadamard blocks
    const n: usize = 128;
    const ns: usize = k / tile_dim;
    const h64 = try gpa.alloc(f64, k * k);
    defer gpa.free(h64);
    const h32 = try gpa.alloc(f32, k * k);
    defer gpa.free(h32);
    @memset(h64, 0.0);
    // Make strip 0 inside block 0 the highest energy (trace = 16 * 50), strip 9 second (16 * 10),
    // and remaining strips low (16 * 1.0 + 0.01 * s).
    for (0..ns) |s| {
        const val: f64 = if (s == 0) 50.0 else if (s == 9) 10.0 else 1.0 + 0.01 * @as(f64, @floatFromInt(s));
        for (0..tile_dim) |dr| {
            const r = s * tile_dim + dr;
            h64[r * k + r] = val;
        }
    }
    // Symmetric off-diagonal coupling between strip 0 and strip 9.
    h64[3 * k + (9 * tile_dim + 5)] = 2.25;
    h64[(9 * tile_dim + 5) * k + 3] = 2.25;
    for (h32, h64) |*d, s| d.* = @floatCast(s);

    const perm64 = try computeStripPerm(gpa, h64, null, k);
    defer gpa.free(perm64);
    const perm32 = try computeStripPerm(gpa, null, h32, k);
    defer gpa.free(perm32);
    try std.testing.expectEqualSlices(usize, perm64, perm32);
    try std.testing.expect(isNonTrivialPerm(perm64));
    // Highest-energy strip 0 inside block 0 must land at the very last strip (quantized first by backward LDLQ).
    try std.testing.expectEqual(@as(usize, 0), perm64[ns - 1]);
    try std.testing.expectEqual(@as(usize, 9), perm64[ns - 2]);

    const hp = try gpa.alloc(f32, k * k);
    defer gpa.free(hp);
    permuteSymmetricStrips(f32, h32, hp, perm32, k);
    const r_last = (ns - 1) * tile_dim + 3;
    const r_prev = (ns - 2) * tile_dim + 5;
    try std.testing.expectApproxEqAbs(@as(f32, 50.0), hp[r_last * k + r_last], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), hp[r_prev * k + r_prev], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.25), hp[r_last * k + r_prev], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.25), hp[r_prev * k + r_last], 1e-6);

    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    const wp = try gpa.alloc(f32, k * n);
    defer gpa.free(wp);
    const wr = try gpa.alloc(f32, k * n);
    defer gpa.free(wr);
    for (w, 0..) |*v, idx| v.* = @floatFromInt(idx);
    permuteRowStrips(f32, w, wp, perm32, k, n);
    // Strip (ns - 1) in wp must equal strip 0 in w.
    try std.testing.expectEqualSlices(f32, w[0 .. tile_dim * n], wp[(ns - 1) * tile_dim * n .. ns * tile_dim * n]);
    unpermuteRowStrips(f32, wp, wr, perm32, k, n);
    try std.testing.expectEqualSlices(f32, w, wr);

    // Trellis strip round-trip.
    const tiles_n: usize = n / tile_dim;
    const tile_words: usize = 32;
    const strip_words = tiles_n * tile_words;
    const trel_orig = try gpa.alloc(i16, ns * strip_words);
    defer gpa.free(trel_orig);
    const trel_perm = try gpa.alloc(i16, ns * strip_words);
    defer gpa.free(trel_perm);
    const trel_rec = try gpa.alloc(i16, ns * strip_words);
    defer gpa.free(trel_rec);
    for (trel_orig, 0..) |*v, idx| v.* = @intCast((idx * 17 + 3) % 30000);
    for (0..ns) |si| {
        @memcpy(trel_perm[si * strip_words ..][0..strip_words], trel_orig[perm32[si] * strip_words ..][0..strip_words]);
    }
    unpermuteTrellisStrips(trel_perm, trel_rec, perm32, tiles_n, tile_words);
    try std.testing.expectEqualSlices(i16, trel_orig, trel_rec);
}
