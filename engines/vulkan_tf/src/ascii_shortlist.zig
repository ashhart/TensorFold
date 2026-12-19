//! Bit-exact ASCII_32K shortlist pre-filter with strict Higham IEEE-754 FP32 Cauchy-Schwarz certification.

const std = @import("std");
const lbf11 = @import("lbf11_codec.zig");

pub const default_shortlist_cap: u32 = 32_768;
pub const default_tail_tile_rows: u32 = 256;

/// IEEE-754 binary32 unit roundoff `u = 2^-24` and smallest positive subnormal `eta = 2^-149`.
const f32_unit_roundoff: f64 = 0x1.0p-24;
const f32_subnormal_unit: f64 = 0x1.0p-149;
const f64_unit_roundoff: f64 = 0x1.0p-53;
const f32_safe_ceiling: f64 = @as(f64, std.math.floatMax(f32)) * 0.5;

pub const Error = error{
    InvalidVocab,
    InvalidDimension,
    InvalidTileRows,
    InvalidTokenId,
    WeightLengthMismatch,
    InputLengthMismatch,
};

/// Result of a bit-exact shortlist + Higham-certified argmax evaluation.
pub const ArgmaxResult = struct {
    token_id: u32,
    score: f32,
    shortlist_evaluated: u32,
    tail_tiles_certified_norm: u32,
    tail_tiles_certified_centroid: u32,
    tail_rows_certified: u32,
    tail_rows_exact: u32,
    fallback_full_scan: bool,
};

/// Converts a raw BF16 bit pattern to IEEE-754 FP32 preserving sign, subnormals, infinities, and NaN payloads.
pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Converts an IEEE-754 FP32 value to BF16 using round-to-nearest-even (preserving NaN payloads).
pub inline fn f32ToBf16Rne(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7F80_0000) == 0x7F80_0000 and (u & 0x007F_FFFF) != 0) return @intCast((u >> 16) | 0x0040);
    const lsb: u32 = (u >> 16) & 1;
    return @truncate((u +% (0x7FFF + lsb)) >> 16);
}

/// Strict IEEE-754 FP32 left-to-right dot product of a BF16 weight row against an FP32 hidden state.
pub fn exactDotBf16(row: []const u16, x: []const f32) f32 {
    @setFloatMode(.strict);
    var acc: f32 = 0.0;
    for (row, x) |w_bits, xv| acc += bf16ToF32(w_bits) * xv;
    return acc;
}

/// Returns the next larger finite IEEE-754 f64 value (or +inf on overflow / NaN passthrough).
pub inline fn nextUpF64(x: f64) f64 {
    @setFloatMode(.strict);
    if (std.math.isNan(x) or x == std.math.inf(f64)) return x;
    if (x == 0.0) return @bitCast(@as(u64, 1));
    const bits: u64 = @bitCast(x);
    return @bitCast(if (x > 0.0) bits + 1 else bits - 1);
}

/// Computes an upward-rounded Higham `gamma_D = (D * u) / (1 - D * u)` for binary32 (`null` if `D * u >= 0.5`).
pub fn highamGammaF32Upper(dim: usize) ?f64 {
    @setFloatMode(.strict);
    if (dim == 0) return 0.0;
    const du: f64 = @as(f64, @floatFromInt(dim)) * f32_unit_roundoff;
    if (!(du < 0.5)) return null;
    return nextUpF64(nextUpF64(du / (1.0 - du)));
}

fn normUpperSlice(comptime is_bf16: bool, slice: if (is_bf16) []const u16 else []const f32) ?f64 {
    @setFloatMode(.strict);
    if (slice.len == 0) return 0.0;
    var max_abs: f64 = 0.0;
    for (slice) |elem| {
        const v: f32 = if (is_bf16) bf16ToF32(elem) else elem;
        if (!std.math.isFinite(v)) return null;
        const a: f64 = @abs(@as(f64, v));
        if (a > max_abs) max_abs = a;
    }
    if (max_abs == 0.0) return 0.0;

    var sum_sq: f64 = 0.0;
    for (slice) |elem| {
        const v: f32 = if (is_bf16) bf16ToF32(elem) else elem;
        const s: f64 = @as(f64, v) / max_abs;
        sum_sq += s * s;
    }
    if (!std.math.isFinite(sum_sq)) return null;
    const raw: f64 = max_abs * @sqrt(sum_sq);
    if (!std.math.isFinite(raw)) return null;

    const k: f64 = @as(f64, @floatFromInt(slice.len + 4)) * f64_unit_roundoff;
    if (!(k < 0.5)) return null;
    const hi: f64 = nextUpF64(nextUpF64(raw * (1.0 + k / (1.0 - k))));
    return if (std.math.isFinite(hi)) hi else null;
}

/// Computes an upward-rounded L2 norm upper bound for an FP32 vector (`null` if non-finite or overflow).
pub fn normUpperF32(x: []const f32) ?f64 {
    return normUpperSlice(false, x);
}

/// Computes an upward-rounded L2 norm upper bound for a BF16 row (`null` if non-finite or overflow).
pub fn normUpperBf16(row: []const u16) ?f64 {
    return normUpperSlice(true, row);
}

/// Computes an upward-rounded L2 residual norm `||row_bf16 - centroid||_2` in strict f64 (`null` if non-finite).
pub fn residualNormUpperBf16(row: []const u16, centroid: []const f64) ?f64 {
    @setFloatMode(.strict);
    if (row.len != centroid.len) return null;
    if (row.len == 0) return 0.0;
    var max_abs: f64 = 0.0;
    for (row, centroid) |w_bits, c| {
        const v: f32 = bf16ToF32(w_bits);
        if (!std.math.isFinite(v) or !std.math.isFinite(c)) return null;
        const d: f64 = @abs(@as(f64, v) - c);
        if (d > max_abs) max_abs = d;
    }
    if (max_abs == 0.0) return 0.0;

    var sum_sq: f64 = 0.0;
    for (row, centroid) |w_bits, c| {
        const s: f64 = (@as(f64, bf16ToF32(w_bits)) - c) / max_abs;
        sum_sq += s * s;
    }
    if (!std.math.isFinite(sum_sq)) return null;
    const raw: f64 = max_abs * @sqrt(sum_sq);
    if (!std.math.isFinite(raw)) return null;

    const k: f64 = @as(f64, @floatFromInt(row.len + 6)) * f64_unit_roundoff;
    if (!(k < 0.5)) return null;
    const hi: f64 = nextUpF64(nextUpF64(raw * (1.0 + k / (1.0 - k))));
    return if (std.math.isFinite(hi)) hi else null;
}

/// Computes an upward-rounded strict f64 upper bound on exact real `centroid . x` (`null` if non-finite).
pub fn dotUpperF64(centroid: []const f64, x: []const f32) ?f64 {
    @setFloatMode(.strict);
    if (centroid.len != x.len) return null;
    var acc: f64 = 0.0;
    var abs_acc: f64 = 0.0;
    for (centroid, x) |c, xv| {
        if (!std.math.isFinite(c) or !std.math.isFinite(xv)) return null;
        const prod: f64 = c * @as(f64, xv);
        acc += prod;
        abs_acc += @abs(prod);
    }
    if (!std.math.isFinite(acc) or !std.math.isFinite(abs_acc)) return null;
    const k: f64 = @as(f64, @floatFromInt(centroid.len + 2)) * f64_unit_roundoff;
    if (!(k < 0.5)) return null;
    const hi: f64 = nextUpF64(acc + nextUpF64((k / (1.0 - k)) * abs_acc));
    return if (std.math.isFinite(hi)) hi else null;
}

/// Computes an upward-rounded Higham FP32 upper bound `(1 + gamma_D) * norm_w * norm_x + subnormal_slack`.
pub fn highamNormUpperBound(norm_w_hi: f64, norm_x_hi: f64, gamma_hi: f64, dim: usize) ?f64 {
    @setFloatMode(.strict);
    if (!std.math.isFinite(norm_w_hi) or !std.math.isFinite(norm_x_hi) or !std.math.isFinite(gamma_hi)) return null;
    const prod: f64 = nextUpF64(norm_w_hi * norm_x_hi);
    const slack: f64 = nextUpF64(2.0 * @as(f64, @floatFromInt(dim)) * f32_subnormal_unit);
    const ub: f64 = nextUpF64(nextUpF64(prod * nextUpF64(1.0 + gamma_hi)) + slack);
    return if (std.math.isFinite(ub) and ub < f32_safe_ceiling) ub else null;
}

/// Computes a Higham FP32 upper bound using a tile centroid dot product plus residual and rounding terms.
pub fn highamCentroidUpperBound(
    centroid_dot_hi: f64,
    radius_hi: f64,
    norm_w_hi: f64,
    norm_x_hi: f64,
    gamma_hi: f64,
    dim: usize,
) ?f64 {
    @setFloatMode(.strict);
    if (!std.math.isFinite(centroid_dot_hi) or !std.math.isFinite(radius_hi) or
        !std.math.isFinite(norm_w_hi) or !std.math.isFinite(norm_x_hi) or !std.math.isFinite(gamma_hi)) return null;
    // Guard raw magnitude below FP32 overflow so Higham's non-overflow premise holds.
    const wx_hi: f64 = nextUpF64(norm_w_hi * norm_x_hi);
    const mag_guard: f64 = nextUpF64(wx_hi * nextUpF64(1.0 + gamma_hi));
    if (!std.math.isFinite(mag_guard) or mag_guard >= f32_safe_ceiling) return null;

    const rad_term: f64 = nextUpF64(radius_hi * norm_x_hi);
    const rnd_term: f64 = nextUpF64(gamma_hi * wx_hi);
    const slack: f64 = nextUpF64(2.0 * @as(f64, @floatFromInt(dim)) * f32_subnormal_unit);
    const ub: f64 = nextUpF64(nextUpF64(nextUpF64(centroid_dot_hi + rad_term) + rnd_term) + slack);
    return if (std.math.isFinite(ub) and ub < f32_safe_ceiling) ub else null;
}

/// Returns true iff `bytes` is a non-empty printable ASCII or whitespace token (`\t`, `\n`, `\r`, `0x20..0x7E`).
pub fn isAsciiToken(bytes: []const u8) bool {
    if (bytes.len == 0) return false;
    for (bytes) |b| {
        if ((b < 0x20 or b > 0x7E) and b != '\t' and b != '\n' and b != '\r') return false;
    }
    return true;
}

/// Deterministic `ASCII_32K` + pinned/special vocabulary partition with O(1) bitset membership.
pub const Shortlist = struct {
    gpa: std.mem.Allocator,
    vocab_size: u32,
    shortlist_ids: []u32,
    tail_ids: []u32,
    membership_bits: []u64,

    /// Builds a deterministic shortlist of at most `cap` tokens: pinned/special IDs first, then ASCII tokens.
    pub fn build(
        gpa: std.mem.Allocator,
        token_pieces: []const []const u8,
        pinned_ids: []const u32,
        cap: u32,
    ) (Error || std.mem.Allocator.Error)!Shortlist {
        if (token_pieces.len == 0 or token_pieces.len > std.math.maxInt(u32)) return error.InvalidVocab;
        const vocab_size: u32 = @intCast(token_pieces.len);
        const membership = try gpa.alloc(u64, (@as(usize, vocab_size) + 63) / 64);
        errdefer gpa.free(membership);
        @memset(membership, 0);

        const effective_cap: usize = @min(@as(usize, cap), token_pieces.len);
        var chosen: std.ArrayList(u32) = .empty;
        defer chosen.deinit(gpa);

        for (pinned_ids) |id| if (id >= vocab_size) return error.InvalidTokenId;
        const sorted_pinned = try gpa.dupe(u32, pinned_ids);
        defer gpa.free(sorted_pinned);
        std.mem.sort(u32, sorted_pinned, {}, std.sort.asc(u32));

        for (sorted_pinned) |id| {
            if (chosen.items.len >= effective_cap) break;
            if (!bitGet(membership, id)) {
                bitSet(membership, id);
                try chosen.append(gpa, id);
            }
        }
        for (token_pieces, 0..) |piece, idx| {
            if (chosen.items.len >= effective_cap) break;
            const id: u32 = @intCast(idx);
            if (!bitGet(membership, id) and isAsciiToken(piece)) {
                bitSet(membership, id);
                try chosen.append(gpa, id);
            }
        }

        std.mem.sort(u32, chosen.items, {}, std.sort.asc(u32));
        const shortlist_ids = try chosen.toOwnedSlice(gpa);
        errdefer gpa.free(shortlist_ids);

        const tail_ids = try gpa.alloc(u32, token_pieces.len - shortlist_ids.len);
        errdefer gpa.free(tail_ids);
        var t_cursor: usize = 0;
        var v: u32 = 0;
        while (v < vocab_size) : (v += 1) {
            if (!bitGet(membership, v)) {
                tail_ids[t_cursor] = v;
                t_cursor += 1;
            }
        }
        return .{
            .gpa = gpa,
            .vocab_size = vocab_size,
            .shortlist_ids = shortlist_ids,
            .tail_ids = tail_ids,
            .membership_bits = membership,
        };
    }

    pub fn deinit(self: *Shortlist) void {
        self.gpa.free(self.shortlist_ids);
        self.gpa.free(self.tail_ids);
        self.gpa.free(self.membership_bits);
    }

    pub fn contains(self: *const Shortlist, token_id: u32) bool {
        return token_id < self.vocab_size and bitGet(self.membership_bits, token_id);
    }
};

/// Higham FP32-certified index over the non-shortlist tail rows of a BF16 LM head.
pub const CertifiedHead = struct {
    gpa: std.mem.Allocator,
    vocab_size: u32,
    dim: usize,
    tile_rows: u32,
    shortlist: *const Shortlist,
    tail_row_norms_hi: []f64,
    tile_max_norms_hi: []f64,
    tile_radii_hi: []f64,
    tile_centroids: []f64,
    all_tail_finite: bool,

    /// Precomputes strict upward-rounded per-row norms and per-tile centroids/radii for the tail rows.
    pub fn init(
        gpa: std.mem.Allocator,
        shortlist: *const Shortlist,
        weights_bf16: []const u16,
        dim: usize,
        tile_rows: u32,
    ) (Error || std.mem.Allocator.Error)!CertifiedHead {
        if (dim == 0) return error.InvalidDimension;
        if (tile_rows == 0) return error.InvalidTileRows;
        const expected = std.math.mul(usize, shortlist.vocab_size, dim) catch return error.WeightLengthMismatch;
        if (weights_bf16.len != expected) return error.WeightLengthMismatch;

        const tail_len = shortlist.tail_ids.len;
        const tile_count: usize = if (tail_len == 0) 0 else (tail_len - 1) / tile_rows + 1;
        const row_norms = try gpa.alloc(f64, tail_len);
        errdefer gpa.free(row_norms);
        const tile_max = try gpa.alloc(f64, tile_count);
        errdefer gpa.free(tile_max);
        const tile_rad = try gpa.alloc(f64, tile_count);
        errdefer gpa.free(tile_rad);
        const centroids = try gpa.alloc(f64, tile_count * dim);
        errdefer gpa.free(centroids);

        var all_finite = true;
        for (0..tile_count) |ti| {
            const r0 = ti * tile_rows;
            const r1 = @min(r0 + tile_rows, tail_len);
            const c_slice = centroids[ti * dim .. (ti + 1) * dim];
            @memset(c_slice, 0.0);

            var tmax: f64 = 0.0;
            var tile_ok = true;
            for (r0..r1) |idx| {
                const row = weights_bf16[@as(usize, shortlist.tail_ids[idx]) * dim ..][0..dim];
                if (normUpperBf16(row)) |rn| {
                    row_norms[idx] = rn;
                    if (rn > tmax) tmax = rn;
                    for (row, c_slice) |w_bits, *acc| acc.* += @as(f64, bf16ToF32(w_bits));
                } else {
                    row_norms[idx] = std.math.inf(f64);
                    tmax = std.math.inf(f64);
                    tile_ok = false;
                    all_finite = false;
                }
            }
            tile_max[ti] = tmax;
            if (!tile_ok) {
                tile_rad[ti] = std.math.inf(f64);
                @memset(c_slice, 0.0);
                continue;
            }
            const count_f: f64 = @floatFromInt(r1 - r0);
            for (c_slice) |*acc| acc.* /= count_f;

            var max_rad: f64 = 0.0;
            for (r0..r1) |idx| {
                const row = weights_bf16[@as(usize, shortlist.tail_ids[idx]) * dim ..][0..dim];
                if (residualNormUpperBf16(row, c_slice)) |rad| {
                    if (rad > max_rad) max_rad = rad;
                } else {
                    max_rad = std.math.inf(f64);
                    all_finite = false;
                }
            }
            tile_rad[ti] = max_rad;
        }
        return .{
            .gpa = gpa,
            .vocab_size = shortlist.vocab_size,
            .dim = dim,
            .tile_rows = tile_rows,
            .shortlist = shortlist,
            .tail_row_norms_hi = row_norms,
            .tile_max_norms_hi = tile_max,
            .tile_radii_hi = tile_rad,
            .tile_centroids = centroids,
            .all_tail_finite = all_finite,
        };
    }

    pub fn deinit(self: *CertifiedHead) void {
        self.gpa.free(self.tail_row_norms_hi);
        self.gpa.free(self.tile_max_norms_hi);
        self.gpa.free(self.tile_radii_hi);
        self.gpa.free(self.tile_centroids);
    }

    /// Computes exact FP32 argmax over all BF16 rows, pruning only Higham-certified impossible tail tiles/rows.
    pub fn argmaxBf16(self: *const CertifiedHead, weights_bf16: []const u16, x: []const f32) Error!ArgmaxResult {
        if (x.len != self.dim) return error.InputLengthMismatch;
        const expected = std.math.mul(usize, self.vocab_size, self.dim) catch return error.WeightLengthMismatch;
        if (weights_bf16.len != expected) return error.WeightLengthMismatch;
        var src = RowSource{ .slice = weights_bf16 };
        return self.argmaxCore(&src, x) catch unreachable;
    }

    /// Evaluates bit-exact argmax from an LBF11 container, decoding only uncertified tiles via O(1) lookup.
    pub fn argmaxLbf11(
        self: *const CertifiedHead,
        gpa: std.mem.Allocator,
        lbf11_blob: []const u8,
        x: []const f32,
    ) (Error || lbf11.Error || std.mem.Allocator.Error)!ArgmaxResult {
        if (x.len != self.dim) return error.InputLengthMismatch;
        const hdr = try lbf11.verifyIntegrity(lbf11_blob);
        const expected = std.math.mul(u64, self.vocab_size, self.dim) catch return error.WeightLengthMismatch;
        if (hdr.total_elems != expected) return error.WeightLengthMismatch;
        const tile_buf = try gpa.alloc(u16, hdr.tile_elems);
        defer gpa.free(tile_buf);
        const row_buf = try gpa.alloc(u16, self.dim);
        defer gpa.free(row_buf);
        var src = RowSource{ .lbf11 = .{ .blob = lbf11_blob, .hdr = hdr, .tile_buf = tile_buf, .row_buf = row_buf, .cached_tile = null } };
        return try self.argmaxCore(&src, x);
    }

    fn argmaxCore(self: *const CertifiedHead, src: *RowSource, x: []const f32) lbf11.Error!ArgmaxResult {
        @setFloatMode(.strict);
        const gamma_hi = highamGammaF32Upper(self.dim);
        const x_norm_hi = normUpperF32(x);
        if (gamma_hi == null or x_norm_hi == null or !self.all_tail_finite) return self.fullScanSource(src, x);

        var best_id: u32 = 0;
        var best_score: f32 = -std.math.inf(f32);
        var has_best = false;
        for (self.shortlist.shortlist_ids) |tok| {
            const score = exactDotBf16(try src.row(tok, self.dim), x);
            if (!std.math.isFinite(score)) return self.fullScanSource(src, x);
            updateBest(&best_id, &best_score, &has_best, tok, score);
        }

        var res: ArgmaxResult = .{
            .token_id = best_id,
            .score = best_score,
            .shortlist_evaluated = @intCast(self.shortlist.shortlist_ids.len),
            .tail_tiles_certified_norm = 0,
            .tail_tiles_certified_centroid = 0,
            .tail_rows_certified = 0,
            .tail_rows_exact = 0,
            .fallback_full_scan = false,
        };
        const g = gamma_hi.?;
        const xn = x_norm_hi.?;
        const tail_len = self.shortlist.tail_ids.len;

        for (0..self.tile_max_norms_hi.len) |ti| {
            const r0 = ti * self.tile_rows;
            const r1 = @min(r0 + self.tile_rows, tail_len);
            if (has_best) {
                const tau: f64 = @as(f64, best_score);
                if (highamNormUpperBound(self.tile_max_norms_hi[ti], xn, g, self.dim)) |ub_norm| {
                    if (ub_norm < tau) {
                        res.tail_tiles_certified_norm += 1;
                        res.tail_rows_certified += @intCast(r1 - r0);
                        continue;
                    }
                }
                const c_slice = self.tile_centroids[ti * self.dim .. (ti + 1) * self.dim];
                if (dotUpperF64(c_slice, x)) |c_dot_hi| {
                    if (highamCentroidUpperBound(c_dot_hi, self.tile_radii_hi[ti], self.tile_max_norms_hi[ti], xn, g, self.dim)) |ub_c| {
                        if (ub_c < tau) {
                            res.tail_tiles_certified_centroid += 1;
                            res.tail_rows_certified += @intCast(r1 - r0);
                            continue;
                        }
                    }
                }
            }
            for (r0..r1) |idx| {
                const tok = self.shortlist.tail_ids[idx];
                if (has_best) {
                    const tau: f64 = @as(f64, best_score);
                    if (highamNormUpperBound(self.tail_row_norms_hi[idx], xn, g, self.dim)) |ub_row| {
                        if (ub_row < tau) {
                            res.tail_rows_certified += 1;
                            continue;
                        }
                    }
                }
                const score = exactDotBf16(try src.row(tok, self.dim), x);
                if (!std.math.isFinite(score)) return self.fullScanSource(src, x);
                updateBest(&best_id, &best_score, &has_best, tok, score);
                res.tail_rows_exact += 1;
            }
        }
        res.token_id = best_id;
        res.score = best_score;
        return res;
    }

    fn fullScanSource(self: *const CertifiedHead, src: *RowSource, x: []const f32) lbf11.Error!ArgmaxResult {
        @setFloatMode(.strict);
        var best_id: u32 = 0;
        var best_score: f32 = -std.math.inf(f32);
        var has_best = false;
        var v: u32 = 0;
        while (v < self.vocab_size) : (v += 1) {
            updateBest(&best_id, &best_score, &has_best, v, exactDotBf16(try src.row(v, self.dim), x));
        }
        return .{
            .token_id = best_id,
            .score = best_score,
            .shortlist_evaluated = @intCast(self.shortlist.shortlist_ids.len),
            .tail_tiles_certified_norm = 0,
            .tail_tiles_certified_centroid = 0,
            .tail_rows_certified = 0,
            .tail_rows_exact = @intCast(self.shortlist.tail_ids.len),
            .fallback_full_scan = true,
        };
    }
};

const RowSource = union(enum) {
    slice: []const u16,
    lbf11: struct { blob: []const u8, hdr: lbf11.Header, tile_buf: []u16, row_buf: []u16, cached_tile: ?u32 },

    fn row(self: *RowSource, row_idx: u32, dim: usize) lbf11.Error![]const u16 {
        switch (self.*) {
            .slice => |w| return w[@as(usize, row_idx) * dim ..][0..dim],
            .lbf11 => |*s| {
                try readLbf11Row(s.blob, s.hdr, row_idx, dim, s.tile_buf, &s.cached_tile, s.row_buf);
                return s.row_buf;
            },
        }
    }
};

/// Reference exact full-vocab FP32 argmax with deterministic lowest-token-ID tie breaking.
pub fn referenceArgmaxBf16(weights_bf16: []const u16, vocab_size: u32, dim: usize, x: []const f32) struct { token_id: u32, score: f32 } {
    @setFloatMode(.strict);
    var best_id: u32 = 0;
    var best_score: f32 = -std.math.inf(f32);
    var has_best = false;
    var v: u32 = 0;
    while (v < vocab_size) : (v += 1) {
        updateBest(&best_id, &best_score, &has_best, v, exactDotBf16(weights_bf16[@as(usize, v) * dim ..][0..dim], x));
    }
    return .{ .token_id = best_id, .score = best_score };
}

inline fn updateBest(best_id: *u32, best_score: *f32, has_best: *bool, tok: u32, score: f32) void {
    @setFloatMode(.strict);
    if (!has_best.*) {
        best_id.* = tok;
        best_score.* = score;
        has_best.* = true;
        return;
    }
    if (std.math.isNan(score)) return;
    if (std.math.isNan(best_score.*) or score > best_score.* or (score == best_score.* and tok < best_id.*)) {
        best_id.* = tok;
        best_score.* = score;
    }
}

inline fn bitGet(bits: []const u64, id: u32) bool {
    return (bits[id >> 6] & (@as(u64, 1) << @intCast(id & 63))) != 0;
}

inline fn bitSet(bits: []u64, id: u32) void {
    bits[id >> 6] |= (@as(u64, 1) << @intCast(id & 63));
}

fn readLbf11Row(blob: []const u8, hdr: lbf11.Header, row_idx: u32, dim: usize, tile_buf: []u16, cached_tile: *?u32, out_row: []u16) lbf11.Error!void {
    const te: u64 = hdr.tile_elems;
    var elem_off: u64 = @as(u64, row_idx) * @as(u64, dim);
    var dst_off: usize = 0;
    while (dst_off < dim) {
        const ti: u32 = @intCast(elem_off / te);
        const in_tile: usize = @intCast(elem_off % te);
        const tlen = try hdr.tileLen(ti);
        if (cached_tile.* == null or cached_tile.*.? != ti) {
            try lbf11.decodeTileWithHeader(blob, hdr, ti, tile_buf[0..tlen]);
            cached_tile.* = ti;
        }
        const take: usize = @min(tlen - in_tile, dim - dst_off);
        @memcpy(out_row[dst_off .. dst_off + take], tile_buf[in_tile .. in_tile + take]);
        dst_off += take;
        elem_off += take;
    }
}
