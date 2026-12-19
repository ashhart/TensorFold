//! Bit-exact scalar (`flashnext_qsa_tile.cuh`), BF16 `m16n8k16` MMA, and FP64 QSA indexer scoring references.
const std = @import("std");
const tp = @import("tile_plan.zig");

pub const Error = tp.Error;
pub const head_dim = tp.head_dim;

pub const MmaReduceOrder = enum {
    k16_fma,
    k16_pairwise,
};

/// Exact BF16 (`u16`) to IEEE-754 f32 widening (preserves signed zero, subnormals, Inf, and NaN).
pub fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Exact IEEE-754 round-to-nearest-even f32 to BF16 (`u16`), matching CUDA `__float2bfloat16_rn`.
pub fn f32ToBf16Rne(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const abs_bits = bits & 0x7FFF_FFFF;
    if (abs_bits > 0x7F80_0000) return @intCast((bits >> 16) | 0x0040);
    if (abs_bits == 0x7F80_0000) return @intCast(bits >> 16);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded = bits + 0x7FFF + lsb;
    return @intCast(rounded >> 16);
}

/// Returns true iff `bits` encodes a finite BF16 value (exponent != 0xFF).
pub fn isFiniteBf16(bits: u16) bool {
    return (bits & 0x7F80) != 0x7F80;
}

/// 5-bit reversal matching `qsa_tile::rev5` (`__brev(c) >> 27`) for `c in 0..31`.
pub fn rev5(c: usize) usize {
    return ((c & 1) << 4) | ((c & 2) << 2) | (c & 4) | ((c & 8) >> 2) | ((c & 16) >> 4);
}

/// Binary counter partial-sum stack matching `qsa_tile::Stack` in `flashnext_qsa_tile.cuh`.
pub const BinaryStack = struct {
    v: [5]f32 = @splat(0.0),

    pub fn push(self: *BinaryStack, c: usize, value: f32) void {
        var x = value;
        inline for (0..5) |k| {
            if (((c >> k) & 1) == 0) {
                self.v[k] = x;
                return;
            }
            x = self.v[k] + x;
        }
        self.v[0] = x;
    }
};

fn validateInputs(
    iq: []const u16,
    pooled: []const u16,
    sc: []f32,
    rows: usize,
    hi: usize,
    nb: usize,
    pos0: usize,
    ratio: usize,
    top: usize,
    pages: ?tp.PageTable,
) Error!usize {
    if (rows == 0 or nb == 0 or hi == 0 or hi > tp.max_heads) return error.InvalidShape;
    if (ratio == 0) return error.InvalidRatio;

    const iq_row_elems = std.math.mul(usize, hi, head_dim) catch return error.DimensionOverflow;
    const iq_need = std.math.mul(usize, rows, iq_row_elems) catch return error.DimensionOverflow;
    if (iq.len < iq_need) return error.BufferSizeMismatch;

    const sc_need = std.math.mul(usize, rows, nb) catch return error.DimensionOverflow;
    if (sc.len < sc_need) return error.BufferSizeMismatch;

    const cmax = try tp.completeBlocks(pos0, rows - 1, ratio);
    if (cmax > top and cmax > nb) return error.BufferSizeMismatch;
    if (pages) |pg| _ = try pg.blocksPerPage(ratio);

    // Fail closed on any non-finite query or referenced pooled key before ReLU can mask NaN to 0.
    for (iq[0..iq_need]) |bits| {
        if (!isFiniteBf16(bits)) return error.NonFiniteInput;
    }
    if (cmax > top) {
        for (0..cmax) |b| {
            const off = try tp.pooledRowOffset(b, ratio, pooled.len, pages);
            for (pooled[off .. off + head_dim]) |bits| {
                if (!isFiniteBf16(bits)) return error.NonFiniteInput;
            }
        }
    }
    return cmax;
}

/// Computes one 128-element BF16 dot using `qsa_tile::Stack` + `rev5` (identical to `fn_qsa_scores`).
pub fn dotScalarStack(q_row: *const [head_dim]u16, k_row: *const [head_dim]u16) Error!f32 {
    var st: BinaryStack = .{};
    for (0..32) |c| {
        const l = rev5(c);
        const base = 4 * l;
        var part: f32 = 0.0;
        inline for (0..4) |e| {
            const kv = bf16ToF32(k_row[base + e]);
            const qv = bf16ToF32(q_row[base + e]);
            part = @mulAdd(f32, kv, qv, part);
        }
        st.push(c, part);
    }
    if (!std.math.isFinite(st.v[0])) return error.NonFiniteOutput;
    return st.v[0];
}

/// Computes one 128-element BF16 dot using an explicit 32-lane butterfly `warp_sum` (`16, 8, 4, 2, 1`).
pub fn dotWarpSumButterfly(q_row: *const [head_dim]u16, k_row: *const [head_dim]u16) Error!f32 {
    var lanes: [32]f32 = undefined;
    for (0..32) |l| {
        const base = 4 * l;
        var part: f32 = 0.0;
        inline for (0..4) |e| {
            const kv = bf16ToF32(k_row[base + e]);
            const qv = bf16ToF32(q_row[base + e]);
            part = @mulAdd(f32, kv, qv, part);
        }
        lanes[l] = part;
    }
    inline for (.{ 16, 8, 4, 2, 1 }) |off| {
        var next: [32]f32 = undefined;
        for (0..32) |l| {
            next[l] = lanes[l] + lanes[l ^ off];
        }
        lanes = next;
    }
    if (!std.math.isFinite(lanes[0])) return error.NonFiniteOutput;
    return lanes[0];
}

/// Computes one 128-element BF16 dot via 8 `m16n8k16` (`K=16`) FP32 MMA steps.
pub fn dotTcMmaK16(
    q_row: *const [head_dim]u16,
    k_row: *const [head_dim]u16,
    order: MmaReduceOrder,
) Error!f32 {
    var acc: f32 = 0.0;
    for (0..tp.k_tiles) |kt| {
        const base = kt * tp.mma_k;
        switch (order) {
            .k16_fma => {
                inline for (0..tp.mma_k) |i| {
                    const qv = bf16ToF32(q_row[base + i]);
                    const kv = bf16ToF32(k_row[base + i]);
                    acc = @mulAdd(f32, qv, kv, acc);
                }
            },
            .k16_pairwise => {
                var prods: [tp.mma_k]f32 = undefined;
                inline for (0..tp.mma_k) |i| {
                    prods[i] = bf16ToF32(q_row[base + i]) * bf16ToF32(k_row[base + i]);
                }
                var s8: [8]f32 = undefined;
                inline for (0..8) |i| s8[i] = prods[2 * i] + prods[2 * i + 1];
                var s4: [4]f32 = undefined;
                inline for (0..4) |i| s4[i] = s8[2 * i] + s8[2 * i + 1];
                const s2_0 = s4[0] + s4[1];
                const s2_1 = s4[2] + s4[3];
                acc += (s2_0 + s2_1);
            },
        }
    }
    if (!std.math.isFinite(acc)) return error.NonFiniteOutput;
    return acc;
}

/// Bit-exact scalar QSA indexer reference matching `flashnext_qsa_tile.cuh` (`scores_body`).
pub fn scoreScalarBitExact(
    iq: []const u16,
    pooled: []const u16,
    sc: []f32,
    rows: usize,
    hi: usize,
    nb: usize,
    pos0: usize,
    ratio: usize,
    top: usize,
    pages: ?tp.PageTable,
) Error!void {
    const cmax = try validateInputs(iq, pooled, sc, rows, hi, nb, pos0, ratio, top, pages);
    if (cmax <= top) return;
    const scale: f32 = @sqrt(@as(f32, @floatFromInt(head_dim)));
    const row_stride = hi * head_dim;

    for (0..rows) |r| {
        const complete = try tp.completeBlocks(pos0, r, ratio);
        if (complete <= top) continue;
        const iq_r = iq[r * row_stride .. (r + 1) * row_stride];
        for (0..complete) |b| {
            const off = try tp.pooledRowOffset(b, ratio, pooled.len, pages);
            const k_ptr: *const [head_dim]u16 = @ptrCast(pooled[off .. off + head_dim].ptr);
            var total: f32 = 0.0;
            for (0..hi) |h| {
                const q_ptr: *const [head_dim]u16 = @ptrCast(iq_r[h * head_dim .. (h + 1) * head_dim].ptr);
                const dot = try dotScalarStack(q_ptr, k_ptr);
                total += @max(dot, 0.0);
                if (!std.math.isFinite(total)) return error.NonFiniteOutput;
            }
            const out_val = total / scale;
            if (!std.math.isFinite(out_val)) return error.NonFiniteOutput;
            sc[r * nb + b] = out_val;
        }
    }
}

/// Tiled BF16 `m16n8k16` MMA QSA indexer scoring reference honoring `TilePlan` grid and boundary masks.
pub fn scoreTcMmaReference(
    iq: []const u16,
    pooled: []const u16,
    sc: []f32,
    cfg: tp.Config,
    pages: ?tp.PageTable,
    order: MmaReduceOrder,
) Error!tp.TilePlan {
    const plan = try tp.planDispatch(cfg);
    const cmax = try validateInputs(iq, pooled, sc, cfg.rows, cfg.hi, cfg.nb, cfg.pos0, cfg.ratio, cfg.top, pages);
    if (plan.skip or cmax <= cfg.top) return plan;

    if (plan.dispatch == .scalar_default) {
        try scoreScalarBitExact(iq, pooled, sc, cfg.rows, cfg.hi, cfg.nb, cfg.pos0, cfg.ratio, cfg.top, pages);
        return plan;
    }

    const scale: f32 = @sqrt(@as(f32, @floatFromInt(head_dim)));
    const row_stride = cfg.hi * head_dim;

    for (0..plan.grid_m) |gm| {
        const r0 = gm * plan.bm;
        const r_end = r0 + @min(plan.bm, cfg.rows - r0);
        const tile_cmax = try tp.completeBlocks(cfg.pos0, r_end - 1, cfg.ratio);
        if (tile_cmax <= cfg.top) continue;

        for (0..plan.grid_n) |gn| {
            const b0 = gn * plan.bn;
            if (b0 >= tile_cmax) break;
            const b_end = b0 + @min(plan.bn, tile_cmax - b0);

            var mr = r0;
            while (mr < r_end) : (mr += tp.mma_m) {
                const mr_end = @min(mr + tp.mma_m, r_end);
                var bn_sub = b0;
                while (bn_sub < b_end) : (bn_sub += tp.mma_n) {
                    const bn_end = @min(bn_sub + tp.mma_n, b_end);
                    for (mr..mr_end) |r| {
                        const complete = try tp.completeBlocks(cfg.pos0, r, cfg.ratio);
                        if (complete <= cfg.top) continue;
                        const iq_r = iq[r * row_stride .. (r + 1) * row_stride];
                        for (bn_sub..bn_end) |b| {
                            if (b >= complete) break;
                            const off = try tp.pooledRowOffset(b, cfg.ratio, pooled.len, pages);
                            const k_ptr: *const [head_dim]u16 = @ptrCast(pooled[off .. off + head_dim].ptr);
                            var total: f32 = 0.0;
                            for (0..cfg.hi) |h| {
                                const q_ptr: *const [head_dim]u16 = @ptrCast(iq_r[h * head_dim .. (h + 1) * head_dim].ptr);
                                const dot = try dotTcMmaK16(q_ptr, k_ptr, order);
                                total += @max(dot, 0.0);
                                if (!std.math.isFinite(total)) return error.NonFiniteOutput;
                            }
                            const out_val = total / scale;
                            if (!std.math.isFinite(out_val)) return error.NonFiniteOutput;
                            sc[r * cfg.nb + b] = out_val;
                        }
                    }
                }
            }
        }
    }
    return plan;
}

/// Float64 ground-truth QSA indexer reference for bounding scalar vs TC MMA FP32 rounding error.
pub fn scoreF64Reference(
    iq: []const u16,
    pooled: []const u16,
    sc: []f32,
    rows: usize,
    hi: usize,
    nb: usize,
    pos0: usize,
    ratio: usize,
    top: usize,
    pages: ?tp.PageTable,
) Error!void {
    const cmax = try validateInputs(iq, pooled, sc, rows, hi, nb, pos0, ratio, top, pages);
    if (cmax <= top) return;
    const scale: f64 = @sqrt(@as(f64, @floatFromInt(head_dim)));
    const row_stride = hi * head_dim;

    for (0..rows) |r| {
        const complete = try tp.completeBlocks(pos0, r, ratio);
        if (complete <= top) continue;
        const iq_r = iq[r * row_stride .. (r + 1) * row_stride];
        for (0..complete) |b| {
            const off = try tp.pooledRowOffset(b, ratio, pooled.len, pages);
            const k_slice = pooled[off .. off + head_dim];
            var total: f64 = 0.0;
            for (0..hi) |h| {
                const q_slice = iq_r[h * head_dim .. (h + 1) * head_dim];
                var dot: f64 = 0.0;
                for (0..head_dim) |d| {
                    dot += @as(f64, bf16ToF32(q_slice[d])) * @as(f64, bf16ToF32(k_slice[d]));
                }
                if (dot > 0.0) total += dot;
            }
            const out_val: f32 = @floatCast(total / scale);
            if (!std.math.isFinite(out_val)) return error.NonFiniteOutput;
            sc[r * nb + b] = out_val;
        }
    }
}
