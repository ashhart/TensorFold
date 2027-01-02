//! Float64 references and CPU FITQ 2.0 stream decode/repack helpers for NemoChonk Metal contracts.
const std = @import("std");
const tf = @import("tensorfold");
const contract = @import("contract");
const ref = @import("metal_nemochonk_exl3_ref.zig");

const c = contract.spec;
const g = contract.gates;
const codes2 = tf.fitq.codes2;

pub const Fq2ExpertHost = struct {
    active_i: u32,
    padded_i: u32,
    w1_f16: []f16, // [padded_i, L]
    w2_f16: []f16, // [L, padded_i]
    w1_svh: []f32, // [padded_i]
    w2_suh: []f16, // [padded_i]
    w2_svh: []f32, // [L]
};

fn sumSlice(vals: []const f64, acc: ?c.Accum, order: g.Order) f64 {
    if (acc) |a| return contract.rows.sumIn(a, order, vals);
    var s: f64 = 0.0;
    for (vals) |v| s += v;
    return s;
}

fn hadamard128(in_vals: []const f64, out_vals: []f64, acc: ?c.Accum, order: g.Order) void {
    var terms: [128]f64 = undefined;
    for (0..128) |i| {
        for (0..128) |j| {
            const sgn: f64 = if ((@popCount(i & j) & 1) == 1) -1.0 else 1.0;
            terms[j] = sgn * in_vals[j];
        }
        out_vals[i] = sumSlice(&terms, acc, order) * ref.inv_sqrt128;
    }
}

fn l1Sum(vals: []const f64) f64 {
    var s: f64 = 0.0;
    for (vals) |v| s += @abs(v);
    return s;
}

fn clampedRelu2(x: f64, clamp_scale: f64) f64 {
    if (std.math.isNan(x)) return x;
    if (!(x > 0.0)) return 0.0;
    const v = ref.bfRound(clamp_scale * std.math.tanh(x / clamp_scale));
    return v * v;
}

/// Pair-repack [K/16, N/16, words*4] -> [N/32, K/16, words*8] with FITQ 2.0 word pairing.
pub fn pairRepackFq2(a: std.mem.Allocator, raw: []const u8, K: usize, N: usize, words: usize, ring: usize) ![]u8 {
    const tile_b = words * 4;
    const out = try ref.pairRepack(a, raw, K, N, tile_b);
    var tmp: [256]u8 = undefined;
    const r_half = ring / 2;
    const f_half = (words - ring) / 2;
    var off: usize = 0;
    while (off < out.len) : (off += tile_b) {
        @memcpy(tmp[0..tile_b], out[off..][0..tile_b]);
        const dst = out[off..][0..tile_b];
        for (0..r_half) |i| {
            @memcpy(dst[(2 * i) * 4 ..][0..4], tmp[i * 4 ..][0..4]);
            @memcpy(dst[(2 * i + 1) * 4 ..][0..4], tmp[(r_half + i) * 4 ..][0..4]);
        }
        for (0..f_half) |i| {
            @memcpy(dst[(ring + 2 * i) * 4 ..][0..4], tmp[(ring + i) * 4 ..][0..4]);
            @memcpy(dst[(ring + 2 * i + 1) * 4 ..][0..4], tmp[(ring + f_half + i) * 4 ..][0..4]);
        }
    }
    return out;
}

/// Decode raw input-major FITQ 2.0 streams [K/16, N/16, W*4] to centred [N, K] FP16 (q - centre).
pub fn unpackFq2TransposedF16(a: std.mem.Allocator, code: codes2.Code, raw: []const u8, N: usize, K: usize) ![]f16 {
    const spec = code.spec();
    const tile_b: usize = @as(usize, spec.W) * 4;
    const centre: f16 = @floatCast(spec.centre32());
    const n_tiles = N / 16;
    const k_tiles = K / 16;
    const wt = try a.alloc(f16, N * K);
    var q: [256]u8 = undefined;
    for (0..k_tiles) |kt| {
        for (0..n_tiles) |nt| {
            const off = (kt * n_tiles + nt) * tile_b;
            codes2.decodeTile(code, raw[off..][0..tile_b], &q);
            for (0..16) |r| {
                const ni = nt * 16 + r;
                const dst = wt[ni * K + kt * 16 ..][0..16];
                for (0..16) |ci| {
                    dst[ci] = @as(f16, @floatFromInt(q[r * 16 + ci])) - centre;
                }
            }
        }
    }
    return wt;
}

pub fn evalFq2RotOut(
    rows: usize,
    N: usize,
    splits: usize,
    sums: []const f32,
    srow: []const f32,
    svh: []const f16,
    acc: ?c.Accum,
    order: g.Order,
    want: []f64,
    mag: ?[]f64,
) void {
    const stride = rows * N;
    var h_in: [128]f64 = undefined;
    var h_out: [128]f64 = undefined;
    var sp_buf: [4]f64 = undefined;
    for (0..rows) |r| for (0..N / 128) |blk| {
        const bi = blk * 128;
        for (0..128) |j| {
            const col = bi + j;
            const off = r * N + col;
            const s = if (splits == 4) blk_s: {
                for (0..4) |sp| sp_buf[sp] = sums[sp * stride + off];
                break :blk_s sumSlice(&sp_buf, acc, order);
            } else @as(f64, sums[off]);
            h_in[j] = s * @as(f64, srow[col]);
        }
        hadamard128(&h_in, &h_out, acc, order);
        const m_h = l1Sum(&h_in) * ref.inv_sqrt128;
        for (0..128) |j| {
            const sv = @as(f64, svh[bi + j]);
            want[r * N + bi + j] = h_out[j] * sv;
            if (mag) |mp| mp[r * N + bi + j] = @max(m_h * @abs(sv), 1.0);
        }
    };
}

pub fn evalFq2Relu2Rot(
    rows: usize,
    N: usize,
    splits: usize,
    clamp_scale: f32,
    sums: []const f32,
    srow: []const f32,
    svh_w1: []const f16,
    suh_w2: []const f16,
    acc: ?c.Accum,
    order: g.Order,
    want: []f64,
    mag: ?[]f64,
) void {
    const stride = rows * N;
    var h_in: [128]f64 = undefined;
    var h_mid: [128]f64 = undefined;
    var h_out: [128]f64 = undefined;
    var sp_buf: [4]f64 = undefined;
    for (0..rows) |r| for (0..N / 128) |blk| {
        const bi = blk * 128;
        for (0..128) |j| {
            const col = bi + j;
            const off = r * N + col;
            const s = if (splits == 4) blk_s: {
                for (0..4) |sp| sp_buf[sp] = sums[sp * stride + off];
                break :blk_s sumSlice(&sp_buf, acc, order);
            } else @as(f64, sums[off]);
            h_in[j] = s * @as(f64, srow[col]);
        }
        hadamard128(&h_in, &h_mid, acc, order);
        for (0..128) |j| {
            const xv = ref.bfRound(h_mid[j] * @as(f64, svh_w1[bi + j]));
            const act = ref.bfRound(clampedRelu2(xv, @as(f64, clamp_scale)));
            h_in[j] = act * @as(f64, suh_w2[bi + j]);
        }
        hadamard128(&h_in, &h_out, acc, order);
        const m_blk = @max(l1Sum(&h_in) * ref.inv_sqrt128, 1.0);
        for (0..128) |j| {
            want[r * N + bi + j] = h_out[j];
            if (mag) |mp| mp[r * N + bi + j] = m_blk;
        }
    };
}

pub fn evalFq2Dense(
    a: std.mem.Allocator,
    rows: usize,
    N: usize,
    K: usize,
    x_bf16: []const u16,
    suh: []const f16,
    srow: []const f32,
    svh: []const f16,
    w_f16: []const f16,
    acc: ?c.Accum,
    order: g.Order,
    want: []f64,
    mag: ?[]f64,
) !void {
    const x_rot = try a.alloc(f64, rows * K);
    defer a.free(x_rot);
    ref.evalRotIn(rows, K, x_bf16, suh, acc, order, x_rot, null);
    for (x_rot) |*v| v.* = ref.f16Round(v.*);
    const terms = try a.alloc(f64, K);
    defer a.free(terms);
    const raw = try a.alloc(f64, N);
    defer a.free(raw);
    const raw_m = try a.alloc(f64, N);
    defer a.free(raw_m);
    var h_out: [128]f64 = undefined;
    for (0..rows) |r| {
        for (0..N) |ni| {
            var m: f64 = 0.0;
            for (0..K) |ki| {
                const prod = x_rot[r * K + ki] * @as(f64, w_f16[ni * K + ki]);
                terms[ki] = prod;
                m += @abs(prod);
            }
            const sr = @as(f64, srow[ni]);
            raw[ni] = sumSlice(terms, acc, order) * sr;
            raw_m[ni] = m * @abs(sr);
        }
        for (0..N / 128) |blk| {
            const bi = blk * 128;
            hadamard128(raw[bi .. bi + 128], &h_out, acc, order);
            var m_blk: f64 = 0.0;
            for (raw_m[bi .. bi + 128]) |rm| m_blk += rm;
            m_blk *= ref.inv_sqrt128;
            for (0..128) |j| {
                const sv = @as(f64, svh[bi + j]);
                want[r * N + bi + j] = h_out[j] * sv;
                if (mag) |mp| mp[r * N + bi + j] = @max(m_blk * @abs(sv), 1.0);
            }
        }
    }
}

pub fn evalFq2PrunedMoe(
    a: std.mem.Allocator,
    rows: usize,
    L: usize,
    topk: usize,
    clamp_scale: f32,
    x_bf16: []const u16,
    w1_suh: []const f16,
    tids: []const u32,
    tw: []const f32,
    norm_w: []const u16,
    experts: []const Fq2ExpertHost,
    acc: ?c.Accum,
    order: g.Order,
    want: []f64,
    mag: ?[]f64,
) !void {
    const x_rot = try a.alloc(f64, rows * L);
    defer a.free(x_rot);
    ref.evalRotIn(rows, L, x_bf16, w1_suh, acc, order, x_rot, null);
    for (x_rot) |*v| v.* = ref.f16Round(v.*);

    var max_pad: usize = 0;
    for (experts) |e| max_pad = @max(max_pad, e.padded_i);
    const terms = try a.alloc(f64, @max(L, max_pad));
    defer a.free(terms);
    const raw1 = try a.alloc(f64, max_pad);
    defer a.free(raw1);
    const act_rot = try a.alloc(f64, max_pad);
    defer a.free(act_rot);
    const raw2 = try a.alloc(f64, L);
    defer a.free(raw2);
    const raw2_m = try a.alloc(f64, L);
    defer a.free(raw2_m);
    const comb = try a.alloc(f64, L);
    defer a.free(comb);
    const comb_m = try a.alloc(f64, L);
    defer a.free(comb_m);
    const sq = try a.alloc(f64, L);
    defer a.free(sq);
    var h_mid: [128]f64 = undefined;
    var h_in: [128]f64 = undefined;
    var h_out: [128]f64 = undefined;

    for (0..rows) |r| {
        @memset(comb, 0.0);
        @memset(comb_m, 0.0);
        for (0..topk) |ki| {
            const e_id = tids[r * topk + ki];
            const w_k: f64 = tw[r * topk + ki];
            const ex = experts[e_id];
            const pad: usize = ex.padded_i;
            for (0..pad) |ni| {
                for (0..L) |li| terms[li] = x_rot[r * L + li] * @as(f64, ex.w1_f16[ni * L + li]);
                raw1[ni] = sumSlice(terms[0..L], acc, order) * @abs(@as(f64, ex.w1_svh[ni]));
            }
            for (0..pad / 128) |blk| {
                const bi = blk * 128;
                hadamard128(raw1[bi .. bi + 128], &h_mid, acc, order);
                for (0..128) |j| {
                    const col = bi + j;
                    var act: f64 = 0.0;
                    if (col < ex.active_i) {
                        const signed = if (std.math.signbit(ex.w1_svh[col])) -h_mid[j] else h_mid[j];
                        const xv = ref.bfRound(signed);
                        act = ref.bfRound(clampedRelu2(xv, @as(f64, clamp_scale)));
                    }
                    h_in[j] = act * @as(f64, ex.w2_suh[col]);
                }
                hadamard128(&h_in, &h_out, acc, order);
                for (0..128) |j| act_rot[bi + j] = ref.f16Round(h_out[j]);
            }
            for (0..L) |ni| {
                var m2: f64 = 0.0;
                for (0..pad) |pi| {
                    const prod = act_rot[pi] * @as(f64, ex.w2_f16[ni * pad + pi]);
                    terms[pi] = prod;
                    m2 += @abs(prod);
                }
                const sc = @abs(@as(f64, ex.w2_svh[ni]));
                raw2[ni] = sumSlice(terms[0..pad], acc, order) * sc;
                raw2_m[ni] = m2 * sc;
            }
            for (0..L / 128) |blk| {
                const bi = blk * 128;
                hadamard128(raw2[bi .. bi + 128], &h_out, acc, order);
                var m_blk: f64 = 0.0;
                for (raw2_m[bi .. bi + 128]) |rm| m_blk += rm;
                m_blk *= ref.inv_sqrt128;
                for (0..128) |j| {
                    const col = bi + j;
                    const signed = if (std.math.signbit(ex.w2_svh[col])) -h_out[j] else h_out[j];
                    comb[col] += w_k * ref.bfRound(signed);
                    comb_m[col] += @abs(w_k) * m_blk;
                }
            }
        }
        for (0..L) |j| {
            comb[j] = ref.bfRound(comb[j]);
            sq[j] = comb[j] * comb[j];
        }
        const tot = sumSlice(sq, acc, order);
        const rstd = 1.0 / @sqrt(tot / @as(f64, @floatFromInt(L)) + 1e-5);
        for (0..L) |j| {
            const nw = c.fromBf16(norm_w[j]);
            const v = comb[j] * rstd * nw;
            want[r * L + j] = v;
            if (mag) |mp| mp[r * L + j] = @max(@abs(v), comb_m[j] * rstd * @abs(nw));
        }
    }
}
