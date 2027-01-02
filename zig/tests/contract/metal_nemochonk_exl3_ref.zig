//! Float64 references, CPU EXL3 trellis unpack/repack, and ABI structs for NemoChonk Metal EXL3 contracts.
const std = @import("std");
const tf = @import("tensorfold");
const contract = @import("contract");

const c = contract.spec;
const g = contract.gates;
const fmt = tf.exl3_projection.format;

pub const inv_sqrt128: f64 = 1.0 / @sqrt(@as(f64, 128.0));

pub const RotInArgs = extern struct { rows: u32, k: u32, x_stride: u32, pad: u32 = 0 };
pub const RotOutArgs = extern struct { rows: u32, n: u32, y_stride: u32, splits: u32 };
pub const Relu2RotArgs = extern struct { rows: u32, n: u32, splits: u32, pad: u32 = 0, clamp_scale: f32 };
pub const DenseArgs = extern struct { rows: u32, n: u32, k: u32, pad: u32 = 0, ks: u64, ns: u64 };
pub const Fp16GemmArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    swz: u32,
    tn: u32,
    tm: u32,
    y_stride: u32 = 0,
    pad1: u32 = 0,
    clamp_scale: f32 = 0.0,
    pad2: u32 = 0,
};
pub const ExpertDesc = extern struct {
    w1_trellis: u64,
    w2_trellis: u64,
    w1_svh: u64,
    w2_suh: u64,
    w2_svh: u64,
    active_i: u32,
    padded_i: u32,
    w1_n_stride: u64,
    w2_n_stride: u64,
};
pub const MoeArgs = extern struct {
    rows: u32,
    latent: u32,
    max_inter: u32,
    experts: u32,
    topk: u32,
    bucketed: u32,
    clamp_scale: f32,
    pad: u32 = 0,
};

pub const ExpertHost = struct {
    active_i: u32,
    padded_i: u32,
    w1_f16: []f16, // [padded_i, L]
    w2_f16: []f16, // [L, padded_i]
    w1_svh: []f16, // [padded_i]
    w2_suh: []f16, // [padded_i]
    w2_svh: []f16, // [L]
};

pub fn useSk4(n: u32, k: u32) bool {
    return n <= 8192 and (k % 512 == 0) and k >= 2048;
}

pub fn bfRound(x: f64) f64 {
    if (!std.math.isFinite(x)) return x;
    return c.fromBf16(c.toBf16(@floatCast(x)));
}

pub fn f16Round(x: f64) f64 {
    if (!std.math.isFinite(x)) return x;
    const h: f16 = @floatCast(x);
    return @floatCast(h);
}

fn clampedRelu2(x: f64, clamp_scale: f64) f64 {
    if (std.math.isNan(x)) return x;
    if (!(x > 0.0)) return 0.0;
    const v = bfRound(clamp_scale * std.math.tanh(x / clamp_scale));
    return v * v;
}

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
        out_vals[i] = sumSlice(&terms, acc, order) * inv_sqrt128;
    }
}

fn l1Sum(vals: []const f64) f64 {
    var s: f64 = 0.0;
    for (vals) |v| s += @abs(v);
    return s;
}

/// Pair-repack [K/16, N/16, tile_b] -> [N/32, K/16, pair_b] matching weights_exl3.zig.
pub fn pairRepack(a: std.mem.Allocator, raw: []const u8, K: usize, N: usize, tile_b: usize) ![]u8 {
    const k_tiles = K / 16;
    const n_tiles = N / 16;
    const n_pairs = n_tiles / 2;
    const pair_b = tile_b * 2;
    const src_ks = n_tiles * tile_b;
    const dst_ns = k_tiles * pair_b;
    const out = try a.alloc(u8, n_pairs * dst_ns);
    for (0..n_pairs) |np| for (0..k_tiles) |kt| {
        @memcpy(out[np * dst_ns + kt * pair_b ..][0..pair_b], raw[kt * src_ks + np * pair_b ..][0..pair_b]);
    };
    return out;
}

pub fn tileBytes(bits: u8) usize {
    return switch (bits) {
        6 => 192,
        4 => 128,
        35 => 112,
        3 => 96,
        25 => 80,
        else => unreachable,
    };
}

pub fn moePrefix(bits: u8) []const u8 {
    return switch (bits) {
        35 => "nc_xp_exl3_k3p5_",
        3 => "nc_xp_exl3_k3_",
        25 => "nc_xp_exl3_k2p5_",
        4 => "nc_xp_exl3_",
        else => unreachable,
    };
}

/// Unpack raw [K/16, N/16, tile_b] EXL3 trellis (mcg for 6/4/3, mul1 for 3.5/2.5) to [N, K] f16.
pub fn unpackTransposedF16(a: std.mem.Allocator, bits: u8, raw: []const u8, N: usize, K: usize) ![]f16 {
    const tr_i16 = std.mem.bytesAsSlice(i16, @as([]align(2) const u8, @alignCast(raw)));
    const wq = try a.alloc(f16, K * N);
    defer a.free(wq);
    const halves: u16 = switch (bits) {
        6 => 12,
        4 => 8,
        35 => 7,
        3 => 6,
        25 => 5,
        else => unreachable,
    };
    const codebook: fmt.Codebook = switch (bits) {
        35, 25 => .mul1,
        else => .mcg,
    };
    fmt.unpack(.{ .halves = halves }, codebook, tr_i16, K / 16, N / 16, wq);
    const wt = try a.alloc(f16, N * K);
    for (0..K) |ki| {
        const row = wq[ki * N ..][0..N];
        for (0..N) |ni| wt[ni * K + ki] = row[ni];
    }
    return wt;
}

pub fn evalRotIn(
    rows: usize,
    K: usize,
    x_bf16: []const u16,
    suh: []const f16,
    acc: ?c.Accum,
    order: g.Order,
    want: []f64,
    mag: ?[]f64,
) void {
    var h_in: [128]f64 = undefined;
    var h_out: [128]f64 = undefined;
    for (0..rows) |r| for (0..K / 128) |blk| {
        const bi = blk * 128;
        for (0..128) |j| h_in[j] = c.fromBf16(x_bf16[r * K + bi + j]) * @as(f64, suh[bi + j]);
        hadamard128(&h_in, &h_out, acc, order);
        const m_blk = @max(l1Sum(&h_in) * inv_sqrt128, 1.0);
        for (0..128) |j| {
            want[r * K + bi + j] = h_out[j];
            if (mag) |mp| mp[r * K + bi + j] = m_blk;
        }
    };
}

pub fn evalRotOut(
    rows: usize,
    N: usize,
    splits: usize,
    sums: []const f32,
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
            const off = r * N + bi + j;
            if (splits == 4) {
                for (0..4) |sp| sp_buf[sp] = sums[sp * stride + off];
                h_in[j] = sumSlice(&sp_buf, acc, order);
            } else {
                h_in[j] = sums[off];
            }
        }
        hadamard128(&h_in, &h_out, acc, order);
        const m_h = l1Sum(&h_in) * inv_sqrt128;
        for (0..128) |j| {
            const sv = @as(f64, svh[bi + j]);
            want[r * N + bi + j] = h_out[j] * sv;
            if (mag) |mp| mp[r * N + bi + j] = @max(m_h * @abs(sv), 1.0);
        }
    };
}

pub fn evalRelu2Rot(
    rows: usize,
    N: usize,
    splits: usize,
    clamp_scale: f32,
    sums: []const f32,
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
            const off = r * N + bi + j;
            if (splits == 4) {
                for (0..4) |sp| sp_buf[sp] = sums[sp * stride + off];
                h_in[j] = sumSlice(&sp_buf, acc, order);
            } else {
                h_in[j] = sums[off];
            }
        }
        hadamard128(&h_in, &h_mid, acc, order);
        for (0..128) |j| {
            const xv = bfRound(h_mid[j] * @as(f64, svh_w1[bi + j]));
            const act = bfRound(clampedRelu2(xv, @as(f64, clamp_scale)));
            h_in[j] = act * @as(f64, suh_w2[bi + j]);
        }
        hadamard128(&h_in, &h_out, acc, order);
        const m_blk = @max(l1Sum(&h_in) * inv_sqrt128, 1.0);
        for (0..128) |j| {
            want[r * N + bi + j] = h_out[j];
            if (mag) |mp| mp[r * N + bi + j] = m_blk;
        }
    };
}

pub fn evalDense(
    a: std.mem.Allocator,
    rows: usize,
    N: usize,
    K: usize,
    x_bf16: []const u16,
    suh: []const f16,
    svh: []const f16,
    w_f16: []const f16,
    acc: ?c.Accum,
    order: g.Order,
    want: []f64,
    mag: ?[]f64,
) !void {
    const x_rot = try a.alloc(f64, rows * K);
    defer a.free(x_rot);
    evalRotIn(rows, K, x_bf16, suh, acc, order, x_rot, null);
    for (x_rot) |*v| v.* = f16Round(v.*);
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
            raw[ni] = sumSlice(terms, acc, order);
            raw_m[ni] = m;
        }
        for (0..N / 128) |blk| {
            const bi = blk * 128;
            hadamard128(raw[bi .. bi + 128], &h_out, acc, order);
            var m_blk: f64 = 0.0;
            for (raw_m[bi .. bi + 128]) |rm| m_blk += rm;
            m_blk *= inv_sqrt128;
            for (0..128) |j| {
                const sv = @as(f64, svh[bi + j]);
                want[r * N + bi + j] = h_out[j] * sv;
                if (mag) |mp| mp[r * N + bi + j] = @max(m_blk * @abs(sv), 1.0);
            }
        }
    }
}

pub fn evalPrunedMoe(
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
    experts: []const ExpertHost,
    acc: ?c.Accum,
    order: g.Order,
    want: []f64,
    mag: ?[]f64,
) !void {
    const x_rot = try a.alloc(f64, rows * L);
    defer a.free(x_rot);
    evalRotIn(rows, L, x_bf16, w1_suh, acc, order, x_rot, null);
    for (x_rot) |*v| v.* = f16Round(v.*);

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
                raw1[ni] = sumSlice(terms[0..L], acc, order);
            }
            for (0..pad / 128) |blk| {
                const bi = blk * 128;
                hadamard128(raw1[bi .. bi + 128], &h_mid, acc, order);
                for (0..128) |j| {
                    const col = bi + j;
                    var act: f64 = 0.0;
                    if (col < ex.active_i) {
                        const xv = bfRound(h_mid[j] * @as(f64, ex.w1_svh[col]));
                        act = bfRound(clampedRelu2(xv, @as(f64, clamp_scale)));
                    }
                    h_in[j] = act * @as(f64, ex.w2_suh[col]);
                }
                hadamard128(&h_in, &h_out, acc, order);
                for (0..128) |j| act_rot[bi + j] = f16Round(h_out[j]);
            }
            for (0..L) |ni| {
                var m2: f64 = 0.0;
                for (0..pad) |pi| {
                    const prod = act_rot[pi] * @as(f64, ex.w2_f16[ni * pad + pi]);
                    terms[pi] = prod;
                    m2 += @abs(prod);
                }
                raw2[ni] = sumSlice(terms[0..pad], acc, order);
                raw2_m[ni] = m2;
            }
            for (0..L / 128) |blk| {
                const bi = blk * 128;
                hadamard128(raw2[bi .. bi + 128], &h_out, acc, order);
                var m_blk: f64 = 0.0;
                for (raw2_m[bi .. bi + 128]) |rm| m_blk += rm;
                m_blk *= inv_sqrt128;
                for (0..128) |j| {
                    const col = bi + j;
                    const sv = @as(f64, ex.w2_svh[col]);
                    const bf_out = bfRound(h_out[j] * sv);
                    comb[col] += w_k * bf_out;
                    comb_m[col] += @abs(w_k) * m_blk * @abs(sv);
                }
            }
        }
        for (0..L) |j| {
            comb[j] = bfRound(comb[j]);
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

pub fn align16(n: usize) usize {
    return (n + 15) & ~@as(usize, 15);
}

pub fn fmtZ(buf: []u8, comptime f: []const u8, args: anytype) ![:0]const u8 {
    if (buf.len == 0) return error.NoSpaceLeft;
    const s = try std.fmt.bufPrint(buf[0 .. buf.len - 1], f, args);
    buf[s.len] = 0;
    return buf[0..s.len :0];
}
