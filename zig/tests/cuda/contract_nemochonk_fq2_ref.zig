//! FP64 references, simulations, and FITQ 2.0 decode/pair-repack helpers for NemoChonk CUDA contracts.
const std = @import("std");
const core = @import("core");
const exl3_ref = @import("contract_nemochonk_exl3_ref.zig");

const c = core.contract.spec;
const rows_ = core.contract.rows;
const codes = core.fitq.v2.codes;

pub const moe_e = exl3_ref.moe_e;
pub const moe_topk = exl3_ref.moe_topk;
pub const moe_act = exl3_ref.moe_act;
pub const moe_pad = exl3_ref.moe_pad;
pub const moe_max_pad = exl3_ref.moe_max_pad;
pub const chooseSplits = exl3_ref.chooseSplits;

pub fn pairWordsBuffer(a: std.mem.Allocator, raw: []const u8, words: usize, ring: usize) ![]u8 {
    const out = try a.dupe(u8, raw);
    const tile_b = words * 4;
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

pub fn pairRepackFq2(a: std.mem.Allocator, raw: []const u8, k_tiles: usize, n_tiles: usize, words: usize, ring: usize) ![]u8 {
    const paired = try pairWordsBuffer(a, raw, words, ring);
    defer a.free(paired);
    return exl3_ref.repackPairs(a, paired, k_tiles, n_tiles, words * 4);
}

pub fn unpackFq2TransposedF64(a: std.mem.Allocator, code: codes.Code, raw: []const u8, n: usize, k: usize) ![]f64 {
    const spec = code.spec();
    const tile_b: usize = @as(usize, spec.W) * 4;
    const centre: f64 = @floatCast(spec.centre32());
    const n_tiles = n / 16;
    const k_tiles = k / 16;
    const wt = try a.alloc(f64, n * k);
    var q: [256]u8 = undefined;
    for (0..k_tiles) |kt| for (0..n_tiles) |nt| {
        const off = (kt * n_tiles + nt) * tile_b;
        codes.decodeTile(code, raw[off..][0..tile_b], &q);
        for (0..16) |r| {
            const ni = nt * 16 + r;
            for (0..16) |ci| wt[ni * k + kt * 16 + ci] = @as(f64, @floatFromInt(q[r * 16 + ci])) - centre;
        }
    };
    return wt;
}

fn dotF64(x: []const f64, w: []const f64) struct { sum: f64, l1: f64 } {
    var sum: f64 = 0.0;
    var l1: f64 = 0.0;
    for (x, w) |xv, wv| {
        const p = xv * wv;
        sum += p;
        l1 += @abs(p);
    }
    return .{ .sum = sum, .l1 = l1 };
}

fn rotateBf16InF16(x_bf16: []const u16, suh: []const f16, rows: usize, k: usize, x_rot: []f64) void {
    for (0..rows) |r| {
        var b: usize = 0;
        while (b < k) : (b += 128) {
            var v: [128]f64 = undefined;
            for (0..128) |j| v[j] = c.fromBf16(x_bf16[r * k + b + j]) * @as(f64, @floatCast(suh[b + j]));
            exl3_ref.fwht128(&v);
            for (0..128) |j| x_rot[r * k + b + j] = @as(f64, @floatCast(@as(f16, @floatCast(v[j]))));
        }
    }
}

fn fwht128Sim(v: *const [128]f64, acc: c.Accum, order: rows_.Order, out: *[128]f64) void {
    const sc: f64 = 1.0 / @sqrt(128.0);
    var t: [128]f64 = undefined;
    for (0..128) |j| {
        for (0..128) |q| t[q] = (if (@popCount(q & j) & 1 == 1) -v[q] else v[q]) * sc;
        out[j] = rows_.sumIn(acc, order, &t);
    }
}

pub fn refFq2RotOut(x_f32: []const f32, srow: []const f32, svh: []const f16, suh: []const f16, rows: usize, n: usize, splits: usize, relu2: bool, out: []f64, cond: []f64) void {
    for (0..rows) |r| {
        var b: usize = 0;
        while (b < n) : (b += 128) {
            var v: [128]f64 = undefined;
            var l1: f64 = 0;
            for (0..128) |j| {
                var acc: f64 = 0;
                for (0..splits) |sp| acc += x_f32[(sp * rows + r) * n + b + j];
                v[j] = acc * @as(f64, srow[b + j]);
                l1 += @abs(v[j]);
            }
            exl3_ref.fwht128(&v);
            if (!relu2) {
                for (0..128) |j| {
                    const sv: f64 = @floatCast(svh[b + j]);
                    out[r * n + b + j] = v[j] * sv;
                    cond[r * n + b + j] = (l1 / @sqrt(128.0)) * @abs(sv);
                }
            } else {
                var u: [128]f64 = undefined;
                var l2: f64 = 0;
                for (0..128) |j| {
                    const x = exl3_ref.bfRound(v[j] * @as(f64, @floatCast(svh[b + j])));
                    u[j] = exl3_ref.clampedRelu2(x, 16.0) * @as(f64, @floatCast(suh[b + j]));
                    l2 += @abs(u[j]);
                }
                exl3_ref.fwht128(&u);
                for (0..128) |j| {
                    out[r * n + b + j] = u[j];
                    cond[r * n + b + j] = @max(l2 / @sqrt(128.0), 1.0);
                }
            }
        }
    }
}

pub fn simFq2RotOut(x_f32: []const f32, srow: []const f32, svh: []const f16, suh: []const f16, rows: usize, n: usize, splits: usize, relu2: bool, acc: c.Accum, order: rows_.Order, out: []f64) void {
    for (0..rows) |r| {
        var b: usize = 0;
        while (b < n) : (b += 128) {
            var v: [128]f64 = undefined;
            var h1: [128]f64 = undefined;
            var sp_t: [4]f64 = undefined;
            for (0..128) |j| {
                for (0..splits) |sp| sp_t[sp] = x_f32[(sp * rows + r) * n + b + j];
                v[j] = rows_.sumIn(acc, order, sp_t[0..splits]) * @as(f64, srow[b + j]);
            }
            fwht128Sim(&v, acc, order, &h1);
            if (!relu2) {
                for (0..128) |j| out[r * n + b + j] = h1[j] * @as(f64, @floatCast(svh[b + j]));
            } else {
                var u: [128]f64 = undefined;
                var h2: [128]f64 = undefined;
                for (0..128) |j| {
                    const x = exl3_ref.bfRound(h1[j] * @as(f64, @floatCast(svh[b + j])));
                    u[j] = exl3_ref.clampedRelu2(x, 16.0) * @as(f64, @floatCast(suh[b + j]));
                }
                fwht128Sim(&u, acc, order, &h2);
                for (0..128) |j| out[r * n + b + j] = h2[j];
            }
        }
    }
}

pub fn refFq2Small(a: std.mem.Allocator, x_f16: []const f16, raw_fq3: []const u8, rows: usize, n: usize, k: usize, splits: usize, out: []f64, cond: []f64) !void {
    const wt = try unpackFq2TransposedF64(a, .fq3, raw_fq3, n, k);
    defer a.free(wt);
    const xf = try a.alloc(f64, rows * k);
    defer a.free(xf);
    for (x_f16, xf) |v, *d| d.* = @floatCast(v);
    const k_tiles = k / 16;
    for (0..splits) |sp| {
        const k0 = ((k_tiles * sp) / splits) * 16;
        const k1 = ((k_tiles * (sp + 1)) / splits) * 16;
        for (0..rows) |r| for (0..n) |ni| {
            const res = dotF64(xf[r * k + k0 .. r * k + k1], wt[ni * k + k0 .. ni * k + k1]);
            out[(sp * rows + r) * n + ni] = res.sum;
            cond[(sp * rows + r) * n + ni] = res.l1;
        };
    }
}

pub fn simFq2Small(a: std.mem.Allocator, x_f16: []const f16, raw_fq3: []const u8, rows: usize, n: usize, k: usize, splits: usize, acc: c.Accum, order: rows_.Order, out: []f64) !void {
    const wt = try unpackFq2TransposedF64(a, .fq3, raw_fq3, n, k);
    defer a.free(wt);
    const terms = try a.alloc(f64, k);
    defer a.free(terms);
    const k_tiles = k / 16;
    for (0..splits) |sp| {
        const k0 = ((k_tiles * sp) / splits) * 16;
        const k1 = ((k_tiles * (sp + 1)) / splits) * 16;
        const len = k1 - k0;
        for (0..rows) |r| for (0..n) |ni| {
            for (0..len) |i| terms[i] = @as(f64, @floatCast(x_f16[r * k + k0 + i])) * wt[ni * k + k0 + i];
            out[(sp * rows + r) * n + ni] = rows_.sumIn(acc, order, terms[0..len]);
        };
    }
}

pub fn refFq2Dense(a: std.mem.Allocator, x_bf16: []const u16, suh: []const f16, srow: []const f32, svh: []const f16, raw_fq3: []const u8, rows: usize, n: usize, k: usize, out: []f64, cond: []f64) !void {
    const wt = try unpackFq2TransposedF64(a, .fq3, raw_fq3, n, k);
    defer a.free(wt);
    const x_rot = try a.alloc(f64, rows * k);
    defer a.free(x_rot);
    rotateBf16InF16(x_bf16, suh, rows, k, x_rot);
    const raw = try a.alloc(f64, n);
    defer a.free(raw);
    const l1_col = try a.alloc(f64, n);
    defer a.free(l1_col);
    for (0..rows) |r| {
        const xr = x_rot[r * k ..][0..k];
        for (0..n) |ni| {
            const res = dotF64(xr, wt[ni * k ..][0..k]);
            const sr: f64 = srow[ni];
            raw[ni] = res.sum * sr;
            l1_col[ni] = res.l1 * @abs(sr);
        }
        var b: usize = 0;
        while (b < n) : (b += 128) {
            var v: [128]f64 = undefined;
            var l1_blk: f64 = 0;
            for (0..128) |j| {
                v[j] = raw[b + j];
                l1_blk += l1_col[b + j];
            }
            exl3_ref.fwht128(&v);
            for (0..128) |j| {
                const sv: f64 = @floatCast(svh[b + j]);
                out[r * n + b + j] = v[j] * sv;
                cond[r * n + b + j] = (l1_blk / @sqrt(128.0)) * @abs(sv);
            }
        }
    }
}

pub fn simFq2Dense(a: std.mem.Allocator, x_bf16: []const u16, suh: []const f16, srow: []const f32, svh: []const f16, raw_fq3: []const u8, rows: usize, n: usize, k: usize, acc: c.Accum, order: rows_.Order, out: []f64) !void {
    const wt = try unpackFq2TransposedF64(a, .fq3, raw_fq3, n, k);
    defer a.free(wt);
    const x_rot = try a.alloc(f64, rows * k);
    defer a.free(x_rot);
    rotateBf16InF16(x_bf16, suh, rows, k, x_rot);
    const terms = try a.alloc(f64, k);
    defer a.free(terms);
    const raw = try a.alloc(f64, n);
    defer a.free(raw);
    for (0..rows) |r| {
        for (0..n) |ni| {
            for (0..k) |ki| terms[ki] = x_rot[r * k + ki] * wt[ni * k + ki];
            raw[ni] = rows_.sumIn(acc, order, terms) * @as(f64, srow[ni]);
        }
        var b: usize = 0;
        while (b < n) : (b += 128) {
            var v: [128]f64 = undefined;
            for (0..128) |j| v[j] = raw[b + j];
            exl3_ref.fwht128(&v);
            for (0..128) |j| out[r * n + b + j] = v[j] * @as(f64, @floatCast(svh[b + j]));
        }
    }
}

fn moeFq2ActBlock(s1: []const f64, w1_svh: []const f32, w2_suh: []const f16, act_i: usize, pad: usize, act_rot: []f64) void {
    var b: usize = 0;
    while (b < pad) : (b += 128) {
        var v: [128]f64 = undefined;
        for (0..128) |j| v[j] = s1[b + j] * @abs(@as(f64, w1_svh[b + j]));
        exl3_ref.fwht128(&v);
        for (0..128) |j| {
            var act: f64 = 0;
            if (b + j < act_i) {
                const signed = if (std.math.signbit(w1_svh[b + j])) -v[j] else v[j];
                act = exl3_ref.clampedRelu2(exl3_ref.bfRound(signed), 16.0);
            }
            v[j] = act * @as(f64, @floatCast(w2_suh[b + j]));
        }
        exl3_ref.fwht128(&v);
        for (0..128) |j| act_rot[b + j] = @as(f64, @floatCast(@as(f16, @floatCast(v[j]))));
    }
}

pub fn evalFq2Moe(
    a: std.mem.Allocator,
    x_bf16: []const u16,
    suh: []const f16,
    tids: []const u32,
    tw: []const f32,
    w1_raw: [moe_e][]const u8,
    w2_raw: [moe_e][]const u8,
    w1_svh: [moe_e][]const f32,
    w2_suh: [moe_e][]const f16,
    w2_svh: [moe_e][]const f32,
    rows: usize,
    L: usize,
    acc: ?c.Accum,
    order: rows_.Order,
    out: []f64,
    cond: ?[]f64,
    bf_mag: ?[]f64,
) !void {
    var w1_t: [moe_e][]f64 = undefined;
    var w2_t: [moe_e][]f64 = undefined;
    var init_n: usize = 0;
    errdefer for (0..init_n) |ei| {
        a.free(w1_t[ei]);
        a.free(w2_t[ei]);
    };
    for (0..moe_e) |ei| {
        const pad: usize = moe_pad[ei];
        w1_t[ei] = try unpackFq2TransposedF64(a, .fq2p5, w1_raw[ei], pad, L);
        errdefer a.free(w1_t[ei]);
        w2_t[ei] = try unpackFq2TransposedF64(a, .fq2p5, w2_raw[ei], L, pad);
        init_n += 1;
    }
    defer for (0..moe_e) |ei| {
        a.free(w1_t[ei]);
        a.free(w2_t[ei]);
    };
    const x_rot = try a.alloc(f64, rows * L);
    defer a.free(x_rot);
    rotateBf16InF16(x_bf16, suh, rows, L, x_rot);
    const terms = try a.alloc(f64, @max(L, moe_max_pad));
    defer a.free(terms);
    const s1 = try a.alloc(f64, moe_max_pad);
    defer a.free(s1);
    const act_rot = try a.alloc(f64, moe_max_pad);
    defer a.free(act_rot);
    const s2 = try a.alloc(f64, L);
    defer a.free(s2);
    @memset(out, 0);
    if (cond) |cp| @memset(cp, 0);
    if (bf_mag) |bp| @memset(bp, 0);
    for (0..rows) |r| {
        const xr = x_rot[r * L ..][0..L];
        for (0..moe_topk) |ki| {
            const ei = tids[r * moe_topk + ki];
            const wk: f64 = tw[r * moe_topk + ki];
            const pad: usize = moe_pad[ei];
            for (0..pad) |ni| {
                if (acc) |ac| {
                    for (0..L) |di| terms[di] = xr[di] * w1_t[ei][ni * L + di];
                    s1[ni] = rows_.sumIn(ac, order, terms[0..L]);
                } else s1[ni] = dotF64(xr, w1_t[ei][ni * L ..][0..L]).sum;
            }
            moeFq2ActBlock(s1, w1_svh[ei], w2_suh[ei], moe_act[ei], pad, act_rot);
            for (0..L) |ni| {
                if (acc) |ac| {
                    for (0..pad) |di| terms[di] = act_rot[di] * w2_t[ei][ni * pad + di];
                    s2[ni] = rows_.sumIn(ac, order, terms[0..pad]);
                } else s2[ni] = dotF64(act_rot[0..pad], w2_t[ei][ni * pad ..][0..pad]).sum;
            }
            var b: usize = 0;
            while (b < L) : (b += 128) {
                var v: [128]f64 = undefined;
                var l2: f64 = 0;
                for (0..128) |j| {
                    v[j] = s2[b + j] * @abs(@as(f64, w2_svh[ei][b + j]));
                    l2 += @abs(v[j]);
                }
                exl3_ref.fwht128(&v);
                for (0..128) |j| {
                    const signed = if (std.math.signbit(w2_svh[ei][b + j])) -v[j] else v[j];
                    const y_k = exl3_ref.bfRound(signed);
                    out[r * L + b + j] += wk * y_k;
                    if (bf_mag) |bp| bp[r * L + b + j] += @abs(wk * y_k);
                    if (cond) |cp| cp[r * L + b + j] += @max(@abs(wk) * (l2 / @sqrt(128.0)) * 4.0, 1.0);
                }
            }
        }
    }
}
