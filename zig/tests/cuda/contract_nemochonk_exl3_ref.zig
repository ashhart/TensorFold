//! FP64 references, simulations, and pair-repack helpers for NemoChonk EXL3 CUDA kernel contracts.
const std = @import("std");
const core = @import("core");
const sp_mod = @import("contract_nemochonk_exl3_spec.zig");

const c = core.contract.spec;
const rows_ = core.contract.rows;
const fmt = core.exl3_format;

pub const moe_e = sp_mod.moe_e;
pub const moe_topk = sp_mod.moe_topk;
pub const moe_act = sp_mod.moe_act;
pub const moe_pad = sp_mod.moe_pad;
pub const moe_max_pad = sp_mod.moe_max_pad;
pub const Kind = sp_mod.Kind;
pub const ControlKind = sp_mod.ControlKind;
pub const Entry = sp_mod.Entry;
pub const entries = sp_mod.entries;
pub const chooseSplits = sp_mod.chooseSplits;
pub const rmsOutOff = sp_mod.rmsOutOff;
pub const specOf = sp_mod.specOf;

pub fn fwht128(v: *[128]f64) void {
    var len: usize = 1;
    while (len < 128) : (len <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += len * 2) {
            for (0..len) |j| {
                const a = v[i + j];
                const b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const sc: f64 = 1.0 / @sqrt(128.0);
    for (v) |*x| x.* *= sc;
}

pub fn bfRound(x: f64) f64 {
    return c.fromBf16(c.toBf16(@floatCast(x)));
}

pub fn clampedRelu2(x: f64, scale: f64) f64 {
    if (!(x > 0.0)) return 0.0;
    const t = bfRound(scale * std.math.tanh(x / scale));
    return bfRound(t * t);
}

pub fn widthOf(bits: u8) fmt.Width {
    return .{ .halves = switch (bits) {
        6 => 12,
        4 => 8,
        35 => 7,
        3 => 6,
        25 => 5,
        else => unreachable,
    } };
}

pub fn codebookOf(bits: u8) fmt.Codebook {
    return switch (bits) {
        35, 25 => .mul1,
        else => .mcg,
    };
}

pub fn tileWordsOf(bits: u8) usize {
    return widthOf(bits).tileWords();
}

pub fn repackPairs(gpa: std.mem.Allocator, raw: []const u8, k_tiles: usize, n_tiles: usize, tile_b: usize) ![]u8 {
    const pair_b = tile_b * 2;
    const out = try gpa.alloc(u8, raw.len);
    const n_pairs = n_tiles / 2;
    const src_ks = n_tiles * tile_b;
    const dst_ns = k_tiles * pair_b;
    for (0..n_pairs) |np| for (0..k_tiles) |kt| {
        @memcpy(out[np * dst_ns + kt * pair_b ..][0..pair_b], raw[kt * src_ks + np * pair_b ..][0..pair_b]);
    };
    return out;
}

fn dotF64(x: []const f64, w: []const f64) struct { sum: f64, l1: f64 } {
    const V = @Vector(4, f64);
    var acc: V = @splat(0.0);
    var abs: V = @splat(0.0);
    var i: usize = 0;
    while (i + 4 <= x.len) : (i += 4) {
        const xv: V = x[i..][0..4].*;
        const wv: V = w[i..][0..4].*;
        const p = xv * wv;
        acc += p;
        abs += @abs(p);
    }
    var sum = @reduce(.Add, acc);
    var l1 = @reduce(.Add, abs);
    while (i < x.len) : (i += 1) {
        const p = x[i] * w[i];
        sum += p;
        l1 += @abs(p);
    }
    return .{ .sum = sum, .l1 = l1 };
}

fn unpackTransposedF64(a: std.mem.Allocator, bits: u8, trellis: []const i16, n: usize, k: usize) ![]f64 {
    const wq = try a.alloc(f16, k * n);
    defer a.free(wq);
    fmt.unpack(widthOf(bits), codebookOf(bits), trellis, k / 16, n / 16, wq);
    const wt = try a.alloc(f64, n * k);
    for (0..k) |ki| {
        const row = wq[ki * n ..][0..n];
        for (0..n) |ni| wt[ni * k + ki] = @floatCast(row[ni]);
    }
    return wt;
}

fn rotateBf16InF16(x_bf16: []const u16, suh: []const f16, rows: usize, k: usize, x_rot: []f64) void {
    for (0..rows) |r| {
        var b: usize = 0;
        while (b < k) : (b += 128) {
            var v: [128]f64 = undefined;
            for (0..128) |j| v[j] = c.fromBf16(x_bf16[r * k + b + j]) * @as(f64, @floatCast(suh[b + j]));
            fwht128(&v);
            for (0..128) |j| x_rot[r * k + b + j] = @as(f64, @floatCast(@as(f16, @floatCast(v[j]))));
        }
    }
}

pub fn refRotIn(x_bf16: []const u16, suh: []const f16, rows: usize, k: usize, out: []f64, cond: []f64) void {
    for (0..rows) |r| {
        var b: usize = 0;
        while (b < k) : (b += 128) {
            var v: [128]f64 = undefined;
            var l1: f64 = 0;
            for (0..128) |j| {
                v[j] = c.fromBf16(x_bf16[r * k + b + j]) * @as(f64, @floatCast(suh[b + j]));
                l1 += @abs(v[j]);
            }
            fwht128(&v);
            for (0..128) |j| {
                out[r * k + b + j] = v[j];
                cond[r * k + b + j] = l1 / @sqrt(128.0);
            }
        }
    }
}

pub fn refRotOut(x_f32: []const f32, svh: []const f16, suh: []const f16, rows: usize, n: usize, splits: usize, relu2: bool, out: []f64, cond: []f64) void {
    for (0..rows) |r| {
        var b: usize = 0;
        while (b < n) : (b += 128) {
            var v: [128]f64 = undefined;
            var l1: f64 = 0;
            for (0..128) |j| {
                var acc: f64 = 0;
                for (0..splits) |sp| acc += x_f32[(sp * rows + r) * n + b + j];
                v[j] = acc;
                l1 += @abs(acc);
            }
            fwht128(&v);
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
                    const x = bfRound(v[j] * @as(f64, @floatCast(svh[b + j])));
                    u[j] = clampedRelu2(x, 16.0) * @as(f64, @floatCast(suh[b + j]));
                    l2 += @abs(u[j]);
                }
                fwht128(&u);
                for (0..128) |j| {
                    out[r * n + b + j] = u[j];
                    cond[r * n + b + j] = @max(l2 / @sqrt(128.0), 1.0);
                }
            }
        }
    }
}

pub fn refSmall(a: std.mem.Allocator, bits: u8, x_f16: []const f16, trellis: []const i16, rows: usize, n: usize, k: usize, splits: usize, out: []f64, cond: []f64) !void {
    const wt = try unpackTransposedF64(a, bits, trellis, n, k);
    defer a.free(wt);
    const xf = try a.alloc(f64, rows * k);
    defer a.free(xf);
    for (x_f16, xf) |v, *d| d.* = @floatCast(v);
    const k_tiles = k / 16;
    for (0..splits) |sp| {
        const k0 = ((k_tiles * sp) / splits) * 16;
        const k1 = ((k_tiles * (sp + 1)) / splits) * 16;
        for (0..rows) |r| {
            const xr = xf[r * k + k0 .. r * k + k1];
            const dst_o = out[(sp * rows + r) * n ..][0..n];
            const dst_c = cond[(sp * rows + r) * n ..][0..n];
            for (0..n) |ni| {
                const res = dotF64(xr, wt[ni * k + k0 .. ni * k + k1]);
                dst_o[ni] = res.sum;
                dst_c[ni] = res.l1;
            }
        }
    }
}

pub fn refDense(a: std.mem.Allocator, bits: u8, x_bf16: []const u16, suh: []const f16, svh: []const f16, trellis: []const i16, rows: usize, n: usize, k: usize, out: []f64, cond: []f64) !void {
    const wt = try unpackTransposedF64(a, bits, trellis, n, k);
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
            raw[ni] = res.sum;
            l1_col[ni] = res.l1;
        }
        var b: usize = 0;
        while (b < n) : (b += 128) {
            var v: [128]f64 = undefined;
            var l1_blk: f64 = 0;
            for (0..128) |j| {
                v[j] = raw[b + j];
                l1_blk += l1_col[b + j];
            }
            fwht128(&v);
            for (0..128) |j| {
                const sv: f64 = @floatCast(svh[b + j]);
                out[r * n + b + j] = v[j] * sv;
                cond[r * n + b + j] = (l1_blk / @sqrt(128.0)) * @abs(sv);
            }
        }
    }
}

fn moeActBlock(s1: []const f64, w1_svh: []const f16, w2_suh: []const f16, act_i: usize, pad: usize, act_rot: []f64) void {
    var b: usize = 0;
    while (b < pad) : (b += 128) {
        var v: [128]f64 = undefined;
        for (0..128) |j| v[j] = s1[b + j];
        fwht128(&v);
        for (0..128) |j| {
            var act: f64 = 0;
            if (b + j < act_i) {
                const xv = bfRound(v[j] * @as(f64, @floatCast(w1_svh[b + j])));
                act = clampedRelu2(xv, 16.0);
            }
            v[j] = act * @as(f64, @floatCast(w2_suh[b + j]));
        }
        fwht128(&v);
        for (0..128) |j| act_rot[b + j] = @as(f64, @floatCast(@as(f16, @floatCast(v[j]))));
    }
}

pub fn refMoe(a: std.mem.Allocator, bits: u8, x_bf16: []const u16, suh: []const f16, tids: []const u32, tw: []const f32, w1_tr: [moe_e][]const i16, w2_tr: [moe_e][]const i16, w1_svh: [moe_e][]const f16, w2_suh: [moe_e][]const f16, w2_svh: [moe_e][]const f16, rows: usize, L: usize, out: []f64, cond: []f64, bf_mag: []f64) !void {
    var w1_t: [moe_e][]f64 = undefined;
    var w2_t: [moe_e][]f64 = undefined;
    var init_n: usize = 0;
    errdefer for (0..init_n) |ei| {
        a.free(w1_t[ei]);
        a.free(w2_t[ei]);
    };
    for (0..moe_e) |ei| {
        const pad: usize = moe_pad[ei];
        w1_t[ei] = try unpackTransposedF64(a, bits, w1_tr[ei], pad, L);
        errdefer a.free(w1_t[ei]);
        w2_t[ei] = try unpackTransposedF64(a, bits, w2_tr[ei], L, pad);
        init_n += 1;
    }
    defer for (0..moe_e) |ei| {
        a.free(w1_t[ei]);
        a.free(w2_t[ei]);
    };
    const x_rot = try a.alloc(f64, rows * L);
    defer a.free(x_rot);
    rotateBf16InF16(x_bf16, suh, rows, L, x_rot);
    const s1 = try a.alloc(f64, moe_max_pad);
    defer a.free(s1);
    const act_rot = try a.alloc(f64, moe_max_pad);
    defer a.free(act_rot);
    const s2 = try a.alloc(f64, L);
    defer a.free(s2);
    @memset(out, 0);
    @memset(cond, 0);
    @memset(bf_mag, 0);
    for (0..rows) |r| {
        const xr = x_rot[r * L ..][0..L];
        for (0..moe_topk) |ki| {
            const ei = tids[r * moe_topk + ki];
            const wk: f64 = tw[r * moe_topk + ki];
            const pad: usize = moe_pad[ei];
            for (0..pad) |ni| s1[ni] = dotF64(xr, w1_t[ei][ni * L ..][0..L]).sum;
            moeActBlock(s1, w1_svh[ei], w2_suh[ei], moe_act[ei], pad, act_rot);
            for (0..L) |ni| s2[ni] = dotF64(act_rot[0..pad], w2_t[ei][ni * pad ..][0..pad]).sum;
            var b: usize = 0;
            while (b < L) : (b += 128) {
                var v: [128]f64 = undefined;
                var l2: f64 = 0;
                for (0..128) |j| {
                    v[j] = s2[b + j];
                    l2 += @abs(v[j]);
                }
                fwht128(&v);
                for (0..128) |j| {
                    const sv: f64 = @floatCast(w2_svh[ei][b + j]);
                    const y_k = bfRound(v[j] * sv);
                    out[r * L + b + j] += wk * y_k;
                    bf_mag[r * L + b + j] += @abs(wk * y_k);
                    cond[r * L + b + j] += @max(@abs(wk) * (l2 / @sqrt(128.0)) * @abs(sv) * 4.0, 1.0);
                }
            }
        }
    }
}

pub fn refRmsNorm(x_f32: []const f32, w_bf16: []const u16, rows: usize, k: usize, n: usize, out: []f64, cond: []f64) void {
    const out_off: usize = rmsOutOff(k, n);
    for (0..rows) |r| {
        var ss: f64 = 0;
        for (0..k) |d| {
            const v: f64 = x_f32[r * k + d];
            ss += v * v;
        }
        const rstd = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(k)) + 1e-5);
        for (0..n) |d| {
            const s = out_off + d;
            out[r * n + d] = x_f32[r * k + s] * rstd * c.fromBf16(w_bf16[s]);
            cond[r * n + d] = @abs(out[r * n + d]) + 1.0;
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

pub fn simRotIn(x_bf16: []const u16, suh: []const f16, rows: usize, k: usize, acc: c.Accum, order: rows_.Order, out: []f64) void {
    for (0..rows) |r| {
        var b: usize = 0;
        while (b < k) : (b += 128) {
            var v: [128]f64 = undefined;
            var o: [128]f64 = undefined;
            for (0..128) |j| v[j] = c.fromBf16(x_bf16[r * k + b + j]) * @as(f64, @floatCast(suh[b + j]));
            fwht128Sim(&v, acc, order, &o);
            for (0..128) |j| out[r * k + b + j] = o[j];
        }
    }
}

pub fn simRotOut(x_f32: []const f32, svh: []const f16, suh: []const f16, rows: usize, n: usize, splits: usize, relu2: bool, acc: c.Accum, order: rows_.Order, out: []f64) void {
    for (0..rows) |r| {
        var b: usize = 0;
        while (b < n) : (b += 128) {
            var v: [128]f64 = undefined;
            var h1: [128]f64 = undefined;
            var sp_t: [4]f64 = undefined;
            for (0..128) |j| {
                for (0..splits) |sp| sp_t[sp] = x_f32[(sp * rows + r) * n + b + j];
                v[j] = rows_.sumIn(acc, order, sp_t[0..splits]);
            }
            fwht128Sim(&v, acc, order, &h1);
            if (!relu2) {
                for (0..128) |j| out[r * n + b + j] = h1[j] * @as(f64, @floatCast(svh[b + j]));
            } else {
                var u: [128]f64 = undefined;
                var h2: [128]f64 = undefined;
                for (0..128) |j| {
                    const x = bfRound(h1[j] * @as(f64, @floatCast(svh[b + j])));
                    u[j] = clampedRelu2(x, 16.0) * @as(f64, @floatCast(suh[b + j]));
                }
                fwht128Sim(&u, acc, order, &h2);
                for (0..128) |j| out[r * n + b + j] = h2[j];
            }
        }
    }
}

pub fn simSmall(a: std.mem.Allocator, bits: u8, x_f16: []const f16, trellis: []const i16, rows: usize, n: usize, k: usize, splits: usize, acc: c.Accum, order: rows_.Order, out: []f64) !void {
    const wt = try unpackTransposedF64(a, bits, trellis, n, k);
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

pub fn simDense(a: std.mem.Allocator, bits: u8, x_bf16: []const u16, suh: []const f16, svh: []const f16, trellis: []const i16, rows: usize, n: usize, k: usize, acc: c.Accum, order: rows_.Order, out: []f64) !void {
    const wt = try unpackTransposedF64(a, bits, trellis, n, k);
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
            raw[ni] = rows_.sumIn(acc, order, terms);
        }
        var b: usize = 0;
        while (b < n) : (b += 128) {
            var v: [128]f64 = undefined;
            for (0..128) |j| v[j] = raw[b + j];
            fwht128(&v);
            for (0..128) |j| out[r * n + b + j] = v[j] * @as(f64, @floatCast(svh[b + j]));
        }
    }
}

pub fn simMoe(a: std.mem.Allocator, bits: u8, x_bf16: []const u16, suh: []const f16, tids: []const u32, tw: []const f32, w1_tr: [moe_e][]const i16, w2_tr: [moe_e][]const i16, w1_svh: [moe_e][]const f16, w2_suh: [moe_e][]const f16, w2_svh: [moe_e][]const f16, rows: usize, L: usize, acc: c.Accum, order: rows_.Order, out: []f64) !void {
    var w1_t: [moe_e][]f64 = undefined;
    var w2_t: [moe_e][]f64 = undefined;
    var init_n: usize = 0;
    errdefer for (0..init_n) |ei| {
        a.free(w1_t[ei]);
        a.free(w2_t[ei]);
    };
    for (0..moe_e) |ei| {
        const pad: usize = moe_pad[ei];
        w1_t[ei] = try unpackTransposedF64(a, bits, w1_tr[ei], pad, L);
        errdefer a.free(w1_t[ei]);
        w2_t[ei] = try unpackTransposedF64(a, bits, w2_tr[ei], L, pad);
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
    for (0..rows) |r| {
        for (0..moe_topk) |ki| {
            const ei = tids[r * moe_topk + ki];
            const wk: f64 = tw[r * moe_topk + ki];
            const pad: usize = moe_pad[ei];
            for (0..pad) |ni| {
                for (0..L) |di| terms[di] = x_rot[r * L + di] * w1_t[ei][ni * L + di];
                s1[ni] = rows_.sumIn(acc, order, terms[0..L]);
            }
            moeActBlock(s1, w1_svh[ei], w2_suh[ei], moe_act[ei], pad, act_rot);
            for (0..L) |ni| {
                for (0..pad) |di| terms[di] = act_rot[di] * w2_t[ei][ni * pad + di];
                s2[ni] = rows_.sumIn(acc, order, terms[0..pad]);
            }
            var b: usize = 0;
            while (b < L) : (b += 128) {
                var v: [128]f64 = undefined;
                for (0..128) |j| v[j] = s2[b + j];
                fwht128(&v);
                for (0..128) |j| out[r * L + b + j] += wk * bfRound(v[j] * @as(f64, @floatCast(w2_svh[ei][b + j])));
            }
        }
    }
}

pub fn simRmsNorm(a: std.mem.Allocator, x_f32: []const f32, w_bf16: []const u16, rows: usize, k: usize, n: usize, acc: c.Accum, order: rows_.Order, out: []f64) !void {
    const out_off: usize = rmsOutOff(k, n);
    const terms = try a.alloc(f64, k);
    defer a.free(terms);
    for (0..rows) |r| {
        for (0..k) |d| {
            const v: f64 = x_f32[r * k + d];
            terms[d] = v * v;
        }
        const ss = rows_.sumIn(acc, order, terms);
        const rstd = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(k)) + 1e-5);
        for (0..n) |d| {
            const s = out_off + d;
            out[r * n + d] = x_f32[r * k + s] * rstd * c.fromBf16(w_bf16[s]);
        }
    }
}
