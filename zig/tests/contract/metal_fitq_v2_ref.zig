//! Independent CPU exact @mulAdd oracle and decoupled FP64 audit for FITQ 2.0 Metal contracts.
const std = @import("std");
const plan = @import("fitq_plan");
const v2 = plan.v2;
const c2 = plan.format.codes2;
const inv_sqrt128: f32 = 0.08838834764831845;
pub fn xorshift(state: *u32) u32 {
    var x = state.*;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state.* = x;
    return x;
}
fn dot4(q: [4]f32, x: [4]f32) f32 {
    @setFloatMode(.strict);
    return @mulAdd(f32, q[3], x[3], @mulAdd(f32, q[2], x[2], @mulAdd(f32, q[1], x[1], q[0] * x[0])));
}
fn dot16(q: [16]f32, x: [16]f32) f32 {
    @setFloatMode(.strict);
    return (dot4(q[0..4].*, x[0..4].*) + dot4(q[4..8].*, x[4..8].*)) + (dot4(q[8..12].*, x[8..12].*) + dot4(q[12..16].*, x[12..16].*));
}
fn sum16(x: [16]f32) f32 {
    @setFloatMode(.strict);
    return (((x[0] + x[4]) + (x[8] + x[12])) + ((x[1] + x[5]) + (x[9] + x[13]))) +
        (((x[2] + x[6]) + (x[10] + x[14])) + ((x[3] + x[7]) + (x[11] + x[15])));
}
fn f32ToBf16(f: f32) u16 {
    const u: u32 = @bitCast(f);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}
fn writeY(dst: []u8, at: usize, v: f32, out_f32: bool) void {
    if (out_f32) std.mem.writeInt(u32, dst[at * 4 ..][0..4], @bitCast(v), .little) else std.mem.writeInt(u16, dst[at * 2 ..][0..2], f32ToBf16(v), .little);
}
fn refFwht128(block: *[128]f32) void {
    @setFloatMode(.strict);
    var v: [4][32]f32 = undefined;
    for (0..4) |q| for (0..32) |l| {
        v[q][l] = block[l + 32 * q];
    };
    var d: usize = 1;
    while (d < 32) : (d <<= 1) for (0..4) |q| {
        var nxt: [32]f32 = undefined;
        for (0..32) |l| nxt[l] = if ((l & d) != 0) (v[q][l ^ d] - v[q][l]) else (v[q][l] + v[q][l ^ d]);
        v[q] = nxt;
    };
    for (0..32) |l| {
        block[l] = (v[0][l] + v[1][l]) + (v[2][l] + v[3][l]);
        block[l + 32] = (v[0][l] - v[1][l]) + (v[2][l] - v[3][l]);
        block[l + 64] = (v[0][l] + v[1][l]) - (v[2][l] + v[3][l]);
        block[l + 96] = (v[0][l] - v[1][l]) - (v[2][l] - v[3][l]);
    }
}
pub fn refRot128In(x: []const f32, sign_in: []const u8, has_sign_in: bool, m: usize, k: usize, out: []f32) void {
    @setFloatMode(.strict);
    var blk: [128]f32 = undefined;
    for (0..m) |mi| {
        var kb: usize = 0;
        while (kb < k) : (kb += 128) {
            for (0..128) |j| {
                const c = kb + j;
                blk[j] = if (has_sign_in and c2.signBit(sign_in, c) == 1) -x[mi * k + c] else x[mi * k + c];
            }
            refFwht128(&blk);
            for (0..128) |j| out[mi * k + kb + j] = blk[j] * inv_sqrt128;
        }
    }
}
fn refReduceExact(p: []const f32, sks: usize, m: usize, n: usize, rot_out: u32, out_signs: []const u8, out_f32: bool, out_bytes: []u8) void {
    @setFloatMode(.strict);
    const total = m * n;
    if (rot_out != 128) {
        for (0..total) |gid| {
            var s: f32 = 0.0;
            for (0..sks) |sk| s += p[sk * total + gid];
            writeY(out_bytes, gid, s, out_f32);
        }
        return;
    }
    var blk: [128]f32 = undefined;
    for (0..m) |mi| {
        var nb: usize = 0;
        while (nb < n) : (nb += 128) {
            for (0..128) |j| {
                var s: f32 = 0.0;
                for (0..sks) |sk| s += p[sk * total + mi * n + nb + j];
                blk[j] = s;
            }
            refFwht128(&blk);
            for (0..128) |j| {
                const col = nb + j;
                const ov = blk[j] * inv_sqrt128;
                writeY(out_bytes, mi * n + col, if (c2.signBit(out_signs, col) == 1) -ov else ov, out_f32);
            }
        }
    }
}
fn refPlain8Exact(a: std.mem.Allocator, raw: []const u8, s_row: []const f32, x: []const f32, m: usize, n: usize, k: usize, sks: u32, rot_out: u32, out_signs: []const u8, out_f32: bool, out_bytes: []u8) !void {
    @setFloatMode(.strict);
    const sk_n: usize = @max(1, sks);
    const ch_per = ((k / 16) + sk_n - 1) / sk_n;
    const partials = try a.alloc(f32, sk_n * m * n);
    defer a.free(partials);
    for (0..n) |row| for (0..sk_n) |sk| {
        const c0 = (sk * ch_per) * 16;
        const c1 = @min(k, ((sk + 1) * ch_per) * 16);
        for (0..m) |mi| {
            var acc: [32]f32 = @splat(0.0);
            var xs: [32]f32 = @splat(0.0);
            for (0..32) |l| {
                var c = c0 + l * 16;
                while (c < c1) : (c += 512) {
                    var q16: [16]f32 = undefined;
                    var x16: [16]f32 = undefined;
                    for (0..16) |j| {
                        q16[j] = @floatFromInt(raw[row * k + c + j]);
                        x16[j] = x[mi * k + c + j];
                    }
                    acc[l] += dot16(q16, x16);
                    xs[l] += sum16(x16);
                }
            }
            var d: usize = 16;
            while (d >= 1) : (d >>= 1) {
                var na: [32]f32 = undefined;
                var nx: [32]f32 = undefined;
                for (0..32) |l| {
                    na[l] = acc[l] + acc[l ^ d];
                    nx[l] = xs[l] + xs[l ^ d];
                }
                acc = na;
                xs = nx;
            }
            partials[(sk * m + mi) * n + row] = (acc[0] - 128.0 * xs[0]) * s_row[row];
        }
    };
    if (sk_n == 1 and rot_out != 128) {
        for (0..m * n) |i| writeY(out_bytes, i, partials[i], out_f32);
    } else refReduceExact(partials, sk_n, m, n, rot_out, out_signs, out_f32, out_bytes);
}
pub fn refGemvExact(a: std.mem.Allocator, raw: []const u8, s_row: []const f32, x: []const f32, code: u32, m: usize, n: usize, k: usize, sks: u32, rot_out: u32, out_signs: []const u8, out_f32: bool, out_bytes: []u8) !void {
    @setFloatMode(.strict);
    if (code == v2.plain8_code_id) return refPlain8Exact(a, raw, s_row, x, m, n, k, sks, rot_out, out_signs, out_f32, out_bytes);
    const ce: c2.Code = @fromBackingInt(@intCast(code));
    const sp = ce.spec();
    const nt = n / 16;
    const kt = k / 16;
    const sk_n: usize = @max(1, sks);
    const tk_per = (kt + sk_n - 1) / sk_n;
    const centre: f32 = @as(f32, @floatFromInt(sp.centre256)) * (1.0 / 256.0);
    const unit: f32 = @bitCast(sp.unit_bits);
    const partials = try a.alloc(f32, sk_n * m * n);
    defer a.free(partials);
    const decoded = try a.alloc(u8, nt * kt * 256);
    defer a.free(decoded);
    const wb: usize = @as(usize, sp.W) * 4;
    for (0..kt) |tk| for (0..nt) |tn| c2.decodeTile(ce, raw[(tk * nt + tn) * wb ..][0..wb], decoded[(tk * nt + tn) * 256 ..][0..256]);
    for (0..sk_n) |sk| {
        const tk0 = @min(kt, sk * tk_per);
        const tk1 = @min(kt, tk0 + tk_per);
        for (0..nt) |tn| for (0..16) |rr| {
            const col = tn * 16 + rr;
            const sr = unit * s_row[col];
            for (0..m) |mi| {
                var acc: f32 = 0.0;
                var xs: f32 = 0.0;
                for (tk0..tk1) |tk| {
                    var q16: [16]f32 = undefined;
                    var x16: [16]f32 = undefined;
                    for (0..16) |j| {
                        q16[j] = @floatFromInt(decoded[(tk * nt + tn) * 256 + rr * 16 + j]);
                        x16[j] = x[mi * k + tk * 16 + j];
                    }
                    acc += dot16(q16, x16);
                    xs += sum16(x16);
                }
                partials[(sk * m + mi) * n + col] = (acc - centre * xs) * sr;
            }
        };
    }
    if (sk_n == 1 and rot_out != 128) {
        for (0..m * n) |i| writeY(out_bytes, i, partials[i], out_f32);
    } else refReduceExact(partials, sk_n, m, n, rot_out, out_signs, out_f32, out_bytes);
}
pub fn auditFp64Bound(a: std.mem.Allocator, raw: []const u8, s_row: []const f32, x_orig: []const f32, code: u32, m: usize, n: usize, k: usize, ri: u32, si: []const u8, ro: u32, so: []const u8, y_exact: []const f32) !f64 {
    const xr = try a.alloc(f64, m * k);
    defer a.free(xr);
    for (0..m) |mi| {
        for (0..k) |ki| xr[mi * k + ki] = if (ri == 128 and c2.signBit(si, ki) == 1) -@as(f64, x_orig[mi * k + ki]) else @as(f64, x_orig[mi * k + ki]);
        if (ri == 128) {
            var kb: usize = 0;
            while (kb < k) : (kb += 128) c2.hadamardF64(xr[mi * k + kb ..][0..128], 128, 1);
        }
    }
    const wn = try a.alloc(f64, n * k);
    defer a.free(wn);
    if (code == v2.plain8_code_id) {
        for (0..n) |ni| for (0..k) |ki| {
            wn[ni * k + ki] = (@as(f64, @floatFromInt(raw[ni * k + ki])) - 128.0) * @as(f64, s_row[ni]);
        };
    } else {
        const ce: c2.Code = @fromBackingInt(@intCast(code));
        const sp = ce.spec();
        var q: [256]u8 = undefined;
        for (0..k / 16) |tk| for (0..n / 16) |tn| {
            const off = (tk * (n / 16) + tn) * @as(usize, sp.W) * 4;
            c2.decodeTile(ce, raw[off..][0 .. @as(usize, sp.W) * 4], &q);
            for (0..16) |rr| for (0..16) |cc| {
                const row = tn * 16 + rr;
                wn[row * k + tk * 16 + cc] = (@as(f64, @floatFromInt(q[rr * 16 + cc])) - sp.centre()) * sp.unit64() * @as(f64, s_row[row]);
            };
        };
    }
    const rb = try a.alloc(f64, n);
    defer a.free(rb);
    var mx: f64 = 0.0;
    for (0..m) |mi| {
        for (0..n) |ni| {
            var acc: f64 = 0.0;
            for (0..k) |ki| acc += xr[mi * k + ki] * wn[ni * k + ki];
            rb[ni] = acc;
        }
        if (ro == 128) {
            var nb: usize = 0;
            while (nb < n) : (nb += 128) c2.hadamardF64(rb[nb..][0..128], 128, 1);
            for (0..n) |ni| if (c2.signBit(so, ni) == 1) {
                rb[ni] = -rb[ni];
            };
        }
        for (0..n) |ni| {
            const d = @abs(@as(f64, y_exact[mi * n + ni]) - rb[ni]);
            if (std.math.isFinite(d) and d > mx) mx = d;
        }
    }
    return mx;
}
pub fn equalBytes(want: []const u8, got: []const u8, out_f32: bool, allow_qnan_payload: bool) bool {
    if (std.mem.eql(u8, want, got)) return true;
    if (!allow_qnan_payload or !out_f32 or want.len != got.len) return false;
    var i: usize = 0;
    while (i < want.len) : (i += 4) {
        const w = std.mem.readInt(u32, want[i..][0..4], .little);
        const g = std.mem.readInt(u32, got[i..][0..4], .little);
        if (w == g) continue;
        const w_qn = std.math.isNan(@as(f32, @bitCast(w))) and (w & 0x7FC00000) == 0x7FC00000;
        const g_qn = std.math.isNan(@as(f32, @bitCast(g))) and (g & 0x7FC00000) == 0x7FC00000;
        if (!(w_qn and g_qn)) return false;
    }
    return true;
}
pub fn countNonFinite(bytes: []const u8, out_f32: bool) usize {
    var nf: usize = 0;
    if (out_f32) {
        for (std.mem.bytesAsSlice(f32, bytes)) |fv| if (!std.math.isFinite(fv)) {
            nf += 1;
        };
    } else for (std.mem.bytesAsSlice(u16, bytes)) |hv| if ((hv & 0x7F80) == 0x7F80) {
        nf += 1;
    };
    return nf;
}
