//! Bit-exact FITQ 2.0 Metal 3.2 decode GEMV contracts, FP64 audit, and seven adversarial controls.
const std = @import("std");
const M = @import("metal");
const plan = @import("fitq_plan");
const v2 = plan.v2;
const c2 = plan.format.codes2;
const sources = @import("kernel_sources");
const R = @import("rig.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;
const options = M.CompileOptions{ .language = M.types.languageVersion(3, 2), .math_functions = .precise };
const inv_sqrt128: f32 = 0.08838834764831845;
const v2_sha256 = [15][]const u8{
    "c5a9922f5feafe38da74f9b912735f837dc8a1525357e64a6cf4b3e1e698f161", "372e7d4abcb125ae53b9cc2e85a4945d91f59f1610f487ba39f40c5ca3b234c6", "02aa98b573a890c9c8fffa293a70e58f90108b92872a88ab3bf3d83e1e7b7e28", "992e9c5793df2bc41eae9c911e2d31acd41c494500257b2f2ac14098f9d4f6f6", "be686f918013246574560c189031a01c0e4bf990038c4ef17f5f8c8f701b1701",
    "ed3fd012903dd76d55031ba3a2da410ba3d7d26383442902e52024067baf999c", "07ac8c524bb544d8a4cef7c885c2636e80e932ce19a1f0749135fb40cdc6a184", "f9e668e159228a7c4d40eb6f8b91bd162d63ba3287af559b852038a37a12121b", "00aa0d66258d3b65020de98fef1c3773b72e4ab8afd867a2397cd0f2b05c76dd", "34fbdf441716b3c82c141cd6d9e84a7d311984729bdf569d5b9cb09007153374",
    "4eea9e7590868ffb827f4916e0fc214755cc938d8fc71e42ea2afde267236d99", "96fa36f4a473060752f4c24fea1a7bd6e5e1806b1366e85ff4aec5dcfb88b1f7", "7c6e451f62e23c4c25d4af4d51cebb0322a25122b18f75ce440932d8bfd4bfba", "3b02281d00a0df2552d8f16f109230ffd433ebf8d8afa8f1ee3d96e1a1d9e706", "be7c335ae67f6174274b5279b96172dbd51c64435f5eea4ae46796c92b6bf938",
};
fn xorshift(state: *u32) u32 {
    var x = state.*;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state.* = x;
    return x;
}
fn pipeOf(device: M.Device, lib: M.Library, sym: []const u8) !M.Pipeline {
    return M.Pipeline.init(device, lib, sym, false);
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
fn refRot128In(x: []const f32, sign_in: []const u8, has_sign_in: bool, m: usize, k: usize, out: []f32) void {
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
fn refGemvExact(a: std.mem.Allocator, raw: []const u8, s_row: []const f32, x: []const f32, code: u32, m: usize, n: usize, k: usize, sks: u32, rot_out: u32, out_signs: []const u8, out_f32: bool, out_bytes: []u8) !void {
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
fn auditFp64Bound(a: std.mem.Allocator, raw: []const u8, s_row: []const f32, x_orig: []const f32, code: u32, m: usize, n: usize, k: usize, ri: u32, si: []const u8, ro: u32, so: []const u8, y_exact: []const f32) !f64 {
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
fn equalBytes(want: []const u8, got: []const u8, out_f32: bool, allow_qnan_payload: bool) bool {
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
fn countNonFinite(bytes: []const u8, out_f32: bool) usize {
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
const CaseCfg = struct {
    code: u32,
    m: usize,
    dr: u32,
    n: usize,
    k: usize,
    sk: u32,
    ri: u32 = 1,
    ro: u32 = 1,
    ow: usize = 0,
    ox: usize = 0,
    out_f32: bool = true,
    corrupt_scale: bool = false,
    repeats: usize = 1,
    zero_output: bool = false,
    non_finite: bool = false,
    stress_cancel: bool = false,
    shared_backing: bool = false,
};
fn runCase(a: std.mem.Allocator, device: M.Device, lib_g: M.Library, r: *R.Rig, cfg: CaseCfg, out_copy: ?[]u8, fp64_max: *f64) !bool {
    r.reset();
    const s_row = try a.alloc(f32, cfg.n);
    defer a.free(s_row);
    for (s_row, 0..) |*v, i| v.* = if (cfg.stress_cancel) 1.0 else 0.02 + 0.001 * @as(f32, @floatFromInt((i * 13) % 37));
    const raw = try a.alloc(u8, @intCast(try v2.payloadBytes(@intCast(cfg.n), @intCast(cfg.k), cfg.code)));
    defer a.free(raw);
    var st_w: u32 = 0xA1B20001 +% cfg.code *% 31;
    for (raw) |*b| b.* = @truncate(xorshift(&st_w) >> 16);
    const x = try a.alloc(f32, cfg.m * cfg.k);
    defer a.free(x);
    var st: u32 = 0x55667788;
    for (x, 0..) |*v, i| v.* = if (cfg.stress_cancel) (if (i % cfg.k == 0) 65504.0 else if (i % cfg.k == 1) 0.25 else if (i % cfg.k == cfg.k - 1) -65504.0 else 0.0) else @as(f32, @floatFromInt(@as(i32, @intCast(xorshift(&st) & 0xFFFF)) - 32768)) / 32768.0;
    if (cfg.non_finite) {
        x[19 * 16 + 7] = @bitCast(@as(u32, 0x7FC01234));
        if (cfg.k >= 512) x[23 + 64] = std.math.inf(f32);
        if (cfg.k >= 128) {
            x[37] = -std.math.inf(f32);
            x[5] = @bitCast(@as(u32, 0x7F800001));
        }
        s_row[3] = std.math.inf(f32);
        s_row[7] = @bitCast(@as(u32, 0x7FC00042));
    }
    const si_bytes = try a.alloc(u8, @intCast(try v2.signBytes(cfg.k)));
    const so_bytes = try a.alloc(u8, @intCast(try v2.signBytes(cfg.n)));
    defer a.free(si_bytes);
    defer a.free(so_bytes);
    for (si_bytes) |*b| b.* = @truncate(xorshift(&st) >> 8);
    for (so_bytes) |*b| b.* = @truncate(xorshift(&st) >> 8);
    const x_eff = try a.dupe(f32, x);
    defer a.free(x_eff);
    if (cfg.ri == 128) refRot128In(x, si_bytes, true, cfg.m, cfg.k, x_eff);
    const out_bytes = cfg.m * cfg.n * (if (cfg.out_f32) @as(usize, 4) else 2);
    const want = try a.alloc(u8, out_bytes);
    defer a.free(want);
    try refGemvExact(a, raw, s_row, x_eff, cfg.code, cfg.m, cfg.n, cfg.k, cfg.sk, cfg.ro, so_bytes, cfg.out_f32, want);
    if (cfg.out_f32 and !cfg.non_finite and !cfg.corrupt_scale and !cfg.stress_cancel) {
        const d64 = try auditFp64Bound(a, raw, s_row, x, cfg.code, cfg.m, cfg.n, cfg.k, cfg.ri, si_bytes, cfg.ro, so_bytes, @alignCast(std.mem.bytesAsSlice(f32, want)));
        if (d64 > fp64_max.*) fp64_max.* = d64;
    }
    if (cfg.corrupt_scale) s_row[0] *= 1.5;
    const wp = try a.alloc(u8, raw.len + cfg.ow);
    const xp = try a.alloc(u8, x.len * 4 + cfg.ox);
    defer a.free(wp);
    defer a.free(xp);
    @memset(wp, 0xEE);
    @memcpy(wp[cfg.ow..][0..raw.len], raw);
    @memset(xp, 0xDD);
    @memcpy(xp[cfg.ox..][0 .. x.len * 4], std.mem.sliceAsBytes(x));
    const rw = try r.input(wp);
    const rs = try r.input(std.mem.sliceAsBytes(s_row));
    const rx = try r.input(xp);
    const rsi = try r.input(si_bytes);
    const rso = try r.input(so_bytes);
    const rxr = try r.scratch(x.len * 4);
    var rp: R.Ref = undefined;
    var ry: R.Ref = undefined;
    var w_ref: R.Ref = .{ .buf = rw.buf, .off = rw.off + cfg.ow };
    var x_ref: R.Ref = .{ .buf = rx.buf, .off = rx.off + cfg.ox };
    if (cfg.shared_backing) {
        const seg = 256 * 1024;
        const pool = try r.output(seg * 4);
        w_ref = .{ .buf = pool.buf, .off = pool.off };
        x_ref = .{ .buf = pool.buf, .off = pool.off + seg };
        rp = .{ .buf = pool.buf, .off = pool.off + seg * 2 };
        ry = .{ .buf = pool.buf, .off = pool.off + seg * 3 };
        @memcpy(pool.buf.contents()[w_ref.off..][0..raw.len], raw);
        @memcpy(pool.buf.contents()[x_ref.off..][0 .. x.len * 4], std.mem.sliceAsBytes(x));
    } else {
        rp = try r.scratch(@max(1, @as(usize, cfg.sk)) * cfg.m * cfg.n * 4);
        ry = try r.output(out_bytes);
        if (cfg.zero_output) @memset(r.bytes(ry, out_bytes), 0);
    }
    const args = v2.GemvArgs{ .n = @intCast(cfg.n), .k = @intCast(cfg.k), .rows = @intCast(cfg.m), .rot_out = cfg.ro, .has_out_signs = @intFromBool(cfg.ro == 128), .out_f32 = @intFromBool(cfg.out_f32), .split_k = cfg.sk, .code = cfg.code };
    const pg = try pipeOf(device, lib_g, try v2.gemvKernel(args.code, cfg.dr, args.split_k));
    defer pg.deinit();
    const pr = try pipeOf(device, lib_g, if (cfg.ro == 128) "tf_fitq2_gemv_reduce_sk_rot128" else "tf_fitq2_gemv_reduce_sk");
    defer pr.deinit();
    const pin = try pipeOf(device, lib_g, "tf_fitq2_rot128_in");
    defer pin.deinit();
    const before = try a.dupe(u8, try r.inputBytes());
    defer a.free(before);
    const need_post = (args.split_k > 1 or cfg.ro == 128);
    var first_got: ?[]u8 = null;
    defer if (first_got) |fg| a.free(fg);
    for (0..cfg.repeats) |_| {
        const pass = r.begin();
        var xg = x_ref;
        if (cfg.ri == 128) {
            try v2.encodeRot128In(pass.e, pin, x_ref, rsi, rxr, @intCast(cfg.m), @intCast(cfg.k), 1, M.Size.of(128, 1, 1));
            xg = rxr;
        }
        var gargs = args;
        if (need_post) gargs.out_f32 = 1;
        try v2.encodeGemvG1(pass.e, pg, w_ref, rs, xg, if (need_post) rp else ry, rp, gargs, v2.gemvGridX(@intCast(cfg.n), cfg.dr, gargs.code), M.Size.of(128, 1, 1));
        if (need_post) try v2.encodeReduce(pass.e, pr, pr, rp, rso, ry, args, M.Size.of(128, 1, 1));
        try r.finish(pass);
        if (!try r.intact()) return error.FitqGuard;
        if (!std.mem.eql(u8, before, try r.inputBytes())) return false;
        const got = r.bytes(ry, out_bytes);
        if (first_got == null) first_got = try a.dupe(u8, got) else if (!std.mem.eql(u8, first_got.?, got)) return false;
        if (!equalBytes(want, got, cfg.out_f32, cfg.non_finite)) return false;
        if (cfg.non_finite and countNonFinite(got, cfg.out_f32) == 0) return false;
        if (out_copy) |dst| @memcpy(dst, got);
    }
    return true;
}
fn checkSha(a: std.mem.Allocator, r: *R.Rig, pipe: M.Pipeline, code: u32, off_t: usize, off_o: usize, corrupt: bool) !bool {
    r.reset();
    const ntiles: usize = 256;
    const in_bytes = try a.alloc(u8, ntiles * v2.specs[code].W * 4 + off_t);
    defer a.free(in_bytes);
    @memset(in_bytes, 0xCC);
    var st: u32 = 0x12345678;
    for (0..ntiles * v2.specs[code].W) |i| std.mem.writeInt(u32, in_bytes[off_t + i * 4 ..][0..4], xorshift(&st), .little);
    if (corrupt) in_bytes[off_t + 3] ^= 1;
    const tin = try r.input(in_bytes);
    const out = try r.output(ntiles * 256 + off_o);
    const pass = r.begin();
    pass.e.setPipeline(pipe);
    pass.e.setBuffer(tin.buf, tin.off + off_t, 0);
    pass.e.setBuffer(out.buf, out.off + off_o, 1);
    pass.e.setValue(code, 2);
    pass.e.setValue(@as(u32, ntiles), 3);
    pass.e.dispatchGroups(M.Size.of(2, 1, 1), M.Size.of(128, 1, 1));
    try r.finish(pass);
    if (!try r.intact()) return error.FitqGuard;
    var dig: [32]u8 = undefined;
    Sha256.hash(out.buf.contents()[out.off + off_o ..][0 .. ntiles * 256], &dig, .{});
    const hex = std.fmt.bytesToHex(dig, .lower);
    return std.mem.eql(u8, &hex, v2_sha256[code]);
}
fn isErr(res: anytype, want: anyerror) bool {
    return if (res) |_| false else |e| e == want;
}
fn checkAliasRefusals(device: M.Device, lib_g: M.Library, r: *R.Rig) !bool {
    r.reset();
    const pool = try r.output(65536);
    @memset(pool.buf.contents()[pool.off..][0..65536], 0);
    const rw: R.Ref, const rs: R.Ref = .{ .{ .buf = pool.buf, .off = pool.off }, .{ .buf = pool.buf, .off = pool.off + 8192 } };
    const rx: R.Ref, const rx_ov: R.Ref = .{ .{ .buf = pool.buf, .off = pool.off + 8704 }, .{ .buf = pool.buf, .off = pool.off + 8960 } };
    const ry: R.Ref, const rp: R.Ref = .{ .{ .buf = pool.buf, .off = pool.off + 16384 }, .{ .buf = pool.buf, .off = pool.off + 24576 } };
    @memset(pool.buf.contents()[rx.off..][0..512], 0xA5);
    var before: [512]u8 = undefined;
    @memcpy(&before, pool.buf.contents()[rx.off..][0..512]);
    const pg1, const pg2 = .{ try pipeOf(device, lib_g, try v2.gemvKernel(10, 1, 1)), try pipeOf(device, lib_g, try v2.gemvKernel(10, 1, 2)) };
    const pr, const pin = .{ try pipeOf(device, lib_g, "tf_fitq2_gemv_reduce_sk"), try pipeOf(device, lib_g, "tf_fitq2_rot128_in") };
    defer for ([_]M.Pipeline{ pg1, pg2, pr, pin }) |p| p.deinit();
    const ga0 = v2.GemvArgs{ .n = 128, .k = 128, .rows = 1, .rot_out = 1, .has_out_signs = 0, .out_f32 = 1, .split_k = 0, .code = 10 };
    const ga1 = v2.GemvArgs{ .n = 128, .k = 128, .rows = 1, .rot_out = 1, .has_out_signs = 0, .out_f32 = 1, .split_k = 1, .code = 10 };
    const ga2 = v2.GemvArgs{ .n = 128, .k = 128, .rows = 1, .rot_out = 1, .has_out_signs = 0, .out_f32 = 1, .split_k = 2, .code = 10 };
    const tg = M.Size.of(128, 1, 1);
    const pass = r.begin();
    const ok0 = isErr(v2.gemvKernel(10, 1, 0), error.InvalidSplitK) and isErr(v2.encodeGemvG1(pass.e, pg1, rw, rs, rx, ry, rp, ga0, 1, tg), error.InvalidSplitK) and isErr(v2.encodeReduce(pass.e, pr, pr, rp, rs, ry, ga0, tg), error.InvalidSplitK);
    const ok1 = isErr(v2.encodeGemvG1(pass.e, pg1, rw, rs, rx, rx, rp, ga1, 1, tg), error.AliasedBuffer) and isErr(v2.encodeGemvG1(pass.e, pg1, rw, rs, rx, rx_ov, rp, ga1, 1, tg), error.AliasedBuffer);
    try v2.encodeGemvG1(pass.e, pg1, rw, rs, rx, ry, rp, ga1, 1, tg);
    const ok2 = isErr(v2.encodeGemvG1(pass.e, pg2, rw, rs, rx, ry, rx, ga2, 1, tg), error.AliasedBuffer) and isErr(v2.encodeGemvG1(pass.e, pg2, rw, rs, rx, ry, rx_ov, ga2, 1, tg), error.AliasedBuffer);
    try v2.encodeGemvG1(pass.e, pg2, rw, rs, rx, ry, rp, ga2, 1, tg);
    const ok_rr = isErr(v2.encodeRot128In(pass.e, pin, rx, rs, rx, 1, 128, 0, tg), error.AliasedBuffer) and isErr(v2.encodeReduce(pass.e, pr, pr, rp, rs, rp, ga1, tg), error.AliasedBuffer);
    try r.finish(pass);
    return ok0 and ok1 and ok2 and ok_rr and (try r.intact()) and std.mem.eql(u8, &before, pool.buf.contents()[rx.off..][0..512]);
}
fn compileCtl(a: std.mem.Allocator, device: M.Device, def: []const u8) !M.Library {
    const src = try std.mem.concat(a, u8, &.{ def, sources.core_fitq2_gemv });
    defer a.free(src);
    return M.Library.fromSource(device, src, options);
}
fn checkRawAliasTrips(a: std.mem.Allocator, device: M.Device, lib_g: M.Library, r: *R.Rig) !bool {
    r.reset();
    var x: [128]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @floatFromInt(i + 1);
    const rx = try r.input(std.mem.sliceAsBytes(&x));
    const rsi = try r.input(&@as([16]u8, @splat(0)));
    const before = try a.dupe(u8, try r.inputBytes());
    defer a.free(before);
    const pin = try pipeOf(device, lib_g, "tf_fitq2_rot128_in");
    defer pin.deinit();
    const pass = r.begin();
    pass.e.setPipeline(pin);
    pass.e.setBuffer(rx.buf, rx.off, 0);
    pass.e.setBuffer(rsi.buf, rsi.off, 1);
    pass.e.setBuffer(rx.buf, rx.off, 2);
    pass.e.setValue([4]u32{ 1, 128, 0, 0 }, 3);
    pass.e.dispatchGroups(M.Size.of(1, 1, 1), M.Size.of(128, 1, 1));
    try r.finish(pass);
    return !std.mem.eql(u8, before, try r.inputBytes());
}
pub fn run(a: std.mem.Allocator, device: M.Device, queue: M.Queue, only: ?[]const u8) !void {
    if (only) |s| if (std.mem.indexOf(u8, "Metal FITQ", s) == null and std.mem.indexOf(u8, s, "fitq") == null) return;
    const lib_g = try M.Library.fromSource(device, sources.core_fitq2_gemv, options);
    defer lib_g.deinit();
    const lib_f16 = try compileCtl(a, device, "#define TF_FQ2_CTL_F16_ACC 1\n");
    const lib_nf = try compileCtl(a, device, "#define TF_FQ2_CTL_FLUSH_NF 1\n");
    const lib_rep = try compileCtl(a, device, "#define TF_FQ2_CTL_BAD_REPEAT 1\n");
    const lib_mut = try compileCtl(a, device, "#define TF_FQ2_CTL_MUTATE_IN 1\n");
    defer lib_f16.deinit();
    defer lib_nf.deinit();
    defer lib_rep.deinit();
    defer lib_mut.deinit();
    var r: R.Rig = .{ .a = a, .device = device, .queue = queue };
    defer r.deinit();
    var passed: usize = 0;
    var failed: usize = 0;
    var caught: usize = 0;
    var fp64_max: f64 = 0.0;
    const p_unp = try pipeOf(device, lib_g, "tf_fitq2_unpack_tiles");
    defer p_unp.deinit();
    for (0..15) |ci| {
        if (try checkSha(a, &r, p_unp, @intCast(ci), 0, 0, false)) passed += 1 else failed += 1;
    }
    for ([_][2]usize{ .{ 4, 4 }, .{ 8, 8 }, .{ 12, 12 } }) |offs| {
        if (try checkSha(a, &r, p_unp, 10, offs[0], offs[1], false)) passed += 1 else failed += 1;
    }
    if (failed == 0) std.debug.print("PASS exact FITQ2 unpack: 15/15 SHA-256 + misaligned (+4/+8/+12) witnesses\n", .{});
    const f_mat = failed;
    const cases = [_]CaseCfg{
        .{ .code = 0, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 4 },                                          .{ .code = 1, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 2 },
        .{ .code = 2, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1 },                                          .{ .code = 3, .m = 4, .dr = 4, .n = 144, .k = 144, .sk = 2 },
        .{ .code = 4, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 4, .ri = 128, .ro = 128 },                    .{ .code = 5, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 4 },
        .{ .code = 6, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1 },                                          .{ .code = 6, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 4, .out_f32 = false },
        .{ .code = 6, .m = 2, .dr = 2, .n = 256, .k = 256, .sk = 2, .ri = 128, .ro = 128 },                    .{ .code = 6, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 4, .out_f32 = false },
        .{ .code = 7, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 2 },                                          .{ .code = 8, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1, .ow = 4, .ox = 4 },
        .{ .code = 8, .m = 2, .dr = 2, .n = 256, .k = 256, .sk = 4 },                                          .{ .code = 8, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 4, .ri = 128, .ro = 128 },
        .{ .code = 9, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1, .ri = 128, .ro = 128 },                    .{ .code = 9, .m = 2, .dr = 2, .n = 256, .k = 256, .sk = 2 },
        .{ .code = 9, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 4, .out_f32 = false },                        .{ .code = 10, .m = 1, .dr = 1, .n = 144, .k = 144, .sk = 1, .ow = 8, .ox = 12 },
        .{ .code = 10, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 4, .ri = 128, .ro = 128, .out_f32 = false }, .{ .code = 10, .m = 2, .dr = 2, .n = 256, .k = 256, .sk = 4 },
        .{ .code = 10, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 4, .repeats = 5 },                           .{ .code = 10, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 2, .shared_backing = true },
        .{ .code = 10, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1, .stress_cancel = true },                  .{ .code = 11, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 2 },
        .{ .code = 12, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 4 },                                         .{ .code = 12, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 2, .out_f32 = false },
        .{ .code = 13, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 4 },                                         .{ .code = 14, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 2 },
        .{ .code = 14, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 4 },                                         .{ .code = 15, .m = 1, .dr = 1, .n = 256, .k = 512, .sk = 1, .ri = 128, .ro = 128, .ow = 1, .ox = 4 },
        .{ .code = 15, .m = 2, .dr = 2, .n = 256, .k = 512, .sk = 2, .out_f32 = false },                       .{ .code = 15, .m = 4, .dr = 4, .n = 144, .k = 512, .sk = 4 },
    };
    for (cases) |tc| if (try runCase(a, device, lib_g, &r, tc, null, &fp64_max)) {
        passed += 1;
    } else {
        failed += 1;
        std.debug.print("FAIL exact FITQ2 code={d} m={d} sk={d} f32={any}\n", .{ tc.code, tc.m, tc.sk, tc.out_f32 });
    };
    if (failed == f_mat) std.debug.print("PASS exact FITQ2 15-code+plain8 matrix: {d} cases bit-exact (max_abs=0.0)\n", .{cases.len});
    const f_inv = failed;
    for ([_]u32{ 6, 8, 9, 10, 12, 14, 15 }) |cd| {
        const sk = v2.chooseSplitK(256, 512);
        const y1 = try a.alloc(u8, 1024);
        const y2 = try a.alloc(u8, 2048);
        const y4 = try a.alloc(u8, 4096);
        defer a.free(y1);
        defer a.free(y2);
        defer a.free(y4);
        const ok1 = try runCase(a, device, lib_g, &r, .{ .code = cd, .m = 1, .dr = 1, .n = 256, .k = 512, .sk = sk }, y1, &fp64_max);
        const ok2 = try runCase(a, device, lib_g, &r, .{ .code = cd, .m = 2, .dr = 2, .n = 256, .k = 512, .sk = sk }, y2, &fp64_max);
        const ok4 = try runCase(a, device, lib_g, &r, .{ .code = cd, .m = 4, .dr = 4, .n = 256, .k = 512, .sk = sk }, y4, &fp64_max);
        if (ok1 and ok2 and ok4 and std.mem.eql(u8, y1, y2[0..1024]) and std.mem.eql(u8, y2, y4[0..2048])) passed += 1 else {
            failed += 1;
            std.debug.print("FAIL exact FITQ2 row-invariance code={d}\n", .{cd});
        }
    }
    if (failed == f_inv) std.debug.print("PASS exact FITQ2 row-invariance: M=1,2,4 byte-identical per row across fq2..fq6+plain8\n", .{});
    const f_nf = failed;
    const nf1 = try runCase(a, device, lib_g, &r, .{ .code = 10, .m = 1, .dr = 1, .n = 256, .k = 512, .sk = 2, .ri = 128, .ro = 128, .non_finite = true }, null, &fp64_max);
    const nf2 = try runCase(a, device, lib_g, &r, .{ .code = 15, .m = 1, .dr = 1, .n = 256, .k = 512, .sk = 1, .out_f32 = false, .non_finite = true }, null, &fp64_max);
    if (nf1 and nf2) passed += 1 else {
        failed += 1;
        std.debug.print("FAIL exact FITQ2 non-finite parity\n", .{});
    }
    if (failed == f_nf) std.debug.print("PASS exact FITQ2 non-finite: NaN/sNaN/+Inf/-Inf parity (BF16 bit-exact, FP32 qNaN canonical)\n", .{});
    const f_al = failed;
    if (try checkAliasRefusals(device, lib_g, &r)) passed += 1 else {
        failed += 1;
        std.debug.print("FAIL exact FITQ2 alias refusals\n", .{});
    }
    if (failed == f_al) std.debug.print("PASS exact FITQ2 alias: overlapping ranges refused, adjacent sub-buffers bit-exact\n", .{});
    if (!try checkSha(a, &r, p_unp, 10, 0, 0, true)) {
        caught += 1;
        std.debug.print("CONTROL FITQ2 unpack_corrupt_word: red as planted\n", .{});
    }
    if (!try runCase(a, device, lib_g, &r, .{ .code = 10, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1, .corrupt_scale = true }, null, &fp64_max)) {
        caught += 1;
        std.debug.print("CONTROL FITQ2 gemv_corrupt_scale: red as planted\n", .{});
    }
    if (!try runCase(a, device, lib_rep, &r, .{ .code = 10, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1, .repeats = 5, .zero_output = true }, null, &fp64_max)) {
        caught += 1;
        std.debug.print("CONTROL FITQ2 repeat: red as planted\n", .{});
    }
    if (!try runCase(a, device, lib_mut, &r, .{ .code = 10, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1 }, null, &fp64_max)) {
        caught += 1;
        std.debug.print("CONTROL FITQ2 immutable-input: red as planted\n", .{});
    }
    if (try checkRawAliasTrips(a, device, lib_g, &r)) {
        caught += 1;
        std.debug.print("CONTROL FITQ2 alias: red as planted\n", .{});
    }
    if (!try runCase(a, device, lib_nf, &r, .{ .code = 15, .m = 1, .dr = 1, .n = 256, .k = 512, .sk = 1, .out_f32 = false, .non_finite = true }, null, &fp64_max)) {
        caught += 1;
        std.debug.print("CONTROL FITQ2 non-finite: red as planted\n", .{});
    }
    if (!try runCase(a, device, lib_f16, &r, .{ .code = 10, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1, .stress_cancel = true }, null, &fp64_max)) {
        caught += 1;
        std.debug.print("CONTROL FITQ2 accumulator: red as planted\n", .{});
    }
    std.debug.print("AUDIT FITQ2 FP64 bound (decoupled): max |y_f32_exact - y_f64_ref| = {e}\n", .{fp64_max});
    std.debug.print("SUMMARY FITQ2: {d} passed, {d} failed, {d}/7 controls red as planted\n", .{ passed, failed, caught });
    if (failed != 0 or caught != 7) return error.Fitq2ContractFailed;
}
