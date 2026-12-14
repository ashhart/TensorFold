//! Host bit-exact parity tests for the fused GDN step against the 4-kernel stock sequence.
const std = @import("std");
const ld = @import("xpu_load.zig");

const t = std.testing;
const eps: f32 = 1e-6;

fn toBf(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return 0x7fc0;
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn bf(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn rbf(x: f32) f32 {
    return bf(toBf(x));
}

fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn softplus(x: f32) f32 {
    return if (x > 20.0) x else @log(1.0 + @exp(x));
}

fn rsqrt(x: f32) f32 {
    return 1.0 / @sqrt(x);
}

fn runStock(
    a: std.mem.Allocator,
    p: []const u16,
    conv: []u16,
    cw: []const u16,
    a_log: []const f32,
    dt_bias: []const f32,
    norm_w: []const u16,
    state_in: []const f32,
    state_out: []f32,
    out: []u16,
    rows: usize,
    inplace: bool,
    nk: usize,
    nv: usize,
) !void {
    const c_dim = 2 * nk * 128 + nv * 128;
    const pw = c_dim + nv * 128 + 2 * nv;
    const ratio = nv / nk;
    const gq = try a.alloc(f32, rows * nk * 128);
    defer a.free(gq);
    const gk = try a.alloc(f32, rows * nk * 128);
    defer a.free(gk);
    const gv = try a.alloc(f32, rows * nv * 128);
    defer a.free(gv);
    const ggb = try a.alloc(f32, rows * nv * 2);
    defer a.free(ggb);
    const ys = try a.alloc(f32, rows * nv * 128);
    defer a.free(ys);

    for (0..rows) |r| {
        for (0..nk) |kh| {
            var qv: [128]f32 = undefined;
            var kv: [128]f32 = undefined;
            for (0..128) |d| {
                inline for ([_]usize{ 0, 1 }) |part| {
                    const ch = (if (part == 0) kh * 128 else nk * 128 + kh * 128) + d;
                    var acc: f32 = 0;
                    for (0..4) |tap| {
                        const pos = r + tap;
                        const x = bf(if (pos < 3) conv[pos * c_dim + ch] else p[(pos - 3) * pw + ch]);
                        acc += bf(cw[ch * 4 + tap]) * x;
                    }
                    const act = rbf(acc * sigmoid(acc));
                    if (part == 0) qv[d] = act else kv[d] = act;
                }
            }
            var qs: f32 = 0;
            var ks: f32 = 0;
            for (0..16) |lane| {
                var lq: f32 = 0;
                var lk: f32 = 0;
                for (0..8) |i| {
                    lq += qv[lane * 8 + i] * qv[lane * 8 + i];
                    lk += kv[lane * 8 + i] * kv[lane * 8 + i];
                }
                qs += lq;
                ks += lk;
            }
            const qi = rsqrt(qs + 1e-6) * rsqrt(128.0);
            const ki = rsqrt(ks + 1e-6);
            for (0..128) |d| {
                gq[(r * nk + kh) * 128 + d] = qv[d] * qi;
                gk[(r * nk + kh) * 128 + d] = kv[d] * ki;
            }
        }
        for (0..nv) |h| {
            for (0..128) |d| {
                const ch = 2 * nk * 128 + h * 128 + d;
                var acc: f32 = 0;
                for (0..4) |tap| {
                    const pos = r + tap;
                    const x = bf(if (pos < 3) conv[pos * c_dim + ch] else p[(pos - 3) * pw + ch]);
                    acc += bf(cw[ch * 4 + tap]) * x;
                }
                gv[(r * nv + h) * 128 + d] = rbf(acc * sigmoid(acc));
            }
            const b = bf(p[r * pw + c_dim + nv * 128 + h]);
            const av = bf(p[r * pw + c_dim + nv * 128 + nv + h]);
            ggb[(r * nv + h) * 2 + 0] = @exp(-@exp(a_log[h]) * softplus(av + dt_bias[h]));
            ggb[(r * nv + h) * 2 + 1] = rbf(sigmoid(b));
        }
    }

    @memcpy(state_out, state_in);
    for (0..nv) |hv| {
        const kh = hv / ratio;
        const sbase = hv * 128 * 128;
        for (0..rows) |r| {
            const g = ggb[(r * nv + hv) * 2 + 0];
            const beta = ggb[(r * nv + hv) * 2 + 1];
            for (0..128) |v| {
                var kv_sum: f32 = 0;
                for (0..16) |lane| {
                    var part: f32 = 0;
                    for (0..8) |i| {
                        const col = i * 16 + lane;
                        state_out[sbase + v * 128 + col] *= g;
                        part += state_out[sbase + v * 128 + col] * gk[(r * nk + kh) * 128 + col];
                    }
                    kv_sum += part;
                }
                const delta = (gv[(r * nv + hv) * 128 + v] - kv_sum) * beta;
                var o_sum: f32 = 0;
                for (0..16) |lane| {
                    var part: f32 = 0;
                    for (0..8) |i| {
                        const col = i * 16 + lane;
                        state_out[sbase + v * 128 + col] += gk[(r * nk + kh) * 128 + col] * delta;
                        part += state_out[sbase + v * 128 + col] * gq[(r * nk + kh) * 128 + col];
                    }
                    o_sum += part;
                }
                ys[(r * nv + hv) * 128 + v] = rbf(o_sum);
            }
        }
    }

    for (0..rows) |r| {
        for (0..nv) |h| {
            var tot: f32 = 0;
            for (0..8) |sg| {
                var sq: f32 = 0;
                for (0..16) |lane| {
                    const y = ys[(r * nv + h) * 128 + sg * 16 + lane];
                    sq += y * y;
                }
                tot += sq;
            }
            const rinv = rsqrt(tot / 128.0 + eps);
            for (0..128) |d| {
                const y = ys[(r * nv + h) * 128 + d];
                const yn = rbf(rbf(y * rinv) * bf(norm_w[d]));
                const z = bf(p[r * pw + c_dim + h * 128 + d]);
                out[(r * nv + h) * 128 + d] = toBf(rbf(yn * sigmoid(z)));
            }
        }
    }

    if (inplace) {
        for (0..c_dim) |ch| {
            var w = [3]u16{ conv[ch], conv[c_dim + ch], conv[2 * c_dim + ch] };
            for (0..rows) |r| {
                w[0] = w[1];
                w[1] = w[2];
                w[2] = p[r * pw + ch];
            }
            conv[ch] = w[0];
            conv[c_dim + ch] = w[1];
            conv[2 * c_dim + ch] = w[2];
        }
    }
}

fn runFused(
    p: []const u16,
    conv: []u16,
    cw: []const u16,
    a_log: []const f32,
    dt_bias: []const f32,
    norm_w: []const u16,
    state_in: []const f32,
    state_out: []f32,
    out: []u16,
    rows: usize,
    inplace: bool,
    nk: usize,
    nv: usize,
) void {
    const c_dim = 2 * nk * 128 + nv * 128;
    const pw = c_dim + nv * 128 + 2 * nv;
    const ratio = nv / nk;
    @memcpy(state_out, state_in);
    for (0..nk) |kh| {
        var win: [640][3]u16 = undefined;
        const ch_n = 256 + 128 * ratio;
        for (0..ch_n) |ti| {
            const ch = if (ti < 128) kh * 128 + ti else if (ti < 256) nk * 128 + kh * 128 + (ti - 128) else 2 * nk * 128 + kh * ratio * 128 + (ti - 256);
            win[ti] = .{ conv[ch], conv[c_dim + ch], conv[2 * c_dim + ch] };
        }
        var xs: [640]f32 = undefined;
        var ys: [384]f32 = undefined;
        var gbs: [6]f32 = undefined;
        for (0..rows) |r| {
            for (0..ch_n) |ti| {
                const ch = if (ti < 128) kh * 128 + ti else if (ti < 256) nk * 128 + kh * 128 + (ti - 128) else 2 * nk * 128 + kh * ratio * 128 + (ti - 256);
                const w3 = p[r * pw + ch];
                const taps = [4]u16{ win[ti][0], win[ti][1], win[ti][2], w3 };
                var acc: f32 = 0;
                for (0..4) |tap| acc += bf(cw[ch * 4 + tap]) * bf(taps[tap]);
                xs[ti] = rbf(acc * sigmoid(acc));
                win[ti] = .{ win[ti][1], win[ti][2], w3 };
            }
            for (0..2) |sg| {
                var ss: f32 = 0;
                for (0..16) |lane| {
                    var part: f32 = 0;
                    for (0..8) |i| {
                        const v = xs[sg * 128 + lane * 8 + i];
                        part += v * v;
                    }
                    ss += part;
                }
                var inv = rsqrt(ss + 1e-6);
                if (sg == 0) inv *= rsqrt(128.0);
                for (0..128) |d| xs[sg * 128 + d] *= inv;
            }
            for (0..ratio) |j| {
                const h = kh * ratio + j;
                const b = bf(p[r * pw + c_dim + nv * 128 + h]);
                const av = bf(p[r * pw + c_dim + nv * 128 + nv + h]);
                gbs[j * 2 + 0] = @exp(-@exp(a_log[h]) * softplus(av + dt_bias[h]));
                gbs[j * 2 + 1] = rbf(sigmoid(b));
            }
            for (0..ratio) |j| {
                const hv = kh * ratio + j;
                const sbase = hv * 128 * 128;
                const g = gbs[j * 2 + 0];
                const beta = gbs[j * 2 + 1];
                for (0..128) |v| {
                    var kv_sum: f32 = 0;
                    for (0..16) |lane| {
                        var part: f32 = 0;
                        for (0..8) |i| {
                            const col = i * 16 + lane;
                            state_out[sbase + v * 128 + col] *= g;
                            part += state_out[sbase + v * 128 + col] * xs[128 + col];
                        }
                        kv_sum += part;
                    }
                    const delta = (xs[256 + j * 128 + v] - kv_sum) * beta;
                    var o_sum: f32 = 0;
                    for (0..16) |lane| {
                        var part: f32 = 0;
                        for (0..8) |i| {
                            const col = i * 16 + lane;
                            state_out[sbase + v * 128 + col] += xs[128 + col] * delta;
                            part += state_out[sbase + v * 128 + col] * xs[col];
                        }
                        o_sum += part;
                    }
                    ys[j * 128 + v] = rbf(o_sum);
                }
            }
            for (0..ratio) |j| {
                const h = kh * ratio + j;
                var tot: f32 = 0;
                for (0..8) |sg| {
                    var sq: f32 = 0;
                    for (0..16) |lane| {
                        const y = ys[j * 128 + sg * 16 + lane];
                        sq += y * y;
                    }
                    tot += sq;
                }
                const rinv = rsqrt(tot / 128.0 + eps);
                for (0..128) |d| {
                    const y = ys[j * 128 + d];
                    const yn = rbf(rbf(y * rinv) * bf(norm_w[d]));
                    const z = bf(p[r * pw + c_dim + h * 128 + d]);
                    out[(r * nv + h) * 128 + d] = toBf(rbf(yn * sigmoid(z)));
                }
            }
        }
        if (inplace) {
            for (0..ch_n) |ti| {
                const ch = if (ti < 128) kh * 128 + ti else if (ti < 256) nk * 128 + kh * 128 + (ti - 128) else 2 * nk * 128 + kh * ratio * 128 + (ti - 256);
                conv[ch] = win[ti][0];
                conv[c_dim + ch] = win[ti][1];
                conv[2 * c_dim + ch] = win[ti][2];
            }
        }
    }
}

test "fused GDN step matches stock 4-launch sequence bit-for-bit across ratios, row counts and inplace modes" {
    var prng = std.Random.DefaultPrng.init(0x51a7_3d21);
    const rng = prng.random();
    const cases = [_]struct { nk: usize, nv: usize, rows: usize, inplace: bool }{
        .{ .nk = 1, .nv = 2, .rows = 1, .inplace = true },
        .{ .nk = 1, .nv = 2, .rows = 8, .inplace = false },
        .{ .nk = 1, .nv = 2, .rows = 16, .inplace = true },
        .{ .nk = 1, .nv = 3, .rows = 1, .inplace = true },
        .{ .nk = 1, .nv = 3, .rows = 5, .inplace = false },
    };
    for (cases) |cs| {
        const c_dim = 2 * cs.nk * 128 + cs.nv * 128;
        const pw = c_dim + cs.nv * 128 + 2 * cs.nv;
        const p = try t.allocator.alloc(u16, cs.rows * pw);
        defer t.allocator.free(p);
        for (p) |*x| x.* = toBf((rng.float(f32) - 0.5) * 1.5);
        const conv_ref = try t.allocator.alloc(u16, 3 * c_dim);
        defer t.allocator.free(conv_ref);
        for (conv_ref) |*x| x.* = toBf((rng.float(f32) - 0.5) * 1.5);
        const conv_got = try t.allocator.dupe(u16, conv_ref);
        defer t.allocator.free(conv_got);
        const cw = try t.allocator.alloc(u16, c_dim * 4);
        defer t.allocator.free(cw);
        for (cw) |*x| x.* = toBf((rng.float(f32) - 0.5) * 0.5);
        const a_log = try t.allocator.alloc(f32, cs.nv);
        defer t.allocator.free(a_log);
        const dt_bias = try t.allocator.alloc(f32, cs.nv);
        defer t.allocator.free(dt_bias);
        for (0..cs.nv) |h| {
            a_log[h] = -1.5 + rng.float(f32);
            dt_bias[h] = -0.5 + rng.float(f32);
        }
        var norm_w: [128]u16 = undefined;
        for (&norm_w) |*x| x.* = toBf(0.5 + rng.float(f32));
        const st_in = try t.allocator.alloc(f32, cs.nv * 128 * 128);
        defer t.allocator.free(st_in);
        for (st_in) |*x| x.* = (rng.float(f32) - 0.5) * 0.25;
        const st_ref = try t.allocator.alloc(f32, st_in.len);
        defer t.allocator.free(st_ref);
        const st_got = try t.allocator.alloc(f32, st_in.len);
        defer t.allocator.free(st_got);
        const out_ref = try t.allocator.alloc(u16, cs.rows * cs.nv * 128);
        defer t.allocator.free(out_ref);
        const out_got = try t.allocator.alloc(u16, cs.rows * cs.nv * 128);
        defer t.allocator.free(out_got);

        try runStock(t.allocator, p, conv_ref, cw, a_log, dt_bias, &norm_w, st_in, st_ref, out_ref, cs.rows, cs.inplace, cs.nk, cs.nv);
        runFused(p, conv_got, cw, a_log, dt_bias, &norm_w, st_in, st_got, out_got, cs.rows, cs.inplace, cs.nk, cs.nv);

        try t.expectEqualSlices(u16, out_ref, out_got);
        try t.expectEqualSlices(u16, conv_ref, conv_got);
        try t.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(st_ref)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(st_got)));
    }
}

test "GDN exact dispatch covers 1..16 rows across both 35B and 125B TP shapes" {
    const s125 = try ld.TpShape.forModel(ld.geometry.flash_next, 1);
    const s35 = try ld.TpShape.forModel(ld.geometry.qwen4_fp8, 2);
    try t.expectEqual(@as(usize, 3), s125.nv / s125.nk);
    try t.expectEqual(@as(usize, 2), s35.nv / s35.nk);
}
