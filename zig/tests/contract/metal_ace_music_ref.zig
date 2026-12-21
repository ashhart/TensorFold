//! Float64 references and accumulator simulations for ACE-Music-V1-Flash Metal contract tests.
const std = @import("std");
const contract = @import("contract");

const c = contract.spec;
const g = contract.gates;
const rows = contract.rows;

pub fn evalSwiglu(gate: []const u16, up: []const u16, want: []f64, mag: []f64) void {
    for (gate, up, want, mag) |gb, ub, *w, *m| {
        const gx: f64 = c.fromBf16(gb);
        const ux: f64 = c.fromBf16(ub);
        const silu = gx / (1.0 + @exp(-gx));
        const val = silu * ux;
        w.* = val;
        m.* = @abs(val);
    }
}

pub fn evalSnake1d(t_dim: usize, c_dim: usize, x: []const f32, alpha: []const f32, inv_beta: []const f32, want: []f64, mag: []f64) void {
    for (0..t_dim) |t| for (0..c_dim) |ch| {
        const idx = t * c_dim + ch;
        const xv: f64 = x[idx];
        const av: f64 = alpha[ch];
        const ib: f64 = inv_beta[ch];
        const s = @sin(xv * av);
        const add = ib * s * s;
        want[idx] = xv + add;
        mag[idx] = @abs(xv) + @abs(add);
    };
}

pub fn snake1dBounds(t_dim: usize, c_dim: usize, x: []const f32, inv_beta: []const f32, allow: []f64) void {
    for (0..t_dim) |t| for (0..c_dim) |ch| {
        const idx = t * c_dim + ch;
        allow[idx] += 32.0 * 0x1p-24 * (@abs(@as(f64, x[idx])) + @abs(@as(f64, inv_beta[ch])) + 1.0);
    };
}

pub fn evalConv7x7(
    a: std.mem.Allocator,
    t_dim: usize,
    f_dim: usize,
    c_in: usize,
    x: []const f32,
    w: []const f32,
    bias: [2]f32,
    acc: ?c.Accum,
    order: g.Order,
    want: []f64,
    mag: ?[]f64,
) !void {
    const max_terms = 1 + 49 * c_in;
    const terms = try a.alloc(f64, max_terms);
    defer a.free(terms);
    const stride_w = 49 * c_in;
    for (0..t_dim) |t| for (0..f_dim) |f| {
        const out_base = (t * f_dim + f) * 2;
        for (0..2) |oc| {
            var nt: usize = 0;
            terms[nt] = bias[oc];
            nt += 1;
            for (0..7) |kt| {
                const it: isize = @as(isize, @intCast(t)) + @as(isize, @intCast(kt)) - 3;
                if (it < 0 or it >= @as(isize, @intCast(t_dim))) continue;
                for (0..7) |kf| {
                    const ifreq: isize = @as(isize, @intCast(f)) + @as(isize, @intCast(kf)) - 3;
                    if (ifreq < 0 or ifreq >= @as(isize, @intCast(f_dim))) continue;
                    const x_off = (@as(usize, @intCast(it)) * f_dim + @as(usize, @intCast(ifreq))) * c_in;
                    const w_off = oc * stride_w + (kt * 7 + kf) * c_in;
                    for (0..c_in) |ch| {
                        terms[nt] = @as(f64, x[x_off + ch]) * @as(f64, w[w_off + ch]);
                        nt += 1;
                    }
                }
            }
            if (acc) |ac| {
                want[out_base + oc] = rows.sumIn(ac, order, terms[0..nt]);
            } else {
                var sum: f64 = 0;
                var abs_sum: f64 = 0;
                for (terms[0..nt]) |v| {
                    sum += v;
                    abs_sum += @abs(v);
                }
                want[out_base + oc] = sum;
                if (mag) |m| m[out_base + oc] = abs_sum;
            }
        }
    };
}
