//! The H3 video VAE contract's float64 references: the want/mag builder and gate 4's simulation.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const c = contract.spec;
const g = contract.gates;
const Vae = @import("metal_h3_vae.zig").Vae;
const head_block = @import("metal_h3_vae.zig").head_block;
const chans = @import("metal_h3_vae.zig").chans;
const dim = @import("metal_h3_vae.zig").dim;
const ffn = @import("metal_h3_vae.zig").ffn;

/// One row's rotary applied to a normalized head: the kernel's RoPE half-split form in float64.
fn rotated(self: *Vae, base: usize, rstd: f64, row: usize, v_at: usize, out: []f64) void {
    _ = v_at;
    const hd = 64;
    const half = 24;
    for (0..hd) |i| {
        if (i < 48) {
            const fi = i % half;
            const cos_v = self.in.rope_c[row * 48 + fi];
            const sin_v = self.in.rope_s[row * 48 + fi];
            if (i < half) {
                out[i] = self.in.qkv[base + i] * rstd * cos_v - self.in.qkv[base + i + half] * rstd * sin_v;
            } else {
                out[i] = self.in.qkv[base + i] * rstd * cos_v + self.in.qkv[base + i - half] * rstd * sin_v;
            }
        } else {
            out[i] = self.in.qkv[base + i] * rstd;
        }
    }
}

/// The kernel's formula in float64: gate 1, 2 and 3's yardstick.
pub fn reference(self: *Vae, want: []f64, mag: []f64) !void {
    const s = self.shape;
    switch (self.which) {
        .matmul => {
            for (0..s.rows) |r| for (0..s.n) |n| {
                var sum: f64 = 0;
                var m: f64 = 0;
                for (0..s.k) |k| {
                    const t = self.in.a[r * s.k + k] * self.in.b[n * s.k + k];
                    sum += t;
                    m += @abs(t);
                }
                want[r * s.n + n] = sum + self.in.d[n];
                mag[r * s.n + n] = m + @abs(self.in.d[n]);
            };
        },
        .swiglu => {
            for (0..s.rows) |r| for (0..s.n) |f| {
                const gate = self.in.a[r * 2 * s.n + f];
                const val = self.in.a[r * 2 * s.n + s.n + f];
                want[r * s.n + f] = val * gate / (1 + @exp(-gate));
                mag[r * s.n + f] = @abs(val * gate) + 0.5 * @abs(val);
            };
        },
        .rmsnorm => {
            var sq: f64 = 0;
            _ = &sq;
            for (0..s.rows) |r| {
                var m: f64 = 0;
                for (0..s.n) |i| {
                    const t = self.in.a[r * s.n + i];
                    sq = t * t;
                    m += sq;
                }
                const inv = 1 / @sqrt(m / @as(f64, @floatFromInt(s.n)) + 1e-5);
                for (0..s.n) |i| {
                    const x = self.in.a[r * s.n + i];
                    want[r * s.n + i] = x * inv * self.in.d[i];
                    mag[r * s.n + i] = @abs(x * inv * self.in.d[i]);
                }
            }
        },
        .layernorm => {
            for (0..s.rows) |r| {
                var mean: f64 = 0;
                for (0..s.n) |i| mean += self.in.a[r * s.n + i];
                mean /= @as(f64, @floatFromInt(s.n));
                var m2: f64 = 0;
                for (0..s.n) |i| {
                    const t = self.in.a[r * s.n + i] - mean;
                    m2 += t * t;
                }
                const rstd = 1 / @sqrt(m2 / @as(f64, @floatFromInt(s.n)) + 1e-5);
                for (0..s.n) |i| {
                    const x = self.in.a[r * s.n + i];
                    want[r * s.n + i] = (x - mean) * rstd * self.in.d[i] + self.in.e[i];
                    mag[r * s.n + i] = (@abs(x) + @abs(mean)) * rstd * @abs(self.in.d[i]) + @abs(self.in.e[i]);
                }
            }
        },
        .postquant => {
            for (0..s.rows) |v| for (0..s.n) |o| {
                var sum: f64 = 0;
                var m: f64 = 0;
                for (0..s.k) |i| {
                    const t = self.in.a[v * s.k + i] * self.in.b[o * s.k + i];
                    sum += t;
                    m += @abs(t);
                }
                want[v * s.n + o] = sum + self.in.d[o];
                mag[v * s.n + o] = m + @abs(self.in.d[o]);
            };
        },
        .unpatch => {
            const out_h = s.n * 16;
            const out_w = s.k * 16;
            const frames = s.rows * 4;
            for (0..frames) |f| {
                const t = f / 4;
                const dt = f % 4;
                for (0..out_h) |row| {
                    const hh = row / 16;
                    const dh = row % 16;
                    for (0..out_w) |col| {
                        const ww = col / 16;
                        const dw = col % 16;
                        const v = (t * s.n + hh) * s.k + ww;
                        for (0..3) |ch| {
                            const o = self.in.proj[v * head_block + ch * 1024 + dt * 256 + dh * 16 + dw];
                            const value = (o * self.in.std_v[ch] + self.in.mean_v[ch]) * 255.0;
                            const at = (f * out_h + row) * out_w * 3 + col * 3 + ch;
                            want[at] = value;
                            mag[at] = (@abs(o) * self.in.std_v[ch] + @abs(self.in.mean_v[ch])) * 255.0;
                        }
                    }
                }
            }
        },
        .vextract => {
            const hd = 64;
            const heads = 32;
            for (0..s.rows) |r| {
                for (0..heads) |h| {
                    for (0..hd) |i| {
                        const value = self.in.qkv[r * 3 * dim + h * 3 * hd + 2 * hd + i];
                        const at = (h * s.rows + r) * hd + i;
                        want[at] = value;
                        mag[at] = @abs(value);
                    }
                }
            }
        },
        .attention => {
            const hd = 64;
            const heads = 32;
            const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
            for (0..s.rows) |r| {
                for (0..heads) |head| {
                    const base = r * 3 * dim + head * 3 * hd;
                    var q_sq: f64 = 0;
                    for (0..hd) |i| q_sq += self.in.qkv[base + i] * self.in.qkv[base + i];
                    const q_rstd = 1 / @sqrt(q_sq / @as(f64, @floatFromInt(hd)) + 1e-5);
                    var q_rot: [64]f64 = undefined;
                    rotated(self, base, q_rstd, r, 0, &q_rot);
                    var gmax: f64 = -std.math.inf(f64);
                    var dots: [512]f64 = undefined;
                    var dots_err: f64 = 0;
                    for (0..s.rows) |k| {
                        const kbase = k * 3 * dim + head * 3 * hd + hd;
                        var k_sq: f64 = 0;
                        for (0..hd) |i| k_sq += self.in.qkv[kbase + i] * self.in.qkv[kbase + i];
                        const k_rstd = 1 / @sqrt(k_sq / @as(f64, @floatFromInt(hd)) + 1e-5);
                        var k_rot: [64]f64 = undefined;
                        rotated(self, kbase, k_rstd, k, 0, &k_rot);
                        var dot: f64 = 0;
                        for (0..hd) |i| {
                            dot += q_rot[i] * k_rot[i];
                            dots_err += @abs(q_rot[i] * k_rot[i]);
                        }
                        dots[k] = dot * scale;
                        if (dots[k] > gmax) gmax = dots[k];
                    }
                    var denom: f64 = 0;
                    var denom_mag: f64 = 0;
                    for (0..s.rows) |k| {
                        denom += @exp(dots[k] - gmax);
                        denom_mag += @abs(dots[k] - gmax) + 1;
                    }
                    // one dot's error scale: the rounding noise that shifts every exponent
                    const dots_mag = dots_err * scale;
                    for (0..hd) |i| {
                        var acc: f64 = 0;
                        var m: f64 = 0;
                        for (0..s.rows) |k| {
                            const wgt = @exp(dots[k] - gmax);
                            const term = wgt * self.in.qkv[k * 3 * dim + head * 3 * hd + 2 * hd + i];
                            acc += term;
                            m += @abs(term);
                        }
                        const value = if (denom > 0) acc / denom else 0;
                        const at = r * dim + head * hd + i;
                        want[at] = value;
                        // the value sum's terms, the running sum's error, the exponents' own error
                        mag[at] = m / @abs(denom) + @abs(value) * (denom_mag / @abs(denom)) + dots_mag * m / @abs(denom);
                    }
                }
            }
        },
        .enc_conv => {
            // the reference convolves the padded stream: causal temporal, then one ring of spatial padding
            const t = 2;
            const h = 4;
            const w = 4;
            const tp = t + 2;
            const hp = h + 2;
            const wp = w + 2;
            var padded: [chans * 4 * 6 * 6]f64 = undefined;
            @memset(&padded, 0);
            for (0..chans) |ci| {
                for (0..t) |tt| {
                    for (0..h) |hh| {
                        for (0..w) |ww| {
                            padded[((ci * tp) + (tt + 2)) * hp * wp + (hh + 1) * wp + (ww + 1)] = self.in.conv_in[((ci * t) + tt) * h * w + hh * w + ww];
                        }
                    }
                }
            }
            const out_t = (tp - 3) + 1;
            const out_h2 = (hp - 3) + 1;
            const out_w2 = (wp - 3) + 1;
            for (0..s.rows) |co| {
                for (0..out_t) |ot| {
                    for (0..out_h2) |oh| {
                        for (0..out_w2) |ow| {
                            var sum: f64 = self.in.conv_b[co];
                            var m: f64 = @abs(self.in.conv_b[co]);
                            for (0..chans) |ci| {
                                for (0..3) |ktt| {
                                    const tt = ot + ktt;
                                    if (tt < 2) continue;
                                    const stt = tt - 2;
                                    if (stt >= t) continue;
                                    for (0..3) |khh| {
                                        for (0..3) |kww| {
                                            const ii = ((ci * tp) + tt) * hp * wp + (oh + khh) * wp + (ow + kww);
                                            const wi = ((co * chans + ci) * 3 + ktt) * 9 + khh * 3 + kww;
                                            const term = padded[ii] * self.in.conv_w[wi];
                                            sum += term;
                                            m += @abs(term);
                                        }
                                    }
                                }
                            }
                            const at = ((co * out_t) + ot) * out_h2 * out_w2 + oh * out_w2 + ow;
                            want[at] = sum;
                            mag[at] = m;
                        }
                    }
                }
            }
        },
    }
}

/// Gate 4's simulation: the same sums in the accumulator and order the kernel uses.
pub fn simulate(self: *Vae, acc: c.Accum, order: g.Order, out: []f64) !void {
    const s = self.shape;
    switch (self.which) {
        .matmul, .postquant => {
            for (0..s.rows * s.n) |i| out[i] = 0;
            for (0..s.rows) |r| for (0..s.n) |n| {
                const t = self.arena.allocator().alloc(f64, s.k) catch return error.OutOfMemory;
                defer self.arena.allocator().free(t);
                for (t, 0..) |*v, k| v.* = self.in.a[r * s.k + k] * self.in.b[n * s.k + k];
                out[r * s.n + n] = @import("contract").rows.sumIn(acc, order, t) + self.in.d[n];
            };
        },
        .rmsnorm => {
            for (0..s.rows * s.n) |i| out[i] = 0;
            for (0..s.rows) |r| {
                const full = self.arena.allocator().alloc(f64, s.n) catch return error.OutOfMemory;
                defer self.arena.allocator().free(full);
                for (full, 0..) |*v, i| v.* = self.in.a[r * s.n + i] * self.in.a[r * s.n + i];
                const ss = @import("contract").rows.sumIn(acc, order, full);
                const inv = 1 / @sqrt(ss / @as(f64, @floatFromInt(s.n)) + 1e-5);
                for (0..s.n) |i| {
                    const x = self.in.a[r * s.n + i];
                    const w = self.in.d[i];
                    out[r * s.n + i] = x * inv * w;
                }
            }
        },
        .layernorm => {
            for (0..s.rows * s.n) |i| out[i] = 0;
            for (0..s.rows) |r| {
                const row = self.in.a[r * s.n .. r * s.n + s.n];
                const mean = @import("contract").rows.sumIn(acc, order, row) / @as(f64, @floatFromInt(s.n));
                const cent = self.arena.allocator().alloc(f64, s.n) catch return error.OutOfMemory;
                defer self.arena.allocator().free(cent);
                for (cent, 0..) |*v, i| v.* = (row[i] - mean) * (row[i] - mean);
                const m2sum = @import("contract").rows.sumIn(acc, order, cent);
                const inv = 1 / @sqrt(m2sum / @as(f64, @floatFromInt(s.n)) + 1e-5);
                for (0..s.n) |i| {
                    const x = self.in.a[r * s.n + i];
                    out[r * s.n + i] = (x - mean) * inv * self.in.d[i] + self.in.e[i];
                }
            }
        },
        .swiglu => {
            for (0..s.rows * s.n) |i| out[i] = self.in.a[i];
        },
        .unpatch, .vextract => {
            // the sums gate skips these: .none accumulation means it never calls this
            @memset(out, 0);
        },
        .enc_conv => {
            // the kernel's one sequential fp32 chain per output: bias, then s.k products
            const t = 2;
            const h = 4;
            const w = 4;
            const tp = t + 2;
            const hp = h + 2;
            const wp = w + 2;
            // one rounding of v in the asked accumulator, through rows' single-term sum
            const rr = struct {
                fn r(a: c.Accum, v: f64) f64 {
                    if (a == .f32) return @as(f32, @floatCast(v));
                    var one = [1]f64{v};
                    return contract.rows.sumIn(a, .sequential, &one);
                }
            }.r;
            var padded: [chans * 4 * 6 * 6]f64 = undefined;
            @memset(&padded, 0);
            for (0..chans) |ci| {
                for (0..t) |tt| {
                    for (0..h) |hh| {
                        for (0..w) |ww| {
                            padded[((ci * tp) + (tt + 2)) * hp * wp + (hh + 1) * wp + (ww + 1)] = self.in.conv_in[((ci * t) + tt) * h * w + hh * w + ww];
                        }
                    }
                }
            }
            const out_t = (tp - 3) + 1;
            const out_h2 = (hp - 3) + 1;
            const out_w2 = (wp - 3) + 1;
            for (0..s.rows) |co| {
                for (0..out_t) |ot| {
                    for (0..out_h2) |oh| {
                        for (0..out_w2) |ow| {
                            var sum: f64 = self.in.conv_b[co];
                            for (0..chans) |ci| {
                                for (0..3) |ktt| {
                                    const tt = ot + ktt;
                                    if (tt < 2) continue;
                                    const stt = tt - 2;
                                    if (stt >= t) continue;
                                    for (0..3) |khh| {
                                        for (0..3) |kww| {
                                            const ii = ((ci * tp) + tt) * hp * wp + (oh + khh) * wp + (ow + kww);
                                            const wi = ((co * chans + ci) * 3 + ktt) * 9 + khh * 3 + kww;
                                            sum = rr(acc, sum + padded[ii] * self.in.conv_w[wi]);
                                        }
                                    }
                                }
                            }
                            const at = ((co * out_t) + ot) * out_h2 * out_w2 + oh * out_w2 + ow;
                            out[at] = sum;
                        }
                    }
                }
            }
        },
        .attention => {
            const hd = 64;
            const heads = 32;
            // one rounding of v in the asked accumulator, through rows' single-term sum
            const f32r = struct {
                fn r(a: c.Accum, v: f64) f64 {
                    if (a == .f32) return @as(f32, @floatCast(v));
                    var one = [1]f64{v};
                    return contract.rows.sumIn(a, .sequential, &one);
                }
            }.r;
            const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
            const rows_n = s.rows;
            for (0..rows_n) |r| {
                for (0..heads) |head| {
                    const base = r * 3 * dim + head * 3 * hd;
                    var q_sq: f64 = 0;
                    for (0..hd) |i| q_sq = f32r(acc, q_sq + self.in.qkv[base + i] * self.in.qkv[base + i]);
                    const q_rstd = 1 / @sqrt(q_sq / @as(f64, @floatFromInt(hd)) + 1e-5);
                    var q_rot: [64]f64 = undefined;
                    rotated(self, base, q_rstd, r, 0, &q_rot);
                    var gmax: f64 = -std.math.inf(f64);
                    var dots: [512]f64 = undefined;
                    for (0..rows_n) |k| {
                        const kbase = k * 3 * dim + head * 3 * hd + hd;
                        var k_sq: f64 = 0;
                        for (0..hd) |i| k_sq = f32r(acc, k_sq + self.in.qkv[kbase + i] * self.in.qkv[kbase + i]);
                        const k_rstd = 1 / @sqrt(k_sq / @as(f64, @floatFromInt(hd)) + 1e-5);
                        var k_rot: [64]f64 = undefined;
                        rotated(self, kbase, k_rstd, k, 0, &k_rot);
                        var dot: f64 = 0;
                        for (0..hd) |i| dot = f32r(acc, dot + q_rot[i] * k_rot[i]);
                        dots[k] = f32r(acc, dot * scale);
                        if (dots[k] > gmax) gmax = dots[k];
                    }
                    var denom: f64 = 0;
                    for (0..rows_n) |k| denom = f32r(acc, denom + @exp(dots[k] - gmax));
                    for (0..hd) |i| {
                        var wsum: f64 = 0;
                        for (0..rows_n) |k| {
                            const wgt = @exp(dots[k] - gmax);
                            wsum = f32r(acc, wsum + wgt * self.in.qkv[k * 3 * dim + head * 3 * hd + 2 * hd + i]);
                        }
                        out[r * dim + head * hd + i] = if (denom > 0) wsum / denom else 0;
                    }
                }
            }
        },
    }
}
