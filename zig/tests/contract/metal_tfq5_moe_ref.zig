//! Float64 reference, RMSNorm, and accumulator simulation for mlx_tf `tfq5_moe_down_rmsnorm_sum_bf16`.
const std = @import("std");
const contract = @import("contract");
const codec = @import("metal_tfq5_codec.zig");

const c = contract.spec;
const g = contract.gates;
const rows_mod = contract.rows;

pub const lut_fp16 = codec.lut_fp16;
pub const flag_has_su: u32 = 1 << 0;
pub const flag_has_sv: u32 = 1 << 1;
pub const flag_per_rowblk_rate: u32 = 1 << 2;
pub const no_vec: u32 = 0xFFFFFFFF;
pub const ergo_eps: f32 = 1e-12;

const inv_sqrt_128 = codec.inv_sqrt_128;
const fp16_max = codec.fp16_max;
const f16BitsToF64 = codec.f16BitsToF64;
const f64ToF16Bits = codec.f64ToF16Bits;
const f64RoundF16 = codec.f64RoundF16;
const roundBf16F64 = codec.roundBf16F64;
const decodeBlock128 = codec.decodeBlock128;
const fwht128_64 = codec.fwht128_64;

pub const ExpertDesc = extern struct {
    word_off: u64,
    sc_off: u32,
    su_off: u32,
    sv_off: u32,
    rate_x2: u32,
    flags: u32,
    rb_rates_off: u32,
    rb_woffs_off: u32,
    pad0: u32 = 0,
};

pub fn align128(v: usize) usize {
    return (v + 127) & ~@as(usize, 127);
}

pub fn depth(s: c.Shape) usize {
    return align128(s.k) + 40;
}

pub const Config = struct {
    top_k: usize,
    n_experts: usize,
    is_mixed: bool,
    add_res: bool,
    rate_x2: u32 = 6,
    plant_act_nan: bool = false,
    zero_res: bool = false,
};

pub const Data = struct {
    a: std.mem.Allocator,
    shape: c.Shape,
    cfg: Config,
    fill: g.Fill,
    n_pad: usize,
    k_pad: usize,
    words: []u32,
    scales: []u16,
    su_sv: []u16,
    rb_rates: []u8,
    rb_woffs: []u64,
    descs: []ExpertDesc,
    act_in: []u16,
    expert_inds: []u32,
    expert_weights: []f32,
    norm_scales: []u16,
    out_init: []u16,

    pub fn init(a: std.mem.Allocator, shape: c.Shape, cfg: Config, fill: g.Fill, seed: u64) !Data {
        const n_pad = align128(shape.n);
        const k_pad = align128(shape.k);
        const n_rb = n_pad / 128;
        const n_bc = k_pad / 128;
        const e_cnt = cfg.n_experts;

        const rb_rates = try a.alloc(u8, @max(e_cnt * n_rb, 1));
        errdefer a.free(rb_rates);
        const rb_woffs = try a.alloc(u64, @max(e_cnt * n_rb, 1));
        errdefer a.free(rb_woffs);
        const descs = try a.alloc(ExpertDesc, e_cnt);
        errdefer a.free(descs);

        const mixed_cycle = [_]u8{ 3, 10, 6, 5, 8, 4, 7, 9 };
        var total_words: usize = 0;
        for (0..e_cnt) |e| {
            const has_su = if (cfg.is_mixed and fill != .stress) (e != 2) else true;
            const has_sv = if (cfg.is_mixed and fill != .stress) (e != 4) else true;
            var flags: u32 = 0;
            if (has_su) flags |= flag_has_su;
            if (has_sv) flags |= flag_has_sv;
            const word_off = total_words;
            const rb_off = e * n_rb;
            var rate_x2: u32 = cfg.rate_x2;
            if (cfg.is_mixed) {
                flags |= flag_per_rowblk_rate;
                rate_x2 = 0;
                var local_off: u64 = 0;
                for (0..n_rb) |rb| {
                    const r2 = mixed_cycle[(e + rb) % mixed_cycle.len];
                    rb_rates[rb_off + rb] = r2;
                    rb_woffs[rb_off + rb] = local_off;
                    local_off += @as(u64, n_bc) * 256 * @as(u64, r2);
                }
                total_words += @intCast(local_off);
            } else {
                for (0..n_rb) |rb| {
                    rb_rates[rb_off + rb] = 0;
                    rb_woffs[rb_off + rb] = 0;
                }
                total_words += n_rb * n_bc * 256 * @as(usize, rate_x2);
            }
            const vec_base = e * (k_pad + n_pad);
            descs[e] = .{
                .word_off = @intCast(word_off),
                .sc_off = @intCast(e * n_rb * n_bc),
                .su_off = if (has_su) @intCast(vec_base) else no_vec,
                .sv_off = if (has_sv) @intCast(vec_base + k_pad) else no_vec,
                .rate_x2 = rate_x2,
                .flags = flags,
                .rb_rates_off = @intCast(rb_off),
                .rb_woffs_off = @intCast(rb_off),
            };
        }

        const words = try a.alloc(u32, total_words);
        errdefer a.free(words);
        const scales = try a.alloc(u16, e_cnt * n_rb * n_bc);
        errdefer a.free(scales);
        const su_sv = try a.alloc(u16, e_cnt * (k_pad + n_pad));
        errdefer a.free(su_sv);
        const act_in = try a.alloc(u16, shape.rows * cfg.top_k * shape.k);
        errdefer a.free(act_in);
        const expert_inds = try a.alloc(u32, shape.rows * cfg.top_k);
        errdefer a.free(expert_inds);
        const expert_weights = try a.alloc(f32, shape.rows * cfg.top_k);
        errdefer a.free(expert_weights);
        const norm_scales = try a.alloc(u16, e_cnt * shape.n);
        errdefer a.free(norm_scales);
        const out_init = try a.alloc(u16, shape.rows * shape.n);
        errdefer a.free(out_init);

        var d = Data{
            .a = a,
            .shape = shape,
            .cfg = cfg,
            .fill = fill,
            .n_pad = n_pad,
            .k_pad = k_pad,
            .words = words,
            .scales = scales,
            .su_sv = su_sv,
            .rb_rates = rb_rates,
            .rb_woffs = rb_woffs,
            .descs = descs,
            .act_in = act_in,
            .expert_inds = expert_inds,
            .expert_weights = expert_weights,
            .norm_scales = norm_scales,
            .out_init = out_init,
        };
        try d.populate(seed);
        return d;
    }

    pub fn deinit(self: Data) void {
        self.a.free(self.words);
        self.a.free(self.scales);
        self.a.free(self.su_sv);
        self.a.free(self.rb_rates);
        self.a.free(self.rb_woffs);
        self.a.free(self.descs);
        self.a.free(self.act_in);
        self.a.free(self.expert_inds);
        self.a.free(self.expert_weights);
        self.a.free(self.norm_scales);
        self.a.free(self.out_init);
    }

    pub fn outputs(self: Data) usize {
        return self.shape.rows * self.shape.n;
    }

    fn expertRbRate(self: Data, desc: ExpertDesc, rb: usize) u32 {
        if ((desc.flags & flag_per_rowblk_rate) != 0) return self.rb_rates[desc.rb_rates_off + rb];
        return desc.rate_x2;
    }

    fn expertRbWordOff(self: Data, desc: ExpertDesc, rb: usize) usize {
        const n_bc = self.k_pad / 128;
        if ((desc.flags & flag_per_rowblk_rate) != 0) {
            return @intCast(desc.word_off + self.rb_woffs[desc.rb_woffs_off + rb]);
        }
        return @intCast(desc.word_off + @as(u64, rb) * n_bc * 256 * @as(u64, desc.rate_x2));
    }

    fn populate(self: *Data, seed: u64) !void {
        const n_rb = self.n_pad / 128;
        const n_bc = self.k_pad / 128;
        const e_cnt = self.cfg.n_experts;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x16F5A0E1);
        const rng = prng.random();

        if (self.fill == .stress) {
            if (n_bc < 4) return error.StressNeedsFourKBlocks;
            const half_bc = (n_bc - 2) / 2;
            for (0..e_cnt) |e| {
                const desc = self.descs[e];
                for (0..n_rb) |rb| {
                    const r2 = self.expertRbRate(desc, rb);
                    const blk_words = 256 * @as(usize, r2);
                    const base = self.expertRbWordOff(desc, rb);
                    for (self.words[base..][0..blk_words]) |*w| w.* = rng.int(u32);
                    for (1..n_bc) |bc| {
                        @memcpy(self.words[base + bc * blk_words ..][0..blk_words], self.words[base..][0..blk_words]);
                    }
                    for (0..n_bc) |bc| {
                        const sc: f64 = if (bc < half_bc) 128.0 else if (bc < 2 * half_bc) -128.0 else if (bc == 2 * half_bc) 0.0 else 0.5;
                        self.scales[desc.sc_off + rb * n_bc + bc] = f64ToF16Bits(sc);
                    }
                }
            }
            @memset(self.su_sv, f64ToF16Bits(1.0));
            @memset(self.norm_scales, c.toBf16(1.0));
            @memset(self.out_init, c.toBf16(0.0));
            const exact_row_vals = [_]u16{ c.toBf16(22.625), c.toBf16(11.3125), c.toBf16(5.65625), c.toBf16(2.828125) };
            for (0..self.shape.rows) |r| {
                for (0..self.cfg.top_k) |slot| {
                    self.expert_inds[r * self.cfg.top_k + slot] = @intCast((r + slot) % e_cnt);
                    self.expert_weights[r * self.cfg.top_k + slot] = if (slot == 0) 1.0 else if (slot == 1) 0.5 else 0.25;
                    const row_slice = self.act_in[(r * self.cfg.top_k + slot) * self.shape.k ..][0..self.shape.k];
                    @memset(row_slice, exact_row_vals[(r + slot) % exact_row_vals.len]);
                }
            }
            return;
        }

        for (self.words) |*w| w.* = rng.int(u32);
        for (self.scales) |*s| s.* = f64ToF16Bits(0.25 + 0.5 * rng.float(f64));
        for (self.su_sv) |*v| v.* = f64ToF16Bits(0.75 + 0.5 * rng.float(f64));
        for (self.act_in) |*v| v.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 1.5);
        for (self.norm_scales) |*v| v.* = c.toBf16(0.75 + 0.5 * rng.float(f32));
        for (self.out_init) |*v| v.* = c.toBf16(if (self.cfg.zero_res) 0.0 else (rng.float(f32) * 2.0 - 1.0) * 1.25);

        for (0..self.shape.rows) |r| {
            for (0..self.cfg.top_k) |slot| {
                self.expert_inds[r * self.cfg.top_k + slot] = @intCast((r * 2 + slot) % e_cnt);
                self.expert_weights[r * self.cfg.top_k + slot] = 0.25 + 0.75 * rng.float(f32);
            }
        }

        if (self.fill == .nonfinite) {
            if (self.cfg.plant_act_nan) {
                if (self.shape.rows < 5) return error.NonfiniteConfigShort;
                // Plant NaN in row 0 slot 0 ACT_IN to expose tfq5_rowblk_dot_fused clamp NaN-drop.
                self.act_in[0] = c.toBf16(std.math.nan(f32));
                return;
            }
            if (self.shape.rows < 5 or e_cnt < self.cfg.top_k + 4) return error.NonfiniteConfigShort;
            // Isolate experts 0..3 to rows 0..2 so rows 3..N remain clean.
            for (0..self.shape.rows) |r| {
                for (0..self.cfg.top_k) |slot| {
                    const base_e = 4 + ((r + slot) % (e_cnt - 4));
                    self.expert_inds[r * self.cfg.top_k + slot] = if (r == 0 and slot == 0)
                        0
                    else if (r == 1 and slot == 0)
                        1
                    else if (r == 2 and slot == 0)
                        2
                    else if (r == 2 and slot == 1)
                        3
                    else
                        @intCast(base_e);
                }
            }
            const y_e1 = try self.a.alloc(f64, self.shape.n);
            defer self.a.free(y_e1);
            try self.evalRowSlotY(1, 0, y_e1, null, null, null);
            const y_e2 = try self.a.alloc(f64, self.shape.n);
            defer self.a.free(y_e2);
            try self.evalRowSlotY(2, 0, y_e2, null, null, null);
            const y_e3 = try self.a.alloc(f64, self.shape.n);
            defer self.a.free(y_e3);
            try self.evalRowSlotY(2, 1, y_e3, null, null, null);

            // Plant NaN in expert 0 rb=0 scale to test NaN through dot/FWHT/y_tmp/rms/OUT.
            self.scales[self.descs[0].sc_off] = f64ToF16Bits(std.math.nan(f64));

            // Plant NaN, +Inf, -Inf in expert 1 norm_scales at columns bounded away from zero.
            const targets = [_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) };
            var planted: usize = 0;
            for (0..self.shape.n) |col| {
                if (planted == targets.len) break;
                if (@abs(y_e1[col]) > 0.05) {
                    const sign: f64 = if (y_e1[col] >= 0.0) 1.0 else -1.0;
                    const v = if (std.math.isNan(targets[planted])) std.math.nan(f32) else @as(f32, @floatCast(targets[planted] * sign));
                    self.norm_scales[1 * self.shape.n + col] = c.toBf16(v);
                    planted += 1;
                }
            }
            if (planted < targets.len) return error.NonfinitePlantShort;

            // Plant cancelling (+Inf) + (-Inf) across row 2 slots 0 and 1 to verify NaN in acc_buf.
            var planted_pair = false;
            for (0..self.shape.n) |col| {
                if (@abs(y_e2[col]) > 0.05 and @abs(y_e3[col]) > 0.05) {
                    const s2: f32 = if (y_e2[col] >= 0.0) std.math.inf(f32) else -std.math.inf(f32);
                    const s3: f32 = if (y_e3[col] >= 0.0) -std.math.inf(f32) else std.math.inf(f32);
                    self.norm_scales[2 * self.shape.n + col] = c.toBf16(s2);
                    self.norm_scales[3 * self.shape.n + col] = c.toBf16(s3);
                    planted_pair = true;
                    break;
                }
            }
            if (!planted_pair) return error.NonfinitePlantShort;
            if (self.cfg.add_res) {
                self.out_init[3 * self.shape.n + 0] = c.toBf16(std.math.nan(f32));
                self.out_init[3 * self.shape.n + 1] = c.toBf16(std.math.inf(f32));
                self.out_init[3 * self.shape.n + 2] = c.toBf16(-std.math.inf(f32));
            }
        }
    }

    fn rotateActRow(self: Data, desc: ExpertDesc, act_row: []const u16, x_rot: []f64, dx_rot: ?[]f64) void {
        const orig_k = self.shape.k;
        const n_bc = self.k_pad / 128;
        const has_su = ((desc.flags & flag_has_su) != 0) and (desc.su_off != no_vec);
        const fwht_eps = c.gamma(12.0, c.unit(.f32));
        for (0..n_bc) |bc| {
            var vx: [128]f64 = undefined;
            var abs_in: f64 = 0.0;
            for (0..128) |j| {
                const col = bc * 128 + j;
                const a_val: f64 = if (col < orig_k) @as(f64, c.fromBf16(act_row[col])) else 0.0;
                const su_val: f64 = if (has_su) f16BitsToF64(self.su_sv[desc.su_off + col]) else 1.0;
                vx[j] = a_val * su_val;
                abs_in += @abs(vx[j]);
            }
            fwht128_64(&vx);
            const err_x = fwht_eps * abs_in * inv_sqrt_128;
            for (0..128) |j| {
                const clamped = if (std.math.isNan(vx[j])) std.math.nan(f64) else std.math.clamp(vx[j], -fp16_max, fp16_max);
                x_rot[bc * 128 + j] = f64RoundF16(clamped);
                if (dx_rot) |dx| {
                    if (std.math.isNan(vx[j])) {
                        dx[bc * 128 + j] = 0.0;
                    } else {
                        const lo = f64RoundF16(std.math.clamp(vx[j] - err_x, -fp16_max, fp16_max));
                        const hi = f64RoundF16(std.math.clamp(vx[j] + err_x, -fp16_max, fp16_max));
                        dx[bc * 128 + j] = @abs(hi - lo);
                    }
                }
            }
        }
    }

    fn evalRowSlotY(self: Data, row: usize, slot: usize, y_out: []f64, mag_out: ?[]f64, tie_out: ?[]f64, fwht_mag_out: ?[]f64) !void {
        const H = self.shape.n;
        const orig_k = self.shape.k;
        const n_rb = self.n_pad / 128;
        const n_bc = self.k_pad / 128;
        const e = self.expert_inds[row * self.cfg.top_k + slot];
        const desc = self.descs[e];
        const has_sv = ((desc.flags & flag_has_sv) != 0) and (desc.sv_off != no_vec);
        const act_row = self.act_in[(row * self.cfg.top_k + slot) * orig_k ..][0..orig_k];

        const x_rot = try self.a.alloc(f64, self.k_pad);
        defer self.a.free(x_rot);
        const dx_rot = try self.a.alloc(f64, self.k_pad);
        defer self.a.free(dx_rot);
        self.rotateActRow(desc, act_row, x_rot, dx_rot);

        var w_blk: [128 * 128]f64 = undefined;
        var y_rot: [128]f64 = undefined;
        var y_mag: [128]f64 = undefined;
        var y_tie: [128]f64 = undefined;

        for (0..n_rb) |rb| {
            const r2 = self.expertRbRate(desc, rb);
            const blk_words = 256 * @as(usize, r2);
            const w_rb_off = self.expertRbWordOff(desc, rb);
            @memset(&y_rot, 0.0);
            @memset(&y_mag, 0.0);
            @memset(&y_tie, 0.0);

            for (0..n_bc) |bc| {
                const fsc = f16BitsToF64(self.scales[desc.sc_off + rb * n_bc + bc]);
                const fsc_abs = @abs(fsc);
                const blk_slice = self.words[w_rb_off + bc * blk_words ..][0..blk_words];
                decodeBlock128(blk_slice, r2, &w_blk);
                const xr = x_rot[bc * 128 ..][0..128];
                const dx = dx_rot[bc * 128 ..][0..128];
                for (0..128) |ir| {
                    var sum: f64 = 0.0;
                    var m_sum: f64 = 0.0;
                    var t_sum: f64 = 0.0;
                    const wrow = w_blk[ir * 128 ..][0..128];
                    for (0..128) |ic| {
                        const wv = wrow[ic];
                        const prod = wv * xr[ic];
                        sum += prod;
                        m_sum += @abs(prod);
                        t_sum += @abs(wv) * dx[ic];
                    }
                    y_rot[ir] += sum * fsc;
                    y_mag[ir] += m_sum * fsc_abs;
                    y_tie[ir] += t_sum * fsc_abs;
                }
            }

            var sum_fwht: f64 = 0.0;
            for (0..128) |ir| sum_fwht += @abs(y_rot[ir]);
            fwht128_64(&y_rot);
            var sum_m: f64 = 0.0;
            var sum_t: f64 = 0.0;
            for (0..128) |ir| {
                sum_m += y_mag[ir];
                sum_t += y_tie[ir];
            }
            for (0..128) |j| {
                const col = rb * 128 + j;
                if (col >= H) break;
                const sv_v: f64 = if (has_sv) f16BitsToF64(self.su_sv[desc.sv_off + col]) else 1.0;
                y_out[col] = y_rot[j] * sv_v;
                if (mag_out) |mo| mo[col] = sum_m * inv_sqrt_128 * @abs(sv_v);
                if (tie_out) |to| to[col] = sum_t * inv_sqrt_128 * @abs(sv_v);
                if (fwht_mag_out) |fm| fm[col] = sum_fwht * inv_sqrt_128 * @abs(sv_v);
            }
        }
    }

    pub fn reference(self: Data, want: []f64, mag: []f64, tie_out: ?[]f64) !void {
        const H = self.shape.n;
        const eps: f64 = ergo_eps;
        const u_f32 = c.unit(.f32);
        const gamma_dot = c.gamma(@floatFromInt(self.k_pad + 24), u_f32);
        const gamma_sq = c.gamma(@floatFromInt(H + 16), u_f32);

        const y_tmp = try self.a.alloc(f64, H);
        defer self.a.free(y_tmp);
        const y_mag = try self.a.alloc(f64, H);
        defer self.a.free(y_mag);
        const y_tie = try self.a.alloc(f64, H);
        defer self.a.free(y_tie);
        const y_fwht = try self.a.alloc(f64, H);
        defer self.a.free(y_fwht);
        const gamma_fwht = c.gamma(10.0, u_f32);

        for (0..self.shape.rows) |r| {
            const row_off = r * H;
            for (0..H) |col| {
                want[row_off + col] = 0.0;
                mag[row_off + col] = 0.0;
                if (tie_out) |to| to[row_off + col] = 0.0;
            }
            for (0..self.cfg.top_k) |slot| {
                const e = self.expert_inds[r * self.cfg.top_k + slot];
                const wk: f64 = self.expert_weights[r * self.cfg.top_k + slot];
                try self.evalRowSlotY(r, slot, y_tmp, y_mag, y_tie, y_fwht);

                var total_sq: f64 = 0.0;
                var d_sq: f64 = 0.0;
                for (0..H) |col| {
                    const yv = y_tmp[col];
                    total_sq += yv * yv;
                    if (std.math.isFinite(yv)) {
                        const err_y = if (self.fill == .stress)
                            gamma_fwht * y_fwht[col]
                        else
                            gamma_dot * y_mag[col] + y_tie[col];
                        d_sq += 2.0 * @abs(yv) * err_y + err_y * err_y;
                    }
                }
                const inv_rms = 1.0 / @sqrt(total_sq / @as(f64, @floatFromInt(H)) + eps);
                const sq_err = d_sq + gamma_sq * total_sq;
                const ms_lo = @max(eps, (total_sq - sq_err) / @as(f64, @floatFromInt(H)) + eps);
                const ms_hi = (total_sq + sq_err) / @as(f64, @floatFromInt(H)) + eps;
                const inv_lo = (1.0 / @sqrt(ms_hi)) * (1.0 - 8.0 * u_f32);
                const inv_hi = (1.0 / @sqrt(ms_lo)) * (1.0 + 8.0 * u_f32);

                for (0..H) |col| {
                    const es: f64 = c.fromBf16(self.norm_scales[e * H + col]);
                    const yv = y_tmp[col];
                    const yn_raw = yv * inv_rms * es;
                    const yn_bf = roundBf16F64(yn_raw);
                    want[row_off + col] += wk * yn_bf;
                    mag[row_off + col] += @abs(wk * yn_bf);
                    if (tie_out) |to| {
                        if (std.math.isFinite(yn_raw) and std.math.isFinite(inv_lo) and std.math.isFinite(inv_hi)) {
                            const err_y = if (self.fill == .stress)
                                gamma_fwht * y_fwht[col]
                            else
                                gamma_dot * y_mag[col] + y_tie[col];
                            const c0 = (yv - err_y) * inv_lo * es;
                            const c1 = (yv - err_y) * inv_hi * es;
                            const c2 = (yv + err_y) * inv_lo * es;
                            const c3 = (yv + err_y) * inv_hi * es;
                            const lo0 = @min(@min(c0, c1), @min(c2, c3));
                            const hi0 = @max(@max(c0, c1), @max(c2, c3));
                            const pad = 4.0 * u_f32 * @max(@abs(lo0), @abs(hi0));
                            const bf_lo = roundBf16F64(lo0 - pad);
                            const bf_hi = roundBf16F64(hi0 + pad);
                            to[row_off + col] += @abs(wk) * @abs(bf_hi - bf_lo);
                        }
                    }
                }
            }
            if (self.cfg.add_res) {
                for (0..H) |col| {
                    const r0: f64 = c.fromBf16(self.out_init[row_off + col]);
                    want[row_off + col] = r0 + want[row_off + col];
                    mag[row_off + col] += @abs(r0);
                }
            }
        }
    }

    pub fn simulate(self: Data, acc: c.Accum, order: g.Order, out: []f64) !void {
        const H = self.shape.n;
        const orig_k = self.shape.k;
        const n_rb = self.n_pad / 128;
        const n_bc = self.k_pad / 128;
        const eps: f64 = ergo_eps;

        const x_rot = try self.a.alloc(f64, self.k_pad);
        defer self.a.free(x_rot);
        const blk_terms = try self.a.alloc(f64, 128 * n_bc);
        defer self.a.free(blk_terms);
        const y_tmp = try self.a.alloc(f64, H);
        defer self.a.free(y_tmp);
        const sq_terms = try self.a.alloc(f64, H);
        defer self.a.free(sq_terms);
        const slot_terms = try self.a.alloc(f64, self.cfg.top_k * H);
        defer self.a.free(slot_terms);
        var w_blk: [128 * 128]f64 = undefined;

        for (0..self.shape.rows) |r| {
            for (0..self.cfg.top_k) |slot| {
                const e = self.expert_inds[r * self.cfg.top_k + slot];
                const wk: f64 = self.expert_weights[r * self.cfg.top_k + slot];
                const desc = self.descs[e];
                const has_sv = ((desc.flags & flag_has_sv) != 0) and (desc.sv_off != no_vec);
                const act_row = self.act_in[(r * self.cfg.top_k + slot) * orig_k ..][0..orig_k];
                self.rotateActRow(desc, act_row, x_rot, null);

                for (0..n_rb) |rb| {
                    const r2 = self.expertRbRate(desc, rb);
                    const blk_words = 256 * @as(usize, r2);
                    const w_rb_off = self.expertRbWordOff(desc, rb);
                    for (0..n_bc) |bc| {
                        const fsc = f16BitsToF64(self.scales[desc.sc_off + rb * n_bc + bc]);
                        const blk_slice = self.words[w_rb_off + bc * blk_words ..][0..blk_words];
                        decodeBlock128(blk_slice, r2, &w_blk);
                        const xr = x_rot[bc * 128 ..][0..128];
                        for (0..128) |ir| {
                            var dot: f64 = 0.0;
                            const wrow = w_blk[ir * 128 ..][0..128];
                            for (0..128) |ic| {
                                if (xr[ic] != 0.0) dot += wrow[ic] * xr[ic];
                            }
                            blk_terms[ir * n_bc + bc] = dot * fsc;
                        }
                    }
                    var vy: [128]f64 = undefined;
                    for (0..128) |ir| vy[ir] = rows_mod.sumIn(acc, order, blk_terms[ir * n_bc ..][0..n_bc]);
                    fwht128_64(&vy);
                    for (0..128) |j| {
                        const col = rb * 128 + j;
                        if (col >= H) break;
                        const sv_v: f64 = if (has_sv) f16BitsToF64(self.su_sv[desc.sv_off + col]) else 1.0;
                        y_tmp[col] = vy[j] * sv_v;
                    }
                }

                for (0..H) |col| sq_terms[col] = y_tmp[col] * y_tmp[col];
                const total_sq = rows_mod.sumIn(acc, order, sq_terms);
                const inv_rms = 1.0 / @sqrt(total_sq / @as(f64, @floatFromInt(H)) + eps);
                for (0..H) |col| {
                    const es: f64 = c.fromBf16(self.norm_scales[e * H + col]);
                    slot_terms[col * self.cfg.top_k + slot] = wk * roundBf16F64(y_tmp[col] * inv_rms * es);
                }
            }

            const row_off = r * H;
            for (0..H) |col| {
                const s = rows_mod.sumIn(acc, order, slot_terms[col * self.cfg.top_k ..][0..self.cfg.top_k]);
                out[row_off + col] = if (self.cfg.add_res) @as(f64, c.fromBf16(self.out_init[row_off + col])) + s else s;
            }
        }
    }
};
