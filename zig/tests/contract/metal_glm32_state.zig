//! Kernel contract probes & planted red controls for GLM float32 KDA, MLA norms, scale and pool kernels.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const bits = @import("metal_glm_bits.zig");
const rig_ = @import("rig.zig");
const m32 = @import("metal_glm32.zig");
const c = contract.spec;
const g = contract.gates;
const mla32 = tf.glm.mla32;
const act32 = tf.glm.activation32;

const kda_shapes = [_]c.Shape{ .{ .rows = 4, .n = 64, .k = 2 }, .{ .rows = 1, .n = 64, .k = 2 }, .{ .rows = 6, .n = 64, .k = 4 } };
const mla_shapes = [_]c.Shape{ .{ .rows = 4, .n = 64, .k = 64 }, .{ .rows = 1, .n = 64, .k = 64 }, .{ .rows = 8, .n = 64, .k = 64 } };
const mla_norm_shapes = [_]c.Shape{ .{ .rows = 4, .n = 64, .k = 64 }, .{ .rows = 1, .n = 64, .k = 64 }, .{ .rows = 8, .n = 128, .k = 64 }, .{ .rows = 6, .n = 128, .k = 64 } };

const Op = enum { kda_step, mla_norms, scale, pool };

const StateCase = struct {
    op: Op,
    pipe: mtl.Pipeline,
    ctrl: ?g.Gate = null,
    label: []const u8,

    fn init(s: *bits.Suite, op: Op, ctrl: ?g.Gate) !StateCase {
        const raw = try m32.requireSource(s, if (op == .kda_step) sources.glm32_kda else sources.glm32_mla);
        const fn_name: [:0]const u8 = switch (op) {
            .kda_step => "glm32_kda_step_f32",
            .mla_norms => "glm32_mla_norms_f32",
            .scale => "glm32_scale_f32",
            .pool => "glm32_pool_f32",
        };
        const text = if (ctrl == null) try s.a.dupe(u8, raw) else switch (op) {
            .kda_step => try bits.edited(s.a, raw, "glm32_kda_step_f32", "* gv;", ";"),
            .mla_norms => try bits.edited(s.a, raw, "glm32_mla_norms_f32", "((src[j] - mean) * inv)", "(src[j] * inv)"),
            .scale => try bits.edited(s.a, raw, "glm32_scale_f32", "x[size_t(tg.y) * a.x_stride + d] * a.factor;", "float(bfloat(x[size_t(tg.y) * a.x_stride + d] * a.factor));"),
            .pool => try bits.edited(s.a, raw, "glm32_pool_f32", "e[j] = metal::precise::exp(logit[j] - top);", "e[j] = (isnan(top) || isnan(logit[j])) ? 1.0f : metal::precise::exp(logit[j] - top);"),
        };
        defer s.a.free(text);
        return .{ .op = op, .pipe = try m32.pipePrecise(s.device, text, fn_name), .ctrl = ctrl, .label = nameOf(op, ctrl) };
    }

    fn nameOf(op: Op, ctrl: ?g.Gate) []const u8 {
        if (ctrl != null) return switch (op) {
            .kda_step => "control: glm launch act32 kda glm32_kda_step_f32 drops gate",
            .mla_norms => "control: glm launch act32 mla glm32_mla_norms_f32 drops LayerNorm mean",
            .scale => "control: glm launch act32 mla glm32_scale_f32 bf16 truncation",
            .pool => "control: glm launch act32 mla glm32_pool_f32 drops NaN",
        };
        return switch (op) {
            .kda_step => "glm launch act32 kda glm32_kda_step_f32",
            .mla_norms => "glm launch act32 mla glm32_mla_norms_f32",
            .scale => "glm launch act32 mla glm32_scale_f32",
            .pool => "glm launch act32 mla glm32_pool_f32",
        };
    }

    pub fn deinit(x: *StateCase) void {
        x.pipe.deinit();
    }

    pub fn controlGate(x: *const StateCase) ?g.Gate {
        return x.ctrl;
    }

    pub fn spec(x: *const StateCase) c.Spec {
        return switch (x.op) {
            .kda_step => .{ .name = x.label, .accum = .none, .depth = m32.depthFixed(512), .ops = 48, .out = .f32, .served = &kda_shapes, .sums = .{ .f16 = 0, .bf16 = 0, .why = "multi-step causal conv, norm, decay and delta recurrence" } },
            .mla_norms => .{ .name = x.label, .accum = .none, .depth = m32.depthFixed(256), .ops = 16, .out = .f32, .served = &mla_norm_shapes, .sums = .{ .f16 = 0, .bf16 = 0, .why = "RMSNorm, LayerNorm and scale" } },
            .scale => .{ .name = x.label, .accum = .none, .depth = m32.depthOne, .ops = 1, .out = .f32, .served = &mla_shapes, .sums = .{ .f16 = 0, .bf16 = 0, .why = "pointwise power-of-two scale" } },
            .pool => .{ .name = x.label, .accum = .none, .depth = m32.depthFixed(8), .ops = 16, .out = .f32, .served = &mla_shapes, .sums = .{ .f16 = 0, .bf16 = 0, .why = "4-key softmax pool" } },
        };
    }

    pub fn plan(x: *const StateCase, s: c.Shape) ?m32.Plan {
        var p: m32.Plan = .{};
        switch (x.op) {
            .kda_step => {
                const H = s.k;
                const D = s.n;
                const W = H * D;
                const ps = 3 * W + 2 * D + H;
                _ = p.add(.input, s.rows * ps * 4);
                _ = p.add(.input, 3 * 3 * W * 4);
                _ = p.add(.input, 4 * 3 * W * 4);
                _ = p.add(.input, s.rows * W * 4);
                _ = p.add(.input, s.rows * W * 4);
                _ = p.add(.input, H * 4);
                _ = p.add(.input, W * 4);
                _ = p.add(.input, H * D * D * 4);
                _ = p.add(.input, D * 4);
                _ = p.add(.output, s.rows * W * 4);
                _ = p.add(.output, H * D * D * 4);
                _ = p.add(.output, 3 * 3 * W * 4);
                p.out_count = s.rows * W + H * D * D + 3 * 3 * W;
            },
            .mla_norms => {
                const ik_w = s.n;
                const stride = 64 + 64 + ik_w + 8;
                _ = p.add(.input, s.rows * stride * 4);
                _ = p.add(.input, 64 * 2);
                _ = p.add(.output, s.rows * 64 * 4);
                _ = p.add(.input, ik_w * 2);
                _ = p.add(.input, ik_w * 2);
                _ = p.add(.output, s.rows * ik_w * 4);
                _ = p.add(.output, s.rows * 8 * 4);
                _ = p.add(.input, 64 * 2);
                _ = p.add(.output, s.rows * 64 * 4);
                p.out_count = s.rows * (64 + ik_w + 8 + 64);
            },
            .scale => {
                _ = p.add(.input, s.rows * s.n * 4);
                _ = p.add(.output, s.rows * s.n * 4);
                p.out_count = s.rows * s.n;
            },
            .pool => {
                _ = p.add(.input, s.rows * 4 * s.n * 4);
                _ = p.add(.input, s.rows * 4 * s.n * 4);
                _ = p.add(.input, 4 * s.n * 2);
                _ = p.add(.output, s.rows * s.n * 4);
                p.out_count = s.rows * s.n;
            },
        }
        return p;
    }

    pub fn fill(x: *const StateCase, s: c.Shape, f: g.Fill, seed: u64, data: [][]u8) !void {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        switch (x.op) {
            .kda_step => {
                for (0..9) |i| m32.fillRandF32(std.mem.bytesAsSlice(f32, data[i]), seed + i, if (i == 7) 0.1 else 0.5);
                for (std.mem.bytesAsSlice(f32, data[5])) |*v| v.* = @exp(v.*);
                if (f == .nonfinite) {
                    const pr = std.mem.bytesAsSlice(f32, data[0]);
                    const W = s.k * s.n;
                    const ps = 3 * W + 2 * s.n + s.k;
                    pr[0] = std.math.nan(f32);
                    if (s.rows > 1) pr[ps + s.n] = std.math.inf(f32);
                }
            },
            .mla_norms => {
                const ik_w = s.n;
                const stride = 128 + ik_w + 8;
                const xp = std.mem.bytesAsSlice(f32, data[0]);
                m32.fillRandF32(xp, seed, 2.0);
                for (0..s.rows) |r| {
                    const bias: f32 = @as(f32, @floatFromInt(r + 1)) * 3.5 - 6.25;
                    for (0..ik_w) |d| xp[r * stride + 128 + d] += bias + @as(f32, @floatFromInt(d % 7)) * 0.4;
                }
                for ([_]usize{ 1, 3, 4, 7 }) |idx| for (std.mem.bytesAsSlice(u16, data[idx])) |*w| {
                    w.* = bits.bf(0.5 + rnd.float(f32));
                };
                if (f == .nonfinite) {
                    xp[0] = std.math.nan(f32);
                    if (s.rows > 1) xp[stride + 64] = std.math.inf(f32);
                    if (s.rows > 2) xp[2 * stride + 128] = -std.math.inf(f32);
                    if (s.rows > 3) xp[3 * stride + 128 + ik_w] = std.math.nan(f32);
                }
            },
            .scale => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                m32.fillRandF32(xs, seed, 3.0);
                if (f == .nonfinite) m32.plantF32(xs, s.rows, s.n);
            },
            .pool => {
                const ik = std.mem.bytesAsSlice(f32, data[0]);
                const ig = std.mem.bytesAsSlice(f32, data[1]);
                m32.fillRandF32(ik, seed, 2.0);
                m32.fillRandF32(ig, seed + 1, 2.0);
                for (std.mem.bytesAsSlice(u16, data[2])) |*w| w.* = bits.bf((rnd.float(f32) - 0.5) * 0.4);
                if (f == .nonfinite) {
                    ig[0] = std.math.nan(f32);
                    if (s.rows > 1) ik[4 * s.n] = std.math.inf(f32);
                    if (s.rows > 2) ik[8 * s.n] = -std.math.inf(f32);
                }
            },
        }
    }

    pub fn encode(x: *const StateCase, e: mtl.ComputeEncoder, r: []const rig_.Ref, s: c.Shape) void {
        e.setPipeline(x.pipe);
        const rows: u32 = @intCast(s.rows);
        const n: u32 = @intCast(s.n);
        const k: u32 = @intCast(s.k);
        switch (x.op) {
            .kda_step => {
                for (r, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
                e.setValue(act32.KdaArgs{ .rows = rows, .proj_stride = 3 * k * n + 2 * n + k, .heads = k, .dim = n, .taps = 4, .lower_bound = -5.0, .eps = 1e-5 }, 12);
                e.dispatchGroups(mtl.Size.of(k, 1, 1), mtl.Size.of(256, 1, 1));
            },
            .mla_norms => {
                const ik_w: u32 = @intCast(s.n);
                for (0..7) |i| e.setBuffer(r[i].buf, r[i].off, i);
                e.setValue(mla32.MlaNormArgs{ .rows = rows, .x_stride = 128 + ik_w + 8, .kv_at = 64, .ik_at = 128, .iw_at = 128 + ik_w, .kv_width = 64, .ik_width = ik_w, .iw_width = 8, .q_width = 64, .kv_eps = 1e-5, .ik_eps = 1e-6, .iw_scale = 1.0 / 64.0, .q_eps = 1e-5 }, 7);
                e.setBuffer(r[7].buf, r[7].off, 8);
                e.setBuffer(r[8].buf, r[8].off, 9);
                e.dispatchGroups(mtl.Size.of(rows, 4, 1), mtl.Size.of(256, 1, 1));
            },
            .scale => {
                for (r, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
                e.setValue(mla32.ScaleArgs{ .rows = rows, .width = n, .x_stride = n, .y_stride = n, .factor = 1.0 / 64.0 }, 2);
                e.dispatchGroups(mtl.Size.of((n + 255) / 256, rows, 1), mtl.Size.of(256, 1, 1));
            },
            .pool => {
                for (r, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
                e.setValue(mla32.PoolArgs{ .first = 0, .count = rows, .i_dim = n, .kpool = 4 }, 4);
                e.dispatchGroups(mtl.Size.of((n + 127) / 128, rows, 1), mtl.Size.of(128, 1, 1));
            },
        }
    }

    pub fn reference(x: *const StateCase, s: c.Shape, data: [][]u8, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        switch (x.op) {
            .kda_step => {
                const H = s.k;
                const D = s.n;
                const W = H * D;
                const C3 = 3 * W;
                const ps = C3 + 2 * D + H;
                const proj = std.mem.bytesAsSlice(f32, data[0]);
                const cs_in = std.mem.bytesAsSlice(f32, data[1]);
                const cw = std.mem.bytesAsSlice(f32, data[2]);
                const fb = std.mem.bytesAsSlice(f32, data[3]);
                const gb = std.mem.bytesAsSlice(f32, data[4]);
                const ae = std.mem.bytesAsSlice(f32, data[5]);
                const dtb = std.mem.bytesAsSlice(f32, data[6]);
                const st_in = std.mem.bytesAsSlice(f32, data[7]);
                const onw = std.mem.bytesAsSlice(f32, data[8]);
                const st_off = s.rows * W;
                const cs_off = st_off + H * D * D;
                for (0..H * D * D) |i| want[st_off + i] = st_in[i];
                for (0..H) |h| {
                    for (0..s.rows) |r| {
                        var q: [64]f64 = undefined;
                        var k: [64]f64 = undefined;
                        var v: [64]f64 = undefined;
                        var gv: [64]f64 = undefined;
                        for (0..3) |part| for (0..D) |d| {
                            const ch = part * W + h * D + d;
                            var acc: f64 = 0;
                            for (0..4) |j| {
                                const e_i = r + j;
                                const xv: f64 = if (e_i < 3) cs_in[e_i * C3 + ch] else proj[(e_i - 3) * ps + ch];
                                acc += xv * @as(f64, cw[j * C3 + ch]);
                            }
                            const sl = acc * m32.sigF64(acc);
                            if (part == 0) q[d] = sl else if (part == 1) k[d] = sl else v[d] = sl;
                        };
                        var pq: f64 = 0;
                        var pk: f64 = 0;
                        for (0..D) |d| {
                            pq += q[d] * q[d];
                            pk += k[d] * k[d];
                            gv[d] = @exp(-5.0 * m32.sigF64(@as(f64, ae[h]) * (@as(f64, fb[r * W + h * D + d]) + @as(f64, dtb[h * D + d]))));
                        }
                        const rq = 1.0 / @sqrt(pq + 1e-6);
                        const rk = 1.0 / @sqrt(pk + 1e-6);
                        const qs = 1.0 / @sqrt(@as(f64, @floatFromInt(D)));
                        for (0..D) |d| {
                            q[d] = (q[d] * rq) * qs;
                            k[d] *= rk;
                        }
                        const beta = m32.sigF64(proj[r * ps + C3 + 2 * D + h]);
                        var yh: [64]f64 = undefined;
                        for (0..D) |dv| {
                            var kv: f64 = 0;
                            for (0..D) |ds| {
                                const si = st_off + (h * D + dv) * D + ds;
                                want[si] *= gv[ds];
                                kv += want[si] * k[ds];
                            }
                            const delta = (v[dv] - kv) * beta;
                            var o: f64 = 0;
                            for (0..D) |ds| {
                                const si = st_off + (h * D + dv) * D + ds;
                                want[si] += k[ds] * delta;
                                o += want[si] * q[ds];
                            }
                            yh[dv] = o;
                        }
                        var po: f64 = 0;
                        for (0..D) |d| po += yh[d] * yh[d];
                        const rn = 1.0 / @sqrt(po / @as(f64, @floatFromInt(D)) + 1e-5);
                        for (0..D) |d| {
                            const out_v = (yh[d] * rn) * @as(f64, onw[d]) * m32.sigF64(gb[r * W + h * D + d]);
                            want[r * W + h * D + d] = out_v;
                            mag[r * W + h * D + d] = @abs(out_v) + 1.0;
                        }
                    }
                    for (0..3) |m| for (0..3) |part| for (0..D) |d| {
                        const ch = part * W + h * D + d;
                        const e_i = s.rows + m;
                        want[cs_off + m * C3 + ch] = if (e_i < 3) cs_in[e_i * C3 + ch] else proj[(e_i - 3) * ps + ch];
                        mag[cs_off + m * C3 + ch] = @abs(want[cs_off + m * C3 + ch]);
                    };
                }
                for (0..H * D * D) |i| mag[st_off + i] = @abs(want[st_off + i]) + 1.0;
            },
            .mla_norms => {
                const ik_w = s.n;
                const stride = 128 + ik_w + 8;
                const xp = std.mem.bytesAsSlice(f32, data[0]);
                const kvw = std.mem.bytesAsSlice(u16, data[1]);
                const ikw = std.mem.bytesAsSlice(u16, data[3]);
                const ikb = std.mem.bytesAsSlice(u16, data[4]);
                const qw = std.mem.bytesAsSlice(u16, data[7]);
                const off_ik = s.rows * 64;
                const off_iw = off_ik + s.rows * ik_w;
                const off_qr = off_iw + s.rows * 8;
                const ik_wf: f64 = @floatFromInt(ik_w);
                for (0..s.rows) |r| {
                    const row = xp[r * stride ..][0..stride];
                    var sq_kv: f64 = 0;
                    var sq_q: f64 = 0;
                    for (0..64) |d| {
                        sq_kv += @as(f64, row[64 + d]) * @as(f64, row[64 + d]);
                        sq_q += @as(f64, row[d]) * @as(f64, row[d]);
                    }
                    var mean: f64 = 0;
                    for (0..ik_w) |d| mean += row[128 + d];
                    mean /= ik_wf;
                    var var_ik: f64 = 0;
                    for (0..ik_w) |d| {
                        const df = @as(f64, row[128 + d]) - mean;
                        var_ik += df * df;
                    }
                    const inv_kv = 1.0 / @sqrt(sq_kv / 64.0 + 1e-5);
                    const inv_q = 1.0 / @sqrt(sq_q / 64.0 + 1e-5);
                    const inv_ik = 1.0 / @sqrt(var_ik / ik_wf + 1e-6);
                    for (0..64) |d| {
                        want[r * 64 + d] = (@as(f64, row[64 + d]) * inv_kv) * c.fromBf16(kvw[d]);
                        mag[r * 64 + d] = @abs(want[r * 64 + d]);
                        want[off_qr + r * 64 + d] = (@as(f64, row[d]) * inv_q) * c.fromBf16(qw[d]);
                        mag[off_qr + r * 64 + d] = @abs(want[off_qr + r * 64 + d]);
                    }
                    for (0..ik_w) |d| {
                        want[off_ik + r * ik_w + d] = ((@as(f64, row[128 + d]) - mean) * inv_ik) * c.fromBf16(ikw[d]) + c.fromBf16(ikb[d]);
                        mag[off_ik + r * ik_w + d] = @abs(want[off_ik + r * ik_w + d]) + 1.0;
                    }
                    for (0..8) |d| {
                        want[off_iw + r * 8 + d] = @as(f64, row[128 + ik_w + d]) * (1.0 / 64.0);
                        mag[off_iw + r * 8 + d] = @abs(want[off_iw + r * 8 + d]);
                    }
                }
            },
            .scale => {
                for (std.mem.bytesAsSlice(f32, data[0]), 0..) |v, i| {
                    want[i] = @as(f64, v) * (1.0 / 64.0);
                    mag[i] = @abs(want[i]);
                }
            },
            .pool => {
                const ik = std.mem.bytesAsSlice(f32, data[0]);
                const ig = std.mem.bytesAsSlice(f32, data[1]);
                const ape = std.mem.bytesAsSlice(u16, data[2]);
                for (0..s.rows) |blk| for (0..s.n) |d| {
                    var lg: [4]f64 = undefined;
                    var top: f64 = -std.math.inf(f64);
                    for (0..4) |j| {
                        lg[j] = @as(f64, ig[(blk * 4 + j) * s.n + d]) + c.fromBf16(ape[j * s.n + d]);
                        top = if (j == 0) lg[j] else if (std.math.isNan(top) or std.math.isNan(lg[j])) std.math.nan(f64) else @max(top, lg[j]);
                    }
                    var sum: f64 = 0;
                    var ex: [4]f64 = undefined;
                    for (0..4) |j| {
                        ex[j] = @exp(lg[j] - top);
                        sum += ex[j];
                    }
                    var out: f64 = 0;
                    var mg: f64 = 0;
                    for (0..4) |j| {
                        const t = (ex[j] / sum) * @as(f64, ik[(blk * 4 + j) * s.n + d]);
                        out += t;
                        mg += @abs(t);
                    }
                    want[blk * s.n + d] = out;
                    mag[blk * s.n + d] = mg;
                };
            },
        }
    }
};

pub fn collect(s: *bits.Suite, only: ?[]const u8) !void {
    const ops = [_]Op{ .kda_step, .mla_norms, .scale, .pool };
    for (ops) |op| {
        if (s.wanted(only, StateCase.nameOf(op, null))) try m32.addCase(s, StateCase, try StateCase.init(s, op, null));
    }
    const ctrls = [_]struct { op: Op, gate: g.Gate }{
        .{ .op = .kda_step, .gate = .shapes },
        .{ .op = .mla_norms, .gate = .shapes },
        .{ .op = .scale, .gate = .shapes },
        .{ .op = .pool, .gate = .nonfinite },
    };
    for (ctrls) |ct| {
        if (s.wanted(only, StateCase.nameOf(ct.op, ct.gate))) try m32.addCase(s, StateCase, try StateCase.init(s, ct.op, ct.gate));
    }
}
