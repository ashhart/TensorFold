//! Kernel contract probes & planted red controls for GLM float32 hyper-connection kernels.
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
const act32 = tf.glm.activation32;

const hc_shapes = [_]c.Shape{ .{ .rows = 4, .n = 256, .k = 256 }, .{ .rows = 1, .n = 256, .k = 256 }, .{ .rows = 8, .n = 256, .k = 256 } };

const Op = enum { streams, stream_mean, hc_expand, hc_mix, hc_split };

const HcCase = struct {
    op: Op,
    pipe: mtl.Pipeline,
    ctrl: ?g.Gate = null,
    label: []const u8,

    fn init(s: *bits.Suite, op: Op, ctrl: ?g.Gate) !HcCase {
        const raw = try m32.requireSource(s, sources.glm32_hc);
        const fn_name: [:0]const u8 = switch (op) {
            .streams => "glm32_streams_f32",
            .stream_mean => "glm32_stream_mean_f32",
            .hc_expand => "glm32_hc_expand_f32",
            .hc_mix => "glm32_hc_mix_f32",
            .hc_split => "glm32_hc_split_f32",
        };
        const text = if (ctrl == null) try s.a.dupe(u8, raw) else switch (op) {
            .streams => try bits.edited(s.a, raw, "glm32_streams_f32", "x[(size_t(r) * 4u + s) * dims.x + d] = v;", "x[(size_t(r) * 4u + s) * dims.x + d] = float(bfloat(v));"),
            .stream_mean => try bits.edited(s.a, raw, "glm32_stream_mean_f32", "y[size_t(r) * dims.x + d] = raw * 0.25f;", "y[size_t(r) * dims.x + d] = float(bfloat(raw * 0.25f));"),
            .hc_expand => try bits.edited(s.a, raw, "glm32_hc_expand_f32", "xnew[(size_t(r) * 4u + s) * D + d] = y + mm;", "xnew[(size_t(r) * 4u + s) * D + d] = float(bfloat(y + mm));"),
            .hc_mix => try bits.edited(s.a, raw, "glm32_hc_mix_f32", "part[(size_t(r) * a.slices + j) * HC_PARTS + tid] = s;", "part[(size_t(r) * a.slices + j) * HC_PARTS + tid] = float(bfloat(s));"),
            .hc_split => try bits.edited(s.a, raw, "glm32_hc_split_f32", "normed[size_t(r) * a.hidden + d] = (xc * inv) * float(normw[d]);", "normed[size_t(r) * a.hidden + d] = float(bfloat((xc * inv) * float(normw[d])));"),
        };
        defer s.a.free(text);
        return .{ .op = op, .pipe = try m32.pipePrecise(s.device, text, fn_name), .ctrl = ctrl, .label = nameOf(op, ctrl) };
    }

    fn nameOf(op: Op, ctrl: ?g.Gate) []const u8 {
        if (ctrl != null) return switch (op) {
            .streams => "control: glm launch act32 hc glm32_streams_f32 bf16 truncation",
            .stream_mean => "control: glm launch act32 hc glm32_stream_mean_f32 bf16 truncation",
            .hc_expand => "control: glm launch act32 hc glm32_hc_expand_f32 bf16 truncation",
            .hc_mix => "control: glm launch act32 hc glm32_hc_mix_f32 bf16 truncation",
            .hc_split => "control: glm launch act32 hc glm32_hc_split_f32 bf16 truncation",
        };
        return switch (op) {
            .streams => "glm launch act32 hc glm32_streams_f32",
            .stream_mean => "glm launch act32 hc glm32_stream_mean_f32",
            .hc_expand => "glm launch act32 hc glm32_hc_expand_f32",
            .hc_mix => "glm launch act32 hc glm32_hc_mix_f32",
            .hc_split => "glm launch act32 hc glm32_hc_split_f32",
        };
    }

    pub fn deinit(x: *HcCase) void {
        x.pipe.deinit();
    }

    pub fn controlGate(x: *const HcCase) ?g.Gate {
        return x.ctrl;
    }

    pub fn spec(x: *const HcCase) c.Spec {
        return switch (x.op) {
            .streams, .stream_mean, .hc_expand => .{ .name = x.label, .accum = .none, .depth = m32.depthFixed(8), .ops = 4, .out = .f32, .served = &hc_shapes, .sums = .{ .f16 = 0, .bf16 = 0, .why = "4-stream copy/mean/expand" } },
            .hc_mix => .{ .name = x.label, .accum = .none, .depth = m32.depthFixed(1024), .ops = 4, .out = .f32, .served = &hc_shapes, .sums = .{ .f16 = 0, .bf16 = 0, .why = "slice partial sums of 1024 terms" } },
            .hc_split => .{ .name = x.label, .accum = .none, .depth = m32.depthFixed(256), .ops = 64, .out = .f32, .served = &hc_shapes, .sums = .{ .f16 = 0, .bf16 = 0, .why = "20-iteration Sinkhorn + RMSNorm" } },
        };
    }

    pub fn plan(x: *const HcCase, s: c.Shape) ?m32.Plan {
        var p: m32.Plan = .{};
        switch (x.op) {
            .streams => {
                _ = p.add(.input, s.rows * s.n * 4);
                _ = p.add(.output, s.rows * 4 * s.n * 4);
                p.out_count = s.rows * 4 * s.n;
            },
            .stream_mean => {
                _ = p.add(.input, s.rows * 4 * s.n * 4);
                _ = p.add(.output, s.rows * s.n * 4);
                p.out_count = s.rows * s.n;
            },
            .hc_expand => {
                _ = p.add(.input, s.rows * 4 * s.n * 4);
                _ = p.add(.input, s.rows * s.n * 4);
                _ = p.add(.input, s.rows * 4 * 4);
                _ = p.add(.input, s.rows * 16 * 4);
                _ = p.add(.output, s.rows * 4 * s.n * 4);
                p.out_count = s.rows * 4 * s.n;
            },
            .hc_mix => {
                _ = p.add(.input, s.rows * 4 * s.n * 4);
                _ = p.add(.input, 24 * 4 * s.n * 2);
                _ = p.add(.output, s.rows * (4 * s.n / 1024) * 25 * 4);
                p.out_count = s.rows * (4 * s.n / 1024) * 25;
            },
            .hc_split => {
                _ = p.add(.input, s.rows * 4 * s.n * 4);
                _ = p.add(.input, s.rows * (4 * s.n / 1024) * 25 * 4);
                _ = p.add(.input, 3 * 4);
                _ = p.add(.input, 24 * 4);
                _ = p.add(.input, s.n * 2);
                _ = p.add(.output, s.rows * s.n * 4);
                _ = p.add(.output, s.rows * 4 * 4);
                _ = p.add(.output, s.rows * 16 * 4);
                p.out_count = s.rows * (s.n + 20);
            },
        }
        return p;
    }

    pub fn fill(x: *const HcCase, s: c.Shape, f: g.Fill, seed: u64, data: [][]u8) !void {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        switch (x.op) {
            .streams => {
                const h = std.mem.bytesAsSlice(f32, data[0]);
                m32.fillRandF32(h, seed, 2.0);
                if (f == .nonfinite) m32.plantF32(h, s.rows, s.n);
            },
            .stream_mean => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                m32.fillRandF32(xs, seed, 2.0);
                if (f == .nonfinite) m32.plantF32(xs, s.rows, 4 * s.n);
            },
            .hc_expand => {
                const xo = std.mem.bytesAsSlice(f32, data[0]);
                const br = std.mem.bytesAsSlice(f32, data[1]);
                m32.fillRandF32(xo, seed, 2.0);
                m32.fillRandF32(br, seed + 1, 2.0);
                m32.fillRandF32(std.mem.bytesAsSlice(f32, data[2]), seed + 2, 1.0);
                m32.fillRandF32(std.mem.bytesAsSlice(f32, data[3]), seed + 3, 0.5);
                if (f == .nonfinite) m32.plantF32(br, s.rows, s.n);
            },
            .hc_mix => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                m32.fillRandF32(xs, seed, 1.5);
                for (std.mem.bytesAsSlice(u16, data[1])) |*w| w.* = bits.bf((rnd.float(f32) - 0.5) * 0.2);
                if (f == .nonfinite) m32.plantF32(xs, s.rows, 4 * s.n);
            },
            .hc_split => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                const pt = std.mem.bytesAsSlice(f32, data[1]);
                m32.fillRandF32(xs, seed, 1.5);
                m32.fillRandF32(pt, seed + 1, 1.0);
                for (0..s.rows) |r| pt[r * 25 + 24] = 50.0 + rnd.float(f32) * 10.0;
                m32.fillRandF32(std.mem.bytesAsSlice(f32, data[2]), seed + 2, 0.2);
                m32.fillRandF32(std.mem.bytesAsSlice(f32, data[3]), seed + 3, 0.2);
                for (std.mem.bytesAsSlice(u16, data[4])) |*w| w.* = bits.bf(0.5 + rnd.float(f32));
                if (f == .nonfinite) m32.plantF32(xs, s.rows, 4 * s.n);
            },
        }
    }

    pub fn encode(x: *const HcCase, e: mtl.ComputeEncoder, r: []const rig_.Ref, s: c.Shape) void {
        e.setPipeline(x.pipe);
        const rows: u32 = @intCast(s.rows);
        const n: u32 = @intCast(s.n);
        for (r, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        switch (x.op) {
            .streams, .stream_mean => {
                e.setValue([2]u32{ n, rows }, 2);
                e.dispatchGroups(mtl.Size.of((n + 255) / 256, rows, 1), mtl.Size.of(256, 1, 1));
            },
            .hc_expand => {
                e.setValue([2]u32{ n, rows }, 5);
                e.dispatchGroups(mtl.Size.of((n + 255) / 256, rows, 1), mtl.Size.of(256, 1, 1));
            },
            .hc_mix => {
                const sl = (4 * n) / 1024;
                e.setValue(act32.HcArgs{ .rows = rows, .hidden = n, .slices = sl, .sinkhorn = 20, .eps = 1e-5, .hc_eps = 1e-6 }, 3);
                e.dispatchGroups(mtl.Size.of(sl, rows, 1), mtl.Size.of(256, 1, 1));
            },
            .hc_split => {
                const sl = (4 * n) / 1024;
                e.setValue(act32.HcArgs{ .rows = rows, .hidden = n, .slices = sl, .sinkhorn = 20, .eps = 1e-5, .hc_eps = 1e-6 }, 8);
                e.dispatchGroups(mtl.Size.of(rows, 2, 1), mtl.Size.of(256, 1, 1));
            },
        }
    }

    pub fn reference(x: *const HcCase, s: c.Shape, data: [][]u8, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        switch (x.op) {
            .streams => {
                const h = std.mem.bytesAsSlice(f32, data[0]);
                for (0..s.rows) |r| for (0..4) |st_i| for (0..s.n) |d| {
                    want[(r * 4 + st_i) * s.n + d] = h[r * s.n + d];
                    mag[(r * 4 + st_i) * s.n + d] = @abs(@as(f64, h[r * s.n + d]));
                };
            },
            .stream_mean => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                for (0..s.rows) |r| for (0..s.n) |d| {
                    var sum: f64 = 0;
                    var mg: f64 = 0;
                    for (0..4) |st_i| {
                        const v: f64 = xs[(r * 4 + st_i) * s.n + d];
                        sum += v;
                        mg += @abs(v);
                    }
                    want[r * s.n + d] = sum * 0.25;
                    mag[r * s.n + d] = mg * 0.25;
                };
            },
            .hc_expand => {
                const xo = std.mem.bytesAsSlice(f32, data[0]);
                const br = std.mem.bytesAsSlice(f32, data[1]);
                const po = std.mem.bytesAsSlice(f32, data[2]);
                const co = std.mem.bytesAsSlice(f32, data[3]);
                for (0..s.rows) |r| for (0..4) |st_i| for (0..s.n) |d| {
                    const y = @as(f64, po[r * 4 + st_i]) * @as(f64, br[r * s.n + d]);
                    var mm: f64 = 0;
                    var mg: f64 = @abs(y);
                    for (0..4) |k| {
                        const t = @as(f64, co[r * 16 + k * 4 + st_i]) * @as(f64, xo[(r * 4 + k) * s.n + d]);
                        mm += t;
                        mg += @abs(t);
                    }
                    want[(r * 4 + st_i) * s.n + d] = y + mm;
                    mag[(r * 4 + st_i) * s.n + d] = mg;
                };
            },
            .hc_mix => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                const fnp = std.mem.bytesAsSlice(u16, data[1]);
                const slices = (4 * s.n) / 1024;
                for (0..s.rows) |r| for (0..slices) |j| {
                    const base = (r * slices + j) * 25;
                    @memset(want[base..][0..25], 0);
                    @memset(mag[base..][0..25], 0);
                    for (0..1024) |off| {
                        const v: f64 = xs[r * 4 * s.n + j * 1024 + off];
                        want[base + 24] += v * v;
                        mag[base + 24] += @abs(v * v);
                    }
                    for (0..6) |og| for (0..8) |sgn| for (0..32) |lane| for (0..4) |tm| for (0..4) |tn| {
                        const w_idx = ((((og * 8 + sgn) * 32 + lane) * slices + j) * 4 + tm) * 4 + tn;
                        const t = c.fromBf16(fnp[w_idx]) * @as(f64, xs[r * 4 * s.n + j * 1024 + sgn * 128 + lane * 4 + tn]);
                        want[base + og * 4 + tm] += t;
                        mag[base + og * 4 + tm] += @abs(t);
                    };
                };
            },
            .hc_split => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                const pt = std.mem.bytesAsSlice(f32, data[1]);
                const sc = std.mem.bytesAsSlice(f32, data[2]);
                const bv = std.mem.bytesAsSlice(f32, data[3]);
                const nw = std.mem.bytesAsSlice(u16, data[4]);
                const slices = (4 * s.n) / 1024;
                const post_off = s.rows * s.n;
                const comb_off = post_off + s.rows * 4;
                for (0..s.rows) |r| {
                    var mix: [25]f64 = @splat(0);
                    for (0..slices) |j| for (0..25) |i| {
                        mix[i] += pt[(r * slices + j) * 25 + i];
                    };
                    const inv_m = 1.0 / @sqrt(mix[24] / @as(f64, @floatFromInt(4 * s.n)) + 1e-5);
                    for (0..24) |i| mix[i] *= inv_m;
                    var pre: [4]f64 = undefined;
                    for (0..4) |i| {
                        pre[i] = 1.0 / (1.0 + @exp(-(mix[i] * sc[0] + bv[i]))) + 1e-6;
                        const pv = 2.0 / (1.0 + @exp(-(mix[4 + i] * sc[1] + bv[4 + i])));
                        want[post_off + r * 4 + i] = pv;
                        mag[post_off + r * 4 + i] = @abs(pv);
                    }
                    var rr: [4][4]f64 = undefined;
                    for (0..4) |ri| {
                        var vs: [4]f64 = undefined;
                        var rm: f64 = -std.math.inf(f64);
                        for (0..4) |ki| {
                            vs[ki] = mix[8 + ri * 4 + ki] * sc[2] + bv[8 + ri * 4 + ki];
                            rm = @max(rm, vs[ki]);
                        }
                        var sum: f64 = 0;
                        for (0..4) |ki| {
                            rr[ri][ki] = @exp(vs[ki] - rm);
                            sum += rr[ri][ki];
                        }
                        for (0..4) |ki| rr[ri][ki] = rr[ri][ki] / (sum + 1e-6) + 1e-6;
                    }
                    for (0..20) |iter| {
                        if (iter > 0) for (0..4) |ri| {
                            var rs: f64 = 0;
                            for (0..4) |ki| rs += rr[ri][ki];
                            for (0..4) |ki| rr[ri][ki] /= (rs + 1e-6);
                        };
                        for (0..4) |ki| {
                            var cs: f64 = 0;
                            for (0..4) |ri| cs += rr[ri][ki];
                            for (0..4) |ri| rr[ri][ki] /= (cs + 1e-6);
                        }
                    }
                    for (0..4) |ri| for (0..4) |ki| {
                        want[comb_off + r * 16 + ri * 4 + ki] = rr[ri][ki];
                        mag[comb_off + r * 16 + ri * 4 + ki] = @abs(rr[ri][ki]);
                    };
                    var xc: [256]f64 = undefined;
                    var xcm: [256]f64 = undefined;
                    var sq: f64 = 0;
                    for (0..s.n) |d| {
                        var v: f64 = 0;
                        var vm: f64 = 0;
                        for (0..4) |st_i| {
                            const t = pre[st_i] * @as(f64, xs[(r * 4 + st_i) * s.n + d]);
                            v += t;
                            vm += @abs(t);
                        }
                        xc[d] = v;
                        xcm[d] = vm;
                        sq += v * v;
                    }
                    const inv_n = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(s.n)) + 1e-5);
                    for (0..s.n) |d| {
                        const nv = (xc[d] * inv_n) * c.fromBf16(nw[d]);
                        want[r * s.n + d] = nv;
                        mag[r * s.n + d] = xcm[d] * inv_n * @abs(c.fromBf16(nw[d])) + @abs(nv);
                    }
                }
            },
        }
    }
};

pub fn collect(s: *bits.Suite, only: ?[]const u8) !void {
    const ops = [_]Op{ .streams, .stream_mean, .hc_expand, .hc_mix, .hc_split };
    for (ops) |op| {
        if (s.wanted(only, HcCase.nameOf(op, null))) try m32.addCase(s, HcCase, try HcCase.init(s, op, null));
    }
    for (ops) |op| {
        if (s.wanted(only, HcCase.nameOf(op, .shapes))) try m32.addCase(s, HcCase, try HcCase.init(s, op, .shapes));
    }
}
