//! Kernel contract probes & planted red controls for GLM float32 linear, norm, SwiGLU and MoE kernels.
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
const lin32 = tf.glm.linear32;

const linear_shapes = [_]c.Shape{ .{ .rows = 4, .n = 64, .k = 128 }, .{ .rows = 1, .n = 32, .k = 64 }, .{ .rows = 8, .n = 64, .k = 256 } };
const elem_shapes = [_]c.Shape{ .{ .rows = 4, .n = 128, .k = 128 }, .{ .rows = 1, .n = 64, .k = 64 }, .{ .rows = 8, .n = 256, .k = 256 } };
const comb_shapes = [_]c.Shape{ .{ .rows = 4, .n = 64, .k = 4 }, .{ .rows = 1, .n = 64, .k = 4 }, .{ .rows = 8, .n = 128, .k = 8 } };

const Op = enum { embed, rms, add, swiglu, affine_dense, bf16_dense, moe_gateup, moe_down, moe_combine };

const MathCase = struct {
    op: Op,
    pipe: mtl.Pipeline,
    ctrl: ?g.Gate = null,
    label: []const u8,

    fn init(s: *bits.Suite, op: Op, ctrl: ?g.Gate) !MathCase {
        const raw = try m32.requireSource(s, sources.glm32_linear);
        const fn_name: [:0]const u8 = switch (op) {
            .embed => "glm32_embed_f32",
            .rms => "glm32_rms_f32",
            .add => "glm32_add_f32",
            .swiglu => "glm32_swiglu_f32",
            .affine_dense => "glm32_affine_dense_f32",
            .bf16_dense => "glm32_bf16_dense_f32",
            .moe_gateup => "glm32_moe_gateup_f32",
            .moe_down => "glm32_moe_down_f32",
            .moe_combine => "glm32_moe_combine_f32",
        };
        const text = if (ctrl == null) try s.a.dupe(u8, raw) else switch (op) {
            .embed => try bits.edited(s.a, raw, "glm32_embed_f32", "code * float(s[g]) + float(b[g]);", "float(bfloat(code * float(s[g]) + float(b[g])));"),
            .rms => try bits.edited(s.a, raw, "glm32_rms_f32", "(xr[j] * inv) * float(w[j]);", "float(bfloat((xr[j] * inv) * float(w[j])));"),
            .add => try bits.edited(s.a, raw, "glm32_add_f32", "out[i] = a[i] + b[i];", "out[i] = float(bfloat(a[i] + b[i]));"),
            .swiglu => try bits.edited(s.a, raw, "glm32_swiglu_f32", "isnan(g) ? g : metal::min(g, a.eps)", "metal::min(g, a.eps)"),
            .affine_dense => try bits.edited(s.a, raw, "glm32_affine_dense_f32", "acc += xr[kk] * wv;", "acc = float(bfloat(acc + xr[kk] * wv));"),
            .bf16_dense => try bits.edited(s.a, raw, "glm32_bf16_dense_f32", "acc += xr[kk] * float(wr[kk]);", "acc = float(bfloat(acc + xr[kk] * float(wr[kk])));"),
            .moe_gateup => try bits.edited(s.a, raw, "glm32_moe_gateup_f32", "isnan(ga) ? ga : metal::min(ga, a.limit)", "metal::min(ga, a.limit)"),
            .moe_down => try bits.edited(s.a, raw, "glm32_moe_down_f32", "acc += xr[kk] * (glm32_code(wr, kk, a.bits) * float(sr[g]) + float(br[g]));", "acc = float(bfloat(acc + xr[kk] * (glm32_code(wr, kk, a.bits) * float(sr[g]) + float(br[g]))));"),
            .moe_combine => try bits.edited(s.a, raw, "glm32_moe_combine_f32", "acc + ys[size_t(r) * a.hidden + d];", "float(bfloat(acc + ys[size_t(r) * a.hidden + d]));"),
        };
        defer s.a.free(text);
        return .{ .op = op, .pipe = try m32.pipePrecise(s.device, text, fn_name), .ctrl = ctrl, .label = nameOf(op, ctrl) };
    }

    fn nameOf(op: Op, ctrl: ?g.Gate) []const u8 {
        if (ctrl != null) return switch (op) {
            .embed => "control: glm launch act32 linear glm32_embed_f32 bf16 truncation",
            .rms => "control: glm launch act32 linear glm32_rms_f32 bf16 truncation",
            .add => "control: glm launch act32 linear glm32_add_f32 bf16 truncation",
            .swiglu => "control: glm launch act32 linear glm32_swiglu_f32 drops NaN",
            .affine_dense => "control: glm launch act32 linear glm32_affine_dense_f32 bf16 accumulator",
            .bf16_dense => "control: glm launch act32 linear glm32_bf16_dense_f32 bf16 accumulator",
            .moe_gateup => "control: glm launch act32 linear glm32_moe_gateup_f32 drops NaN",
            .moe_down => "control: glm launch act32 linear glm32_moe_down_f32 bf16 accumulator",
            .moe_combine => "control: glm launch act32 linear glm32_moe_combine_f32 bf16 truncation",
        };
        return switch (op) {
            .embed => "glm launch act32 linear glm32_embed_f32",
            .rms => "glm launch act32 linear glm32_rms_f32",
            .add => "glm launch act32 linear glm32_add_f32",
            .swiglu => "glm launch act32 linear glm32_swiglu_f32",
            .affine_dense => "glm launch act32 linear glm32_affine_dense_f32",
            .bf16_dense => "glm launch act32 linear glm32_bf16_dense_f32",
            .moe_gateup => "glm launch act32 linear glm32_moe_gateup_f32",
            .moe_down => "glm launch act32 linear glm32_moe_down_f32",
            .moe_combine => "glm launch act32 linear glm32_moe_combine_f32",
        };
    }

    pub fn deinit(x: *MathCase) void {
        x.pipe.deinit();
    }

    pub fn controlGate(x: *const MathCase) ?g.Gate {
        return x.ctrl;
    }

    pub fn spec(x: *const MathCase) c.Spec {
        return switch (x.op) {
            .affine_dense, .bf16_dense, .moe_down => .{ .name = x.label, .accum = .f32, .depth = m32.depthK, .ops = 2, .out = .f32, .served = &linear_shapes },
            .moe_gateup => .{ .name = x.label, .accum = .none, .depth = m32.depthK, .ops = 24, .out = .f32, .served = &linear_shapes, .sums = .{ .f16 = 0, .bf16 = 0, .why = "SwiGLU non-linear post-op over dot product" } },
            .moe_combine => .{ .name = x.label, .accum = .none, .depth = m32.depthFixed(16), .ops = 4, .out = .f32, .served = &comb_shapes, .sums = .{ .f16 = 0, .bf16 = 0, .why = "short 4..8-term combine sum" } },
            .rms => .{ .name = x.label, .accum = .none, .depth = m32.depthK, .ops = 16, .out = .f32, .served = &elem_shapes, .sums = .{ .f16 = 0, .bf16 = 0, .why = "non-linear rsqrt normalization" } },
            .embed => .{ .name = x.label, .accum = .none, .depth = m32.depthOne, .ops = 2, .out = .f32, .served = &elem_shapes, .sums = .{ .f16 = 0, .bf16 = 0, .why = "pointwise dequant lookup" } },
            .add, .swiglu => .{ .name = x.label, .accum = .none, .depth = m32.depthOne, .ops = 16, .out = .f32, .served = &elem_shapes, .sums = .{ .f16 = 0, .bf16 = 0, .why = "pointwise op" } },
        };
    }

    pub fn plan(x: *const MathCase, s: c.Shape) ?m32.Plan {
        var p: m32.Plan = .{};
        switch (x.op) {
            .embed => {
                _ = p.add(.input, s.rows * 4);
                _ = p.add(.input, 32 * s.n * 4 / 8);
                _ = p.add(.input, 32 * (s.n / 64) * 2);
                _ = p.add(.input, 32 * (s.n / 64) * 2);
                _ = p.add(.output, s.rows * s.n * 4);
                p.out_count = s.rows * s.n;
            },
            .rms => {
                _ = p.add(.input, s.rows * s.n * 4);
                _ = p.add(.input, s.n * 2);
                _ = p.add(.output, s.rows * s.n * 4);
                p.out_count = s.rows * s.n;
            },
            .add => {
                _ = p.add(.input, s.rows * s.n * 4);
                _ = p.add(.input, s.rows * s.n * 4);
                _ = p.add(.output, s.rows * s.n * 4);
                p.out_count = s.rows * s.n;
            },
            .swiglu => {
                _ = p.add(.input, s.rows * 2 * s.n * 4);
                _ = p.add(.output, s.rows * s.n * 4);
                p.out_count = s.rows * s.n;
            },
            .affine_dense => {
                _ = p.add(.input, s.rows * s.k * 4);
                _ = p.add(.input, s.n * s.k * 4 / 8);
                _ = p.add(.input, s.n * (s.k / 64) * 2);
                _ = p.add(.input, s.n * (s.k / 64) * 2);
                _ = p.add(.output, s.rows * s.n * 4);
                p.out_count = s.rows * s.n;
            },
            .bf16_dense => {
                _ = p.add(.input, s.rows * s.k * 4);
                _ = p.add(.input, s.n * s.k * 2);
                _ = p.add(.output, s.rows * s.n * 4);
                p.out_count = s.rows * s.n;
            },
            .moe_gateup => {
                _ = p.add(.input, s.rows * s.k * 4);
                _ = p.add(.input, s.rows * 2 * 4);
                _ = p.add(.input, 4 * s.n * s.k * 4 / 8);
                _ = p.add(.input, 4 * s.n * (s.k / 64) * 2);
                _ = p.add(.input, 4 * s.n * (s.k / 64) * 2);
                _ = p.add(.input, 4 * s.n * s.k * 4 / 8);
                _ = p.add(.input, 4 * s.n * (s.k / 64) * 2);
                _ = p.add(.input, 4 * s.n * (s.k / 64) * 2);
                _ = p.add(.output, s.rows * 2 * s.n * 4);
                p.out_count = s.rows * 2 * s.n;
            },
            .moe_down => {
                _ = p.add(.input, s.rows * 2 * s.k * 4);
                _ = p.add(.input, s.rows * 2 * 4);
                _ = p.add(.input, 4 * s.n * s.k * 4 / 8);
                _ = p.add(.input, 4 * s.n * (s.k / 64) * 2);
                _ = p.add(.input, 4 * s.n * (s.k / 64) * 2);
                _ = p.add(.output, s.rows * 2 * s.n * 4);
                p.out_count = s.rows * 2 * s.n;
            },
            .moe_combine => {
                _ = p.add(.input, s.rows * s.n * 4);
                _ = p.add(.input, s.rows * s.k * s.n * 4);
                _ = p.add(.input, s.rows * s.k * 4);
                _ = p.add(.output, s.rows * s.n * 4);
                p.out_count = s.rows * s.n;
            },
        }
        return p;
    }

    pub fn fill(x: *const MathCase, s: c.Shape, f: g.Fill, seed: u64, data: [][]u8) !void {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        switch (x.op) {
            .embed => {
                for (std.mem.bytesAsSlice(u32, data[0]), 0..) |*id, i| id.* = @intCast(i % 32);
                m32.fillAffine(data[1], data[2], data[3], seed + 1, false);
                if (f == .nonfinite) {
                    const ss = std.mem.bytesAsSlice(u16, data[2]);
                    ss[0] = 0x7fc0;
                    if (s.rows > 1) ss[s.n / 64] = 0x7f80;
                    if (s.rows > 2) ss[2 * (s.n / 64)] = 0xff80;
                }
            },
            .rms => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                m32.fillRandF32(xs, seed, 2.0);
                for (std.mem.bytesAsSlice(u16, data[1])) |*w| w.* = bits.bf(0.5 + rnd.float(f32));
                if (f == .nonfinite) m32.plantF32(xs, s.rows, s.n);
            },
            .add => {
                const a = std.mem.bytesAsSlice(f32, data[0]);
                const b = std.mem.bytesAsSlice(f32, data[1]);
                m32.fillRandF32(a, seed, 2.0);
                m32.fillRandF32(b, seed + 1, 2.0);
                if (f == .nonfinite) m32.plantF32(a, s.rows, s.n);
            },
            .swiglu => {
                const gu = std.mem.bytesAsSlice(f32, data[0]);
                m32.fillRandF32(gu, seed, 3.0);
                if (f == .nonfinite) m32.plantF32(gu, s.rows, 2 * s.n);
            },
            .affine_dense => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                if (f == .stress) {
                    for (0..s.rows) |r| m32.fillStressPair(xs[r * s.k ..][0..s.k], seed + r);
                    m32.fillAffine(data[1], data[2], data[3], seed + 1, true);
                } else {
                    m32.fillRandF32(xs, seed, 2.0);
                    m32.fillAffine(data[1], data[2], data[3], seed + 1, false);
                    if (f == .nonfinite) m32.plantF32(xs, s.rows, s.k);
                }
            },
            .bf16_dense => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                const ws = std.mem.bytesAsSlice(u16, data[1]);
                if (f == .stress) {
                    for (0..s.rows) |r| m32.fillStressPair(xs[r * s.k ..][0..s.k], seed + r);
                    @memset(ws, bits.bf(1.0));
                } else {
                    m32.fillRandF32(xs, seed, 2.0);
                    for (ws) |*w| w.* = bits.bf((rnd.float(f32) - 0.5) * 0.5);
                    if (f == .nonfinite) m32.plantF32(xs, s.rows, s.k);
                }
            },
            .moe_gateup => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                m32.fillRandF32(xs, seed, 2.0);
                for (std.mem.bytesAsSlice(i32, data[1]), 0..) |*p, i| p.* = @intCast(i % 4);
                m32.fillAffine(data[2], data[3], data[4], seed + 1, false);
                m32.fillAffine(data[5], data[6], data[7], seed + 2, false);
                if (f == .nonfinite) m32.plantF32(xs, s.rows, s.k);
            },
            .moe_down => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                for (std.mem.bytesAsSlice(i32, data[1]), 0..) |*p, i| p.* = @intCast(i % 4);
                if (f == .stress) {
                    for (0..s.rows * 2) |r| m32.fillStressPair(xs[r * s.k ..][0..s.k], seed + r);
                    m32.fillAffine(data[2], data[3], data[4], seed + 1, true);
                } else {
                    m32.fillRandF32(xs, seed, 2.0);
                    m32.fillAffine(data[2], data[3], data[4], seed + 1, false);
                    if (f == .nonfinite) m32.plantF32(xs, s.rows * 2, s.k);
                }
            },
            .moe_combine => {
                const ys = std.mem.bytesAsSlice(f32, data[0]);
                const ye = std.mem.bytesAsSlice(f32, data[1]);
                const ws = std.mem.bytesAsSlice(f32, data[2]);
                m32.fillRandF32(ys, seed, 2.0);
                m32.fillRandF32(ye, seed + 1, 2.0);
                m32.fillRandF32(ws, seed + 2, 1.0);
                if (f == .nonfinite) m32.plantF32(ys, s.rows, s.n);
            },
        }
    }

    pub fn encode(x: *const MathCase, e: mtl.ComputeEncoder, r: []const rig_.Ref, s: c.Shape) void {
        e.setPipeline(x.pipe);
        const rows: u32 = @intCast(s.rows);
        const n: u32 = @intCast(s.n);
        const k: u32 = @intCast(s.k);
        for (r, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        switch (x.op) {
            .embed => {
                e.setValue(lin32.EmbedArgs{ .rows = rows, .hidden = n, .bits = 4, .group = 64 }, 5);
                e.dispatchGroups(mtl.Size.of((n + 127) / 128, rows, 1), mtl.Size.of(128, 1, 1));
            },
            .rms => {
                e.setValue(lin32.RowsArgs{ .rows = rows, .width = n, .x_stride = n, .y_stride = n, .eps = 1e-5 }, 3);
                e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
            },
            .add => {
                e.setValue(rows * n, 3);
                e.dispatchGroups(mtl.Size.of((rows * n + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
            },
            .swiglu => {
                e.setValue(lin32.RowsArgs{ .rows = rows, .width = n, .x_stride = 2 * n, .y_stride = n, .eps = 10.0 }, 2);
                e.dispatchGroups(mtl.Size.of((n + 255) / 256, rows, 1), mtl.Size.of(256, 1, 1));
            },
            .affine_dense => {
                e.setValue(lin32.AffineArgs{ .rows = rows, .n = n, .k = k, .ldx = k, .ldo = n, .out_col0 = 0, .bits = 4, .group = 64 }, 5);
                e.dispatchGroups(mtl.Size.of((n + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
            },
            .bf16_dense => {
                e.setValue(lin32.Bf16Args{ .rows = rows, .n = n, .k = k, .ldx = k, .ldo = n }, 3);
                e.dispatchGroups(mtl.Size.of((n + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
            },
            .moe_gateup => {
                e.setValue(lin32.MoeArgs{ .rows = rows, .topk = 2, .n = n, .k = k, .experts = 4, .bits = 4, .group = 64, .up_bits = 4, .up_group = 64, .limit = 10.0 }, 9);
                e.dispatchGroups(mtl.Size.of((n + 3) / 4, rows * 2, 1), mtl.Size.of(128, 1, 1));
            },
            .moe_down => {
                e.setValue(lin32.MoeArgs{ .rows = rows, .topk = 2, .n = n, .k = k, .experts = 4, .bits = 4, .group = 64, .up_bits = 4, .up_group = 64, .limit = 0 }, 6);
                e.dispatchGroups(mtl.Size.of((n + 3) / 4, rows * 2, 1), mtl.Size.of(128, 1, 1));
            },
            .moe_combine => {
                e.setValue(lin32.CombArgs{ .rows = rows, .hidden = n, .topk = k }, 4);
                e.dispatchGroups(mtl.Size.of((n + 255) / 256, rows, 1), mtl.Size.of(256, 1, 1));
            },
        }
    }

    pub fn reference(x: *const MathCase, s: c.Shape, data: [][]u8, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        switch (x.op) {
            .embed => {
                const ids = std.mem.bytesAsSlice(u32, data[0]);
                const w = std.mem.bytesAsSlice(u32, data[1]);
                const sc = std.mem.bytesAsSlice(u16, data[2]);
                const bi = std.mem.bytesAsSlice(u16, data[3]);
                const rw = s.n * 4 / 32;
                const rg = s.n / 64;
                for (0..s.rows) |r| for (0..s.n) |d| {
                    const id = ids[r];
                    const v = m32.dequantCode(w, rw, id, d, 4) * c.fromBf16(sc[id * rg + d / 64]) + c.fromBf16(bi[id * rg + d / 64]);
                    want[r * s.n + d] = v;
                    mag[r * s.n + d] = @abs(v);
                };
            },
            .rms => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                const ws = std.mem.bytesAsSlice(u16, data[1]);
                for (0..s.rows) |r| {
                    var sq: f64 = 0;
                    for (0..s.n) |d| {
                        const v: f64 = xs[r * s.n + d];
                        sq += v * v;
                    }
                    const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(s.n)) + 1e-5);
                    for (0..s.n) |d| {
                        const v = (@as(f64, xs[r * s.n + d]) * inv) * c.fromBf16(ws[d]);
                        want[r * s.n + d] = v;
                        mag[r * s.n + d] = @abs(v);
                    }
                }
            },
            .add => {
                const a = std.mem.bytesAsSlice(f32, data[0]);
                const b = std.mem.bytesAsSlice(f32, data[1]);
                for (a, b, 0..) |av, bv, i| {
                    want[i] = @as(f64, av) + @as(f64, bv);
                    mag[i] = @abs(@as(f64, av)) + @abs(@as(f64, bv));
                }
            },
            .swiglu => {
                const gu = std.mem.bytesAsSlice(f32, data[0]);
                for (0..s.rows) |r| for (0..s.n) |d| {
                    const gv: f64 = gu[r * 2 * s.n + d];
                    const uv: f64 = gu[r * 2 * s.n + s.n + d];
                    const gt = if (std.math.isNan(gv)) gv else @min(gv, 10.0);
                    const up = if (std.math.isNan(uv)) uv else @min(@max(uv, -10.0), 10.0);
                    want[r * s.n + d] = (gt * m32.sigF64(gt)) * up;
                    mag[r * s.n + d] = @abs(want[r * s.n + d]);
                };
            },
            .affine_dense => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                const w = std.mem.bytesAsSlice(u32, data[1]);
                const sc = std.mem.bytesAsSlice(u16, data[2]);
                const bi = std.mem.bytesAsSlice(u16, data[3]);
                const rw = s.k * 4 / 32;
                const rg = s.k / 64;
                for (0..s.rows) |r| for (0..s.n) |col| {
                    var acc: f64 = 0;
                    var mg: f64 = 0;
                    for (0..s.k) |kk| {
                        const t = @as(f64, xs[r * s.k + kk]) * (m32.dequantCode(w, rw, col, kk, 4) * c.fromBf16(sc[col * rg + kk / 64]) + c.fromBf16(bi[col * rg + kk / 64]));
                        acc += t;
                        mg += @abs(t);
                    }
                    want[r * s.n + col] = acc;
                    mag[r * s.n + col] = mg;
                };
            },
            .bf16_dense => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                const ws = std.mem.bytesAsSlice(u16, data[1]);
                for (0..s.rows) |r| for (0..s.n) |col| {
                    var acc: f64 = 0;
                    var mg: f64 = 0;
                    for (0..s.k) |kk| {
                        const t = @as(f64, xs[r * s.k + kk]) * c.fromBf16(ws[col * s.k + kk]);
                        acc += t;
                        mg += @abs(t);
                    }
                    want[r * s.n + col] = acc;
                    mag[r * s.n + col] = mg;
                };
            },
            .moe_gateup => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                const pk = std.mem.bytesAsSlice(i32, data[1]);
                const gw = std.mem.bytesAsSlice(u32, data[2]);
                const gs = std.mem.bytesAsSlice(u16, data[3]);
                const gb = std.mem.bytesAsSlice(u16, data[4]);
                const uw = std.mem.bytesAsSlice(u32, data[5]);
                const us = std.mem.bytesAsSlice(u16, data[6]);
                const ub = std.mem.bytesAsSlice(u16, data[7]);
                const rw = s.k * 4 / 32;
                const rg = s.k / 64;
                for (0..s.rows * 2) |slot| for (0..s.n) |col| {
                    const r = slot / 2;
                    const erow = @as(usize, @intCast(pk[slot])) * s.n + col;
                    var ga: f64 = 0;
                    var ua: f64 = 0;
                    var mg: f64 = 0;
                    for (0..s.k) |kk| {
                        const xv: f64 = xs[r * s.k + kk];
                        const gval = xv * (m32.dequantCode(gw, rw, erow, kk, 4) * c.fromBf16(gs[erow * rg + kk / 64]) + c.fromBf16(gb[erow * rg + kk / 64]));
                        const uval = xv * (m32.dequantCode(uw, rw, erow, kk, 4) * c.fromBf16(us[erow * rg + kk / 64]) + c.fromBf16(ub[erow * rg + kk / 64]));
                        ga += gval;
                        ua += uval;
                        mg += @abs(gval) + @abs(uval);
                    }
                    const gt = if (std.math.isNan(ga)) ga else @min(ga, 10.0);
                    const up = if (std.math.isNan(ua)) ua else @min(@max(ua, -10.0), 10.0);
                    want[slot * s.n + col] = (gt * m32.sigF64(gt)) * up;
                    mag[slot * s.n + col] = mg * (@abs(up) + 1.0);
                };
            },
            .moe_down => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                const pk = std.mem.bytesAsSlice(i32, data[1]);
                const w = std.mem.bytesAsSlice(u32, data[2]);
                const sc = std.mem.bytesAsSlice(u16, data[3]);
                const bi = std.mem.bytesAsSlice(u16, data[4]);
                const rw = s.k * 4 / 32;
                const rg = s.k / 64;
                for (0..s.rows * 2) |slot| for (0..s.n) |col| {
                    const erow = @as(usize, @intCast(pk[slot])) * s.n + col;
                    var acc: f64 = 0;
                    var mg: f64 = 0;
                    for (0..s.k) |kk| {
                        const t = @as(f64, xs[slot * s.k + kk]) * (m32.dequantCode(w, rw, erow, kk, 4) * c.fromBf16(sc[erow * rg + kk / 64]) + c.fromBf16(bi[erow * rg + kk / 64]));
                        acc += t;
                        mg += @abs(t);
                    }
                    want[slot * s.n + col] = acc;
                    mag[slot * s.n + col] = mg;
                };
            },
            .moe_combine => {
                const ys = std.mem.bytesAsSlice(f32, data[0]);
                const ye = std.mem.bytesAsSlice(f32, data[1]);
                const ws = std.mem.bytesAsSlice(f32, data[2]);
                for (0..s.rows) |r| for (0..s.n) |d| {
                    var acc: f64 = 0;
                    var mg: f64 = @abs(@as(f64, ys[r * s.n + d]));
                    for (0..s.k) |kk| {
                        const t = @as(f64, ws[r * s.k + kk]) * @as(f64, ye[(r * s.k + kk) * s.n + d]);
                        acc += t;
                        mg += @abs(t);
                    }
                    want[r * s.n + d] = acc + @as(f64, ys[r * s.n + d]);
                    mag[r * s.n + d] = mg;
                };
            },
        }
    }

    pub fn simulate(x: *const MathCase, s: c.Shape, data: [][]u8, acc: c.Accum, order: g.Order, out: []f64) !void {
        var terms: [256]f64 = undefined;
        switch (x.op) {
            .affine_dense => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                const w = std.mem.bytesAsSlice(u32, data[1]);
                const sc = std.mem.bytesAsSlice(u16, data[2]);
                const bi = std.mem.bytesAsSlice(u16, data[3]);
                const rw = s.k * 4 / 32;
                const rg = s.k / 64;
                for (0..s.rows) |r| for (0..s.n) |col| {
                    for (0..s.k) |kk| terms[kk] = @as(f64, xs[r * s.k + kk]) * (m32.dequantCode(w, rw, col, kk, 4) * c.fromBf16(sc[col * rg + kk / 64]) + c.fromBf16(bi[col * rg + kk / 64]));
                    out[r * s.n + col] = m32.sumOrder(acc, order, terms[0..s.k]);
                };
            },
            .bf16_dense => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                const ws = std.mem.bytesAsSlice(u16, data[1]);
                for (0..s.rows) |r| for (0..s.n) |col| {
                    for (0..s.k) |kk| terms[kk] = @as(f64, xs[r * s.k + kk]) * c.fromBf16(ws[col * s.k + kk]);
                    out[r * s.n + col] = m32.sumOrder(acc, order, terms[0..s.k]);
                };
            },
            .moe_down => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                const pk = std.mem.bytesAsSlice(i32, data[1]);
                const w = std.mem.bytesAsSlice(u32, data[2]);
                const sc = std.mem.bytesAsSlice(u16, data[3]);
                const bi = std.mem.bytesAsSlice(u16, data[4]);
                const rw = s.k * 4 / 32;
                const rg = s.k / 64;
                for (0..s.rows * 2) |slot| for (0..s.n) |col| {
                    const erow = @as(usize, @intCast(pk[slot])) * s.n + col;
                    for (0..s.k) |kk| terms[kk] = @as(f64, xs[slot * s.k + kk]) * (m32.dequantCode(w, rw, erow, kk, 4) * c.fromBf16(sc[erow * rg + kk / 64]) + c.fromBf16(bi[erow * rg + kk / 64]));
                    out[slot * s.n + col] = m32.sumOrder(acc, order, terms[0..s.k]);
                };
            },
            else => @memset(out, 0),
        }
    }
};

pub fn collect(s: *bits.Suite, only: ?[]const u8) !void {
    const ops = [_]Op{ .embed, .rms, .add, .swiglu, .affine_dense, .bf16_dense, .moe_gateup, .moe_down, .moe_combine };
    for (ops) |op| {
        if (s.wanted(only, MathCase.nameOf(op, null))) try m32.addCase(s, MathCase, try MathCase.init(s, op, null));
    }
    const ctrls = [_]struct { op: Op, gate: g.Gate }{
        .{ .op = .embed, .gate = .shapes },
        .{ .op = .rms, .gate = .shapes },
        .{ .op = .add, .gate = .shapes },
        .{ .op = .swiglu, .gate = .nonfinite },
        .{ .op = .affine_dense, .gate = .sums },
        .{ .op = .bf16_dense, .gate = .sums },
        .{ .op = .moe_gateup, .gate = .nonfinite },
        .{ .op = .moe_down, .gate = .sums },
        .{ .op = .moe_combine, .gate = .shapes },
    };
    for (ctrls) |ct| {
        if (s.wanted(only, MathCase.nameOf(ct.op, ct.gate))) try m32.addCase(s, MathCase, try MathCase.init(s, ct.op, ct.gate));
    }
}
