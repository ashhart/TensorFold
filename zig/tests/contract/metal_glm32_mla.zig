//! Kernel contract probes & planted red controls for GLM float32 MLA absorb/unabsorb/attention kernels.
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

const mla_shapes = [_]c.Shape{ .{ .rows = 4, .n = 64, .k = 64 }, .{ .rows = 1, .n = 64, .k = 64 }, .{ .rows = 8, .n = 64, .k = 64 } };
const score_shapes = [_]c.Shape{ .{ .rows = 4, .n = 16, .k = 128 }, .{ .rows = 1, .n = 8, .k = 64 }, .{ .rows = 6, .n = 24, .k = 128 } };
const softmax_shapes = [_]c.Shape{ .{ .rows = 4, .n = 16, .k = 128 }, .{ .rows = 1, .n = 8, .k = 64 }, .{ .rows = 6, .n = 24, .k = 128 }, .{ .rows = 8, .n = 32, .k = 64 } };

const Op = enum { absorb_kvb, unabsorb_kvb, per_head_affine, index_scores, mla_scores, mla_softmax_values };

const MlaCase = struct {
    op: Op,
    pipe: mtl.Pipeline,
    ctrl: ?g.Gate = null,
    label: []const u8,

    fn init(s: *bits.Suite, op: Op, ctrl: ?g.Gate) !MlaCase {
        const raw = try m32.requireSource(s, sources.glm32_mla);
        const fn_name: [:0]const u8 = switch (op) {
            .absorb_kvb => "glm32_absorb_kvb_f32",
            .unabsorb_kvb => "glm32_unabsorb_kvb_f32",
            .per_head_affine => "glm32_per_head_affine_f32",
            .index_scores => "glm32_index_scores_f32",
            .mla_scores => "glm32_mla_scores_f32",
            .mla_softmax_values => "glm32_mla_softmax_values_f32",
        };
        const text = if (ctrl == null) try s.a.dupe(u8, raw) else switch (op) {
            .absorb_kvb => try bits.edited(s.a, raw, "glm32_absorb_kvb_f32", "acc += qr[kk] * wv;", "acc = float(bfloat(acc + qr[kk] * wv));"),
            .unabsorb_kvb => try bits.edited(s.a, raw, "glm32_unabsorb_kvb_f32", "acc += ar[kk] * (glm32_mla_code(wr, kk, a.bits) * float(sr[g]) + float(br[g]));", "acc = float(bfloat(acc + ar[kk] * (glm32_mla_code(wr, kk, a.bits) * float(sr[g]) + float(br[g]))));"),
            .per_head_affine => try bits.edited(s.a, raw, "glm32_per_head_affine_f32", "acc += xr[kk] * (glm32_mla_code(wr, kk, a.bits) * float(sr[g]) + float(br[g]));", "acc = float(bfloat(acc + xr[kk] * (glm32_mla_code(wr, kk, a.bits) * float(sr[g]) + float(br[g]))));"),
            .index_scores => try bits.edited(s.a, raw, "glm32_index_scores_f32", "isnan(dot) ? dot : metal::max(dot, 0.0f);", "metal::max(dot, 0.0f);"),
            .mla_scores => try bits.edited(s.a, raw, "glm32_mla_scores_f32", "dot += qr[d] * kr[d];", "dot = float(bfloat(dot + qr[d] * kr[d]));"),
            .mla_softmax_values => try bits.edited(s.a, raw, "glm32_mla_softmax_values_f32", "(!isnan(gm) && gdenom == 0.0f) ? 0.0f : acc / gdenom;", "acc / gdenom;"),
        };
        defer s.a.free(text);
        return .{ .op = op, .pipe = try m32.pipePrecise(s.device, text, fn_name), .ctrl = ctrl, .label = nameOf(op, ctrl) };
    }

    fn nameOf(op: Op, ctrl: ?g.Gate) []const u8 {
        if (ctrl != null) return switch (op) {
            .absorb_kvb => "control: glm launch act32 mla glm32_absorb_kvb_f32 bf16 accumulator",
            .unabsorb_kvb => "control: glm launch act32 mla glm32_unabsorb_kvb_f32 bf16 accumulator",
            .per_head_affine => "control: glm launch act32 mla glm32_per_head_affine_f32 bf16 accumulator",
            .index_scores => "control: glm launch act32 mla glm32_index_scores_f32 drops NaN",
            .mla_scores => "control: glm launch act32 mla glm32_mla_scores_f32 bf16 accumulator",
            .mla_softmax_values => "control: glm launch act32 mla glm32_mla_softmax_values_f32 all-masked NaN",
        };
        return switch (op) {
            .absorb_kvb => "glm launch act32 mla glm32_absorb_kvb_f32",
            .unabsorb_kvb => "glm launch act32 mla glm32_unabsorb_kvb_f32",
            .per_head_affine => "glm launch act32 mla glm32_per_head_affine_f32",
            .index_scores => "glm launch act32 mla glm32_index_scores_f32",
            .mla_scores => "glm launch act32 mla glm32_mla_scores_f32",
            .mla_softmax_values => "glm launch act32 mla glm32_mla_softmax_values_f32",
        };
    }

    pub fn deinit(x: *MlaCase) void {
        x.pipe.deinit();
    }

    pub fn controlGate(x: *const MlaCase) ?g.Gate {
        return x.ctrl;
    }

    pub fn spec(x: *const MlaCase) c.Spec {
        return switch (x.op) {
            .absorb_kvb, .unabsorb_kvb, .per_head_affine => .{ .name = x.label, .accum = .f32, .depth = m32.depthK, .ops = 2, .out = .f32, .served = &mla_shapes },
            .mla_scores => .{ .name = x.label, .accum = .f32, .depth = m32.depthK, .ops = 2, .out = .f32, .served = &score_shapes },
            .index_scores => .{ .name = x.label, .accum = .none, .depth = m32.depthFixed(256), .ops = 8, .out = .f32, .served = &score_shapes, .sums = .{ .f16 = 0, .bf16 = 0, .why = "ReLU-clamped head-weighted score sum" } },
            .mla_softmax_values => .{ .name = x.label, .accum = .none, .depth = m32.depthFixed(64), .ops = 24, .out = .f32, .served = &softmax_shapes, .sums = .{ .f16 = 0, .bf16 = 0, .why = "softmax exp + weighted sum" } },
        };
    }

    pub fn plan(x: *const MlaCase, s: c.Shape) ?m32.Plan {
        var p: m32.Plan = .{};
        switch (x.op) {
            .absorb_kvb, .unabsorb_kvb => {
                const H: usize = 2;
                const rows_w = H * (s.k + s.n);
                const k_w = if (x.op == .absorb_kvb) s.n else s.k;
                _ = p.add(.input, rows_w * k_w * 4 / 8);
                _ = p.add(.input, rows_w * (k_w / 64) * 2);
                _ = p.add(.input, rows_w * (k_w / 64) * 2);
                _ = p.add(.input, s.rows * H * s.k * 4);
                _ = p.add(.output, s.rows * H * s.n * 4);
                p.out_count = s.rows * H * s.n;
            },
            .per_head_affine => {
                const H: usize = 2;
                _ = p.add(.input, s.rows * H * s.k * 4);
                _ = p.add(.input, H * s.n * s.k * 4 / 8);
                _ = p.add(.input, H * s.n * (s.k / 64) * 2);
                _ = p.add(.input, H * s.n * (s.k / 64) * 2);
                _ = p.add(.output, s.rows * H * s.n * 4);
                p.out_count = s.rows * H * s.n;
            },
            .index_scores => {
                const blocks = (16 + s.rows) / 4;
                _ = p.add(.input, s.rows * 4 * 64 * 4);
                _ = p.add(.input, s.rows * 4 * 4);
                _ = p.add(.input, blocks * 64 * 4);
                _ = p.add(.output, s.rows * blocks * 4);
                p.out_count = s.rows * blocks;
            },
            .mla_scores => {
                const H: usize = 2;
                _ = p.add(.input, s.rows * H * s.k * 4);
                _ = p.add(.input, s.n * s.k * 4);
                _ = p.add(.input, s.rows * s.n * 4);
                _ = p.add(.output, s.rows * H * s.n * 4);
                p.out_count = s.rows * H * s.n;
            },
            .mla_softmax_values => {
                const H: usize = 2;
                _ = p.add(.input, s.rows * H * s.n * 4);
                _ = p.add(.input, s.n * s.k * 4);
                _ = p.add(.input, s.rows * s.n * 4);
                _ = p.add(.scratch, s.rows * H * s.n * 4);
                _ = p.add(.output, s.rows * H * s.k * 4);
                p.out_count = s.rows * H * s.k;
            },
        }
        return p;
    }

    pub fn fill(x: *const MlaCase, s: c.Shape, f: g.Fill, seed: u64, data: [][]u8) !void {
        switch (x.op) {
            .absorb_kvb, .unabsorb_kvb => {
                const xs = std.mem.bytesAsSlice(f32, data[3]);
                if (f == .stress) {
                    for (0..s.rows * 2) |r| m32.fillStressPair(xs[r * s.k ..][0..s.k], seed + r);
                    m32.fillAffine(data[0], data[1], data[2], seed + 1, true);
                } else {
                    m32.fillRandF32(xs, seed, 2.0);
                    m32.fillAffine(data[0], data[1], data[2], seed + 1, false);
                    if (f == .nonfinite) m32.plantF32(xs, s.rows * 2, s.k);
                }
            },
            .per_head_affine => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                if (f == .stress) {
                    for (0..s.rows * 2) |r| m32.fillStressPair(xs[r * s.k ..][0..s.k], seed + r);
                    m32.fillAffine(data[1], data[2], data[3], seed + 1, true);
                } else {
                    m32.fillRandF32(xs, seed, 2.0);
                    m32.fillAffine(data[1], data[2], data[3], seed + 1, false);
                    if (f == .nonfinite) m32.plantF32(xs, s.rows * 2, s.k);
                }
            },
            .index_scores => {
                const iq = std.mem.bytesAsSlice(f32, data[0]);
                m32.fillRandF32(iq, seed, 2.0);
                m32.fillRandF32(std.mem.bytesAsSlice(f32, data[1]), seed + 1, 1.0);
                m32.fillRandF32(std.mem.bytesAsSlice(f32, data[2]), seed + 2, 2.0);
                if (f == .nonfinite) m32.plantF32(iq, s.rows, 4 * 64);
            },
            .mla_scores => {
                const ql = std.mem.bytesAsSlice(f32, data[0]);
                const ks = std.mem.bytesAsSlice(f32, data[1]);
                const idx = std.mem.bytesAsSlice(i32, data[2]);
                for (0..s.rows) |r| for (0..s.n) |j| {
                    idx[r * s.n + j] = @intCast(j);
                };
                if (f == .stress) {
                    for (0..s.rows * 2) |r| m32.fillStressPair(ql[r * s.k ..][0..s.k], seed + r);
                    @memset(ks, 1.0);
                } else {
                    m32.fillRandF32(ql, seed, 2.0);
                    m32.fillRandF32(ks, seed + 1, 2.0);
                    if (f == .nonfinite) m32.plantF32(ql, s.rows * 2, s.k);
                }
            },
            .mla_softmax_values => {
                const sc = std.mem.bytesAsSlice(f32, data[0]);
                const ks = std.mem.bytesAsSlice(f32, data[1]);
                const idx = std.mem.bytesAsSlice(i32, data[2]);
                m32.fillRandF32(sc, seed, 2.0);
                m32.fillRandF32(ks, seed + 1, 2.0);
                for (0..s.rows) |r| for (0..s.n) |j| {
                    idx[r * s.n + j] = @intCast(j);
                };
                if (f == .nonfinite) {
                    m32.plantF32(sc, s.rows * 2, s.n);
                    for (@min(s.rows, 4)..s.rows) |r| for (0..s.n) |j| if ((j + r) % 3 == 0) {
                        idx[r * s.n + j] = -1;
                        sc[(r * 2) * s.n + j] = -std.math.inf(f32);
                        sc[(r * 2 + 1) * s.n + j] = -std.math.inf(f32);
                    };
                } else {
                    for (0..s.n) |j| {
                        sc[j] = -120.0 - 2.25 * @as(f32, @floatFromInt(j));
                        sc[s.n + j] = -145.0 + 0.75 * @as(f32, @floatFromInt(j));
                    }
                    if (s.rows > 1) for (0..s.n) |j| if (j % 3 == 1) {
                        idx[s.n + j] = -1;
                        sc[2 * s.n + j] = -std.math.inf(f32);
                        sc[3 * s.n + j] = -std.math.inf(f32);
                    } else {
                        sc[2 * s.n + j] = -110.0 - 1.5 * @as(f32, @floatFromInt(j));
                    };
                    if (s.rows > 2) for (0..s.n) |j| {
                        idx[2 * s.n + j] = -1;
                        sc[4 * s.n + j] = -std.math.inf(f32);
                        sc[5 * s.n + j] = -std.math.inf(f32);
                    };
                    for (@min(s.rows, 3)..s.rows) |r| {
                        const cut = @max(@as(usize, 1), s.n / 2 + (r % 3));
                        for (0..s.n) |j| if (j >= cut) {
                            idx[r * s.n + j] = -1;
                            sc[(r * 2) * s.n + j] = -std.math.inf(f32);
                            sc[(r * 2 + 1) * s.n + j] = -std.math.inf(f32);
                        } else {
                            sc[(r * 2) * s.n + j] = -105.0 - @as(f32, @floatFromInt(r * 3 + j));
                        };
                    }
                }
            },
        }
    }

    pub fn encode(x: *const MlaCase, e: mtl.ComputeEncoder, r: []const rig_.Ref, s: c.Shape) void {
        e.setPipeline(x.pipe);
        const rows: u32 = @intCast(s.rows);
        const n: u32 = @intCast(s.n);
        const k: u32 = @intCast(s.k);
        for (r, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        switch (x.op) {
            .absorb_kvb => {
                e.setValue(mla32.KvbArgs{ .rows = rows, .heads = 2, .nope = k, .v_dim = n, .kv_lora = n, .q_stride = 2 * k, .bits = 4, .group = 64 }, 5);
                e.dispatchGroups(mtl.Size.of((n + 3) / 4, rows * 2, 1), mtl.Size.of(128, 1, 1));
            },
            .unabsorb_kvb => {
                e.setValue(mla32.KvbArgs{ .rows = rows, .heads = 2, .nope = n, .v_dim = n, .kv_lora = k, .q_stride = 0, .bits = 4, .group = 64 }, 5);
                e.dispatchGroups(mtl.Size.of((n + 3) / 4, rows * 2, 1), mtl.Size.of(128, 1, 1));
            },
            .per_head_affine => {
                e.setValue(mla32.HeadAffineArgs{ .rows = rows, .heads = 2, .in_dim = k, .out_dim = n, .ldx = 2 * k, .ldo = 2 * n, .bits = 4, .group = 64 }, 5);
                e.dispatchGroups(mtl.Size.of((n + 3) / 4, rows * 2, 1), mtl.Size.of(128, 1, 1));
            },
            .index_scores => {
                const blocks: u32 = (16 + rows) / 4;
                e.setValue(mla32.IndexArgs{ .rows = rows, .p0 = 16, .q_stride = 256, .w_stride = 4, .s_stride = blocks, .i_heads = 4, .i_dim = 64, .kpool = 4 }, 4);
                e.dispatchGroups(mtl.Size.of((blocks + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
            },
            .mla_scores => {
                e.setValue(mla32.AttnArgs{ .rows = rows, .heads = 2, .kv_lora = k, .p0 = 0, .score_stride = n, .max_keys = n, .key_width = n, .key_length = n, .sparse = 1, .scale = 1.0 / 16.0 }, 4);
                e.dispatchGroups(mtl.Size.of((n + 3) / 4, rows * 2, 1), mtl.Size.of(128, 1, 1));
            },
            .mla_softmax_values => {
                e.setValue(mla32.AttnArgs{ .rows = rows, .heads = 2, .kv_lora = k, .p0 = 0, .score_stride = n, .max_keys = n, .key_width = n, .key_length = n, .sparse = 1, .scale = 1.0 / 16.0 }, 5);
                e.dispatchGroups(mtl.Size.of(2, rows, 1), mtl.Size.of(256, 1, 1));
            },
        }
    }

    pub fn reference(x: *const MlaCase, s: c.Shape, data: [][]u8, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        switch (x.op) {
            .absorb_kvb => {
                const w = std.mem.bytesAsSlice(u32, data[0]);
                const sc = std.mem.bytesAsSlice(u16, data[1]);
                const bi = std.mem.bytesAsSlice(u16, data[2]);
                const qp = std.mem.bytesAsSlice(f32, data[3]);
                const rw = s.n * 4 / 32;
                const rg = s.n / 64;
                for (0..s.rows) |r| for (0..2) |h| for (0..s.n) |col| {
                    var acc: f64 = 0;
                    var mg: f64 = 0;
                    for (0..s.k) |kk| {
                        const wr = h * (s.k + s.n) + kk;
                        const t = @as(f64, qp[(r * 2 + h) * s.k + kk]) * (m32.dequantCode(w, rw, wr, col, 4) * c.fromBf16(sc[wr * rg + col / 64]) + c.fromBf16(bi[wr * rg + col / 64]));
                        acc += t;
                        mg += @abs(t);
                    }
                    want[(r * 2 + h) * s.n + col] = acc;
                    mag[(r * 2 + h) * s.n + col] = mg;
                };
            },
            .unabsorb_kvb => {
                const w = std.mem.bytesAsSlice(u32, data[0]);
                const sc = std.mem.bytesAsSlice(u16, data[1]);
                const bi = std.mem.bytesAsSlice(u16, data[2]);
                const att = std.mem.bytesAsSlice(f32, data[3]);
                const rw = s.k * 4 / 32;
                const rg = s.k / 64;
                for (0..s.rows) |r| for (0..2) |h| for (0..s.n) |col| {
                    const wr = h * (s.n + s.n) + s.n + col;
                    var acc: f64 = 0;
                    var mg: f64 = 0;
                    for (0..s.k) |kk| {
                        const t = @as(f64, att[(r * 2 + h) * s.k + kk]) * (m32.dequantCode(w, rw, wr, kk, 4) * c.fromBf16(sc[wr * rg + kk / 64]) + c.fromBf16(bi[wr * rg + kk / 64]));
                        acc += t;
                        mg += @abs(t);
                    }
                    want[(r * 2 + h) * s.n + col] = acc;
                    mag[(r * 2 + h) * s.n + col] = mg;
                };
            },
            .per_head_affine => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                const w = std.mem.bytesAsSlice(u32, data[1]);
                const sc = std.mem.bytesAsSlice(u16, data[2]);
                const bi = std.mem.bytesAsSlice(u16, data[3]);
                const rw = s.k * 4 / 32;
                const rg = s.k / 64;
                for (0..s.rows) |r| for (0..2) |h| for (0..s.n) |col| {
                    const wr = h * s.n + col;
                    var acc: f64 = 0;
                    var mg: f64 = 0;
                    for (0..s.k) |kk| {
                        const t = @as(f64, xs[(r * 2 + h) * s.k + kk]) * (m32.dequantCode(w, rw, wr, kk, 4) * c.fromBf16(sc[wr * rg + kk / 64]) + c.fromBf16(bi[wr * rg + kk / 64]));
                        acc += t;
                        mg += @abs(t);
                    }
                    want[(r * 2 + h) * s.n + col] = acc;
                    mag[(r * 2 + h) * s.n + col] = mg;
                };
            },
            .index_scores => {
                const blocks = (16 + s.rows) / 4;
                const iq = std.mem.bytesAsSlice(f32, data[0]);
                const iw = std.mem.bytesAsSlice(f32, data[1]);
                const pl = std.mem.bytesAsSlice(f32, data[2]);
                for (0..s.rows) |r| {
                    const rb = (16 + r + 1) / 4;
                    for (0..blocks) |blk| {
                        if (blk >= rb) {
                            want[r * blocks + blk] = -std.math.inf(f64);
                            continue;
                        }
                        var tot: f64 = 0;
                        var mg: f64 = 0;
                        for (0..4) |h| {
                            var dot: f64 = 0;
                            for (0..64) |d| dot += @as(f64, iq[r * 256 + h * 64 + d]) * @as(f64, pl[blk * 64 + d]);
                            const relu = if (std.math.isNan(dot)) dot else @max(dot, 0.0);
                            const t = @as(f64, iw[r * 4 + h]) * relu;
                            tot += t;
                            mg += @abs(t) + @abs(@as(f64, iw[r * 4 + h])) * 10.0;
                        }
                        want[r * blocks + blk] = tot;
                        mag[r * blocks + blk] = mg;
                    }
                }
            },
            .mla_scores => {
                const ql = std.mem.bytesAsSlice(f32, data[0]);
                const ks = std.mem.bytesAsSlice(f32, data[1]);
                for (0..s.rows * 2) |bh| for (0..s.n) |j| {
                    var dot: f64 = 0;
                    var mg: f64 = 0;
                    for (0..s.k) |d| {
                        const t = @as(f64, ql[bh * s.k + d]) * @as(f64, ks[j * s.k + d]);
                        dot += t;
                        mg += @abs(t);
                    }
                    want[bh * s.n + j] = dot * (1.0 / 16.0);
                    mag[bh * s.n + j] = mg * (1.0 / 16.0);
                };
            },
            .mla_softmax_values => {
                const sc = std.mem.bytesAsSlice(f32, data[0]);
                const ks = std.mem.bytesAsSlice(f32, data[1]);
                const idx = std.mem.bytesAsSlice(i32, data[2]);
                for (0..s.rows * 2) |bh| {
                    const r = bh / 2;
                    var m: f64 = -std.math.inf(f64);
                    for (0..s.n) |j| {
                        const v: f64 = sc[bh * s.n + j];
                        m = if (std.math.isNan(m) or std.math.isNan(v)) std.math.nan(f64) else @max(m, v);
                    }
                    var pr: [32]f64 = undefined;
                    var denom: f64 = 0;
                    for (0..s.n) |j| {
                        const v: f64 = sc[bh * s.n + j];
                        pr[j] = if (std.math.isNan(m)) std.math.nan(f64) else if (v == -std.math.inf(f64)) 0.0 else @exp(v - m);
                        denom += pr[j];
                    }
                    const zero_masked = !std.math.isNan(m) and denom == 0.0;
                    for (0..s.k) |d| {
                        if (zero_masked) {
                            want[bh * s.k + d] = 0.0;
                            mag[bh * s.k + d] = 0.0;
                            continue;
                        }
                        var acc: f64 = 0;
                        var mg: f64 = 0;
                        for (0..s.n) |j| {
                            const ki = idx[r * s.n + j];
                            if (ki >= 0 and @as(usize, @intCast(ki)) < s.n) {
                                const t = pr[j] * @as(f64, ks[@as(usize, @intCast(ki)) * s.k + d]);
                                acc += t;
                                mg += @abs(t);
                            }
                        }
                        want[bh * s.k + d] = acc / denom;
                        mag[bh * s.k + d] = mg / denom;
                    }
                }
            },
        }
    }

    pub fn simulate(x: *const MlaCase, s: c.Shape, data: [][]u8, acc: c.Accum, order: g.Order, out: []f64) !void {
        var terms: [256]f64 = undefined;
        switch (x.op) {
            .absorb_kvb => {
                const w = std.mem.bytesAsSlice(u32, data[0]);
                const sc = std.mem.bytesAsSlice(u16, data[1]);
                const bi = std.mem.bytesAsSlice(u16, data[2]);
                const qp = std.mem.bytesAsSlice(f32, data[3]);
                const rw = s.n * 4 / 32;
                const rg = s.n / 64;
                for (0..s.rows) |r| for (0..2) |h| for (0..s.n) |col| {
                    for (0..s.k) |kk| {
                        const wr = h * (s.k + s.n) + kk;
                        terms[kk] = @as(f64, qp[(r * 2 + h) * s.k + kk]) * (m32.dequantCode(w, rw, wr, col, 4) * c.fromBf16(sc[wr * rg + col / 64]) + c.fromBf16(bi[wr * rg + col / 64]));
                    }
                    out[(r * 2 + h) * s.n + col] = m32.sumOrder(acc, order, terms[0..s.k]);
                };
            },
            .unabsorb_kvb => {
                const w = std.mem.bytesAsSlice(u32, data[0]);
                const sc = std.mem.bytesAsSlice(u16, data[1]);
                const bi = std.mem.bytesAsSlice(u16, data[2]);
                const att = std.mem.bytesAsSlice(f32, data[3]);
                const rw = s.k * 4 / 32;
                const rg = s.k / 64;
                for (0..s.rows) |r| for (0..2) |h| for (0..s.n) |col| {
                    const wr = h * (s.n + s.n) + s.n + col;
                    for (0..s.k) |kk| terms[kk] = @as(f64, att[(r * 2 + h) * s.k + kk]) * (m32.dequantCode(w, rw, wr, kk, 4) * c.fromBf16(sc[wr * rg + kk / 64]) + c.fromBf16(bi[wr * rg + kk / 64]));
                    out[(r * 2 + h) * s.n + col] = m32.sumOrder(acc, order, terms[0..s.k]);
                };
            },
            .per_head_affine => {
                const xs = std.mem.bytesAsSlice(f32, data[0]);
                const w = std.mem.bytesAsSlice(u32, data[1]);
                const sc = std.mem.bytesAsSlice(u16, data[2]);
                const bi = std.mem.bytesAsSlice(u16, data[3]);
                const rw = s.k * 4 / 32;
                const rg = s.k / 64;
                for (0..s.rows) |r| for (0..2) |h| for (0..s.n) |col| {
                    const wr = h * s.n + col;
                    for (0..s.k) |kk| terms[kk] = @as(f64, xs[(r * 2 + h) * s.k + kk]) * (m32.dequantCode(w, rw, wr, kk, 4) * c.fromBf16(sc[wr * rg + kk / 64]) + c.fromBf16(bi[wr * rg + kk / 64]));
                    out[(r * 2 + h) * s.n + col] = m32.sumOrder(acc, order, terms[0..s.k]);
                };
            },
            .mla_scores => {
                const ql = std.mem.bytesAsSlice(f32, data[0]);
                const ks = std.mem.bytesAsSlice(f32, data[1]);
                for (0..s.rows * 2) |bh| for (0..s.n) |j| {
                    for (0..s.k) |d| terms[d] = @as(f64, ql[bh * s.k + d]) * @as(f64, ks[j * s.k + d]);
                    out[bh * s.n + j] = m32.sumOrder(acc, order, terms[0..s.k]) * (1.0 / 16.0);
                };
            },
            else => @memset(out, 0),
        }
    }
};

pub fn collect(s: *bits.Suite, only: ?[]const u8) !void {
    const ops = [_]Op{ .absorb_kvb, .unabsorb_kvb, .per_head_affine, .index_scores, .mla_scores, .mla_softmax_values };
    for (ops) |op| {
        if (s.wanted(only, MlaCase.nameOf(op, null))) try m32.addCase(s, MlaCase, try MlaCase.init(s, op, null));
    }
    const ctrls = [_]struct { op: Op, gate: g.Gate }{
        .{ .op = .absorb_kvb, .gate = .sums },
        .{ .op = .unabsorb_kvb, .gate = .sums },
        .{ .op = .per_head_affine, .gate = .sums },
        .{ .op = .index_scores, .gate = .nonfinite },
        .{ .op = .mla_scores, .gate = .sums },
        .{ .op = .mla_softmax_values, .gate = .shapes },
    };
    for (ctrls) |ct| {
        if (s.wanted(only, MlaCase.nameOf(ct.op, ct.gate))) try m32.addCase(s, MlaCase, try MlaCase.init(s, ct.op, ct.gate));
    }
}
