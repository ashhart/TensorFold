//! Five-gate Metal contract suite for clean-room `utq_rot_bf16` and `utq_proj_bf16` kernels and planted controls.

const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const proj = @import("utq_metal_proj");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const utq = tf.utq;
const Pipes = proj.PipelinesFor(mtl);

const base = "core utq ";
const rot_sums_why = "bf16 output rounds intermediate 128-pt sums; fp16 overflows to Inf/NaN while fp32 is exact";

pub const Kind = enum { rot, proj };
pub const Control = enum { none, drop_nan, drop_partial, half_accum };

pub const Variant = struct {
    name: []const u8,
    kind: Kind,
    bpw_x2: u8 = 6,
    cb: utq.CodebookId = .gauss128_i8,
    ctl: Control = .none,
};

const variants = [_]Variant{
    .{ .name = base ++ "rot bf16", .kind = .rot },
    .{ .name = base ++ "proj cb0 r3", .kind = .proj, .bpw_x2 = 3, .cb = .gauss128_i8 },
    .{ .name = base ++ "proj cb0 r6", .kind = .proj, .bpw_x2 = 6, .cb = .gauss128_i8 },
    .{ .name = base ++ "proj cb1 r8", .kind = .proj, .bpw_x2 = 8, .cb = .gauss512_i8 },
    .{ .name = base ++ "proj cb1 r12", .kind = .proj, .bpw_x2 = 12, .cb = .gauss512_i8 },
    .{ .name = base ++ "proj cb2 r8", .kind = .proj, .bpw_x2 = 8, .cb = .gauss1024_i8 },
    .{ .name = base ++ "proj cb2 r10", .kind = .proj, .bpw_x2 = 10, .cb = .gauss1024_i8 },
    .{ .name = base ++ "rot control: dropped nan", .kind = .rot, .ctl = .drop_nan },
    .{ .name = base ++ "proj control: dropped partial", .kind = .proj, .bpw_x2 = 6, .cb = .gauss128_i8, .ctl = .drop_partial },
    .{ .name = base ++ "proj control: fp16 accum", .kind = .proj, .bpw_x2 = 6, .cb = .gauss128_i8, .ctl = .half_accum },
};

const rot_served = [_]c.Shape{
    .{ .rows = 4, .n = 128, .k = 128 },
    .{ .rows = 1, .n = 256, .k = 190 },
    .{ .rows = 2, .n = 256, .k = 256 },
};

const proj_served = [_]c.Shape{
    .{ .rows = 4, .n = 32, .k = 128 },
    .{ .rows = 1, .n = 64, .k = 256 },
    .{ .rows = 8, .n = 45, .k = 256 },
};

fn rotDepth(_: c.Shape) usize {
    return 128;
}

fn projDepth(s: c.Shape) usize {
    return s.k;
}

fn f32ToBf16Bits(v: f32) u16 {
    const r = utq.oracle.bf16Round(v);
    return @truncate(@as(u32, @bitCast(r)) >> 16);
}

fn bf16BitsToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn fwht128InAcc(vals: *[128]f64, acc: c.Accum) void {
    var step: usize = 1;
    while (step < 128) : (step <<= 1) {
        var b: usize = 0;
        while (b < 128) : (b += step * 2) {
            for (0..step) |i| {
                const a0 = vals[b + i];
                const b0 = vals[b + i + step];
                const s = a0 + b0;
                const d = a0 - b0;
                vals[b + i] = switch (acc) {
                    .f16 => @as(f16, @floatCast(s)),
                    .bf16 => bf16BitsToF32(f32ToBf16Bits(@floatCast(s))),
                    .f32 => @as(f32, @floatCast(s)),
                    .none => s,
                };
                vals[b + i + step] = switch (acc) {
                    .f16 => @as(f16, @floatCast(d)),
                    .bf16 => bf16BitsToF32(f32ToBf16Bits(@floatCast(d))),
                    .f32 => @as(f32, @floatCast(d)),
                    .none => d,
                };
            }
        }
    }
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    pipes: *const Pipes,
    owned_pipes: ?Pipes = null,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    x_f32: []f32 = &.{},
    x_bf16_u16: []u16 = &.{},
    signs: []u32 = &.{},
    tw: []u32 = &.{},
    scales: []f32 = &.{},
    ref_x: rig_.Ref = undefined,
    ref_signs: rig_.Ref = undefined,
    ref_words: rig_.Ref = undefined,
    ref_scales: rig_.Ref = undefined,
    ref_lut: rig_.Ref = undefined,
    ref_out: rig_.Ref = undefined,

    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, shared: *const Pipes, v: Variant) !Probe {
        var owned: ?Pipes = null;
        if (v.ctl != .none) {
            const needle: []const u8 = switch (v.ctl) {
                .drop_nan => "v = float(bfloat(x_in[row * args.orig_k + k]));",
                .drop_partial => "(partial[2][lane] + partial[3][lane])",
                .half_accum => "float acc = 0.0f;",
                .none => unreachable,
            };
            const repl: []const u8 = switch (v.ctl) {
                .drop_nan => "float raw_x = x_in[row * args.orig_k + k]; v = isfinite(raw_x) ? float(bfloat(raw_x)) : 0.0f;",
                .drop_partial => "(partial[2][lane])",
                .half_accum => "half acc = half(0.0h);",
                .none => unreachable,
            };
            if (std.mem.indexOf(u8, sources.core_utq_proj, needle) == null) return error.ControlNotPlanted;
            var src = try std.mem.replaceOwned(u8, a, sources.core_utq_proj, needle, repl);
            defer a.free(src);
            if (v.ctl == .half_accum) {
                const fma_n = "acc = fma(q0, float(x_row[k0]), acc);\n                acc = fma(q1, float(x_row[k0 + 1u]), acc);";
                const fma_r = "acc += half(q0) * half(float(x_row[k0])); acc += half(q1) * half(float(x_row[k0 + 1u]));";
                const src2 = try std.mem.replaceOwned(u8, a, src, fma_n, fma_r);
                a.free(src);
                src = src2;
            }
            owned = try Pipes.loadSource(device, src);
        }
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .v = v, .pipes = shared, .owned_pipes = owned };
    }

    fn deinit(p: *Probe) void {
        p.drop();
        if (p.owned_pipes) |*op| op.deinit();
        p.rig.deinit();
    }

    fn drop(p: *Probe) void {
        p.a.free(p.x_f32);
        p.a.free(p.x_bf16_u16);
        p.a.free(p.signs);
        p.a.free(p.tw);
        p.a.free(p.scales);
        p.x_f32 = &.{};
        p.x_bf16_u16 = &.{};
        p.signs = &.{};
        p.tw = &.{};
        p.scales = &.{};
        p.rig.reset();
    }

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        if (p.v.kind == .rot) {
            if ((shape.n % utq.format.hadamard_block) != 0 or shape.k > shape.n) return false;
        } else {
            if ((shape.k % utq.format.hadamard_block) != 0) return false;
        }
        p.drop();
        p.shape = shape;
        p.fill = fill;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();

        if (p.v.kind == .rot) {
            const k_pad = shape.n;
            const orig_k = shape.k;
            p.x_f32 = try p.a.alloc(f32, shape.rows * orig_k);
            p.signs = try p.a.alloc(u32, k_pad >> 5);
            if (fill == .stress) {
                @memset(p.signs, 0);
                for (0..shape.rows) |r| {
                    const row = p.x_f32[r * orig_k ..][0..orig_k];
                    for (row, 0..) |*v, i| v.* = if (i == 0) 65536.0 else if (i == 1) -65536.0 else 1.0;
                }
            } else {
                for (p.signs) |*s| s.* = rng.int(u32);
                for (p.x_f32) |*v| v.* = utq.oracle.bf16Round((rng.float(f32) * 2.0 - 1.0) * 1.5);
                if (fill == .nonfinite) {
                    p.x_f32[0] = std.math.nan(f32);
                    if (shape.rows > 1) p.x_f32[orig_k] = std.math.inf(f32);
                    if (shape.rows > 2) p.x_f32[2 * orig_k] = -std.math.inf(f32);
                    if (shape.rows > 3) {
                        p.x_f32[3 * orig_k] = std.math.inf(f32);
                        p.x_f32[3 * orig_k + 1] = -std.math.inf(f32);
                    }
                }
            }
            p.ref_x = try p.rig.input(std.mem.sliceAsBytes(p.x_f32));
            p.ref_signs = try p.rig.input(std.mem.sliceAsBytes(p.signs));
            p.ref_out = try p.rig.output(shape.rows * k_pad * 2);
            return true;
        }

        const n_rt = (shape.n + utq.format.tile_rows - 1) / utq.format.tile_rows;
        const n_pad = n_rt * utq.format.tile_rows;
        const n_cb = shape.k / utq.format.tile_cols;
        const nw = utq.format.tileWords(p.v.bpw_x2);

        p.tw = try p.a.alloc(u32, n_rt * n_cb * nw);
        p.scales = try p.a.alloc(f32, n_pad);
        p.x_f32 = try p.a.alloc(f32, shape.rows * shape.k);
        p.x_bf16_u16 = try p.a.alloc(u16, shape.rows * shape.k);

        for (p.tw) |*w| w.* = rng.int(u32);
        if (fill == .stress) {
            // Mirror second half of K tiles onto first half so +/-16384 cancel exactly in FP32 in any order.
            const half_cb = n_cb / 2;
            for (0..n_rt) |rt| {
                for (0..half_cb) |cb_i| {
                    const src = p.tw[(rt * n_cb + cb_i) * nw ..][0..nw];
                    const dst = p.tw[(rt * n_cb + half_cb + cb_i) * nw ..][0..nw];
                    @memcpy(dst, src);
                }
            }
            @memset(p.scales, 1.0);
            const half_k = shape.k / 2;
            for (0..shape.rows) |r| {
                for (0..shape.k) |k| {
                    // 2^17 overflows FP16 and drops 2^6 in BF16, while 2^22 / 2^-1 = 2^23 stays exact in FP32.
                    const v: f32 = if ((k & 3) == 0) (if (k < half_k) 131072.0 else -131072.0) else 64.0;
                    p.x_f32[r * shape.k + k] = v;
                    p.x_bf16_u16[r * shape.k + k] = f32ToBf16Bits(v);
                }
            }
        } else {
            for (p.scales) |*s| s.* = 0.5 + rng.float(f32);
            for (p.x_f32, p.x_bf16_u16) |*xf, *xh| {
                const v = utq.oracle.bf16Round((rng.float(f32) * 2.0 - 1.0) * 1.5);
                xf.* = v;
                xh.* = f32ToBf16Bits(v);
            }
            if (fill == .nonfinite) {
                p.x_f32[0] = std.math.nan(f32);
                p.x_bf16_u16[0] = f32ToBf16Bits(std.math.nan(f32));
                if (shape.rows > 1) {
                    p.x_f32[shape.k] = std.math.inf(f32);
                    p.x_bf16_u16[shape.k] = f32ToBf16Bits(std.math.inf(f32));
                }
                if (shape.rows > 2) {
                    p.x_f32[2 * shape.k] = -std.math.inf(f32);
                    p.x_bf16_u16[2 * shape.k] = f32ToBf16Bits(-std.math.inf(f32));
                }
                if (shape.rows > 3) {
                    p.x_f32[3 * shape.k] = std.math.inf(f32);
                    p.x_bf16_u16[3 * shape.k] = f32ToBf16Bits(std.math.inf(f32));
                    p.x_f32[3 * shape.k + 1] = -std.math.inf(f32);
                    p.x_bf16_u16[3 * shape.k + 1] = f32ToBf16Bits(-std.math.inf(f32));
                }
            }
        }

        p.ref_words = try p.rig.input(std.mem.sliceAsBytes(p.tw));
        p.ref_scales = try p.rig.input(std.mem.sliceAsBytes(p.scales));
        p.ref_x = try p.rig.input(std.mem.sliceAsBytes(p.x_bf16_u16));
        p.ref_lut = try p.rig.input(utq.luts.canonical_blob);
        p.ref_out = try p.rig.output(shape.rows * shape.n * 4);
        return true;
    }

    pub fn run(p: *Probe) !void {
        const active = if (p.owned_pipes) |*op| op else p.pipes;
        const pass = p.rig.begin();
        if (p.v.kind == .rot) {
            const args = try proj.makeRotArgs(p.shape.k, p.shape.n, p.shape.rows);
            active.encodeRotate(
                pass.e,
                .{ .buf = p.ref_x.buf, .off = p.ref_x.off },
                .{ .buf = p.ref_signs.buf, .off = p.ref_signs.off },
                .{ .buf = p.ref_out.buf, .off = p.ref_out.off },
                args,
            );
        } else {
            const n_rt = (p.shape.n + utq.format.tile_rows - 1) / utq.format.tile_rows;
            const n_cb = p.shape.k / utq.format.tile_cols;
            const args = try proj.makeProjArgs(n_rt, n_cb, p.shape.n, p.shape.rows, p.v.bpw_x2, p.v.cb);
            active.encodeProject(
                pass.e,
                .{ .buf = p.ref_words.buf, .off = p.ref_words.off },
                .{ .buf = p.ref_scales.buf, .off = p.ref_scales.off },
                .{ .buf = p.ref_x.buf, .off = p.ref_x.off },
                .{ .buf = p.ref_lut.buf, .off = p.ref_lut.off },
                .{ .buf = p.ref_out.buf, .off = p.ref_out.off },
                args,
            );
        }
        try p.rig.finish(pass);
    }

    pub fn count(p: *Probe) usize {
        return p.shape.rows * p.shape.n;
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        if (p.v.kind == .rot) {
            const k_pad = p.shape.n;
            const orig_k = p.shape.k;
            const inv = utq.format.inv_sqrt_128_f64;
            for (0..p.shape.rows) |r| {
                const x_row = p.x_f32[r * orig_k ..][0..orig_k];
                var blk: usize = 0;
                while (blk < k_pad) : (blk += 128) {
                    var vals: [128]f64 = undefined;
                    var block_mag: f64 = 0;
                    for (0..128) |i| {
                        const k = blk + i;
                        const xv: f64 = if (k < orig_k) utq.oracle.bf16Round(x_row[k]) else 0.0;
                        const bit: u1 = @truncate(p.signs[k >> 5] >> @as(u5, @intCast(k & 31)));
                        vals[i] = if (bit == 1) -xv else xv;
                        block_mag += @abs(xv);
                    }
                    fwht128InAcc(&vals, .none);
                    for (0..128) |i| {
                        want[r * k_pad + blk + i] = vals[i] * inv;
                        mag[r * k_pad + blk + i] = block_mag * inv;
                    }
                }
            }
            return;
        }

        const n_rt = (p.shape.n + utq.format.tile_rows - 1) / utq.format.tile_rows;
        const n_cb = p.shape.k / utq.format.tile_cols;
        const nw = utq.format.tileWords(p.v.bpw_x2);
        const lut = utq.luts.slice(p.v.cb);
        for (0..p.shape.rows) |row| {
            const x_row = p.x_f32[row * p.shape.k ..][0..p.shape.k];
            try utq.oracle.projectTrellisF64(
                std.mem.sliceAsBytes(p.tw),
                std.mem.sliceAsBytes(p.scales),
                x_row,
                n_rt,
                n_cb,
                p.shape.n,
                p.v.bpw_x2,
                p.v.cb,
                want[row * p.shape.n ..][0..p.shape.n],
            );
            for (0..p.shape.n) |r_idx| {
                const rt = r_idx / utq.format.tile_rows;
                const lane: u5 = @intCast(r_idx % utq.format.tile_rows);
                var m: f64 = 0;
                for (0..n_cb) |cb_i| {
                    const tile = p.tw[(rt * n_cb + cb_i) * nw ..][0..nw];
                    const states = utq.format.unpackTileLaneStates(tile, p.v.bpw_x2, lane);
                    for (0..utq.format.tile_cols) |ci| {
                        const q: i8 = lut[utq.format.hashIndex(states[ci], p.v.cb)];
                        m += @abs(@as(f64, @floatFromInt(q)) * utq.format.inv_128_f64 * @as(f64, x_row[cb_i * 8 + ci]));
                    }
                }
                mag[row * p.shape.n + r_idx] = m * @abs(@as(f64, p.scales[r_idx]));
            }
        }
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        if (p.v.kind == .rot) {
            const k_pad = p.shape.n;
            const orig_k = p.shape.k;
            const inv = utq.format.inv_sqrt_128_f64;
            for (0..p.shape.rows) |r| {
                const x_row = p.x_f32[r * orig_k ..][0..orig_k];
                var blk: usize = 0;
                while (blk < k_pad) : (blk += 128) {
                    var vals: [128]f64 = undefined;
                    for (0..128) |i| {
                        const k = blk + i;
                        const xv: f64 = if (k < orig_k) utq.oracle.bf16Round(x_row[k]) else 0.0;
                        const bit: u1 = @truncate(p.signs[k >> 5] >> @as(u5, @intCast(k & 31)));
                        vals[i] = if (bit == 1) -xv else xv;
                    }
                    fwht128InAcc(&vals, acc);
                    for (0..128) |i| out[r * k_pad + blk + i] = vals[i] * inv;
                }
            }
            return;
        }

        const n_cb = p.shape.k / utq.format.tile_cols;
        const nw = utq.format.tileWords(p.v.bpw_x2);
        const lut = utq.luts.slice(p.v.cb);
        const terms = try p.a.alloc(f64, p.shape.k);
        defer p.a.free(terms);
        for (0..p.shape.rows) |row| {
            const x_row = p.x_f32[row * p.shape.k ..][0..p.shape.k];
            for (0..p.shape.n) |r_idx| {
                const rt = r_idx / utq.format.tile_rows;
                const lane: u5 = @intCast(r_idx % utq.format.tile_rows);
                for (0..n_cb) |cb_i| {
                    const tile = p.tw[(rt * n_cb + cb_i) * nw ..][0..nw];
                    const states = utq.format.unpackTileLaneStates(tile, p.v.bpw_x2, lane);
                    for (0..utq.format.tile_cols) |ci| {
                        const q: i8 = lut[utq.format.hashIndex(states[ci], p.v.cb)];
                        terms[cb_i * 8 + ci] = @as(f64, @floatFromInt(q)) * utq.format.inv_128_f64 * @as(f64, x_row[cb_i * 8 + ci]);
                    }
                }
                out[row * p.shape.n + r_idx] = contract.rows.sumIn(acc, order, terms) * @as(f64, p.scales[r_idx]);
            }
        }
    }

    pub fn check(p: *Probe, at: g.Gate) !?[]const u8 {
        if (at == .nonfinite) {
            const got = try p.rig.outputBytes();
            const n = p.count();
            const want = try p.a.alloc(f64, n);
            defer p.a.free(want);
            const mag = try p.a.alloc(f64, n);
            defer p.a.free(mag);
            try p.reference(want, mag);
            const sp = p.kernel().spec;
            for (want, 0..) |w, i| {
                if (c.classOf(c.read(sp.out, got, i)) != c.classOf(w)) return "output non-finite class differed from float64";
            }
            return null;
        }
        if (at != .shapes) return null;
        const got = try p.rig.outputBytes();
        const n = p.count();

        // 1. Exact 0-ULP bit equality against fixed-order scalar oracle (normal-range inputs).
        if (p.v.kind == .rot) {
            const k_pad = p.shape.n;
            const orig_k = p.shape.k;
            const rot_ref = try p.a.alloc(f32, k_pad);
            defer p.a.free(rot_ref);
            for (0..p.shape.rows) |r| {
                try utq.oracle.rotateInputBf16(p.x_f32[r * orig_k ..][0..orig_k], std.mem.sliceAsBytes(p.signs), orig_k, k_pad, rot_ref);
                for (0..k_pad) |k| {
                    const idx = r * k_pad + k;
                    const got_bits = std.mem.readInt(u16, got[idx * 2 ..][0..2], .little);
                    const ref_bits = f32ToBf16Bits(rot_ref[k]);
                    if (got_bits != ref_bits) return "utq_rot_bf16 differed from fixed-order scalar oracle";
                }
            }
        } else {
            const n_rt = (p.shape.n + utq.format.tile_rows - 1) / utq.format.tile_rows;
            const n_cb = p.shape.k / utq.format.tile_cols;
            const y32 = try p.a.alloc(f32, p.shape.n);
            defer p.a.free(y32);
            for (0..p.shape.rows) |row| {
                try utq.oracle.projectTrellisF32Ordered(
                    std.mem.sliceAsBytes(p.tw),
                    std.mem.sliceAsBytes(p.scales),
                    p.x_f32[row * p.shape.k ..][0..p.shape.k],
                    n_rt,
                    n_cb,
                    p.shape.n,
                    p.v.bpw_x2,
                    p.v.cb,
                    .strided,
                    y32,
                );
                for (0..p.shape.n) |r_idx| {
                    const idx = row * p.shape.n + r_idx;
                    const got_bits = std.mem.readInt(u32, got[idx * 4 ..][0..4], .little);
                    const ref_bits: u32 = @bitCast(y32[r_idx]);
                    if (got_bits != ref_bits) return "utq_proj_bf16 differed from strided FP32 oracle";
                }
            }
        }

        // 2. Independent FP64 formula within contract bound.
        const want = try p.a.alloc(f64, n);
        defer p.a.free(want);
        const mag = try p.a.alloc(f64, n);
        defer p.a.free(mag);
        try p.reference(want, mag);
        const sp = p.kernel().spec;
        for (want, mag, 0..) |w, m, i| {
            const v = c.read(sp.out, got, i);
            const limit = c.bound(sp, p.shape, w, m);
            if (v != w and !(@abs(v - w) <= limit)) return "UTQ Metal output exceeded float64 contract bound";
        }
        return null;
    }

    pub fn kernel(p: *Probe) g.Kernel {
        const is_rot = p.v.kind == .rot;
        return .{
            .spec = .{
                .name = p.v.name,
                .accum = .f32,
                .depth = if (is_rot) rotDepth else projDepth,
                .ops = if (is_rot) 2 else 1,
                .out = if (is_rot) .bf16 else .f32,
                .nan = .propagate,
                .tiles = if (is_rot)
                    .{ .{}, .{ .size = 128, .step = 128, .min = 128 }, .{} }
                else
                    .{ .{}, .{ .size = 32, .step = 1, .min = 1 }, .{ .size = 128, .step = 128, .min = 128 } },
                .served = if (is_rot) &rot_served else &proj_served,
                .sums = if (is_rot) .{ .f16 = 100, .bf16 = 0, .exact = false, .why = rot_sums_why } else .{ .f16 = 100, .bf16 = 100, .exact = true },
            },
            .ctx = p,
            .vt = &vt,
            .control = switch (p.v.ctl) {
                .none => null,
                .drop_nan => .nonfinite,
                .drop_partial => .shapes,
                .half_accum => .sums,
            },
        };
    }

    const vt = g.hooks(Probe);
};

pub const Suite = struct {
    a: std.mem.Allocator,
    shared: ?Pipes = null,
    probes: std.ArrayList(*Probe) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        var needed = false;
        for (variants) |v| {
            if (only == null or std.mem.indexOf(u8, v.name, only.?) != null) {
                needed = true;
                break;
            }
        }
        if (!needed) return s;
        s.shared = try Pipes.load(device);
        try s.shared.?.checkCompiledLimits();
        for (variants) |v| {
            if (only) |text| if (std.mem.indexOf(u8, v.name, text) == null) continue;
            const p = try a.create(Probe);
            errdefer a.destroy(p);
            p.* = try Probe.init(a, device, queue, &s.shared.?, v);
            errdefer p.deinit();
            try contract.register(a, &s.probes, kernels, p, p.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        if (s.shared) |*sh| sh.deinit();
        s.a.destroy(s);
    }
};
